"""Worker entry point. All outputs live in a new temporary directory."""

import hashlib
import json
import os
import random
import resource
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

from fixtures import _MASK, _geometry, _next_u64, _totals, oracle
from test_seeded import stream

RUST = Path("rust/target/release/replicas")
RATTLE = Path("client/bazel-bin/replicas")
ARMS = [(name, n) for name in ("production", "rayon", "rattle") for n in (1, 4)]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(args, **kwargs):
    print("+", *args, flush=True)
    start = time.monotonic()
    proc = subprocess.run(args, **kwargs)
    duration = time.monotonic() - start
    print(f"exit {proc.returncode} after {duration:.3f}s", flush=True)
    proc.check_returncode()
    return duration


def build():
    if Path("measure_guard.sh").exists():
        run(["bash", "measure_guard.sh"])
    for key in ["parallel", "rand"]:
        Path(key).mkdir()
        run(["tar", "-xzf", key + ".tar.gz", "--strip-components=1", "-C", key])
    # The expanded dependency trees contain many small files on the remote volume.
    # Rehydrate them locally from the content-addressed archives.
    for name in (
        "cargo/registry/cache",
        "cargo/registry/index",
        "repos/content_addressable",
    ):
        src = Path("/pilot-cache") / name
        if src.is_dir():
            shutil.copytree(src, name)
    bazel = ["bazel", "--host_jvm_args=-XX:ActiveProcessorCount=8"]
    bazel_s = run(
        [
            *bazel,
            "build",
            "--jobs=8",
            "--spawn_strategy=local",
            "--noshow_progress",
            "--repository_cache=" + str(Path("repos").resolve()),
            "//:replicas",
        ],
        cwd="client",
    )
    run([*bazel, "shutdown"], cwd="client")
    env = dict(
        os.environ,
        CARGO_HOME=str(Path("cargo").resolve()),
        RUSTFLAGS="-Ctarget-cpu=x86-64-v3",
    )
    rust_s = run(
        [
            "cargo",
            "build",
            "--locked",
            "--offline",
            "--release",
            "--jobs=6",
            "--bin",
            "replicas",
            "-p",
            "spin-sim",
        ],
        cwd="rust",
        env=env,
    )
    return dict(
        bazel_s=bazel_s,
        cargo_s=rust_s,
        rust=sha(RUST.read_bytes()),
        rattle=sha(RATTLE.read_bytes()),
    )


def child_cpu():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def replay(arm, case, table, expected=None):
    name, workers = arm
    count, width, height, sweeps, seed, rule = case
    binary = RATTLE if name == "rattle" else RUST
    args = [workers, count, width, height, sweeps, seed, *table, name, rule]
    cpu = child_cpu()
    start = time.monotonic()
    data = subprocess.check_output([binary, *map(str, args)], timeout=60)
    wall = time.monotonic() - start
    average_cpus = (child_cpu() - cpu) / wall
    header, body = data.split(b"\n", 1)
    actual, ns = map(int, header.split())
    record = 48 + width * height
    if actual != workers or ns <= 0 or len(body) != count * record:
        raise ValueError((arm, header, len(body)))
    if expected is not None and body != expected:
        index = next(i for i, (a, b) in enumerate(zip(body, expected)) if a != b)
        raise ValueError(
            (
                case,
                arm,
                "replica and byte",
                divmod(index, record),
                body[index],
                expected[index],
            )
        )
    return dict(ns=ns, average_cpus=average_cpus), body


def bond(x):
    x = (x + 0x9E3779B97F4A7C15) & _MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK
    return 1 if x >> 63 else -1


def verify(case, table, output):
    count, width, height, sweeps, seed, _ = case
    n = width * height
    bonds = [bond(seed ^ i) for i in range(2 * n)]
    edges, _ = _geometry((height, width), bonds)
    fixture = struct.pack("<6I", 2, height, width, 1, count, sweeps)
    fixture += struct.pack(f"<{2 * n}b", *bonds)
    if n <= 256:
        for i in range(count):
            state = stream(seed, i)
            spins = bytes(1 if _next_u64(state) >> 63 else 255 for _ in range(n))
            fixture += struct.pack("<4Q9q", *state, *table) + spins
        reference = oracle(fixture)
    for i in range(count):
        offset = i * (48 + n)
        draws = struct.unpack_from("<4Q", output, offset)
        totals = struct.unpack_from("<qq", output, offset + 32)
        spins = struct.unpack_from(f"<{n}b", output, offset + 48)
        if not set(spins) <= {-1, 1} or totals != _totals(spins, edges):
            raise ValueError(("bad observable or spin", case, i))
        if n <= 256:
            state = list(struct.unpack_from("<4Q", reference, offset))
            if draws != tuple(_next_u64(state) for _ in range(4)):
                raise ValueError(("bad RNG advancement", case, i))
            if spins != struct.unpack_from(f"<{n}b", reference, offset + 48):
                raise ValueError(("wrong trajectory", case, i))


def check(case):
    rule = case[-1]
    table = list(map(int, subprocess.check_output([RUST, "table", rule]).split()))
    if len(table) != 9:
        raise ValueError(table)
    _, expected = replay(("production", 1), case, table)
    verify(case, table, expected)
    for arm in ARMS:
        replay(arm, case, table, expected)
    print("Replay passed", case, sha(expected))
    return dict(case=case, table=table, sha256=sha(expected)), expected


def placement():
    allowed = sorted(os.sched_getaffinity(0))
    groups = {}
    for cpu in allowed:
        sib = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        groups.setdefault(sib.read_text().strip() if sib.exists() else str(cpu), cpu)
    selected = list(groups.values())[:4]
    if len(selected) != 4:
        raise RuntimeError(f"need four independent logical CPUs: {groups}")
    os.sched_setaffinity(0, selected)
    actual = sorted(os.sched_getaffinity(0))
    if actual != selected:
        raise RuntimeError(f"requested {selected}, got {actual}")
    cpuinfo = Path("/proc/cpuinfo").read_text().splitlines()
    model = next(
        line.split(":", 1)[1].strip()
        for line in cpuinfo
        if line.startswith("model name")
    )
    return dict(model=model, allowed=allowed, selected=selected)


def orders(full):
    rng = random.Random(0x5EED)
    blocks = []
    for _ in range(2 if full else 1):
        order = rng.sample(ARMS, len(ARMS))
        for i in range(len(ARMS) if full else 1):
            row = order[i:] + order[:i]
            blocks.extend([row, row[::-1]])
    rng.shuffle(blocks)
    return blocks


def bench(case, full):
    entry, expected = check(case)

    def sample(arm):
        return replay(arm, case, entry["table"], expected)[0]

    aa = [[sample(("rayon", 4))["ns"] for _ in range(2)] for _ in range(4)]
    blocks = []
    for order in orders(full):
        blocks.append({f"{name}{n}": sample((name, n)) for name, n in order})
    summary = {}
    for key in blocks[0]:
        ns = [b[key]["ns"] for b in blocks]
        cpus = median(b[key]["average_cpus"] for b in blocks)
        if full and key.endswith("4") and cpus < 1.2:
            raise RuntimeError(f"parallel execution not observed for {key}: {cpus}")
        summary[key] = dict(median_ms=median(ns) / 1e6, average_cpus=cpus)
    ratios = {}
    for base in ("rayon", "production"):
        for workers in (1, 4):
            den = f"{base}{workers}"
            num = f"rattle{workers}"
            samples = sorted(b[num]["ns"] / b[den]["ns"] for b in blocks)
            ratios[den] = dict(median=median(samples))
            if full:
                # n=24. Binomial sign interval with nominal coverage above 95%.
                ratios[den]["ci95"] = [samples[6], samples[-7]]
    print("Case", case, summary, ratios)
    return dict(
        **entry, aa_rayon4_ns=aa, blocks=blocks, summary=summary, rattle_over=ratios
    )


def main(mode):
    if "avx2" not in Path("/proc/cpuinfo").read_text().split():
        raise RuntimeError("AVX2 required")
    report = dict(build=build())
    if Path("host_preflight.sh").exists():
        run(["bash", "host_preflight.sh"])
    report["placement"] = placement()
    report["replay"] = [
        check((n, 7, 5, s, 0x5EED, rule))[0]
        for n, s in [(1, 0), (7, 1), (13, 7)]
        for rule in ("metropolis", "gibbs")
    ]
    full = mode == "bench"
    cases = [
        (64, 64, 64, 64, 0x5EED, "metropolis"),
        (32, 128, 128, 32, 0xCAFE, "gibbs"),
    ]
    if not full:
        cases = [(8, 32, 32, 3, 0xCAFE, "gibbs")]
    report["timings"] = [bench(case, full) for case in cases]
    print("Complete", mode)
    Path("report.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main(sys.argv[1])
