"""Run isolated x86-64 comparisons. Only pass the pilot sources to Modal."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

REVISION = "3237c1496bb7566637d2bacf51c67d8c984d4e56"
COMPILER = "f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0"
ARCHIVE = "05c736b843a8db2713e532f3c047bb35ba4d3f7d05e24341dc5c36dc4b74af8d"
BAZEL = "7f775b54bbec487efaf0f49ccda1d2ed02cd34f582edfdd6aeeec76e39ef585c"
HERE = Path(__file__).resolve().parent
SWEEP = "0b274f68d5d28ce079332ced90c0dadac69f64a8869e172849193c618e2e50b4"
app = modal.App("peapods-rattle-pilot", include_source=False)
cache = modal.Volume.from_name("peapods-rattle-3237c14-pilot", create_if_missing=True)
image = (
    modal.Image.from_registry("rust:1.90.0-bookworm", add_python="3.13")
    .apt_install("zstd", "binutils", "file", "musl-tools")
    .run_commands(
        "rustup target add x86_64-unknown-linux-musl",
        "curl -fsSL https://releases.bazel.build/9.3.1/release/bazel-9.3.1-linux-x86_64 -o /usr/local/bin/bazel"
        f" && echo '{BAZEL}  /usr/local/bin/bazel' | sha256sum -c - && chmod +x /usr/local/bin/bazel",
        f"git init -q /opt/upstream && git -C /opt/upstream fetch --depth=1 https://github.com/anthropics/rattle.git {REVISION}"
        f" && git -C /opt/upstream checkout --quiet --detach {REVISION}",
        "curl -fsSL https://github.com/CS21B043/rattle-bench/releases/download/rattle-3237c1496/rattle-3237c1496-x86_64-linux.tar.zst -o /tmp/compiler.tar.zst"
        f" && echo '{ARCHIVE}  /tmp/compiler.tar.zst' | sha256sum -c -"
        " && mkdir /tmp/compiler && tar --zstd -xf /tmp/compiler.tar.zst --strip-components=1 -C /tmp/compiler"
        f" && echo '{COMPILER}  /tmp/compiler/rattle' | sha256sum -c -"
        " && install -D /tmp/compiler/rattle /opt/upstream/rattle/build/rattle",
    )
)


@app.function(
    image=image,
    cpu=(8, 8),
    memory=(32768, 32768),
    timeout=2400,
    retries=0,
    max_containers=1,
    volumes={"/cache": cache},
    serialized=True,
)
def run(files: dict[str, bytes], mode: str):
    start = time.monotonic()
    os.chdir("/opt/upstream/rattle")
    if "avx2" not in Path("/proc/cpuinfo").read_text().split():
        raise RuntimeError("Need AVX2")
    digest = hashlib.sha256(Path("build/rattle").read_bytes()).hexdigest()
    if digest != COMPILER:
        raise RuntimeError("Compiler mismatch")
    print("Rattle", digest, flush=True)
    for name, data in files.items():
        dest = Path("pilot") / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    report = Path("pilot/report.json")
    report.unlink(missing_ok=True)
    proc = subprocess.run([sys.executable, "-B", "-u", "pilot/driver.py", mode])
    cache.commit()
    print(
        "Elapsed",
        round(time.monotonic() - start, 3),
        "exit",
        proc.returncode,
        flush=True,
    )
    return proc.returncode, report.read_bytes() if proc.returncode == 0 else None


@app.local_entrypoint()
def main(mode: str = "probe", out: str = ""):
    if mode not in ("probe", "contracts", "sweep", "smoke", "bench", "cold"):
        raise ValueError(mode)
    files = {"driver.py": (HERE / "driver.py").read_bytes()}
    if mode == "cold":
        for name in ("kernel.rs", "BUILD.bazel"):
            files[name] = (HERE / name).read_bytes()
    if mode in ("contracts", "sweep"):
        for src in (HERE / mode).rglob("*"):
            if src.is_file() and src.suffix in {".rt", ".antt", ".bazel"}:
                files[str(src.relative_to(HERE))] = src.read_bytes()
    if mode in ("smoke", "bench"):
        for name in (
            "kernel.rs",
            "baseline.rs",
            "fixtures.py",
            "compare.py",
            "balance.py",
            "BUILD.bazel",
        ):
            files[name] = (HERE / name).read_bytes()
        root = HERE.parents[1]
        tracked = subprocess.check_output(
            ["git", "-C", root, "ls-files", "spin-sim/src/*.rs"], text=True
        ).splitlines()
        for name in ("Cargo.toml", "Cargo.lock", "spin-sim/Cargo.toml", *tracked):
            files["peapods/" + name] = (root / name).read_bytes()
        files["peapods/src/lib.rs"] = b""
        files["peapods/spin-sim/src/bin/production.rs"] = (
            HERE / "production.rs.in"
        ).read_bytes()
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    if hashes.get("peapods/spin-sim/src/mcmc/sweep.rs", SWEEP) != SWEEP:
        raise RuntimeError("Production sweep changed since pilot design")
    status, report = run.remote(files, mode)
    if status:
        raise SystemExit(status)
    if out:
        result = dict(
            mode=mode,
            revision=REVISION,
            compiler=COMPILER,
            inputs=hashes,
            **json.loads(report),
        )
        Path(out).write_text(json.dumps(result, indent=2) + "\n")
