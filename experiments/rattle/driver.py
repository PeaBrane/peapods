"""Run inside rattle/ in a disposable source tree. Never edit a live checkout."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROBABILITY = "88b202573ac1165be0f84107c5c69de422e650f0"
NUMERICS = "839d94f8278a719d8530728d326f4c45b42e13bd"
TRAVERSAL = "27b5dc5fb00d5b41f72793785026336085cb6169"

LIBRARIES = {
    "contracts": {},
    "sweep": {"probability": PROBABILITY, "numerics": NUMERICS},
    "wolff": {"traversal": TRAVERSAL},
    "cmr": {"probability": PROBABILITY, "traversal": TRAVERSAL},
}


def fetch_libraries(*programs):
    revisions = {
        name: revision
        for program in programs
        for name, revision in LIBRARIES[program].items()
    }
    for name, revision in revisions.items():
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError(f"Expected a full commit ID for antt-{name}")
        dep = Path("pilot") / name
        dep.mkdir()
        url = f"https://github.com/PeaBrane/antt-{name}.git"
        git = ["git", "-C", dep]
        subprocess.run([*git, "init", "-q"], check=True)
        subprocess.run(
            [*git, "fetch", "--depth=1", "--no-tags", url, revision], check=True
        )
        subprocess.run([*git, "checkout", "-q", "--detach", revision], check=True)
        print(f"antt-{name}", revision, flush=True)
    return {f"{name}_revision": rev for name, rev in revisions.items()}


def build(target, *, reject_at=None, proof_error=None):
    start = time.monotonic()
    result = subprocess.run(
        [
            "bazel",
            "--host_jvm_args=-XX:ActiveProcessorCount=8",
            "build",
            "--jobs=8",
            "--disk_cache=/cache/actions",
            "--repository_cache=/cache/repos",
            "--spawn_strategy=local",
            "--noshow_progress",
            "--nokeep_going",
            r"--remote_download_regex=.*\.verdict$",
            target,
        ],
        capture_output=reject_at is not None,
        text=True,
    )
    elapsed = time.monotonic() - start
    if reject_at is not None:
        log = result.stdout + result.stderr
        goals = [
            line.strip()
            for line in log.splitlines()
            if line.strip().startswith("goal ")
        ]
        if proof_error:
            # A hand-written proof can fail before a generated goal appears.
            # Match both the diagnostic and the source line in its own block.
            proof_file, diagnostic = proof_error
            goals = [
                line.strip()
                for block in log.split("error: ")[1:]
                if diagnostic in block.splitlines()[0] and f"/{proof_file}:" in block
                for line in block.splitlines()
                if re.match(r"^\s*\d+ \|", line)
            ]
        if result.returncode != 1 or not any(reject_at in line for line in goals):
            print(log[-2500:])
            raise RuntimeError(f"Expected rejection at {reject_at!r}, got {goals!r}")
        for goal in goals:
            print(goal[:200])
        if reject_at == "clause-gained":
            print(log[-2500:])
    else:
        result.check_returncode()
    print(target, "exit", result.returncode, "seconds", round(elapsed, 3), flush=True)
    return elapsed


def contracts():
    target = "//pilot/contracts:peapods_flip"
    elapsed = build(target)
    binary = Path("bazel-bin/pilot/contracts/peapods_flip")
    subprocess.run([binary], check=True)
    report = {
        "build_s": elapsed,
        "sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
    }
    # Mutate only the disposable copy. The original source stays on the host.
    src = Path("pilot/contracts/src/main.rt")
    source = src.read_text()
    mutant = source.replace(
        "interaction: 2 * (gain as i64)", "interaction: 1 * (gain as i64)"
    )
    if source == mutant:
        raise RuntimeError("No mutation applied")
    src.write_text(mutant)
    build(target, reject_at="clause-gained")
    return {**report, "negative_control": "gained rejected"}


def checked_sweep():
    controls = {
        "cached_across_seam": (
            "if x == 0 { s[left] } else { previous }",
            "previous",
            "fields-claim-0 ",
        ),
        "half_energy": ("de -= 2 * gain;", "de -= gain;", "check_sweep-claim-4 "),
        "inclusive_threshold": (
            "draws[i] < row[(4",
            "draws[i] <= row[(4",
            "check_sweep-claim-1 ",
        ),
        "wrong_rotation": (
            "d.rotate_left(45)",
            "d.rotate_left(44)",
            "rng.new ≡ specs.advance rng.old",
        ),
        "cached_across_prepared_seam": (
            "if j > i { s[j] } else { previous }",
            "previous",
            "cached_field-claim-0 ",
        ),
        "missing_gibbs_denominator": (
            "if gibbs { one + weight } else { one }",
            "one",
            "result ≡ specs.cutoff weight uphill gibbs",
        ),
        "aliased_replica": (
            "(initial t root j random n)",
            "(initial t root i random n)",
            "pathwise policy f f ticks",
        ),
        "wrong_reference_rule": (
            "specs.Coupled result (specs.cutoff weight uphill gibbs)",
            "specs.Coupled result (specs.cutoff weight uphill false)",
            "coupled_cutoff a.weight a.uphill a.gibbs",
        ),
    }
    return checked_program(
        "sweep",
        "periodic",
        controls,
        sources={"aliased_replica": "specs/Lib.antt"},
        proof_errors={
            "aliased_replica": ("specs/Lib.antt", "two types first differ"),
            "wrong_reference_rule": ("proofs/Lib.antt", "grind"),
        },
    )


def checked_wolff():
    controls = {
        "backward_bond": (
            "let source = if d % 2 == 0 { i } else { j };",
            "let source = i;",
            "result.1 ≡ specs.slot w n i d",
        ),
        "duplicate_discovery": (
            "if a[b] && m[j] == 0 {",
            "if a[b] && m[j] != 0 {",
            "let free : get_or l.m j 0 ≡ 0",
        ),
        "missed_flip": (
            "if m[i] == 0 { old } else { !old }",
            "if m[i] == 0 { old } else { old }",
            "flip.loop-i ",
        ),
        "bond_tie": (
            "draw(rng) < threshold;",
            "draw(rng) <= threshold;",
            "activate.loop-k ",
        ),
        "half_boundary_energy": (
            "de += 2 * value(",
            "de += 1 * value(",
            "change-claim-1 ",
        ),
        "seed_bias": (
            "if x >= range - range % bound",
            "if x > range - range % bound",
            "returns-clause-selected",
        ),
        "wrong_draw_count": (
            "cond live accepted (2 ^ 62 - accepted)",
            "cond live accepted (2 ^ 62)",
            "draw_interval e p x bound ok",
        ),
    }
    return checked_program(
        "wolff",
        "wolff",
        controls,
        sources={"wrong_draw_count": "specs/Lib.antt"},
        proof_errors={
            "duplicate_discovery": ("proofs/Lib.antt", "grind"),
            "wrong_draw_count": ("proofs/Lib.antt", "grind"),
        },
    )


def checked_cmr():
    controls = {
        "red_only_extension": (
            "x && y && !(grey && inside)",
            "x && y && !grey",
            "returns-clause-rule",
        ),
        "resampled_blue": (
            "x && y && !(grey && inside)",
            "x && y",
            "returns-clause-rule",
        ),
        "inclusive_threshold": (
            "draw(rng) < threshold",
            "draw(rng) <= threshold",
            "returns-clause-taken",
        ),
        "spent_on_skip": (
            "return (false, 0);",
            "draw(rng); return (false, 0);",
            "returns-then-c-eq0-clause-next",
        ),
        "wrong_stack_end": ("let i = s[t];", "let i = s[0];", "search-claim-0"),
        "uncancelled_flip": ("mask ^= k;", "mask |= k;", "apply.loop-i "),
        "counted_cancelled_move": (
            "if mask != 0 {",
            "if grey[i] != 0 {",
            "apply.loop-i ",
        ),
        "wrong_red_measure": (
            "let red = cond (eqb t 1) r 0",
            "let red = cond (eqb t 1) p 0",
            "closed_factor d p r t bp br relation",
        ),
        "shared_bond_tape": (
            "qb, qr, k, cd, ba",
            "qb, qr, k, ab, ba",
            "returns-clause-execution",
        ),
        "wrong_swap_energy": (
            "let v = defects(w, n, b, bonds);",
            "let v = defects(w, n, a, bonds);",
            "returns-clause-assignment",
        ),
        "shared_swap_tape": (
            "h (cold, hot, ac, bd)",
            "h (cold, hot, ac, ac)",
            "compose (allBlocks n) (parallel l r)",
        ),
    }
    return checked_program(
        "cmr",
        "cmr",
        controls,
        sources={
            "wrong_red_measure": "specs/Lib.antt",
            "shared_swap_tape": "proofs/Operational.antt",
        },
        proof_errors={
            "wrong_red_measure": ("proofs/Lib.antt", "grind"),
            "shared_swap_tape": ("proofs/Operational.antt", "two types first differ"),
        },
    )


def checked_program(package, name, controls, *, sources=None, proof_errors=None):
    target = f"//pilot/{package}:{name}"
    elapsed = build(target)
    binary = Path("bazel-bin/pilot") / package / name

    def check_binary():
        data = binary.read_bytes()
        if data != binary.with_suffix(".verdict").read_bytes():
            raise RuntimeError(f"{package} executable differs from its verdict")
        subprocess.run([binary], check=True, timeout=15)
        return hashlib.sha256(data).hexdigest()

    digest = check_binary()
    sources = sources or {}
    proof_errors = proof_errors or {}
    rejected = {}
    for case, (old, new, goal) in controls.items():
        src = Path("pilot") / package / sources.get(case, "src/main.rt")
        source = src.read_text()
        if source.count(old) != 1:
            raise RuntimeError(f"Expected one mutation site for {case}")
        try:
            src.write_text(source.replace(old, new))
            print("Checking", case, flush=True)
            build(target, reject_at=goal, proof_error=proof_errors.get(case))
            rejected[case] = goal.strip()
        finally:
            src.write_text(source)
    build(target)
    if check_binary() != digest:
        raise RuntimeError(f"{package} executable changed after restoring the sources")
    return {"build_s": elapsed, "sha256": digest, "rejected": rejected}


def rustc(out, *, lto=True):
    args = [
        "rustc",
        "--edition=2021",
        "-Copt-level=3",
        "-Cpanic=abort",
        "-Ccodegen-units=1",
        "-Ctarget-cpu=x86-64-v3",
        "--target=x86_64-unknown-linux-musl",
    ]
    if lto:
        args.append("-Clto=fat")
    start = time.monotonic()
    subprocess.run([*args, "pilot/kernel.rs", "-o", out], check=True)
    return time.monotonic() - start


def artifact(exe):
    desc = subprocess.check_output(["file", "-b", exe], text=True).strip()
    if "statically linked" not in desc and "static-pie linked" not in desc:
        raise RuntimeError(desc)
    return {
        "bytes": exe.stat().st_size,
        "file": desc,
        "sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
    }


def cold():
    # No cat probe, proofs, disk cache, preexisting Bazel server or Cargo build.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rust = root / "rust"
        plain = root / "plain"
        plain_s = rustc(plain, lto=False)
        rust_s = rustc(rust)
        start = time.monotonic()
        subprocess.run(
            [
                "bazel",
                f"--output_user_root={root}/bazel",
                "--host_jvm_args=-XX:ActiveProcessorCount=8",
                "build",
                "--jobs=8",
                "--disk_cache=",
                f"--repository_cache={root}/repos",
                "--spawn_strategy=local",
                "--noshow_progress",
                "//pilot:no_proofs",
            ],
            check=True,
        )
        bazel_s = time.monotonic() - start
        # As with rustc, give the compiler its standard library but no compiled
        # application. Start from kernel.rs and write a new executable.
        libraries = "core,os,access,heap,global,alloc,std"
        direct = root / "rattle"
        isolated = root / "direct"
        isolated.mkdir()
        shutil.copyfile("pilot/kernel.rs", isolated / "kernel.rs")
        lib = Path("bazel-bin/library").resolve()
        args = [
            Path("build/rattle").resolve(),
            "build",
            "--unproved",
            "--crate-name",
            "no_proofs",
            "--no-debug-assertions",
            "no_proofs",
            "--edition",
            "no_proofs/2021",
            "-O3",
            "--whole-program",
            "--no-fallback",
            "--threads",
            "8",
            "--output",
            direct,
            "--library-crates",
            libraries,
            *(f"{x}={lib}/{x}/{x}.rti" for x in libraries.split(",")),
            "no_proofs=kernel.rs,core,std",
        ]
        start = time.monotonic()
        subprocess.run(args, cwd=isolated, check=True)
        direct_s = time.monotonic() - start
        result = dict(
            rustc_s=rust_s,
            rustc_no_lto_s=plain_s,
            rattle_bazel_s=bazel_s,
            rattle_direct_s=direct_s,
            rust=artifact(rust),
            rust_no_lto=artifact(plain),
            rattle_bazel=artifact(Path("bazel-bin/pilot/no_proofs")),
            rattle_direct=artifact(direct),
        )
        print(result, flush=True)
        return result


def compare(mode):
    from compare import check

    target = "//pilot:sweep"
    times = {"rattle_dependencies_s": build("//tests/programs/cat")}
    times["rattle_target_s"] = build(target)
    rust, rattle = Path("/tmp/rust"), Path("/tmp/rattle")
    times["rustc_s"] = rustc(rust)
    shutil.copyfile("bazel-bin/pilot/sweep", rattle)
    rattle.chmod(0o755)
    times["original_s"] = build("//pilot:original")
    original = Path("/tmp/original")
    shutil.copyfile("bazel-bin/pilot/original", original)
    original.chmod(0o755)
    unstripped = [artifact(x) for x in (rust, rattle)]
    binaries = []
    for exe in (rust, rattle):
        # Keep Rattle's original verdict bytes intact for testing and timing.
        stripped = exe.with_suffix(".stripped")
        subprocess.run(["strip", "--strip-all", "-o", stripped, exe], check=True)
        binaries.append(artifact(stripped))
    print("Stripped executables", binaries, flush=True)
    root = Path("pilot/peapods")
    subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "--release",
            "--bin",
            "production",
            *(["--bin", "initial"] if mode == "smoke" else []),
            "-p",
            "spin-sim",
        ],
        cwd=root,
        env={
            **os.environ,
            "CARGO_HOME": "/cache/cargo",
            "CARGO_BUILD_JOBS": "6",
            "RUSTFLAGS": "-Ctarget-cpu=x86-64-v3",
        },
        check=True,
    )
    production = root / "target/release/production"
    result = check(rust, rattle, production, original, mode == "bench")
    if mode == "smoke":
        from compare import seeded_parity

        result["seeded"] = seeded_parity(rust, rattle, production)
    result["original"] = artifact(original)
    result["production_sha256"] = hashlib.sha256(production.read_bytes()).hexdigest()
    return {
        **result,
        "times": times,
        "unstripped": unstripped,
        "stripped": binaries,
        "size_pass": binaries[1]["bytes"] <= 0.9 * binaries[0]["bytes"],
    }


def main(mode):
    if mode == "cold":
        return cold()
    if mode == "probe":
        elapsed = build("//tests/programs/cat")
        sample = b"Ising 2D\x00\xff"
        data = subprocess.check_output(
            ["bazel-bin/tests/programs/cat/cat"], input=sample
        )
        if sample != data:
            raise RuntimeError("cat round trip failed")
        print("cat proof and binary round trip passed")
        return {"sample_s": elapsed}
    checks = {
        "contracts": contracts,
        "sweep": checked_sweep,
        "wolff": checked_wolff,
        "cmr": checked_cmr,
    }
    if mode in checks:
        revisions = fetch_libraries(mode)
        return {**revisions, **checks[mode]()}
    return compare(mode)


if __name__ == "__main__":
    report = main(sys.argv[1])
    Path("pilot/report.json").write_text(json.dumps(report, indent=2) + "\n")
