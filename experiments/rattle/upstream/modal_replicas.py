"""Freeze a small source snapshot and run one isolated Linux build and replay."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import modal
from modal_pilot import COMPILER, REVISION, cache, image

HERE = Path(__file__).resolve().parent
SOURCES = {
    "parallel": (
        "alexvresearch/rattle-parallel",
        "6a96f12363c6b198b5b9f506dfb71530c3a24db4",
        "ef5deeea8b72258dde3957611481585d0133c846193463df827fadca654ff215",
    ),
    "rand": (
        "PraxisGrove/rattle-rand",
        "591bf1a4521b8908aacb0092309779397eba5938",
        "22c5ca3ec5dae63201565524ef03bc92915134dd7e0425746a767454e8ddc864",
    ),
}

app = modal.App("peapods-rattle-replicas-only", include_source=False)


@app.function(
    image=image,
    cpu=(8, 8),
    memory=(32768, 32768),
    timeout=900,
    max_containers=1,
    retries=0,
    serialized=True,
    volumes={"/pilot-cache": cache.with_mount_options(read_only=True)},
)
def trial(files, mode):
    begin = time.monotonic()
    tool = Path("/opt/upstream/rattle")
    if hashlib.sha256((tool / "build/rattle").read_bytes()).hexdigest() != COMPILER:
        raise RuntimeError("Rattle compiler digest mismatch")
    if (
        subprocess.check_output(["git", "-C", tool, "rev-parse", "HEAD"])
        .decode()
        .strip()
        != REVISION
    ):
        raise RuntimeError("Rattle source revision mismatch")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for name, content in files.items():
            dest = root / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(content)
        proc = subprocess.Popen(
            [sys.executable, "-Bu", "run.py", mode],
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        log = []
        for line in proc.stdout:
            log.append(line)
            if line.startswith(("+", "exit ", "Replay", "ERROR", "Case", "Complete")):
                print(line.rstrip(), flush=True)
        proc.wait()
        results = root / "report.json"
        return (
            proc.returncode,
            "".join(log),
            json.loads(results.read_bytes()) if proc.returncode == 0 else None,
            time.monotonic() - begin,
        )


def snapshot(sources):
    files = {"run.py": (HERE / "run.py").read_bytes()}
    for name in ("fixtures.py", "test_seeded.py"):
        files[name] = (HERE.parent / name).read_bytes()
    for name in ("BUILD.bazel", "MODULE.bazel", "src/main.rs", "src/kernel.rs"):
        files["client/" + name] = (HERE / name).read_bytes()
    for key, (_, _, digest) in SOURCES.items():
        archive = Path(sources) / f"{key}.tar.gz"
        data = archive.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"wrong source archive: {archive}")
        files[archive.name] = data
    root = HERE.parents[2]
    tracked = subprocess.check_output(
        ["git", "-C", root, "ls-files", "spin-sim/src/*.rs"], text=True
    ).splitlines()
    for name in ["Cargo.toml", "Cargo.lock", "spin-sim/Cargo.toml", *tracked]:
        files["rust/" + name] = (root / name).read_bytes()
    files["rust/src/lib.rs"] = b""
    adapter = "rust/spin-sim/src/bin/replicas/"
    files[adapter + "main.rs"] = (HERE / "src/rayon.rs.in").read_bytes()
    files[adapter + "kernel.rs"] = files["client/src/kernel.rs"]
    if "BENCH_TOOLS" in os.environ:
        for script in ("host_preflight.sh", "measure_guard.sh"):
            files[script] = (Path(os.environ["BENCH_TOOLS"]) / script).read_bytes()
    return files


@app.local_entrypoint()
def main(out: str, sources: str, mode: str = "smoke"):
    if mode not in {"smoke", "bench"}:
        raise ValueError(mode)
    files = snapshot(sources)
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        mode=mode,
        revision=REVISION,
        compiler=COMPILER,
        sources=SOURCES,
        inputs={k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
    )
    (folder / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")
    status, log, report, duration = trial.remote(files, mode)
    (folder / "run.log").write_text(log)
    print(log[-2300:])
    receipt = dict(**manifest, exit_code=status, elapsed_s=duration, report=report)
    (folder / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    if status != 0:
        raise SystemExit(status)
