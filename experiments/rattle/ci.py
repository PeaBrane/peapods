"""Replay the current checkout against a checked Rattle build on x86-64 Linux."""

import hashlib
import os
import shutil
import subprocess
import tempfile
from contextlib import chdir
from pathlib import Path

import driver
from compare import parity, seeded_parity
from toolchain import ARCHIVE, ARCHIVE_URL, BAZEL, BAZEL_VERSION, COMPILER, REVISION

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def run(*args):
    subprocess.run(args, check=True)


def verify(file, digest):
    with file.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"{file} SHA-256 mismatch: expected {digest}, got {actual}")


def build_kernels(tmp, cache=None):
    run("git", "init", "-q", "upstream")
    url = "https://github.com/anthropics/rattle.git"
    run("git", "-C", "upstream", "fetch", "--depth=1", url, REVISION)
    run("git", "-C", "upstream", "checkout", "-q", "--detach", REVISION)
    workspace = tmp / "upstream/rattle"

    bazel = tmp / "bazel"
    url = (
        f"https://releases.bazel.build/{BAZEL_VERSION}/release/"
        f"bazel-{BAZEL_VERSION}-linux-x86_64"
    )
    run("curl", "-fsSL", url, "-o", bazel)
    verify(bazel, BAZEL)
    bazel.chmod(0o755)

    archive = tmp / "compiler.tar.zst"
    run("curl", "-fsSL", ARCHIVE_URL, "-o", archive)
    verify(archive, ARCHIVE)
    Path("compiler").mkdir()
    run("tar", "--zstd", "-xf", archive, "--strip-components=1", "-C", "compiler")
    archive.unlink()
    compiler = Path("compiler/rattle")
    verify(compiler, COMPILER)
    compiler.chmod(0o755)
    (workspace / "build").mkdir(exist_ok=True)
    compiler.rename(workspace / "build/rattle")

    with chdir(workspace):
        Path("pilot").mkdir()
        for name in ("BUILD.bazel", "kernel.rs", "baseline.rs"):
            shutil.copyfile(HERE / name, Path("pilot") / name)
        programs = {
            "contracts": "peapods_flip",
            "sweep": "periodic",
            "wolff": "wolff",
            "cmr": "cmr",
        }
        driver.fetch_libraries(*programs)
        for package in programs:
            for src in (HERE / package).rglob("*"):
                if src.suffix in {".rt", ".antt", ".bazel"}:
                    dst = Path("checks") / src.relative_to(HERE)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dst)
        cache_flags = []
        if cache is not None:
            cache_flags = [
                f"--disk_cache={cache / 'actions'}",
                f"--repository_cache={cache / 'repos'}",
            ]
        # Each proof action already runs multiple threads and can use several GiB.
        run(
            bazel,
            "--batch",
            f"--output_user_root={tmp}/outputs",
            "build",
            "--jobs=1",
            "--spawn_strategy=local",
            *cache_flags,
            # A cache hit normally materializes only the published executable.
            r"--remote_download_regex=.*\.verdict$",
            "--nokeep_going",
            "//pilot:sweep",
            *(f"//checks/{package}:{name}" for package, name in programs.items()),
        )
        # The rule also publishes unchecked binaries. Require the verdict bytes.
        run("cmp", "bazel-bin/pilot/sweep.verdict", "bazel-bin/pilot/sweep")
        shutil.copy("bazel-bin/pilot/sweep", tmp / "rattle")
        for package, name in programs.items():
            exe = Path("bazel-bin/checks") / package / name
            run("cmp", exe.with_suffix(".verdict"), exe)
            run(exe)
        driver.rustc(tmp / "rust")


def build_production():
    # The adapters access private modules, so compile them in a disposable crate.
    Path("src").mkdir()
    Path("src/lib.rs").touch()
    for name in ("Cargo.toml", "Cargo.lock", "spin-sim/Cargo.toml"):
        Path(name).parent.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / name, name)
    shutil.copytree(ROOT / "spin-sim/src", "spin-sim/src")
    bins = Path("spin-sim/src/bin")
    bins.mkdir(exist_ok=True)
    shutil.copyfile(HERE / "production.rs.in", bins / "production.rs")
    shutil.copyfile(HERE / "initial.rs", bins / "initial.rs")
    run(
        "cargo",
        "build",
        "--locked",
        "--release",
        "--jobs=2",
        "--target-dir=target",
        "--package=spin-sim",
        "--bin=production",
        "--bin=initial",
        '--config=build.rustflags=["-Ctarget-cpu=x86-64-v3"]',
    )


def main():
    if "avx2" not in Path("/proc/cpuinfo").read_text().split():
        raise RuntimeError("Rattle requires AVX2")
    cache = os.environ.get("RATTLE_BAZEL_CACHE")
    cache_dir = Path(cache).resolve() if cache else None
    with tempfile.TemporaryDirectory() as work, chdir(work):
        tmp = Path.cwd()
        build_kernels(tmp, cache_dir)
        build_production()
        binaries = (tmp / "rust", tmp / "rattle", tmp / "target/release/production")
        print("Sweep parity", parity(*binaries, full=True))
        print("Seeded parity", seeded_parity(*binaries))


if __name__ == "__main__":
    main()
