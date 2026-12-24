"""Snapshot or restore private project files without overwriting local work."""

import argparse
import filecmp
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path

REPOSITORY = "PeaBrane/peapods-research"
ROOTS = ("notes", "refs", "paper")
SMALL_FILE_LIMIT = 1024 * 1024
SKIP_DIRS = {
    ".claude",
    ".codex",
    ".git",
    ".idea",
    ".ipynb_checkpoints",
    ".lake",
    ".pytest_cache",
    ".ruff_cache",
    ".text",
    ".venv",
    ".vscode",
    "__pycache__",
    "node_modules",
    "target",
    "venv",
}
SOURCE_SUFFIXES = {
    ".bib",
    ".c",
    ".cc",
    ".cjs",
    ".cls",
    ".cpp",
    ".h",
    ".hpp",
    ".ini",
    ".ipynb",
    ".jl",
    ".js",
    ".lean",
    ".md",
    ".mjs",
    ".py",
    ".pyi",
    ".r",
    ".rs",
    ".rst",
    ".sh",
    ".sty",
    ".tex",
    ".toml",
    ".ts",
    ".yaml",
    ".yml",
}
MEDIA_SUFFIXES = {".jpeg", ".jpg", ".pdf", ".png", ".svg", ".webp"}
BULK_SUFFIXES = {
    ".bin",
    ".bz2",
    ".dump",
    ".gz",
    ".h5",
    ".hdf5",
    ".npy",
    ".npz",
    ".parquet",
    ".pickle",
    ".pkl",
    ".tar",
    ".tgz",
    ".wit",
    ".xz",
    ".zip",
    ".zst",
}
SECRET_SUFFIXES = {".key", ".kdbx", ".p12", ".pem", ".pfx"}
# Checkout-relative globs that the snapshot omits, one per line; "#" starts a comment. The file is not a dotfile,
# so it travels in the snapshot itself.
EXCLUDE_FILE = Path("notes/snapshot-exclude.txt")
# Checkout-relative files snapshotted whatever their suffix, size or content. SQLite databases among them are copied
# with the backup API, so the copy is consistent and includes committed WAL content.
LEDGER = Path("notes/ledger/research.sqlite")
ALLOWLIST = (LEDGER,)
RETIRED = (
    LEDGER.with_name("publications.sqlite"),
    LEDGER.with_name("citations.sqlite"),
)
# pages.sqlite is a page-text cache, rebuilt locally with `research.py pages --rebuild`.
OMITTED_NAMES = {"pages.sqlite"}
SQLITE_SIDE_SUFFIXES = ("-journal", "-shm", "-wal")
SQLITE_HEADER = b"SQLite format 3\0"


def check_sidecars(root: Path, databases: tuple[Path, ...]) -> None:
    for database in databases:
        for suffix in SQLITE_SIDE_SUFFIXES:
            side = root / (str(database) + suffix)
            if os.path.lexists(side):
                raise ValueError(
                    f"Preserve and reconcile SQLite side file before restore: {side}"
                )


def glob_regex(pattern: str) -> re.Pattern[str]:
    """Compile a checkout-relative glob: `**` crosses directories, `*` and `?` stay within one, and a trailing `/`
    selects everything below that directory."""
    if pattern.endswith("/"):
        pattern += "**"
    parts = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            parts.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            parts.append(".*")
            i += 2
        elif pattern[i] == "*":
            parts.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(parts))


def exclude_patterns(root: Path) -> list[re.Pattern[str]]:
    path = root / EXCLUDE_FILE
    if path.is_symlink() or not path.is_file():
        return []
    lines = (line.strip() for line in path.read_text().splitlines())
    return [glob_regex(line) for line in lines if line and not line.startswith("#")]


def run(*command: str, cwd: Path | None = None) -> str:
    result = subprocess.run(
        command, cwd=cwd, capture_output=True, text=True, check=False
    )
    if result.returncode:
        raise ValueError(result.stderr.strip() or f"Command failed: {command[0]}")
    return result.stdout.strip()


def tracked_paths(root: Path) -> set[Path]:
    output = run("git", "ls-files", "-z", "--", *ROOTS, cwd=root)
    return {Path(name) for name in output.split("\0") if name}


def include_file(source: Path) -> bool:
    if source.name.startswith(".") and source.name != ".python-version":
        return False
    if source.name in OMITTED_NAMES or source.name.endswith(SQLITE_SIDE_SUFFIXES):
        return False
    suffix = source.suffix.lower()
    if suffix in SECRET_SUFFIXES:
        return False
    if suffix in SOURCE_SUFFIXES | MEDIA_SUFFIXES:
        return True
    if suffix in BULK_SUFFIXES or source.stat().st_size > SMALL_FILE_LIMIT:
        return False
    with source.open("rb") as handle:
        sample = handle.read(8192)
    if b"\0" in sample:
        return False
    try:
        sample.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def research_files(root: Path, *, snapshot: bool) -> list[Path]:
    files = []
    for name in ROOTS:
        base = root / name
        if base.is_symlink():
            raise ValueError(f"Research root is a symlink: {base}")
        if not base.exists():
            continue
        if not base.is_dir():
            raise ValueError(f"Research root is not a directory: {base}")
        for directory, dirs, names in os.walk(base, followlinks=False):
            parent = Path(directory)
            for child in [*dirs, *names]:
                if (parent / child).is_symlink() and not snapshot:
                    raise ValueError(f"Snapshot contains a symlink: {parent / child}")
            if snapshot:
                dirs[:] = [
                    child
                    for child in dirs
                    if child not in SKIP_DIRS and not (parent / child).is_symlink()
                ]
            elif any(child in SKIP_DIRS for child in dirs):
                raise ValueError(f"Snapshot contains a managed directory: {parent}")
            for child in names:
                source = parent / child
                if source.is_symlink():
                    continue
                if not source.is_file():
                    raise ValueError(f"Not a regular file: {source}")
                if snapshot and not include_file(source):
                    continue
                files.append(source.relative_to(root))
    return sorted(files)


def allowlisted_files(root: Path) -> list[Path]:
    files = []
    for ref in ALLOWLIST:
        if any((root / part).is_symlink() for part in [ref, *ref.parents[:-1]]):
            continue
        if (root / ref).is_file():
            files.append(ref)
    return files


def is_sqlite(path: Path) -> bool:
    with path.open("rb") as handle:
        return handle.read(len(SQLITE_HEADER)) == SQLITE_HEADER


def validate_sqlite(db: sqlite3.Connection, source: Path) -> None:
    if (
        db.execute("PRAGMA integrity_check").fetchone() != ("ok",)
        or db.execute("PRAGMA foreign_key_check").fetchone()
    ):
        raise ValueError(f"Invalid SQLite backup: {source}")


def backup_sqlite(source: Path, target: Path) -> None:
    try:
        with (
            closing(sqlite3.connect(source)) as src,
            closing(sqlite3.connect(target)) as dst,
        ):
            src.backup(dst)
            dst.execute("PRAGMA journal_mode=DELETE")
            validate_sqlite(dst, target)
            target.chmod(0o600)
    except sqlite3.Error as error:
        raise ValueError(f"SQLite backup failed: {source}: {error}") from error


def snapshot(
    root: Path, destination: Path, tracked: set[Path], commit: str
) -> tuple[int, int]:
    if destination.is_symlink():
        raise ValueError(f"Snapshot destination is a symlink: {destination}")
    destination = destination.resolve()
    if destination.is_relative_to(root.resolve()):
        raise ValueError("Snapshot destination must be outside the source checkout")
    if destination.exists() and (
        not destination.is_dir() or any(destination.iterdir())
    ):
        raise ValueError(f"Snapshot destination must be empty: {destination}")
    if any(os.path.lexists(root / ref) for ref in RETIRED):
        raise ValueError(
            "Separate ledgers present. Verify the unified migration before snapshot"
        )
    patterns = exclude_patterns(root)
    found = {*research_files(root, snapshot=True), *allowlisted_files(root)}
    candidates = [ref for ref in sorted(found) if ref not in tracked]
    selected = [
        ref
        for ref in candidates
        if not any(pattern.fullmatch(ref.as_posix()) for pattern in patterns)
    ]
    if os.path.lexists(root / LEDGER) and LEDGER not in selected:
        raise ValueError(
            f"Snapshot would omit {LEDGER}. Check exclusions, tracked files and symlinks"
        )
    if not selected:
        raise ValueError("No research files selected for snapshot")
    destination.mkdir(exist_ok=True)
    total = 0
    for ref in selected:
        target = destination / ref
        target.parent.mkdir(parents=True, exist_ok=True)
        if ref in ALLOWLIST:
            if not is_sqlite(root / ref):
                raise ValueError(f"Invalid SQLite ledger: {ref}")
            backup_sqlite(root / ref, target)
        else:
            shutil.copy2(root / ref, target)
        total += target.stat().st_size
    metadata = {
        "format": 1,
        "source_repository": "PeaBrane/peapods",
        "source_commit": commit,
        "research_ledger": LEDGER in selected,
        "files": len(selected),
        "bytes": total,
        "excluded": len(candidates) - len(selected),
    }
    (destination / "snapshot.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (destination / ".gitignore").write_text(".DS_Store\n.venv/\n__pycache__/\n")
    (destination / "README.md").write_text(
        "# Peapods private files\n\n"
        "Lightweight notes, papers, references, ledger and its research database, source, figures, and small evidence files.\n"
        "Bulk datasets, witnesses, dumps, archives, environments, caches, and other binaries are omitted.\n"
        "Omitted artifacts remain on the source Mac; no retrieval manifest is required.\n\n"
        "Restore and snapshot instructions live in the public "
        "[restore-private-files skill](https://github.com/PeaBrane/peapods/tree/main/skills/restore-private-files).\n"
    )
    return len(selected), total


def restore(
    root: Path, source: Path, tracked: set[Path], *, dry_run: bool = False
) -> tuple[int, int]:
    metadata_file = source / "snapshot.json"
    if metadata_file.is_symlink():
        raise ValueError("Snapshot metadata is a symlink")
    metadata = {}
    if metadata_file.exists():
        metadata = json.loads(metadata_file.read_text())
        if (
            not isinstance(metadata, dict)
            or metadata.get("format") != 1
            or metadata.get("source_repository") != "PeaBrane/peapods"
        ):
            raise ValueError("Not a supported peapods research snapshot")
    incoming = research_files(source, snapshot=False)
    if not incoming:
        raise ValueError("Snapshot contains no research files")
    if "research_ledger" in metadata:
        declared = metadata["research_ledger"]
        if not isinstance(declared, bool) or any(ref in incoming for ref in RETIRED):
            raise ValueError("Invalid ledger declaration or unexpected split database")
        if declared and LEDGER not in incoming:
            raise ValueError(f"Snapshot is missing its declared {LEDGER}")
        if not declared and LEDGER in incoming:
            raise ValueError("Files-only snapshot unexpectedly contains a ledger")
    check_sidecars(source, (LEDGER, *RETIRED, LEDGER.with_name("pages.sqlite")))
    if LEDGER.with_name("pages.sqlite") in incoming:
        raise ValueError("Snapshot contains the local page cache")
    if any(ref in incoming and not (root / ref).exists() for ref in (LEDGER, *RETIRED)):
        check_sidecars(root, (LEDGER, *RETIRED))
    if any(ref in incoming for ref in RETIRED) and (root / LEDGER).exists():
        raise ValueError(
            "Restore a split legacy snapshot only into an empty research checkout"
        )
    if LEDGER in incoming and any((root / ref).exists() for ref in RETIRED):
        raise ValueError(
            "Resolve separate local ledgers before restoring a unified snapshot"
        )
    if LEDGER in incoming:
        database = source / LEDGER
        if not is_sqlite(database):
            raise ValueError("Expected a self-contained SQLite ledger")
        try:
            with closing(
                sqlite3.connect(
                    database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True
                )
            ) as db:
                validate_sqlite(db, database)
        except sqlite3.Error as error:
            raise ValueError(f"Invalid SQLite ledger: {error}") from error
    pending = []
    conflicts = []
    for ref in incoming:
        target = root / ref
        if ref in tracked:
            conflicts.append(f"public tracked file: {ref}")
            continue
        blocked = False
        for component in [target, *target.parents]:
            if component == root:
                break
            if component.is_symlink() or (
                component != target and component.exists() and not component.is_dir()
            ):
                conflicts.append(f"unsafe destination: {ref}")
                blocked = True
                break
        if blocked:
            continue
        if target.exists():
            if not target.is_file() or not filecmp.cmp(
                source / ref, target, shallow=False
            ):
                conflicts.append(f"local file differs: {ref}")
            continue
        pending.append(ref)
    if conflicts:
        preview = "\n".join(conflicts[:10])
        raise ValueError(
            f"Restore blocked ({len(conflicts)} conflicts); nothing copied:\n{preview}"
        )
    if not dry_run:
        for ref in pending:
            target = root / ref
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / ref, target)
            if ref == LEDGER:
                target.chmod(0o600)
    return len(pending), len(incoming) - len(pending)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser(
        "snapshot",
        allow_abbrev=False,
        help="copy a lightweight private-file snapshot to an empty directory",
    )
    export.add_argument("destination", type=Path)
    import_command = commands.add_parser(
        "restore",
        allow_abbrev=False,
        help="restore private files from the companion GitHub repo",
    )
    import_command.add_argument(
        "--dry-run",
        action="store_true",
        help="check access and conflicts without copying",
    )
    args = parser.parse_args()
    try:
        root = Path(run("git", "rev-parse", "--show-toplevel"))
        tracked = tracked_paths(root)
        if args.command == "snapshot":
            commit = run("git", "rev-parse", "HEAD", cwd=root)
            count, size = snapshot(root, args.destination, tracked, commit)
            scope = (
                "with ledger"
                if (args.destination / LEDGER).is_file()
                else "files only, no ledger"
            )
            print(
                f"Snapshot ({scope}): {count} files, {size / 1024**2:.1f} MiB in {args.destination.absolute()}"
            )
            return 0
        metadata = json.loads(run("gh", "api", f"repos/{REPOSITORY}"))
        if metadata.get("full_name") != REPOSITORY or not metadata.get("private"):
            raise ValueError(
                "Expected the private PeaBrane/peapods-research repository"
            )
        with tempfile.TemporaryDirectory(prefix="peapods-research-") as scratch:
            checkout = Path(scratch) / "research"
            run(
                "gh",
                "repo",
                "clone",
                REPOSITORY,
                str(checkout),
                "--",
                "--depth",
                "1",
                "--quiet",
            )
            count, unchanged = restore(root, checkout, tracked, dry_run=args.dry_run)
        action = "Would restore" if args.dry_run else "Restored"
        print(
            f"{action} {count} files; {unchanged} already identical. Temporary clone removed."
        )
        return 0
    except (OSError, ValueError) as error:
        print(f"ERROR {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
