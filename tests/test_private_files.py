"""Protect local work while transferring private project files."""

import json
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "skills/restore-private-files/scripts/private_files.py"
)
SPEC = spec_from_file_location("private_files", SCRIPT)
private_files = module_from_spec(SPEC)
SPEC.loader.exec_module(private_files)


def write(root, name, content="source\n"):
    target = root / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    return target


def make_snapshot(root):
    root.mkdir()
    write(
        root,
        "snapshot.json",
        json.dumps({"format": 1, "source_repository": "PeaBrane/peapods"}),
    )
    return root


def query(database, sql):
    with closing(sqlite3.connect(database)) as connection:
        return connection.execute(sql).fetchall()


def test_snapshot_preserves_core_and_small_evidence_but_omits_bulk(tmp_path):
    root = tmp_path / "project"
    keep = [
        "notes/proof.md",
        "notes/build/verify.cpp",
        "notes/manifest.json",
        "notes/audit.out",
        "notes/ledger/ledger.toml",
        "refs/paper.pdf",
        "paper/figure.png",
    ]
    for name in keep:
        write(root, name)
    for name in [
        "notes/vector.wit.xz",
        "notes/data/run.npz",
        "notes/.venv/code.py",
        "notes/target/source.rs",
        "notes/.git/config",
        "notes/.env",
        "notes/secret.pem",
        "paper/public.md",
    ]:
        write(root, name)
    write(root, "notes/large.json", "x" * (private_files.SMALL_FILE_LIMIT + 1))
    binary = root / "notes/verify"
    binary.write_bytes(b"ELF\0binary")
    destination = tmp_path / "snapshot"
    count, _ = private_files.snapshot(
        root, destination, {Path("paper/public.md")}, "test-commit"
    )
    assert count == len(keep)
    assert all((destination / name).exists() for name in keep)
    assert not (destination / "notes/vector.wit.xz").exists()
    assert not (destination / "notes/large.json").exists()
    assert not (destination / "notes/verify").exists()
    metadata = json.loads((destination / "snapshot.json").read_text())
    assert metadata["source_commit"] == "test-commit"


def test_snapshot_omits_paths_listed_in_the_exclude_file(tmp_path):
    root = tmp_path / "project"
    for name in [
        "notes/campaign/round1/check.py",
        "notes/campaign/release/run.sh",
        "notes/archived/data.json",
        "notes/archived/deep/proof.md",
    ]:
        write(root, name)
    keep = [
        "notes/campaign/README.md",
        "notes/campaign/round1/result.md",
        "notes/other/check.py",
        "notes/snapshot-exclude.txt",
    ]
    for name in keep[:-1]:
        write(root, name)
    write(
        root,
        "notes/snapshot-exclude.txt",
        "# archived publicly\n\nnotes/campaign/**/*.py\nnotes/campaign/**/*.sh\nnotes/archived/\n",
    )
    destination = tmp_path / "snapshot"
    count, _ = private_files.snapshot(root, destination, set(), "test")
    assert count == len(keep)
    assert all((destination / name).exists() for name in keep)
    assert not (destination / "notes/campaign/round1/check.py").exists()
    assert not (destination / "notes/archived").exists()
    assert json.loads((destination / "snapshot.json").read_text())["excluded"] == 4


def test_snapshot_includes_allowlisted_database_beyond_size_limit(tmp_path):
    name = "research.sqlite"
    root = tmp_path / "project"
    write(root, "notes/proof.md")
    database = root / "notes/ledger" / name
    database.parent.mkdir(parents=True)
    size = private_files.SMALL_FILE_LIMIT + 1
    with closing(sqlite3.connect(database)) as connection:
        connection.execute("CREATE TABLE blobs (data BLOB)")
        connection.execute("INSERT INTO blobs VALUES (randomblob(?))", (size,))
        connection.commit()
    destination = tmp_path / "snapshot"
    count, total = private_files.snapshot(root, destination, set(), "test")
    copy = destination / "notes/ledger" / name
    assert count == 2
    assert copy.stat().st_size > private_files.SMALL_FILE_LIMIT
    assert query(copy, "PRAGMA integrity_check") == [("ok",)]
    assert query(copy, "SELECT length(data) FROM blobs") == [(size,)]
    proof = destination / "notes/proof.md"
    assert total == copy.stat().st_size + proof.stat().st_size
    assert json.loads((destination / "snapshot.json").read_text())["bytes"] == total


def test_snapshot_copies_committed_wal_rows_into_one_self_contained_file(tmp_path):
    name = "research.sqlite"
    root = tmp_path / "project"
    database = root / "notes/ledger" / name
    database.parent.mkdir(parents=True)
    destination = tmp_path / "snapshot"
    with closing(sqlite3.connect(database)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("CREATE TABLE claims (name TEXT)")
        writer.executemany("INSERT INTO claims VALUES (?)", [("a",), ("b",)])
        writer.commit()
        assert (root / "notes/ledger" / f"{name}-wal").stat().st_size > 0
        private_files.snapshot(root, destination, set(), "test")
    ledger = destination / "notes/ledger"
    assert [path.name for path in ledger.iterdir()] == [name]
    copy = ledger / name
    assert query(copy, "PRAGMA journal_mode") == [("delete",)]
    assert query(copy, "PRAGMA integrity_check") == [("ok",)]
    assert query(copy, "SELECT name FROM claims ORDER BY name") == [("a",), ("b",)]


def test_snapshot_omits_page_cache_and_sqlite_side_files(tmp_path):
    root = tmp_path / "project"
    write(root, "notes/ledger/ledger.toml")
    # Empty files pass the text check, so only the name rules keep these out.
    for name in [
        "notes/ledger/pages.sqlite",
        "notes/ledger/pages.sqlite-wal",
        "notes/ledger/research.sqlite-wal",
        "notes/ledger/research.sqlite-shm",
        "notes/ledger/research.sqlite-journal",
    ]:
        write(root, name, "")
    destination = tmp_path / "snapshot"
    count, _ = private_files.snapshot(root, destination, set(), "test")
    assert count == 1
    ledger = destination / "notes/ledger"
    assert [path.name for path in ledger.iterdir()] == ["ledger.toml"]


def test_exclude_globs_keep_single_stars_within_one_directory():
    assert private_files.glob_regex("notes/c/*.py").fullmatch("notes/c/a.py")
    assert not private_files.glob_regex("notes/c/*.py").fullmatch("notes/c/d/a.py")
    assert private_files.glob_regex("notes/c/**/*.py").fullmatch("notes/c/a.py")
    assert private_files.glob_regex("notes/c/**/*.py").fullmatch("notes/c/d/e/a.py")
    assert not private_files.glob_regex("notes/c/**/*.py").fullmatch("notes/cx/a.py")


def test_snapshot_refuses_nonempty_destination(tmp_path):
    root = tmp_path / "project"
    write(root, "notes/proof.md")
    destination = tmp_path / "snapshot"
    write(destination, "precious.txt", "keep")
    with pytest.raises(ValueError, match="must be empty"):
        private_files.snapshot(root, destination, set(), "test")
    assert (destination / "precious.txt").read_text() == "keep"


def test_cli_snapshot_uses_callers_checkout_when_skill_is_installed_elsewhere(
    tmp_path, monkeypatch
):
    root = tmp_path / "project"
    write(root, "notes/proof.md", "Selected checkout's proof\n")
    subprocess.run(
        ["git", "init", "--quiet", str(root)], check=True, capture_output=True
    )
    destination = tmp_path / "snapshot"
    git_run = private_files.run

    def run(*command, cwd=None):
        if command == ("git", "rev-parse", "HEAD"):
            return "test-commit"
        return git_run(*command, cwd=cwd)

    monkeypatch.chdir(root / "notes")
    monkeypatch.setattr(private_files, "run", run)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "snapshot", str(destination)])
    assert private_files.main() == 0
    assert (destination / "notes/proof.md").read_text() == "Selected checkout's proof\n"


def test_restore_is_idempotent_and_leaves_existing_artifacts(tmp_path):
    source = make_snapshot(tmp_path / "snapshot")
    write(source, "notes/proof.md")
    write(source, "refs/paper.pdf")
    root = tmp_path / "project"
    write(root, "notes/data/run.npz", "local data")
    assert private_files.restore(root, source, set()) == (2, 0)
    assert private_files.restore(root, source, set()) == (0, 2)
    assert (root / "notes/data/run.npz").read_text() == "local data"


def test_restore_preflights_all_conflicts_before_copying(tmp_path):
    source = make_snapshot(tmp_path / "snapshot")
    write(source, "notes/a-new.md")
    write(source, "notes/z-conflict.md", "remote")
    root = tmp_path / "project"
    write(root, "notes/z-conflict.md", "local")
    with pytest.raises(ValueError, match="nothing copied"):
        private_files.restore(root, source, set())
    assert not (root / "notes/a-new.md").exists()
    assert (root / "notes/z-conflict.md").read_text() == "local"


def test_restore_dry_run_does_not_create_research_files(tmp_path):
    source = make_snapshot(tmp_path / "snapshot")
    write(source, "notes/proof.md")
    root = tmp_path / "project"
    root.mkdir()
    assert private_files.restore(root, source, set(), dry_run=True) == (1, 0)
    assert not (root / "notes").exists()


def test_restore_does_not_require_a_manifest(tmp_path):
    source = tmp_path / "snapshot"
    write(source, "notes/proof.md")
    root = tmp_path / "project"
    root.mkdir()
    assert private_files.restore(root, source, set()) == (1, 0)


def test_restore_refuses_public_tracked_files(tmp_path):
    source = make_snapshot(tmp_path / "snapshot")
    write(source, "paper/public.md")
    root = tmp_path / "project"
    root.mkdir()
    with pytest.raises(ValueError, match="public tracked file"):
        private_files.restore(root, source, {Path("paper/public.md")})
    assert not (root / "paper").exists()


@pytest.mark.parametrize("location", ["source", "destination", "parent"])
def test_restore_refuses_symlinks(tmp_path, location):
    source = make_snapshot(tmp_path / "snapshot")
    write(source, "notes/proof.md")
    root = tmp_path / "project"
    root.mkdir()
    outside = tmp_path / "outside"
    write(outside, "proof.md", "keep")
    if location == "source":
        (source / "notes/proof.md").unlink()
        (source / "notes/proof.md").symlink_to(outside / "proof.md")
    elif location == "destination":
        (root / "notes").mkdir()
        (root / "notes/proof.md").symlink_to(outside / "proof.md")
    else:
        (root / "notes").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink|unsafe destination"):
        private_files.restore(root, source, set())
    assert (outside / "proof.md").read_text() == "keep"


def test_cli_clones_checks_copies_and_removes_temporary_clone(tmp_path, monkeypatch):
    source = make_snapshot(tmp_path / "snapshot")
    write(source, "notes/proof.md")
    root = tmp_path / "project"
    root.mkdir()
    clones = []

    def run(*command, cwd=None):
        if command[:3] == ("git", "rev-parse", "--show-toplevel"):
            return str(root)
        if command[:2] == ("git", "ls-files"):
            return ""
        if command[:2] == ("gh", "api"):
            return json.dumps({"full_name": private_files.REPOSITORY, "private": True})
        if command[:3] == ("gh", "repo", "clone"):
            destination = Path(command[4])
            clones.append(destination)
            shutil.copytree(source, destination)
            return ""
        raise AssertionError(command)

    monkeypatch.setattr(private_files, "run", run)
    monkeypatch.setattr(sys, "argv", ["private_files.py", "restore"])
    assert private_files.main() == 0
    assert (root / "notes/proof.md").read_text() == "source\n"
    assert len(clones) == 1
    assert not clones[0].parent.exists()


@pytest.mark.parametrize(
    "metadata", [{"full_name": private_files.REPOSITORY, "private": False}, None]
)
def test_cli_requires_existing_access_to_private_repository(
    tmp_path, monkeypatch, metadata
):
    root = tmp_path / "project"
    root.mkdir()

    def run(*command, cwd=None):
        if command[:3] == ("git", "rev-parse", "--show-toplevel"):
            return str(root)
        if command[:2] == ("git", "ls-files"):
            return ""
        if command[:2] == ("gh", "api"):
            if metadata is None:
                raise ValueError("Not Found (HTTP 404)")
            return json.dumps(metadata)
        raise AssertionError("Must not clone without access to the private repository")

    monkeypatch.setattr(private_files, "run", run)
    monkeypatch.setattr(sys, "argv", ["private_files.py", "restore"])
    assert private_files.main() == 1
    assert not (root / "notes").exists()


@pytest.mark.parametrize("legacy", ["publications.sqlite", "citations.sqlite"])
def test_split_store_cannot_be_lost_or_mixed_on_sync(tmp_path, legacy):
    root, incoming = tmp_path / "checkout", tmp_path / "snapshot"
    write(root, "notes/ledger/research.sqlite")
    old = write(root, "notes/ledger/" + legacy)
    with pytest.raises(ValueError, match="Separate ledgers"):
        private_files.snapshot(root, incoming, set(), "test")
    assert not incoming.exists()
    old.unlink()
    write(incoming, "notes/ledger/" + legacy)
    with pytest.raises(ValueError, match="legacy snapshot"):
        private_files.restore(root, incoming, set())
    assert not old.exists()


def test_restore_checks_database_before_copying_siblings(tmp_path):
    source, root = tmp_path / "snapshot", tmp_path / "checkout"
    write(source, "notes/proof.md")
    ledger = source / private_files.LEDGER
    ledger.parent.mkdir()
    with closing(sqlite3.connect(ledger)) as db:
        db.executescript("""
        PRAGMA foreign_keys=OFF;
        CREATE TABLE works(id INTEGER PRIMARY KEY);
        CREATE TABLE evidence(work INTEGER REFERENCES works);
        INSERT INTO evidence VALUES(7);
        """)
    with pytest.raises(ValueError, match="Invalid SQLite"):
        private_files.restore(root, source, set())
    assert not root.exists()


@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal"])
@pytest.mark.parametrize("incoming", [False, True])
def test_restore_rejects_detached_sqlite_files_before_copy(tmp_path, suffix, incoming):
    source, root = tmp_path / "snapshot", tmp_path / "project"
    write(source, "notes/first.md")
    ledger = (root if incoming else source) / private_files.LEDGER
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(ledger)) as db:
        db.execute("CREATE TABLE records(id INTEGER PRIMARY KEY)")
    side = write(
        source if incoming else root,
        str(private_files.LEDGER) + suffix,
        "local history",
    )
    for preview in (True, False):
        with pytest.raises(ValueError, match="SQLite side file"):
            private_files.restore(root, source, set(), dry_run=preview)
        assert not (root / "notes/first.md").exists()
        assert not (side.parent / "research.sqlite").exists()
        assert side.read_text() == "local history"


@pytest.mark.parametrize("reason", ["excluded", "tracked", "symlink"])
def test_snapshot_cannot_silently_drop_ledger(tmp_path, reason):
    root, dest = tmp_path / "source", tmp_path / "dest"
    write(root, "notes/other.md")
    database = root / private_files.LEDGER
    database.parent.mkdir()
    with closing(sqlite3.connect(database)) as db:
        db.execute("CREATE TABLE records(id INTEGER PRIMARY KEY)")
    tracked = set()
    if reason == "excluded":
        write(root, "notes/snapshot-exclude.txt", "notes/ledger/*.sqlite\n")
    elif reason == "tracked":
        tracked.add(private_files.LEDGER)
    else:
        database.symlink_to(database.rename(root / "outside.sqlite"))
    with pytest.raises(ValueError, match="would omit"):
        private_files.snapshot(root, dest, tracked, "test")
    assert not dest.exists()


def test_restore_detects_missing_ledger_before_restoring_notes(tmp_path):
    source, snapshot, dest = (
        tmp_path / "source",
        tmp_path / "backup",
        tmp_path / "checkout",
    )
    write(source, "notes/essay.md")
    db = source / private_files.LEDGER
    db.parent.mkdir()
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE records(id INTEGER PRIMARY KEY)")
    private_files.snapshot(source, snapshot, set(), "test")
    (snapshot / private_files.LEDGER).unlink()
    with pytest.raises(ValueError, match="missing its declared"):
        private_files.restore(dest, snapshot, set())
    assert not dest.exists()


def test_files_only_snapshot_cannot_silently_install_an_added_ledger(tmp_path):
    source, snapshot, dest = (
        tmp_path / "source",
        tmp_path / "backup",
        tmp_path / "checkout",
    )
    write(source, "notes/essay.md")
    private_files.snapshot(source, snapshot, set(), "test")
    ledger = snapshot / private_files.LEDGER
    ledger.parent.mkdir()
    with closing(sqlite3.connect(ledger)) as db:
        db.execute("CREATE TABLE records(id INTEGER PRIMARY KEY)")
    with pytest.raises(ValueError, match="Files-only"):
        private_files.restore(dest, snapshot, set())
    assert not dest.exists()


@pytest.mark.parametrize("declared", [0, 1, "true", None, False, True])
def test_restore_rejects_malformed_or_split_current_manifest(tmp_path, declared):
    source, root = make_snapshot(tmp_path / "incoming"), tmp_path / "project"
    manifest = source / "snapshot.json"
    data = json.loads(manifest.read_text())
    data["research_ledger"] = declared
    manifest.write_text(json.dumps(data))
    write(source, "notes/first.md")
    if isinstance(declared, bool):
        write(source, "notes/ledger/publications.sqlite")
    with pytest.raises(ValueError, match="Invalid ledger declaration"):
        private_files.restore(root, source, set())
    assert not root.exists()
