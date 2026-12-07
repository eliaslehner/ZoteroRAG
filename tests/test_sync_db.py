import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import portalocker
import pytest

from scripts import sync_db


def store(path, content):
    collection = path / "collection" / "papers"
    collection.mkdir(parents=True)
    (collection / "storage.sqlite").write_bytes(content)
    (path / "meta.json").write_text(json.dumps({"collections": {}, "aliases": {}}))
    return path


def contents(path):
    return (path / "collection" / "papers" / "storage.sqlite").read_bytes()


@pytest.mark.parametrize("route", ["local", "upload", "download"])
def test_sync_mirrors_store_and_excludes_lock(tmp_path, monkeypatch, route):
    src = store(tmp_path / "source with spaces", b"new")
    dst = store(tmp_path / "target with spaces", b"old")
    (src / ".lock").write_bytes(b"source lock")
    (dst / ".lock").write_bytes(b"target lock")
    (dst / "collection" / "obsolete").mkdir()
    run = subprocess.run
    calls = []

    def fake_ssh(args, **kwargs):
        executable, separator, host, command = args
        assert [executable, separator, host] == ["ssh", "--", "user@example"]
        _, module_switch, module, operation, encoded = command.split()
        calls.append(operation)
        return run([sys.executable, module_switch, module, operation, encoded], **kwargs)

    monkeypatch.setenv("ZOTERORAG_REMOTE_PYTHON", "python")
    monkeypatch.setattr(sync_db.subprocess, "run", fake_ssh)
    source = f"user@example:{src}" if route == "download" else str(src)
    target = f"user@example:{dst}" if route == "upload" else str(dst)
    sync_db.sync(source, target)

    assert contents(dst) == b"new"
    assert (dst / ".lock").read_bytes() == b"target lock"
    assert not (dst / "collection" / "obsolete").exists()
    assert calls == {"local": [], "upload": ["--import"], "download": ["--export"]}[route]


@pytest.mark.parametrize("busy", ["source", "target"])
def test_sync_refuses_locked_store(tmp_path, busy):
    src = store(tmp_path / "source", b"new")
    dst = store(tmp_path / "target", b"old")
    with (tmp_path / busy / ".lock").open("a+b") as lock:
        portalocker.lock(lock, portalocker.LOCK_EX | portalocker.LOCK_NB)
        with pytest.raises(ValueError, match="locked"):
            sync_db.sync(str(src), str(dst))
    assert contents(dst) == b"old"


def test_sync_reports_process_holding_store(tmp_path, monkeypatch):
    src = store(tmp_path / "source", b"source")
    monkeypatch.setattr(sync_db, "find_qdrant_lock_holders", lambda path: [SimpleNamespace(pid=17)])
    with (src / ".lock").open("a+b") as handle:
        portalocker.lock(handle, portalocker.LOCK_EX | portalocker.LOCK_NB)
        with pytest.raises(ValueError, match="PID 17"):
            sync_db.sync(str(src), str(tmp_path / "destination"))


def test_available_stores_do_not_trigger_a_system_wide_process_scan(tmp_path, monkeypatch):
    def unexpected_scan(path):
        pytest.fail("A free store lock already proves the store is available")

    monkeypatch.setattr(sync_db, "find_qdrant_lock_holders", unexpected_scan)
    src = store(tmp_path / "source", b"new")
    dst = tmp_path / "destination"
    sync_db.sync(str(src), str(dst))
    assert contents(dst) == b"new"


def test_sync_rejects_partial_transfer(tmp_path):
    dst = store(tmp_path / "target", b"old")
    with pytest.raises(zipfile.BadZipFile):
        sync_db.import_store(dst, io.BytesIO(b"incomplete"))
    assert contents(dst) == b"old"


def test_sync_leaves_unrelated_directory_intact(tmp_path):
    src = store(tmp_path / "source", b"new")
    dst = tmp_path / "unrelated"
    dst.mkdir()
    existing = dst / "notes"
    existing.write_text("keep")
    with pytest.raises(FileNotFoundError):
        sync_db.sync(str(src), str(dst))
    assert existing.read_text() == "keep"
    assert set(dst.iterdir()) == {existing}


def test_sync_restores_previous_store_on_error(tmp_path, monkeypatch):
    src = store(tmp_path / "source", b"new")
    dst = store(tmp_path / "target", b"old")
    rename = Path.rename

    def fail_install(path, target):
        if path.parent.name == "incoming" and path.name == "meta.json":
            raise OSError("install failed")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", fail_install)
    with pytest.raises(OSError, match="install failed"):
        sync_db.sync(str(src), str(dst))
    assert contents(dst) == b"old"
    assert (dst / "meta.json").is_file()
