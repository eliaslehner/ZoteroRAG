"""Transfer a closed Qdrant store between local directories or SSH endpoints.

Run in the project environment on both endpoints. For SSH, set
ZOTERORAG_REMOTE_PYTHON to the remote shell's command for that environment's
Python if it is not on PATH. The remote project must include this module.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

import portalocker

from indexer.locking import find_qdrant_lock_holders


@contextmanager
def locked_store(path: Path):
    lock = path / ".lock"
    if not lock.exists() and any(path.iterdir()):
        check_metadata(path)
    holders = find_qdrant_lock_holders(path)
    if holders:
        pids = ", ".join(str(p.pid) for p in holders)
        raise ValueError(f"Store at {path} is in use by PID {pids}. Stop it before syncing.")
    with lock.open("a+b") as handle:
        try:
            portalocker.lock(handle, portalocker.LOCK_EX | portalocker.LOCK_NB)
        except portalocker.exceptions.LockException as exc:
            raise ValueError(f"Store at {path} is locked. Stop its user before syncing.") from exc
        yield


def check_metadata(path: Path):
    metadata = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or not isinstance(metadata.get("collections"), dict):
        raise ValueError(f"Expected Qdrant metadata at {path}")


def export_store(path: Path, output):
    with locked_store(path):
        check_metadata(path)
        with zipfile.ZipFile(output, "w") as archive:
            for entry in path.rglob("*"):
                if entry == path / ".lock":
                    continue
                attributes = getattr(entry.lstat(), "st_file_attributes", 0)
                if entry.is_symlink() or attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                    raise ValueError(f"Unexpected link in Qdrant store at {entry}")
                archive.write(entry, entry.relative_to(path))


def install_store(staged: Path, path: Path, backup: Path):
    old_entries = [entry for entry in path.iterdir() if entry.name != ".lock"]
    if old_entries:
        check_metadata(path)
    backup.mkdir()
    installed = []
    try:
        for entry in old_entries:
            entry.rename(backup / entry.name)
        for entry in staged.iterdir():
            target = path / entry.name
            entry.rename(target)
            installed.append(target)
    except OSError:
        for entry in installed:
            entry.rename(staged / entry.name)
        for entry in backup.iterdir():
            entry.rename(path / entry.name)
        raise


def import_store(path: Path, source):
    path.mkdir(parents=True, exist_ok=True)
    with locked_store(path), tempfile.TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / "incoming"
        with zipfile.ZipFile(source) as archive:
            for member in archive.namelist():
                parts = Path(member.replace("\\", "/")).parts
                if not parts or Path(member).anchor or ".." in parts or parts[0].lower() == ".lock":
                    raise ValueError("Invalid path in store transfer")
            archive.extractall(staged)
        check_metadata(staged)
        install_store(staged, path, Path(temp) / "previous")


def remote_endpoint(value: str):
    if re.match(r"^[A-Za-z]:", value):
        return None
    match = re.fullmatch(r"((?:[\w.-]+@)?(?:[\w.-]+|\[[a-fA-F0-9:]+\])):(.+)", value)
    return match.groups() if match else None


def ssh_transfer(endpoint, operation, archive):
    host, path = endpoint
    # Keep path text out of the remote shell on both Windows and POSIX hosts.
    encoded = base64.urlsafe_b64encode(path.encode()).decode()
    python = os.environ.get("ZOTERORAG_REMOTE_PYTHON", "python")
    command = f"{python} -m scripts.sync_db --{operation} {encoded}"
    streams = {"stdout": archive} if operation == "export" else {"stdin": archive}
    subprocess.run(["ssh", "--", host, command], check=True, **streams)


def sync(source: str, destination: str):
    origin = remote_endpoint(source)
    target = remote_endpoint(destination)
    src = Path(source).expanduser().resolve() if not origin else None
    dst = Path(destination).expanduser().resolve() if not target else None
    if src and dst and (src == dst or src in dst.parents or dst in src.parents):
        raise ValueError("Source and destination must be separate store directories")
    with tempfile.TemporaryFile() as snapshot:
        if origin:
            ssh_transfer(origin, "export", snapshot)
        else:
            export_store(src, snapshot)
        snapshot.seek(0)
        if target:
            ssh_transfer(target, "import", snapshot)
        else:
            import_store(dst, snapshot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export", dest="send", help=argparse.SUPPRESS)
    mode.add_argument("--import", dest="receive", help=argparse.SUPPRESS)
    parser.add_argument("paths", nargs="*", metavar="PATH")
    args = parser.parse_args()
    try:
        if args.send or args.receive:
            path = Path(base64.urlsafe_b64decode(args.send or args.receive).decode()).expanduser()
            if args.send:
                export_store(path, sys.stdout.buffer)
            else:
                with tempfile.TemporaryFile() as snapshot:
                    shutil.copyfileobj(sys.stdin.buffer, snapshot)
                    snapshot.seek(0)
                    import_store(path, snapshot)
        elif len(args.paths) == 2:
            sync(*args.paths)
        else:
            parser.error("provide source and destination as local paths or user@host:path")
    except (OSError, ValueError, zipfile.BadZipFile, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Transfer failed: {exc}\n")


if __name__ == "__main__":
    main()
