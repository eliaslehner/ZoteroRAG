"""Process-level lock diagnostics for the embedded Qdrant store."""

from __future__ import annotations

import atexit
import logging
import os
import signal
import sys
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import psutil


@dataclass
class ProcessInfo:
    pid: int
    cmdline: list[str]
    create_time: float
    cwd: str | None


_LOCK_FILENAME = ".lock"


def find_qdrant_lock_holders(qdrant_path: Path) -> list[ProcessInfo]:
    """Return processes that appear to hold the Qdrant lock.

    Primary signal: an open file handle on <qdrant_path>/.lock.
    Fallback signal: cmdline contains mcp_server.server or indexer.build_index
    AND cwd matches the project root (qdrant_path.parent).
    """
    lock_path = (qdrant_path / _LOCK_FILENAME).resolve()
    project_root = qdrant_path.parent.resolve()
    own_pid = os.getpid()
    holders: list[ProcessInfo] = []
    seen_pids: set[int] = set()

    for proc in psutil.process_iter(["pid", "cmdline", "create_time"]):
        try:
            pid = proc.info["pid"]
            # Don't report ourselves — the caller is the one raising the lock
            # error, not the one holding it. Our own cmdline/cwd would otherwise
            # match the fallback heuristic.
            if pid == own_pid:
                continue
            cmdline = proc.info.get("cmdline") or []
            create_time = proc.info.get("create_time") or 0.0

            matched = False
            cwd_resolved: str | None = None

            # Primary check: open file handle on .lock
            try:
                for f in proc.open_files():
                    if Path(f.path).resolve() == lock_path:
                        matched = True
                        break
            except (psutil.AccessDenied, psutil.NoSuchProcess):
                pass

            # Fallback: cmdline + cwd match
            if not matched and cmdline:
                joined = " ".join(cmdline)
                if "mcp_server.server" in joined or "indexer.build_index" in joined:
                    try:
                        cwd_resolved = proc.cwd()
                        if cwd_resolved and Path(cwd_resolved).resolve() == project_root:
                            matched = True
                    except (psutil.AccessDenied, psutil.NoSuchProcess):
                        pass

            if matched and pid not in seen_pids:
                seen_pids.add(pid)
                if cwd_resolved is None:
                    # Only reached via the primary (open_files) path
                    try:
                        cwd_resolved = proc.cwd()
                    except (psutil.AccessDenied, psutil.NoSuchProcess):
                        cwd_resolved = None
                holders.append(
                    ProcessInfo(
                        pid=pid,
                        cmdline=list(cmdline),
                        create_time=create_time,
                        cwd=cwd_resolved,
                    )
                )
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    return holders


def _kill_instruction(pid: int) -> str:
    if sys.platform.startswith("win"):
        return f"taskkill /PID {pid} /F   (or use Task Manager)"
    return f"kill {pid}   (or `kill -9 {pid}` if it does not respond)"


def _format_holder(h: ProcessInfo) -> str:
    cmd = " ".join(h.cmdline) if h.cmdline else "<unknown>"
    started = (
        datetime.fromtimestamp(h.create_time).strftime("%Y-%m-%d %H:%M:%S")
        if h.create_time
        else "<unknown>"
    )
    cwd = h.cwd or "<unknown>"
    return (
        f"  PID {h.pid} — {cmd}\n"
        f"  Started: {started}\n"
        f"  CWD: {cwd}\n"
        f"  To stop: {_kill_instruction(h.pid)}"
    )


def diagnose_lock_failure(qdrant_path: Path) -> str:
    """Build a human-readable diagnostic when QdrantClient reports the storage is locked."""
    # The whole point of this function is to turn a cryptic lock error into a
    # useful one. If the scan itself fails (broken psutil, Windows WMI glitch,
    # etc.) we must not shadow the original error with a psutil traceback —
    # fall back to the "no holder identified" message so __cause__ chaining
    # still exposes the underlying qdrant-client error.
    try:
        holders = find_qdrant_lock_holders(qdrant_path)
    except Exception:
        logger.exception("find_qdrant_lock_holders failed during diagnostic")
        holders = []
    lock_path = qdrant_path / _LOCK_FILENAME

    if not holders:
        return (
            f"Qdrant storage at {qdrant_path} appears to be locked, but no holder "
            f"process could be identified.\n\n"
            f"This is rare. If the error persists after closing Claude Desktop and any "
            f"indexer process, the lock file may be stale due to a filesystem issue. "
            f"As a last resort, delete:\n"
            f"  {lock_path}\n"
            f"and retry. Do NOT delete it while another Python process is running against "
            f"this storage."
        )

    header = (
        f"Qdrant storage at {qdrant_path} is locked by another process. "
        f"This is usually an orphaned MCP subprocess from a prior Claude Desktop session.\n"
    )
    body = "\n\n".join(_format_holder(h) for h in holders)
    return f"{header}\n{body}"


logger = logging.getLogger(__name__)

_install_lock = threading.Lock()
_installed = False
_closed = False


def _safe_close(client) -> None:
    """Close the Qdrant client at most once, swallowing any exception.

    Idempotent under serial invocation (the expected usage: atexit + signal
    handlers, both of which run on the main thread). Not concurrency-safe by
    design — adding a lock here would risk deadlock with signal handlers.
    """
    global _closed
    if _closed:
        return
    _closed = True
    try:
        client.close()
    except Exception:
        logger.exception("QdrantClient.close() raised during shutdown — ignoring")


def _reset_shutdown_state_for_testing() -> None:
    """Test-only hook to reset module state between tests."""
    global _installed, _closed
    with _install_lock:
        _installed = False
        _closed = False


def install_shutdown_hooks(client) -> None:
    """Register atexit + SIGINT/SIGTERM handlers that close the Qdrant client.

    Idempotent: only the first call per process actually registers handlers.
    """
    global _installed
    with _install_lock:
        if _installed:
            return
        _installed = True

    atexit.register(_safe_close, client)

    def _handler(signum, frame):
        _safe_close(client)
        # Re-raise default behavior so the interpreter still exits with the right code.
        signal.signal(signum, signal.SIG_DFL)
        signal.raise_signal(signum)

    # Install on the main thread only; otherwise skip with a debug log.
    try:
        signal.signal(signal.SIGINT, _handler)
        signal.signal(signal.SIGTERM, _handler)
    except ValueError:
        logger.debug("signal handlers not installed (not on main thread)")
