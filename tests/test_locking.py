"""Unit tests for indexer.locking."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from indexer.locking import ProcessInfo, find_qdrant_lock_holders


def test_process_info_fields():
    p = ProcessInfo(pid=1, cmdline=["python", "-m", "x"], create_time=0.0, cwd="/tmp")
    assert p.pid == 1
    assert p.cmdline == ["python", "-m", "x"]
    assert p.create_time == 0.0
    assert p.cwd == "/tmp"


def test_find_lock_holders_empty_dir(tmp_qdrant_dir: Path):
    # No .lock file, no holders.
    assert find_qdrant_lock_holders(tmp_qdrant_dir) == []


def test_find_lock_holders_excludes_self(tmp_qdrant_dir: Path):
    """The current process must never report itself as a lock holder,
    even if its cmdline/cwd match the fallback heuristic. The caller is
    the one raising the lock error — it is not a holder."""
    lock = tmp_qdrant_dir / ".lock"
    lock.write_text("tmp lock file")
    # Even though we have no open handle on .lock, the test runner's cmdline
    # could otherwise match fallback heuristics in some setups. Confirm
    # explicit self-exclusion regardless.
    holders = find_qdrant_lock_holders(tmp_qdrant_dir)
    assert os.getpid() not in [h.pid for h in holders]


def test_find_lock_holders_detects_open_lock_file(tmp_qdrant_dir: Path):
    """Spawn a child process that opens the .lock file and keeps it open.
    Verify find_qdrant_lock_holders() returns that child.

    Note: on Windows with uv-managed venvs, sys.executable is a launcher shim
    that forks a real Python child with a different PID. The shim does NOT hold
    the file handle — only the real child does. The child therefore prints its
    own os.getpid() and the assertion uses that value, not Popen(...).pid.
    """
    lock = tmp_qdrant_dir / ".lock"
    lock.write_text("tmp lock file")

    child_code = (
        f"import os, sys; "
        f"f = open(r'{lock}', 'r'); "
        f"print(os.getpid(), flush=True); "
        f"sys.stdin.buffer.read(1)"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", child_code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        line = proc.stdout.readline().strip()
        assert line.isdigit(), f"child did not report a PID, got: {line!r}"
        child_pid = int(line)

        holders = find_qdrant_lock_holders(tmp_qdrant_dir)
        pids = [h.pid for h in holders]
        assert child_pid in pids, f"expected {child_pid} in {pids}"
    finally:
        # Release the real child even when sys.executable launches a Windows shim.
        proc.stdin.close()
        proc.wait(timeout=5)


import sys as _sys
from unittest.mock import patch

from indexer.locking import diagnose_lock_failure


def test_diagnose_message_with_holder(tmp_qdrant_dir: Path):
    fake = ProcessInfo(
        pid=12345,
        cmdline=["python.exe", "-m", "mcp_server.server"],
        create_time=0.0,
        cwd=str(tmp_qdrant_dir.parent),
    )
    with patch("indexer.locking.find_qdrant_lock_holders", return_value=[fake]):
        msg = diagnose_lock_failure(tmp_qdrant_dir)
    assert "12345" in msg
    assert "mcp_server.server" in msg
    # Platform-correct kill instruction
    if _sys.platform.startswith("win"):
        assert "taskkill" in msg
    else:
        assert "kill 12345" in msg


def test_diagnose_message_no_holder(tmp_qdrant_dir: Path):
    with patch("indexer.locking.find_qdrant_lock_holders", return_value=[]):
        msg = diagnose_lock_failure(tmp_qdrant_dir)
    # Should fall back to a "no holder found" message and mention .lock
    assert "no holder" in msg.lower() or "could not identify" in msg.lower()
    assert ".lock" in msg


def test_diagnose_message_multiple_holders(tmp_qdrant_dir: Path):
    holders = [
        ProcessInfo(pid=111, cmdline=["python", "-m", "mcp_server.server"],
                    create_time=0.0, cwd=None),
        ProcessInfo(pid=222, cmdline=["python", "-m", "indexer.build_index"],
                    create_time=0.0, cwd=None),
    ]
    with patch("indexer.locking.find_qdrant_lock_holders", return_value=holders):
        msg = diagnose_lock_failure(tmp_qdrant_dir)
    assert "111" in msg and "222" in msg


from unittest.mock import MagicMock

from indexer.locking import install_shutdown_hooks, _reset_shutdown_state_for_testing


@pytest.fixture(autouse=False)
def _reset_shutdown():
    _reset_shutdown_state_for_testing()
    yield
    _reset_shutdown_state_for_testing()


def test_install_shutdown_hooks_registers_once(_reset_shutdown):
    client = MagicMock()

    # Count atexit registrations performed inside install_shutdown_hooks
    with patch("indexer.locking.atexit.register") as reg:
        install_shutdown_hooks(client)
        install_shutdown_hooks(client)  # second call is a no-op
    assert reg.call_count == 1


def test_install_shutdown_hooks_closes_client_on_atexit(_reset_shutdown):
    client = MagicMock()
    with patch("indexer.locking.atexit.register"):
        install_shutdown_hooks(client)
    # Simulate interpreter shutdown by invoking the registered callback directly.
    from indexer.locking import _safe_close
    _safe_close(client)
    _safe_close(client)  # idempotent — must not raise
    assert client.close.call_count == 1


def test_safe_close_swallows_exceptions(_reset_shutdown):
    from indexer.locking import _safe_close
    client = MagicMock()
    client.close.side_effect = RuntimeError("boom")
    # Must not raise
    _safe_close(client)
