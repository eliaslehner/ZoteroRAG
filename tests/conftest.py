"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def tmp_qdrant_dir(tmp_path: Path) -> Path:
    """A temporary directory that looks like a Qdrant storage root."""
    d = tmp_path / "qdrant_storage"
    d.mkdir()
    return d
