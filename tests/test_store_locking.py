"""Integration: VectorStore translates Qdrant lock errors into diagnostics."""

from __future__ import annotations

from pathlib import Path

import pytest

from indexer.config import QdrantConfig
from indexer.store import VectorStore


def _make_cfg() -> QdrantConfig:
    return QdrantConfig(collection_name="test_lock", distance="Cosine")


def test_second_vectorstore_raises_diagnostic(tmp_qdrant_dir: Path):
    cfg = _make_cfg()
    first = VectorStore(tmp_qdrant_dir, cfg, embed_dim=8)
    try:
        with pytest.raises(RuntimeError) as excinfo:
            VectorStore(tmp_qdrant_dir, cfg, embed_dim=8)
        msg = str(excinfo.value)
        assert str(tmp_qdrant_dir) in msg
        # Our diagnostic always contains one of these phrases; the stock qdrant
        # error says "already accessed by another instance" and would fail here.
        assert ("is locked by another process" in msg
                or "appears to be locked" in msg), (
            f"Expected our diagnostic message, got: {msg!r}"
        )
        # The original qdrant-client error must be chained so the underlying
        # cause remains available for debugging.
        assert excinfo.value.__cause__ is not None
        assert "already accessed" in str(excinfo.value.__cause__)
    finally:
        first.client.close()
