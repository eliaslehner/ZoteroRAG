"""Qdrant vector store wrapper with incremental update support."""

from __future__ import annotations

import hashlib
import logging
import uuid
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    HasIdCondition,
    MatchValue,
    PointStruct,
    VectorParams,
)

from .chunk import Chunk
from .config import QdrantConfig
from .extract import Paper
from .locking import diagnose_lock_failure, install_shutdown_hooks

logger = logging.getLogger(__name__)


def compute_paper_hash(pdf_path: Path) -> str:
    """Hash a PDF by size + mtime — fast, avoids re-reading the file.

    Good enough for "did this file change?" since Zotero replaces PDFs
    atomically when metadata changes.
    """
    st = pdf_path.stat()
    h = hashlib.sha256()
    h.update(str(st.st_size).encode())
    h.update(str(int(st.st_mtime)).encode())
    return h.hexdigest()[:16]


class VectorStore:
    """Qdrant wrapper scoped to one collection."""

    def __init__(
        self, qdrant_path: Path, cfg: QdrantConfig, embed_dim: int,
        *, identity: dict | None = None, adopt_legacy: bool = False,
    ):
        qdrant_path.mkdir(parents=True, exist_ok=True)
        try:
            self.client = QdrantClient(path=str(qdrant_path))
        except RuntimeError as e:
            if "already accessed" in str(e):
                raise RuntimeError(diagnose_lock_failure(qdrant_path)) from e
            raise
        self.cfg = cfg
        self.embed_dim = embed_dim
        try:
            self._ensure_collection(identity, adopt_legacy)
        except Exception:
            self.client.close()
            raise
        install_shutdown_hooks(self.client)

    def _ensure_collection(self, identity: dict | None, adopt_legacy: bool) -> None:
        distance = {
            "Cosine": Distance.COSINE,
            "Dot": Distance.DOT,
            "Euclid": Distance.EUCLID,
        }[self.cfg.distance]

        if not self.client.collection_exists(self.cfg.collection_name):
            if adopt_legacy:
                raise ValueError("The collection to adopt does not exist. Check your config.")
            logger.info(
                "Creating Qdrant collection %s (dim=%d, distance=%s)",
                self.cfg.collection_name,
                self.embed_dim,
                self.cfg.distance,
            )
            self.client.create_collection(
                collection_name=self.cfg.collection_name,
                vectors_config=VectorParams(size=self.embed_dim, distance=distance),
                metadata={"embedding": identity} if identity is not None else None,
            )
            # Indexes for fast filter-by-paper
            self.client.create_payload_index(
                self.cfg.collection_name, "zotero_key", "keyword"
            )
            self.client.create_payload_index(
                self.cfg.collection_name, "paper_hash", "keyword"
            )
            return

        config = self.client.get_collection(self.cfg.collection_name).config
        vectors = config.params.vectors
        if not isinstance(vectors, VectorParams) or (
            vectors.size != self.embed_dim or vectors.distance != distance
        ):
            raise ValueError(
                f"Collection {self.cfg.collection_name!r} has a different vector size or "
                "distance. Set a new qdrant.collection_name and build a separate index."
            )
        if identity is None:
            return
        recorded = (config.metadata or {}).get("embedding")
        if recorded is not None and recorded != identity:
            raise ValueError(
                f"Collection {self.cfg.collection_name!r} uses {recorded}, but the config "
                f"requests {identity}. Set a new qdrant.collection_name for this model."
            )
        if recorded is None:
            if not adopt_legacy and self.count():
                raise ValueError(
                    "This existing collection has no recorded embedding model. With its "
                    "original model configuration, run python -m indexer.build_index "
                    "--adopt-legacy-index once. If unsure, build a new collection."
                )
            self.client.update_collection(self.cfg.collection_name, metadata={"embedding": identity})

    def get_indexed_hashes(self) -> dict[str, str]:
        """Return {zotero_key: paper_hash} for all currently-indexed papers.

        Uses scroll with payload projection to be memory-friendly.
        """
        result: dict[str, str] = {}
        counts: dict[str, int] = {}
        expected_counts: dict[str, int] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.cfg.collection_name,
                limit=500,
                offset=offset,
                with_payload=["zotero_key", "paper_hash", "chunk_count"],
                with_vectors=False,
            )
            for p in points:
                if p.payload:
                    key = p.payload["zotero_key"]
                    paper_hash = p.payload.get("paper_hash", "")
                    result.setdefault(key, paper_hash)
                    if result[key] != paper_hash:
                        result[key] = ""
                    counts[key] = counts.get(key, 0) + 1
                    if p.payload.get("chunk_count") is not None:
                        expected_counts[key] = p.payload["chunk_count"]
            if offset is None:
                break
        # A partial upsert or interrupted cleanup must be retried on the next run.
        for key, expected in expected_counts.items():
            if counts[key] != expected:
                result[key] = ""
        return result

    def delete_paper(self, zotero_key: str) -> None:
        """Remove all chunks of one paper (used before re-indexing a changed paper)."""
        self.client.delete(
            collection_name=self.cfg.collection_name,
            points_selector=Filter(
                must=[FieldCondition(key="zotero_key", match=MatchValue(value=zotero_key))]
            ),
        )

    def upsert_paper_chunks(
        self,
        paper: Paper,
        chunks: list[Chunk],
        embeddings: np.ndarray,
        paper_hash: str,
    ) -> None:
        """Replace a paper's chunks and remove obsolete or legacy point IDs."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Mismatch: {len(chunks)} chunks vs {len(embeddings)} embeddings"
            )

        points = []
        for chunk, emb in zip(chunks, embeddings):
            payload = {
                "zotero_key": paper.zotero_key,
                "paper_hash": paper_hash,
                "chunk_count": len(chunks),
                "page": chunk.page,
                "page_end": chunk.page_end,
                "chunk_idx": chunk.chunk_idx,
                "text": chunk.text,
                "filename": paper.filename,
                # Optional BibTeX metadata
                "title": paper.title,
                "authors": paper.authors,
                "year": paper.year,
                "doi": paper.doi,
                "citation_key": paper.citation_key,
                "display_name": paper.display_name,
            }
            points.append(
                PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"zotero:{paper.zotero_key}/{chunk.chunk_idx}")),
                    vector=emb.tolist(),
                    payload=payload,
                )
            )

        self.client.upsert(
            collection_name=self.cfg.collection_name,
            points=points,
        )
        if points:
            self.client.delete(
                collection_name=self.cfg.collection_name,
                points_selector=Filter(
                    must=[FieldCondition(key="zotero_key", match=MatchValue(value=paper.zotero_key))],
                    must_not=[HasIdCondition(has_id=[point.id for point in points])],
                ),
            )

    def count(self) -> int:
        return self.client.count(self.cfg.collection_name).count
