"""Qdrant vector store wrapper with incremental update support."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import uuid
from dataclasses import asdict, dataclass
from functools import wraps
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
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from .chunk import Chunk
from .config import ChunkingConfig, Config, QdrantConfig
from .extract import Paper
from .locking import diagnose_lock_failure, install_shutdown_hooks
from .sparse import SPARSE_IDENTITY, SPARSE_NAME, SparseIndex

logger = logging.getLogger(__name__)


def compute_paper_hash(pdf_path: Path) -> str:
    """Fingerprint the source bytes and the version of PDF text normalization."""
    with pdf_path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    # Older builds used file stats and a different line-break normalization.
    # Their chunks are regenerated once, even if the PDF itself has not changed.
    return f"text-v2:{digest}"


def paper_metadata(paper: Paper) -> dict:
    """Fields shared by every chunk, including a hash for payload-only updates."""
    metadata = {
        "filename": paper.filename,
        "title": paper.title,
        "authors": paper.authors,
        "year": paper.year,
        "doi": paper.doi,
        "citation_key": paper.citation_key,
        "display_name": paper.display_name,
    }
    encoded = json.dumps(metadata, sort_keys=True, ensure_ascii=False).encode("utf-8")
    metadata["metadata_hash"] = hashlib.sha256(encoded).hexdigest()
    return metadata


@dataclass
class IndexedPaper:
    paper_hash: str
    metadata_hash: str | None


def _with_store_lock(method):
    """Keep local Qdrant reads and multi-step paper replacements mutually exclusive."""
    @wraps(method)
    def locked(self, *args, **kwargs):
        with self.lock:
            return method(self, *args, **kwargs)
    return locked


class VectorStore:
    """Qdrant wrapper scoped to one collection."""

    def __init__(
        self, qdrant_path: Path, cfg: QdrantConfig, embed_dim: int,
        *, identity: dict | None = None, chunking: ChunkingConfig | None = None,
        adopt_legacy: bool = False,
    ):
        qdrant_path.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        try:
            self.client = QdrantClient(path=str(qdrant_path), force_disable_check_same_thread=True)
        except RuntimeError as e:
            if "already accessed" in str(e):
                raise RuntimeError(diagnose_lock_failure(qdrant_path)) from e
            raise
        self.cfg = cfg
        self.embed_dim = embed_dim
        self._sparse: SparseIndex | None = None
        try:
            metadata = {}
            if identity is not None:
                metadata["embedding"] = identity
            if chunking is not None:
                metadata["chunking"] = asdict(chunking)
            cache_id = self._ensure_collection(metadata, adopt_legacy)
            if cache_id is not None:
                # The per-collection UUID also distinguishes a recreated collection.
                vocabulary_file = qdrant_path / f"bm25-{uuid.UUID(cache_id).hex}.json"
                self._sparse = SparseIndex(self.client, cfg.collection_name, vocabulary_file)
        except Exception:
            self.client.close()
            raise
        install_shutdown_hooks(self)

    @classmethod
    def from_config(cls, cfg: Config, *, adopt_legacy: bool = False) -> VectorStore:
        return cls(
            cfg.paths.qdrant_path, cfg.qdrant, cfg.embedding.embed_dim,
            identity=cfg.embedding.index_identity(), chunking=cfg.chunking,
            adopt_legacy=adopt_legacy,
        )

    def _ensure_collection(self, metadata: dict, adopt_legacy: bool) -> str | None:
        distance = {
            "Cosine": Distance.COSINE,
            "Dot": Distance.DOT,
            "Euclid": Distance.EUCLID,
        }[self.cfg.distance]

        hybrid = self.cfg.retrieval_mode != "dense"
        if not self.client.collection_exists(self.cfg.collection_name):
            if adopt_legacy:
                raise ValueError("The collection to adopt does not exist. Check your config.")
            logger.info(
                "Creating Qdrant collection %s (dim=%d, distance=%s)",
                self.cfg.collection_name,
                self.embed_dim,
                self.cfg.distance,
            )
            if hybrid:
                metadata["sparse"] = SPARSE_IDENTITY
                metadata["sparse_cache_id"] = uuid.uuid4().hex
            self.client.create_collection(
                collection_name=self.cfg.collection_name,
                vectors_config=VectorParams(size=self.embed_dim, distance=distance),
                sparse_vectors_config={SPARSE_NAME: SparseVectorParams()} if hybrid else None,
                metadata=metadata or None,
            )
            # Indexes for fast filter-by-paper
            self.client.create_payload_index(
                self.cfg.collection_name, "zotero_key", "keyword"
            )
            self.client.create_payload_index(
                self.cfg.collection_name, "paper_hash", "keyword"
            )
            return metadata.get("sparse_cache_id")

        config = self.client.get_collection(self.cfg.collection_name).config
        vectors = config.params.vectors
        if not isinstance(vectors, VectorParams) or (
            vectors.size != self.embed_dim or vectors.distance != distance
        ):
            raise ValueError(
                f"Collection {self.cfg.collection_name!r} has a different vector size or "
                "distance. Set a new qdrant.collection_name and build a separate index."
            )
        recorded = config.metadata or {}
        sparse_vectors = config.params.sparse_vectors or {}
        if hybrid and SPARSE_NAME not in sparse_vectors:
            raise ValueError(
                "This collection has no BM25 sparse vectors. Set a new qdrant.collection_name "
                "and rebuild the hybrid index. The existing collection supports dense retrieval."
            )
        cache_id = None
        if SPARSE_NAME in sparse_vectors:
            cache_id = recorded.get("sparse_cache_id")
            if (not cache_id or recorded.get("sparse") != SPARSE_IDENTITY
                    or sparse_vectors[SPARSE_NAME].modifier is not None):
                raise ValueError(
                    "Incompatible BM25 sparse index. Set a new qdrant.collection_name "
                    "and rebuild with the requested lexical settings."
                )
        for field, requested in metadata.items():
            if recorded.get(field) is not None and recorded[field] != requested:
                raise ValueError(
                    f"Collection {self.cfg.collection_name!r} has {field} settings "
                    f"{recorded[field]}, but the config requests {requested}. "
                    "Set a new qdrant.collection_name to build a separate index."
                )
        missing = [field for field in metadata if recorded.get(field) is None]
        if missing:
            if not adopt_legacy and self.count():
                raise ValueError(
                    f"This collection has no recorded {', '.join(missing)} settings. With "
                    "the original model and chunking, run python -m indexer.build_index "
                    "--adopt-legacy-index once. If unsure, build a new collection."
                )
            self.client.update_collection(self.cfg.collection_name, metadata={**recorded, **metadata})
        return cache_id

    @_with_store_lock
    def sparse_query(self, text: str) -> SparseVector:
        """Return BM25 query weights for the current generation of stored passages."""
        if self._sparse is None:
            raise ValueError("This collection supports only dense retrieval.")
        return self._sparse.query(text)

    def get_indexed_hashes(self) -> dict[str, str]:
        return {key: state.paper_hash for key, state in self.get_indexed_papers().items()}

    @_with_store_lock
    def get_indexed_papers(self) -> dict[str, IndexedPaper]:
        """Read only the fields needed to compare all chunks with their source paper."""
        result: dict[str, IndexedPaper] = {}
        counts: dict[str, int] = {}
        expected_counts: dict[str, int] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.cfg.collection_name,
                limit=500,
                offset=offset,
                with_payload=["zotero_key", "paper_hash", "metadata_hash", "chunk_count"],
                with_vectors=False,
            )
            for p in points:
                if p.payload:
                    key = p.payload["zotero_key"]
                    paper_hash = p.payload.get("paper_hash", "")
                    metadata_hash = p.payload.get("metadata_hash")
                    state = result.setdefault(key, IndexedPaper(paper_hash, metadata_hash))
                    if state.paper_hash != paper_hash:
                        state.paper_hash = ""
                    if state.metadata_hash != metadata_hash:
                        state.metadata_hash = None
                    counts[key] = counts.get(key, 0) + 1
                    if p.payload.get("chunk_count") is not None:
                        expected = p.payload["chunk_count"]
                        if expected_counts.setdefault(key, expected) != expected:
                            state.paper_hash = ""
            if offset is None:
                break
        # A partial upsert or interrupted cleanup must be retried on the next run.
        for key, expected in expected_counts.items():
            if counts[key] != expected:
                result[key].paper_hash = ""
        return result

    @_with_store_lock
    def update_paper_metadata(self, zotero_key: str, metadata: dict) -> None:
        self.client.set_payload(
            collection_name=self.cfg.collection_name,
            payload=metadata,
            points=Filter(must=[FieldCondition(key="zotero_key", match=MatchValue(value=zotero_key))]),
            wait=True,
        )

    @_with_store_lock
    def delete_paper(self, zotero_key: str) -> None:
        """Remove all chunks belonging to a deleted attachment."""
        if self._sparse is not None:
            self._sparse.invalidate()
        self.client.delete(
            collection_name=self.cfg.collection_name,
            points_selector=Filter(
                must=[FieldCondition(key="zotero_key", match=MatchValue(value=zotero_key))]
            ),
        )

    @_with_store_lock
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
        metadata = paper_metadata(paper)
        for chunk, emb in zip(chunks, embeddings):
            payload = {
                "zotero_key": paper.zotero_key,
                "paper_hash": paper_hash,
                "chunk_count": len(chunks),
                "page": chunk.page,
                "page_end": chunk.page_end,
                "chunk_idx": chunk.chunk_idx,
                "text": chunk.text,
                **metadata,
            }
            points.append(
                PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"zotero:{paper.zotero_key}/{chunk.chunk_idx}")),
                    vector=emb.tolist(),
                    payload=payload,
                )
            )

        if self._sparse is not None:
            self._sparse.invalidate()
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

    @_with_store_lock
    def count(self) -> int:
        return self.client.count(self.cfg.collection_name).count

    @_with_store_lock
    def close(self) -> None:
        self.client.close()
