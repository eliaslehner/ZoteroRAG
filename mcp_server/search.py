"""Search logic — used by all MCP tools."""

from __future__ import annotations

import logging
from dataclasses import dataclass, asdict
from threading import Lock
from typing import Any

from qdrant_client.models import (
    FieldCondition, Filter, IsEmptyCondition, MatchValue, PayloadField, Prefetch, Rrf, RrfQuery,
    ScoredPoint,
)

from evaluation.reranker import PassageReranker
from evaluation.retrieval import RRF_CONSTANT
from indexer.config import Config
from indexer.embed import Embedder
from indexer.sparse import SPARSE_NAME
from indexer.store import VectorStore

logger = logging.getLogger(__name__)

HYBRID_SCORE_TYPES = {"hybrid": "rrf", "hybrid+rerank": "cross_encoder_logit"}


@dataclass
class SearchHit:
    """One search result."""

    score: float
    text: str
    zotero_key: str
    page: int
    chunk_idx: int
    filename: str
    # Optional metadata
    title: str | None = None
    authors: list[str] | None = None
    year: int | None = None
    doi: str | None = None
    citation_key: str | None = None
    display_name: str | None = None
    page_end: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def short_reference(self) -> str:
        """Human-readable citation reference."""
        locator = f"PDF p.{self.page}"
        if self.page_end is None:
            locator = f"from {locator}"
        elif self.page_end != self.page:
            locator = f"PDF pp.{self.page}–{self.page_end}"
        return f"[{self.citation_key or self.display_name or self.zotero_key}, {locator}]"


class SearchEngine:
    """Unified search interface over the Qdrant store."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.embedder = Embedder(cfg.embedding, hf_cache=cfg.paths.hf_cache)
        self.store = VectorStore.from_config(cfg)
        self._reranker: PassageReranker | None = None
        self._reranker_lock = Lock()
        logger.info("SearchEngine initialized — %d points in store", self.store.count())

    def search(
        self,
        query: str,
        top_k: int,
        zotero_key: str | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
    ) -> list[SearchHit]:
        """Find ranked passages, optionally restricted to a paper or publication years."""
        if top_k < 1:
            raise ValueError("top_k must be positive")
        # Build filter
        must = []
        if zotero_key:
            must.append(FieldCondition(key="zotero_key", match=MatchValue(value=zotero_key)))
        if year_min is not None or year_max is not None:
            from qdrant_client.models import Range
            r = Range(
                gte=year_min if year_min is not None else None,
                lte=year_max if year_max is not None else None,
            )
            must.append(FieldCondition(key="year", range=r))

        query_filter = Filter(must=must) if must else None

        # Embed query
        query_vec = self.embedder.embed_query(query)

        mode = self.cfg.qdrant.retrieval_mode
        with self.store.lock:
            if mode == "dense":
                points = self.store.client.query_points(
                    collection_name=self.cfg.qdrant.collection_name,
                    query=query_vec.tolist(), limit=top_k, query_filter=query_filter,
                    with_payload=True,
                ).points
            else:
                limit = max(self.cfg.mcp.rerank_top_n, top_k) if mode == "hybrid+rerank" else top_k
                points = self._hybrid_points(query, query_vec.tolist(), query_filter, limit)

        hits: list[SearchHit] = []
        for point in points:
            p = point.payload or {}
            hits.append(
                SearchHit(
                    score=float(point.score),
                    text=p.get("text", ""),
                    zotero_key=p.get("zotero_key", ""),
                    page=p.get("page", 0),
                    page_end=p.get("page_end"),
                    chunk_idx=p.get("chunk_idx", 0),
                    filename=p.get("filename", ""),
                    title=p.get("title"),
                    authors=p.get("authors"),
                    year=p.get("year"),
                    doi=p.get("doi"),
                    citation_key=p.get("citation_key"),
                    display_name=p.get("display_name"),
                )
            )
        if mode == "hybrid+rerank" and hits:
            # GPU scoring does not hold the Qdrant lock or a reference to a live cursor.
            with self._reranker_lock:
                if self._reranker is None:
                    cache = self.cfg.paths.hf_cache
                    self._reranker = PassageReranker(
                        self.cfg.embedding.device, cache_folder=cache / "hub" if cache else None,
                    )
                scores = self._reranker.score(query, [hit.text for hit in hits])
            for hit, score in zip(hits, scores, strict=True):
                hit.score = float(score)
            # Preserve the fused ranking for equal cross-encoder scores.
            hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:top_k]

    def _hybrid_points(
        self, query: str, dense_vector: list[float], query_filter: Filter | None, limit: int,
    ) -> list[ScoredPoint]:
        size = self.store.count()
        if not size:
            return []
        prefetches = [Prefetch(query=dense_vector, filter=query_filter, limit=size)]
        sparse = self.store.sparse_query(query)
        if sparse.indices:
            prefetches.append(Prefetch(
                query=sparse, using=SPARSE_NAME, filter=query_filter, limit=size,
                # The smallest positive float32 excludes zero-overlap scores.
                score_threshold=2.0 ** -149,
            ))
        # Qdrant counts positions from zero. The benchmark counts ranks from one.
        return self.store.client.query_points(
            collection_name=self.cfg.qdrant.collection_name,
            prefetch=prefetches, query=RrfQuery(rrf=Rrf(k=RRF_CONSTANT + 1)),
            query_filter=query_filter, limit=limit, with_payload=True,
        ).points

    def has_publication_years(self) -> bool:
        """Check whether at least one indexed passage has year metadata."""
        with self.store.lock:
            dated, _ = self.store.client.scroll(
                collection_name=self.cfg.qdrant.collection_name,
                scroll_filter=Filter(must_not=[IsEmptyCondition(is_empty=PayloadField(key="year"))]),
                limit=1, with_payload=False, with_vectors=False,
            )
        return bool(dated)

    def get_paper_neighborhood(
        self,
        zotero_key: str,
        around_page: int | None = None,
        around_chunk_idx: int | None = None,
        radius: int = 2,
    ) -> list[SearchHit]:
        """Get chunks around a specific location in a paper (for context expansion)."""
        paper_filter = Filter(must=[FieldCondition(key="zotero_key", match=MatchValue(value=zotero_key))])
        points = []
        offset = None
        with self.store.lock:
            while True:
                batch, offset = self.store.client.scroll(
                    collection_name=self.cfg.qdrant.collection_name,
                    scroll_filter=paper_filter,
                    limit=500, offset=offset,
                    with_payload=True, with_vectors=False,
                )
                points.extend(batch)
                if offset is None:
                    break

        all_chunks = sorted(
            points,
            key=lambda p: (p.payload.get("chunk_idx", 0) if p.payload else 0),
        )

        # Find target chunk
        target_idx = None
        if around_chunk_idx is not None:
            for i, pt in enumerate(all_chunks):
                if pt.payload and pt.payload.get("chunk_idx") == around_chunk_idx:
                    target_idx = i
                    break
        elif around_page is not None:
            # Find first chunk on that page
            for i, pt in enumerate(all_chunks):
                if pt.payload and (
                    pt.payload["page"] <= around_page <= (pt.payload.get("page_end") or pt.payload["page"])
                ):
                    target_idx = i
                    break

        if target_idx is None:
            return []

        lo = max(0, target_idx - radius)
        hi = min(len(all_chunks), target_idx + radius + 1)

        return [
            SearchHit(
                score=1.0,  # No real score here
                text=pt.payload.get("text", ""),
                zotero_key=pt.payload.get("zotero_key", ""),
                page=pt.payload.get("page", 0),
                page_end=pt.payload.get("page_end"),
                chunk_idx=pt.payload.get("chunk_idx", 0),
                filename=pt.payload.get("filename", ""),
                title=pt.payload.get("title"),
                authors=pt.payload.get("authors"),
                year=pt.payload.get("year"),
                doi=pt.payload.get("doi"),
                citation_key=pt.payload.get("citation_key"),
                display_name=pt.payload.get("display_name"),
            )
            for pt in all_chunks[lo:hi]
            if pt.payload
        ]

    def list_papers(self) -> list[dict[str, Any]]:
        """List all indexed papers with basic metadata."""
        with self.store.lock:
            return self._list_papers()

    def _list_papers(self) -> list[dict[str, Any]]:
        papers: dict[str, dict] = {}
        offset = None
        while True:
            points, offset = self.store.client.scroll(
                collection_name=self.cfg.qdrant.collection_name,
                limit=500,
                offset=offset,
                with_payload=[
                    "zotero_key", "filename", "title", "authors", "year",
                    "citation_key", "display_name",
                ],
                with_vectors=False,
            )
            for pt in points:
                if not pt.payload:
                    continue
                zkey = pt.payload.get("zotero_key")
                if zkey and zkey not in papers:
                    papers[zkey] = {
                        "zotero_key": zkey,
                        "filename": pt.payload.get("filename"),
                        "title": pt.payload.get("title"),
                        "authors": pt.payload.get("authors"),
                        "year": pt.payload.get("year"),
                        "citation_key": pt.payload.get("citation_key"),
                        "display_name": pt.payload.get("display_name"),
                    }
            if offset is None:
                break

        return sorted(
            papers.values(),
            key=lambda p: (p.get("year") or 0, p.get("display_name") or ""),
        )
