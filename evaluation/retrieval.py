"""Passage ranking for the dense, hybrid and cross-encoder ablations."""

from __future__ import annotations

import numpy as np

from indexer.sparse import (
    BM25_B as BM25_B,
    BM25_K1 as BM25_K1,
    BM25Index as BM25Index,
    TOKENS as TOKENS,
)


MODES = ("dense", "hybrid", "hybrid+rerank")
RRF_CONSTANT = 60


def normalized_documents(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms > 0, norms, 1)


def rank_passages(
    query, vector, documents, texts, k, *, lexical=None, reranker=None, rerank_top_n=20,
) -> list[tuple[int, dict]]:
    """Rank the full dense list and positive lexical matches, with one-based RRF ranks."""
    vector = np.asarray(vector, dtype=np.float32)
    cosine = documents @ (vector / (np.linalg.norm(vector) or 1))
    if not np.all(np.isfinite(cosine)):
        raise ValueError("Non-finite cosine scores")
    dense_order = np.argsort(-cosine, kind="stable")
    order = dense_order
    fusion = None
    rerank_scores = {}
    if lexical is not None:
        lexical_scores = lexical.scores(query)
        matches = np.flatnonzero(lexical_scores > 0)
        lexical_order = matches[np.argsort(-lexical_scores[matches], kind="stable")]
        ranks = 1 / (RRF_CONSTANT + np.arange(1, len(order) + 1))
        fusion = np.zeros(len(order))
        fusion[dense_order] = ranks
        fusion[lexical_order] += ranks[:len(lexical_order)]
        # Ties retain dense order, and dense cosine ties retain source order.
        order = dense_order[np.argsort(-fusion[dense_order], kind="stable")]
    if reranker is not None:
        candidates = order[:rerank_top_n]
        scores = np.asarray(reranker.score(query, [texts[i] for i in candidates]))
        if scores.shape != (len(candidates),) or not np.all(np.isfinite(scores)):
            raise ValueError("Invalid cross-encoder scores for the candidate passages")
        rerank_scores = dict(zip(candidates, scores))
        order = candidates[np.argsort(-scores, kind="stable")]

    hits = []
    for idx in order[:k]:
        scores = {"cosine": float(cosine[idx])}
        if fusion is not None:
            scores["rrf_score"] = float(fusion[idx])
        if rerank_scores:
            scores["reranker_score"] = float(rerank_scores[idx])
        hits.append((int(idx), scores))
    return hits
