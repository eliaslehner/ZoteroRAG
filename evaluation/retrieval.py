"""Passage ranking for the dense, hybrid and cross-encoder ablations."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np


MODES = ("dense", "hybrid", "hybrid+rerank")
BM25_K1 = 1.2
BM25_B = 0.75
RRF_CONSTANT = 60
# Keep a decimal number intact and split compounds and punctuation into terms.
TOKENS = re.compile(r"\d+(?:\.\d+)?|[^\W\d_]+", re.UNICODE)


class BM25Index:
    """Precompute each term's Okapi BM25 contribution to matching passages."""

    def __init__(self, passages: list[str]):
        self.size = len(passages)
        postings = defaultdict(list)
        lengths = np.zeros(self.size)
        for index, text in enumerate(passages):
            terms = TOKENS.findall(text.casefold())
            lengths[index] = len(terms)
            for term, frequency in Counter(terms).items():
                postings[term].append((index, frequency))

        mean_length = lengths.mean() if len(lengths) else 0
        self.weights = {}
        for term, pairs in postings.items():
            indices, frequencies = np.asarray(pairs).T
            df = len(indices)
            idf = math.log1p((self.size - df + 0.5) / (df + 0.5))
            normalization = BM25_K1 * (1 - BM25_B + BM25_B * lengths[indices] / mean_length)
            weights = idf * frequencies * (BM25_K1 + 1) / (frequencies + normalization)
            self.weights[term] = (indices, weights)

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(self.size)
        for term, frequency in Counter(TOKENS.findall(query.casefold())).items():
            if term in self.weights:
                indices, weights = self.weights[term]
                scores[indices] += frequency * weights
        return scores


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
