"""Okapi BM25 scoring shared by the evaluator and the local Qdrant collection."""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import PointVectors, SparseVector


BM25_K1 = 1.2
BM25_B = 0.75
# Keep a decimal number intact and split compounds and punctuation into terms.
TOKENS = re.compile(r"\d+(?:\.\d+)?|[^\W\d_]+", re.UNICODE)
SPARSE_NAME = "bm25"
SPARSE_IDENTITY = {
    "version": 1, "token_pattern": TOKENS.pattern, "case": "casefold",
    "k1": BM25_K1, "b": BM25_B,
}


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


class SparseIndex:
    """The vocabulary file marks a complete generation of document vectors.

    The store lock covers invalidation, updates, and queries. A text mutation removes
    the file before touching Qdrant. The next query rebuilds once for all pending
    changes, even when a previous process stopped partway through the writes.
    """

    def __init__(self, client: QdrantClient, collection: str, vocabulary_file: Path):
        self.client = client
        self.collection = collection
        self.vocabulary_file = vocabulary_file
        self.vocabulary: dict[str, int] | None = None

    def invalidate(self) -> None:
        self.vocabulary_file.unlink(missing_ok=True)
        self.vocabulary = None

    def query(self, text: str) -> SparseVector:
        if self.vocabulary is None:
            try:
                words = json.loads(self.vocabulary_file.read_text(encoding="utf-8"))
            except FileNotFoundError:
                words = self._rebuild()
            self.vocabulary = {word: i for i, word in enumerate(words)}
        counts = Counter(TOKENS.findall(text.casefold()))
        indices = []
        values = []
        for word, frequency in counts.items():
            if word in self.vocabulary:
                indices.append(self.vocabulary[word])
                values.append(float(frequency))
        return SparseVector(indices=indices, values=values)

    def _rebuild(self) -> list[str]:
        ids = []
        texts = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection, offset=offset, limit=256, with_payload=["text"],
                with_vectors=False,
            )
            for point in points:
                ids.append(point.id)
                texts.append(point.payload["text"])
            if offset is None:
                break

        index = BM25Index(texts)
        words = sorted(index.weights)
        vectors = [SparseVector(indices=[], values=[]) for _ in texts]
        for dimension, word in enumerate(words):
            positions, weights = index.weights[word]
            for i, weight in zip(positions, weights):
                vectors[i].indices.append(dimension)
                vectors[i].values.append(float(weight))
        for start in range(0, len(ids), 256):
            self.client.update_vectors(self.collection, [
                PointVectors(id=point_id, vector={SPARSE_NAME: vector})
                for point_id, vector in zip(ids[start:start + 256], vectors[start:start + 256])
            ], wait=True)

        # Publish only after every batch succeeds. Leave incomplete writes for retry.
        temporary = self.vocabulary_file.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as file:
            json.dump(words, file, ensure_ascii=False, separators=(",", ":"))
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(self.vocabulary_file)
        return words
