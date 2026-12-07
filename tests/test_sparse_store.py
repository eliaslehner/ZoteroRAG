from dataclasses import replace

import numpy as np
import pytest

from indexer.chunk import Chunk
from indexer.config import QdrantConfig
from indexer.extract import Paper
from indexer.sparse import BM25Index
from indexer.store import VectorStore


HYBRID = QdrantConfig("hybrid", "Cosine", retrieval_mode="hybrid")


def insert(store, directory, key, texts):
    paper = Paper(key, directory / f"{key}.pdf", f"{key}.pdf")
    chunks = [Chunk(text, 1, i) for i, text in enumerate(texts)]
    store.upsert_paper_chunks(paper, chunks, np.tile([1.0, 0.0], (len(chunks), 1)), str(texts))


def assert_matches_evaluator(store, query, texts):
    sparse = store.sparse_query(query)
    hits = store.client.query_points(
        store.cfg.collection_name, query=sparse, using="bm25", limit=len(texts),
    ).points
    expected = BM25Index(texts).scores(query)
    assert {hit.payload["text"]: hit.score for hit in hits} == pytest.approx(
        {text: score for text, score in zip(texts, expected) if score > 0}
    )


def test_incremental_sparse_scores_and_cached_reopen(tmp_path, monkeypatch):
    first = ["Alpha alpha 71", "!!!"]
    second = ["Alpha 62.5 and beta", "71 beta"]
    query = "ALPHA alpha 62.5 71"
    store = VectorStore(tmp_path, HYBRID, 2)
    try:
        insert(store, tmp_path, "A", first)
        assert_matches_evaluator(store, query, first)
        insert(store, tmp_path, "B", second)
        assert_matches_evaluator(store, query, first + second)
        insert(store, tmp_path, "A", ["alpha"])
        assert_matches_evaluator(store, query, ["alpha", *second])
        store.delete_paper("B")
        assert_matches_evaluator(store, query, ["alpha"])
        assert not store.sparse_query("now-absent 71").indices
    finally:
        store.close()

    reopened = VectorStore(tmp_path, replace(HYBRID, retrieval_mode="hybrid+rerank"), 2)
    try:
        def unexpected(*args, **kwargs):
            pytest.fail("A valid generation must survive reopening and metadata edits")

        monkeypatch.setattr(reopened.client, "update_vectors", unexpected)
        reopened.update_paper_metadata("A", {"year": 2020})
        assert_matches_evaluator(reopened, query, ["alpha"])
        hits = reopened.client.query_points("hybrid", query=[1., 0.]).points
        assert len(hits) == 1 and hits[0].payload["year"] == 2020
    finally:
        reopened.close()


def test_interrupted_sparse_refresh_is_rebuilt_from_live_payloads(tmp_path, monkeypatch):
    store = VectorStore(tmp_path, HYBRID, 2)
    texts = ["alpha alpha", "beta"]
    try:
        insert(store, tmp_path, "A", texts[:1])
        assert_matches_evaluator(store, "alpha", texts[:1])
        insert(store, tmp_path, "B", texts[1:])
        update = store.client.update_vectors

        def write_first_only(collection, points, **kwargs):
            update(collection, points[:1], **kwargs)
            raise RuntimeError("interrupted sparse write")

        monkeypatch.setattr(store.client, "update_vectors", write_first_only)
        with pytest.raises(RuntimeError, match="interrupted"):
            store.sparse_query("alpha beta")
    finally:
        store.close()
    reopened = VectorStore(tmp_path, HYBRID, 2)
    try:
        assert_matches_evaluator(reopened, "alpha beta", texts)
    finally:
        reopened.close()


def test_dense_collection_requires_separate_hybrid_build(tmp_path):
    dense = replace(HYBRID, retrieval_mode="dense")
    store = VectorStore(tmp_path, dense, 2)
    try:
        insert(store, tmp_path, "A", ["original"])
    finally:
        store.close()
    with pytest.raises(ValueError, match="new qdrant.collection_name"):
        VectorStore(tmp_path, HYBRID, 2, adopt_legacy=True)
    reopened = VectorStore(tmp_path, dense, 2)
    try:
        hits = reopened.client.query_points(dense.collection_name, query=[1., 0.]).points
        assert [point.payload["text"] for point in hits] == ["original"]
    finally:
        reopened.close()
