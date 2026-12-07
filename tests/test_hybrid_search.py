import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from indexer.chunk import Chunk
from indexer.config import Config
from indexer.extract import Paper
from mcp_server import server
from mcp_server.search import SearchEngine
from scripts import test_search as search_cli


@pytest.fixture
def cfg(tmp_path):
    settings = Config.load("config.example.toml")
    settings.paths = replace(settings.paths, qdrant_path=tmp_path / "store", hf_cache=None)
    settings.embedding = replace(settings.embedding, embed_dim=2, device="cpu")
    settings.qdrant.retrieval_mode = "hybrid"
    settings.mcp.rerank_top_n = 2
    return settings


@pytest.fixture
def engine(cfg, monkeypatch):
    client = QdrantClient(":memory:")
    name = cfg.qdrant.collection_name
    client.create_collection(
        name, vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
        sparse_vectors_config={"bm25": models.SparseVectorParams()},
    )

    def sparse_query(query):
        indices = {"71": [7], "unknown": [99], "!!!": []}[query]
        return models.SparseVector(indices=indices, values=[1.] * len(indices))

    store = SimpleNamespace(client=client, lock=RLock(), count=lambda: client.count(name).count,
                            sparse_query=sparse_query)
    monkeypatch.setattr("mcp_server.search.VectorStore.from_config", lambda _: store)
    search = SearchEngine(cfg)
    monkeypatch.setattr(search.embedder, "embed_query", lambda text: np.array([1., 0.]))
    monkeypatch.setattr(server, "engine", search, raising=False)
    monkeypatch.setattr(server, "cfg", cfg)
    try:
        yield search
    finally:
        client.close()


def insert(engine, records):
    points = []
    for pid, key, year, dense, lexical_weight in records:
        sparse = models.SparseVector(indices=[7], values=[lexical_weight])
        points.append(models.PointStruct(
            id=pid, vector={"": dense, "bm25": sparse},
            payload={"zotero_key": key, "year": year, "page": pid, "text": f"Passage {pid}"},
        ))
    engine.store.client.upsert(engine.cfg.qdrant.collection_name, points)


def seed(engine):
    insert(engine, [
        (1, "A", 2024, [1., 0.], 0.), (2, "A", 2024, [-1., 0.], 1.),
        (3, "A", 2024, [0., 1.], 0.),
        (4, "A", 2021, [1., 0.], 4.), (5, "B", 2024, [1., 0.], 5.),
    ])


def test_real_qdrant_rrf_applies_both_filters_before_fusion(engine):
    assert engine.search("71", 3) == []
    seed(engine)
    hits = engine.search("71", 3, zotero_key="A", year_min=2024)
    assert [h.page for h in hits] == [2, 1, 3]
    assert [h.score for h in hits] == pytest.approx([1 / 63 + 1 / 61, 1 / 61, 1 / 62])
    assert engine.search("71", 3, year_min=2050) == []
    for query in ("unknown", "!!!"):
        hits = engine.search(query, 2, zotero_key="A", year_min=2024)
        assert [h.page for h in hits] == [1, 3]
        assert [h.score for h in hits] == pytest.approx([1 / 61, 1 / 62])


def test_equal_fusion_scores_keep_dense_order(engine):
    insert(engine, [(1, "A", 2020, [1., 0.], 1.), (2, "A", 2020, [0., 1.], 2.)])
    hits = engine.search("71", 2)
    assert [hit.page for hit in hits] == [1, 2]
    assert hits[0].score == pytest.approx(hits[1].score)


def test_reranker_is_shared_and_scores_only_the_fused_candidates(engine, monkeypatch):
    seed(engine)
    engine.cfg.qdrant.retrieval_mode = "hybrid+rerank"
    reranker = Mock()
    reranker.score.return_value = [0.2, 1.4]
    load = Mock(return_value=reranker)
    monkeypatch.setattr("mcp_server.search.PassageReranker", load)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(engine.search, "71", 1, "A", 2024) for _ in range(2)]
        for future in futures:
            hit, = future.result(timeout=5)
            assert hit.page == 1 and hit.score == 1.4
    load.assert_called_once_with("cpu", cache_folder=None)
    reranker.score.assert_called_with("71", ["Passage 2", "Passage 1"])
    reranker.score.return_value = [1., 1., 1.]
    hits = engine.search("71", 3, zotero_key="A", year_min=2024)
    assert [hit.page for hit in hits] == [2, 1, 3]


def test_mcp_identifies_fusion_scores_and_preserves_dense_responses(engine):
    seed(engine)
    args = {"claim": "71", "zotero_key": "A", "top_k": 1}
    hybrid = json.loads(server._handle_tool("verify_claim", args)[0].text)
    assert hybrid["score_type"] == "rrf"
    assert hybrid["top_score"] > 0
    assert "top_similarity" not in hybrid
    search = json.loads(server._handle_tool("search_papers", {"query": "71"})[0].text)
    assert search["score_type"] == "rrf"
    engine.cfg.qdrant.retrieval_mode = "dense"
    dense = json.loads(server._handle_tool("verify_claim", args)[0].text)
    assert dense["top_similarity"] == pytest.approx(1.)
    assert "score_type" not in dense and "top_score" not in dense


def test_cli_and_mcp_label_cross_encoder_logits(engine, monkeypatch, capsys):
    seed(engine)
    engine.cfg.qdrant.retrieval_mode = "hybrid+rerank"
    reranker = Mock()
    reranker.score.side_effect = lambda text, passages: [-1.] * len(passages)
    monkeypatch.setattr("mcp_server.search.PassageReranker", lambda *args, **kwargs: reranker)
    args = {"claim": "71", "zotero_key": "A", "top_k": 1}
    result = json.loads(server._handle_tool("verify_claim", args)[0].text)
    assert result["score_type"] == "cross_encoder_logit" and result["top_score"] == -1.
    monkeypatch.setattr(search_cli.Config, "load", lambda: engine.cfg)
    monkeypatch.setattr(search_cli, "SearchEngine", lambda cfg: engine)
    monkeypatch.setattr(sys, "argv", ["test_search", "71", "--top-k", "1"])
    search_cli.main()
    assert "Score (cross_encoder_logit): -1.0000" in capsys.readouterr().out


def test_ingested_paper_is_retrievable_through_its_bm25_vector(cfg, monkeypatch):
    search = SearchEngine(cfg)
    monkeypatch.setattr(search.embedder, "embed_query", lambda text: np.array([1., 0.]))
    try:
        for key, text, vector in [
            ("DOC00001", "Baseline study", [1., 0.]), ("DOC00002", "Accuracy reached 71", [0., 1.]),
        ]:
            paper = Paper(key, cfg.paths.qdrant_path.parent / f"{key}.pdf", f"{key}.pdf")
            search.store.upsert_paper_chunks(
                paper, [Chunk(text, 1, 0, 1)], np.asarray([vector]), "fingerprint"
            )
        hit, = search.search("71", 1)
        assert hit.zotero_key == "DOC00002" and hit.score == pytest.approx(1 / 62 + 1 / 61)
    finally:
        search.store.close()
