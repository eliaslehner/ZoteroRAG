import math
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from evaluation import run
from evaluation.dataset import load_dataset
from evaluation.retrieval import BM25Index, rank_passages


EXAMPLE = Path(__file__).parents[1] / "evaluation" / "example.json"


def test_bm25_matches_numbers_and_accounts_for_passage_length_and_frequency():
    index = BM25Index(["Alpha alpha 62.5", "alpha 71", "beta"])
    idf = math.log1p(1.5 / 2.5)
    assert index.scores("ALPHA") == pytest.approx([
        idf * 2 * 2.2 / (2 + 1.2 * (.25 + .75 * 3 / 2)), idf, 0,
    ])
    assert np.flatnonzero(index.scores("62.5%")).tolist() == [0]
    assert np.flatnonzero(index.scores("71")).tolist() == [1]
    assert np.all(index.scores("62") == 0)
    assert np.all(BM25Index(["!", "."]).scores("unseen") == 0)


def test_rrf_uses_positive_matches_and_reranks_only_the_hybrid_candidates():
    texts = ["first", "second", "71 percent"]
    vectors = np.array([[1., 0.], [0., 1.], [-1., 0.]])
    index = BM25Index(texts)

    def retrieve(query, **options):
        return rank_passages(query, [1., 0.], vectors, texts, 2, **options)

    assert [idx for idx, _ in retrieve("71")] == [0, 1]
    assert [idx for idx, _ in retrieve("unseen", lexical=index)] == [0, 1]
    hybrid = retrieve("71", lexical=index)
    assert [idx for idx, _ in hybrid] == [2, 0]
    assert hybrid[0][1]["rrf_score"] == pytest.approx(1 / 63 + 1 / 61)
    assert hybrid[1][1]["rrf_score"] == pytest.approx(1 / 61)

    reranker = Mock()
    reranker.score.return_value = [-2., 4.]
    hits = retrieve("71", lexical=index, reranker=reranker, rerank_top_n=2)
    reranker.score.assert_called_once_with("71", ["71 percent", "first"])
    assert [(idx, scores["reranker_score"]) for idx, scores in hits] == [(0, 4), (2, -2)]
    reranker.score.return_value = [0., 0.]
    tied = retrieve("71", lexical=index, reranker=reranker, rerank_top_n=2)
    assert [idx for idx, _ in tied] == [2, 0]
    reranker.score.return_value = [float("nan"), 0.]
    with pytest.raises(ValueError, match="cross-encoder scores"):
        retrieve("71", lexical=index, reranker=reranker, rerank_top_n=2)


def test_modes_share_one_corpus_and_measure_their_own_memory(monkeypatch):
    dataset = load_dataset(EXAMPLE)
    preset = EXAMPLE.parent / "models" / "granite-r2.toml"
    cfg, _ = run.load_embedding_config(preset)
    monkeypatch.setattr(run, "load_embedding_config", lambda _: (replace(cfg, device="cuda"), None))
    cuda = Mock()
    cuda.max_memory_allocated.return_value = 200 * 2**20
    cuda.get_device_name.return_value = "test device"
    monkeypatch.setattr(torch, "cuda", cuda)
    encoder = Mock()
    encoder.embed_documents.return_value = np.tile([0., 1.], (len(dataset.passages), 1))
    encoder.embed_query.return_value = np.array([0., 1.])
    monkeypatch.setattr(run, "Embedder", lambda *args, **kwargs: encoder)
    index = Mock(wraps=BM25Index)
    monkeypatch.setattr(run, "BM25Index", index)
    reranker = Mock(identity={"model": "fixture", "revision": "fixture"})
    reranker.score.side_effect = lambda text, passages: list(range(len(passages)))

    def load_reranker(device, cache_folder):
        cuda.max_memory_allocated.return_value = 300 * 2**20
        return reranker

    monkeypatch.setattr("evaluation.reranker.PassageReranker", load_reranker)
    dense, hybrid, reranked = run.benchmark_modes(dataset, None, 2, list(reversed(run.MODES)), 3)
    assert [dense["mode"], hybrid["mode"], reranked["mode"]] == list(run.MODES)
    encoder.embed_documents.assert_called_once()
    index.assert_called_once()
    # One untimed warmup per mode followed by every measured query.
    assert encoder.embed_query.call_count == 3 * (len(dataset.queries) + 1)
    assert reranker.score.call_count == len(dataset.queries) + 1
    assert dense["peak_torch_allocated_mib"] == hybrid["peak_torch_allocated_mib"] == 200
    assert reranked["peak_torch_allocated_mib"] == 300
    assert dense["index_seconds"] == dense["model_load_and_corpus_seconds"]
    assert dense["lexical_index_seconds"] == 0
    assert hybrid["index_seconds"] == reranked["index_seconds"]
    assert hybrid["reranker"] is None and reranked["reranker"] == reranker.identity
    assert reranked["retrieval"]["rerank_top_n"] == 3
    for row in (dense, hybrid, reranked):
        assert row["query_count"] == len(dataset.queries)
        assert len(row["queries"][0]["hits"]) == 2
        assert "hit_rate@2" in row["confidence_intervals"]
        assert row["query_latency_ms"]["median"] >= 0


def test_modes_reject_unverified_drafts_and_short_candidate_lists_before_loading_models():
    dataset = load_dataset(EXAMPLE)
    with pytest.raises(ValueError, match="awaits gold quote review"):
        run.benchmark_modes(replace(dataset, draft=True), None, 5, list(run.MODES))
    with pytest.raises(ValueError, match="at least --top-k"):
        run.benchmark_modes(dataset, None, 5, ["hybrid+rerank"], 4)
