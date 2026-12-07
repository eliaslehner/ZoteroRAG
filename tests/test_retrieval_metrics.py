import json
import sys
from pathlib import Path

import numpy as np
import pytest

from evaluation.dataset import load_dataset
from evaluation.run import main, rank_queries, summarize_results


EXAMPLE = Path(__file__).parents[1] / "evaluation" / "example.json"


def test_bootstrap_uses_queries_as_observations():
    rows = [
        {"first_evidence_rank": 1, "latency_ms": 10},
        {"first_evidence_rank": None, "latency_ms": 20},
        {"first_evidence_rank": 2, "latency_ms": 30},
        {"first_evidence_rank": None, "latency_ms": 40},
    ]
    report = summarize_results(rows, 5)
    assert summarize_results(rows, 5) == report
    assert report["query_count"] == 4
    assert report["metrics"] == {"hit_rate@1": .25, "hit_rate@5": .5, "mrr@5": .375}
    assert report["confidence_intervals"]["hit_rate@5"] == [0, 1]
    assert summarize_results(rows[2:3], 5)["confidence_intervals"]["mrr@5"] == [.5, .5]
    assert report["query_latency_ms"] == {"median": 25, "p95": 38.5}


def test_fingerprint_includes_the_source_passages(tmp_path):
    sample = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    path = tmp_path / "sample.json"
    path.write_text(json.dumps(sample))
    dataset = load_dataset(path)

    sample["documents"][0]["pages"][0]["text"] += " The apparatus was calibrated daily."
    path.write_text(json.dumps(sample))
    assert dataset.fingerprint != load_dataset(path).fingerprint


def test_rank_records_time_for_each_retrieved_query(monkeypatch):
    dataset = load_dataset(EXAMPLE)
    ticks = iter([1., 1.01, 2., 2.02, 3., 3.03, 4., 4.04])
    monkeypatch.setattr("evaluation.run.time.perf_counter", lambda: next(ticks))

    class Encoder:
        def embed_query(self, query):
            return np.array([1.0, 0.0])

    docs = np.tile([1.0, 0.0], (len(dataset.passages), 1))
    report = rank_queries(dataset, Encoder(), docs, 5)
    assert [row["latency_ms"] for row in report["queries"]] == pytest.approx([10, 20, 30, 40])
    assert report["query_latency_ms"] == pytest.approx({"median": 25, "p95": 38.5})


@pytest.mark.parametrize("filename,flag", [("private.draft.json", True), ("private.json", False)])
def test_draft_can_be_validated_but_cannot_be_ranked(tmp_path, filename, flag, monkeypatch, capsys):
    sample = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    sample["queries"][0]["verified"] = flag
    path = tmp_path / filename
    path.write_text(json.dumps(sample))
    monkeypatch.setattr(sys, "argv", ["evaluation.run", "--dataset", str(path), "--validate-only"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["unverified_queries"] == ([] if flag else ["cursor-accuracy"])
    assert report["queries_without_matching_chunks"] == []
    with pytest.raises(ValueError, match="awaits gold quote review"):
        rank_queries(load_dataset(path), None, None, 1)


@pytest.mark.parametrize("include_short", [True, False])
def test_validation_fails_for_each_unreachable_evidence_even_with_another_hit(
    tmp_path, monkeypatch, capsys, include_short,
):
    text = "Four small words span two chunks."
    evidence = [{"document": "d", "page": 1, "quote": text}]
    if include_short:
        evidence.append({"document": "d", "page": 1, "quote": "Four"})
    sample = {
        "chunking": {"chunk_size": 14, "chunk_overlap": 0, "min_chunk_chars": 1},
        "documents": [{"id": "d", "pages": [{"page": 1, "text": text}]}],
        "queries": [{"id": "q", "query": "Find it", "evidence": evidence}],
    }
    path = tmp_path / "sample.json"
    path.write_text(json.dumps(sample))
    monkeypatch.setattr(sys, "argv", ["evaluation.run", "--dataset", str(path), "--validate-only"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    report = json.loads(capsys.readouterr().out)
    assert report["queries_without_matching_chunks"] == ([] if include_short else ["q"])
    assert report["unmatched_evidence"] == [{"query": "q", "evidence": 1, "document": "d", "page": 1}]
