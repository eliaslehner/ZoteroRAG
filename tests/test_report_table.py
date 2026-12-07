import json
import sys

import pytest

from evaluation.report_table import main, render_table
from evaluation.run import summarize_results


MODEL = "Qwen/Qwen3-Embedding-4B"


def report(k=5):
    row = summarize_results(
        [
            {"id": "private-question", "first_evidence_rank": 1, "latency_ms": 8},
            {"id": "private-quote", "first_evidence_rank": None, "latency_ms": 12},
        ],
        k,
    )
    row.update(
        embedding={"model_name": MODEL},
        model_load_and_corpus_seconds=1.5,
        device="cuda:0",
        peak_torch_allocated_mib=2048,
    )
    return {
        "dataset_sha256": "a" * 64,
        "chunking": {"chunk_size": 2500, "chunk_overlap": 500, "min_chunk_chars": 200},
        "top_k": k,
        "models": [row],
    }


def write(path, content):
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def test_table_contains_only_aggregates_and_uses_recorded_index_time(tmp_path, monkeypatch, capsys):
    dense = report()
    hybrid = report()
    hybrid["models"][0].update(mode="hybrid", index_seconds=2.75, lexical_index_seconds=1.25)
    reranked = report()["models"][0]
    reranked.update(
        embedding={"model_name": "/private/manuscript"},
        mode="hybrid+rerank",
        device="cpu",
        index_seconds=3.0,
    )
    del reranked["peak_torch_allocated_mib"]
    hybrid["models"].append(reranked)
    paths = [write(tmp_path / "private-results.json", dense), write(tmp_path / "more.json", hybrid)]
    monkeypatch.setattr(sys, "argv", ["report_table", *map(str, paths)])
    main()
    table = capsys.readouterr().out
    assert f"| {MODEL} | dense |" in table and f"| {MODEL} | hybrid |" in table
    assert "Custom model " in table and " | hybrid+rerank | " in table
    assert "50.0 [0.0, 100.0]" in table and "0.500 [0.000, 1.000]" in table
    assert "| 1.500 | 10.00 | 2,048 |" in table
    assert "| 2.750 | 10.00 | 2,048 |" in table
    assert "| 3.000 | 10.00 | n/a |" in table
    assert "private" not in table and "manuscript" not in table

    output = tmp_path / "results" / "table.md"
    monkeypatch.setattr(sys, "argv", ["report_table", *map(str, paths), "--output", str(output)])
    main()
    assert output.read_text(encoding="utf-8") == table


@pytest.mark.parametrize("difference", ["dataset_sha256", "chunking", "top_k"])
def test_rejects_incomparable_reports(tmp_path, difference):
    first, second = report(), report()
    second[difference] = {
        "dataset_sha256": "b" * 64,
        "chunking": {**first["chunking"], "chunk_overlap": 400},
        "top_k": 3,
    }[difference]
    with pytest.raises(ValueError, match="same dataset_sha256, chunking and top_k"):
        render_table(
            [write(tmp_path / "first.json", first), write(tmp_path / "second.json", second)]
        )


def test_rejects_duplicates_and_validation_only(tmp_path):
    data = report()
    data["models"].append(dict(data["models"][0], mode="dense"))
    with pytest.raises(ValueError, match="Duplicate model and mode"):
        render_table([write(tmp_path / "duplicate.json", data)])
    data["models"] = []
    with pytest.raises(ValueError, match="measured model run"):
        render_table([write(tmp_path / "validation.json", data)])


@pytest.mark.parametrize(
    "path,invalid_value",
    [
        (["device"], "unknown"),
        (["mode"], "other"),
        (["mode"], "hybrid"),  # The legacy fixture has no hybrid indexing time.
        (["peak_torch_allocated_mib"], None),
        (["query_latency_ms", "median"], float("inf")),
        (["metrics", "hit_rate@5"], 2),
        (["confidence_intervals", "mrr@5"], [0.7, 0.3]),
        (["confidence_intervals", "hit_rate@1"], []),
        (["bootstrap", "confidence"], 0.9),
    ],
)
def test_rejects_invalid_measures(tmp_path, path, invalid_value):
    data = report()
    obj = data["models"][0]
    for key in path[:-1]:
        obj = obj[key]
    obj[path[-1]] = invalid_value
    with pytest.raises(ValueError):
        render_table([write(tmp_path / "invalid.json", data)])


def test_one_result_depth_has_one_hit_column(tmp_path):
    table = render_table([write(tmp_path / "top-one.json", report(k=1))])
    assert table.count("Hit@1") == 1
    assert "MRR@1" in table
