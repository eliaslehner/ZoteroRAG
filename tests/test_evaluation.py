import json
from pathlib import Path

import numpy as np
import pymupdf
import pytest

from evaluation.dataset import load_dataset
from evaluation.run import rank_queries


def test_source_page_quote_and_rank_metrics(tmp_path):
    # Repeat a quote on another page and in another paper to check all three gold conditions.
    pages = [
        {"page": 1, "text": "Control used the old decoder. Accuracy rose by four points."},
        {"page": 2, "text": "Treatment used the tuned decoder. Accuracy rose by four points."},
    ]
    pdf_path = tmp_path / "source.pdf"
    with pymupdf.open() as pdf:
        for item in pages:
            page = pdf.new_page()
            page.insert_text((50, 50), item["text"])
        pdf.save(pdf_path)
    sample = {
        "chunking": {"chunk_size": 80, "chunk_overlap": 0, "min_chunk_chars": 1},
        "documents": [{"id": "source", "pdf": pdf_path.name}, {"id": "other", "pages": pages}],
        "queries": [
            {
                "id": "q1",
                "query": "Which decoder helped treatment?",
                "evidence": [
                    {"document": "source", "page": 2, "quote": "Accuracy rose by four points."}
                ],
            },
            {
                "id": "q2",
                "query": "Which decoder helped control?",
                "evidence": [
                    {"document": "other", "page": 1, "quote": "Control used the old decoder."}
                ],
            },
        ],
    }
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(json.dumps(sample))
    dataset = load_dataset(dataset_path)
    assert [q.relevant for q in dataset.queries] == [{1}, {2}]

    class FixedEmbedder:
        def embed_query(self, query):
            return np.array([1.0, 0.0])

    documents = np.array([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0], [-1.0, 0.0]])
    result = rank_queries(dataset, FixedEmbedder(), documents, 2)
    assert result["metrics"] == {"hit_rate@1": 0.0, "hit_rate@2": 0.5, "mrr@2": 0.25}
    assert [row["first_evidence_rank"] for row in result["queries"]] == [2, None]

    sample["chunking"]["chunk_size"] = 300
    dataset_path.write_text(json.dumps(sample))
    combined = load_dataset(dataset_path)
    assert (combined.passages[0].page, combined.passages[0].page_end) == (1, 2)
    assert [query.relevant for query in combined.queries] == [{0}, {1}]

    sample["queries"][0]["evidence"][0]["page"] = 3
    dataset_path.write_text(json.dumps(sample))
    with pytest.raises(ValueError, match="gold quote missing from source, PDF page 3"):
        load_dataset(dataset_path)


def test_example_has_one_reachable_quote_per_question():
    dataset = load_dataset(Path(__file__).parents[1] / "evaluation" / "example.json")
    assert len(dataset.passages) == 6
    assert len(dataset.queries) == 4
    assert all(len(q.relevant) == 1 for q in dataset.queries)
