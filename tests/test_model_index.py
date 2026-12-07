from __future__ import annotations

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest
from qdrant_client.models import PointStruct

from indexer.chunk import chunk_paper_pages
from indexer.config import EmbeddingConfig, MCPConfig, QdrantConfig
from indexer.embed import Embedder
from indexer.extract import PageText, Paper
from indexer.store import VectorStore
from mcp_server.search import SearchHit


QWEN = EmbeddingConfig("Qwen/Qwen3-Embedding-4B", "cpu", "float32", 2, 2, "Find evidence.")


def test_legacy_config_keeps_dense_search_and_hybrid_settings_are_validated():
    assert QdrantConfig("papers", "Cosine").retrieval_mode == "dense"
    assert MCPConfig(5, 20, 3).rerank_top_n == 20
    with pytest.raises(ValueError, match="retrieval_mode"):
        QdrantConfig("papers", "Cosine", "unknown")
    with pytest.raises(ValueError, match="Cosine"):
        QdrantConfig("papers", "Euclid", "hybrid")
    with pytest.raises(ValueError, match="rerank_top_n"):
        MCPConfig(5, 20, 3, 0)


@pytest.mark.parametrize(("name", "query", "passage"), [
    (QWEN.model_name, "Instruct: Find evidence.\nQuery: ", ""),
    ("microsoft/harrier-oss-v1-270m", "Instruct: Find evidence.\nQuery: ", ""),
    ("ibm-granite/granite-embedding-311m-multilingual-r2", "", ""),
    ("BAAI/bge-m3", "", ""),
    ("nvidia/Nemotron-3-Embed-1B-BF16", "query: ", "passage: "),
])
def test_model_specific_encoder_prompts(name, query, passage):
    class Recorder:
        def encode(self, inputs, *, prompt, **kwargs):
            calls.append((inputs, prompt))
            return np.array([[0.6, 0.8]])

    calls = []
    encoder = Embedder(replace(QWEN, model_name=name))
    encoder.model = Recorder()
    encoder.embed_documents(["Text"])
    encoder.embed_query("Question")
    assert calls == [(["Text"], passage), (["Question"], query)]


def test_load_uses_configured_hub_cache_and_revision(tmp_path, monkeypatch):
    loader = Mock()
    loader.return_value.get_embedding_dimension.return_value = QWEN.embed_dim
    monkeypatch.setattr("sentence_transformers.SentenceTransformer", loader)
    encoder = Embedder(replace(QWEN, revision="pinned-commit"), hf_cache=tmp_path)
    assert encoder.model is loader.return_value
    assert loader.call_args.kwargs["cache_folder"] == str(tmp_path / "hub")
    assert loader.call_args.kwargs["revision"] == "pinned-commit"


def test_reopen_requires_same_model_even_at_same_dimension(tmp_qdrant_dir):
    collection = QdrantConfig("papers", "Cosine")
    granite = replace(QWEN, model_name="ibm-granite/granite-embedding-311m-multilingual-r2")
    first = VectorStore(tmp_qdrant_dir, collection, 2, identity=QWEN.index_identity())
    first.client.close()
    with pytest.raises(ValueError, match="new qdrant.collection_name"):
        VectorStore(tmp_qdrant_dir, collection, 2, identity=granite.index_identity())
    with pytest.raises(ValueError, match="different vector size"):
        VectorStore(tmp_qdrant_dir, collection, 1, identity=QWEN.index_identity())
    reopened = VectorStore(tmp_qdrant_dir, collection, 2, identity=QWEN.index_identity())
    reopened.client.close()


def test_legacy_adoption_and_reindex_keep_only_current_chunks(tmp_qdrant_dir):
    collection = QdrantConfig("papers", "Cosine")
    old = VectorStore(tmp_qdrant_dir, collection, 2)
    old.client.upsert("papers", [
        PointStruct(id=1, vector=[1.0, 0.0], payload={"zotero_key": "KEY", "paper_hash": "old"})
    ])
    old.client.close()
    identity = QWEN.index_identity()
    with pytest.raises(ValueError, match="adopt-legacy-index"):
        VectorStore(tmp_qdrant_dir, collection, 2, identity=identity)
    store = VectorStore(tmp_qdrant_dir, collection, 2, identity=identity, adopt_legacy=True)
    try:
        assert store.get_indexed_hashes() == {"KEY": "old"}
        pages = [PageText(2, "First page"), PageText(3, "Second page")]
        chunks = chunk_paper_pages(pages, chunk_size=40, chunk_overlap=0, min_chunk_chars=1)
        assert [(c.page, c.page_end) for c in chunks] == [(2, 3)]
        paper = Paper("KEY", tmp_qdrant_dir / "example.pdf", "example.pdf")
        for _ in range(2):
            store.upsert_paper_chunks(paper, chunks, np.array([[0.8, 0.6]]), "new")
        assert store.count() == 1
        assert store.get_indexed_hashes() == {"KEY": "new"}
        points, _ = store.client.scroll("papers")
        assert points[0].payload["page_end"] == 3
    finally:
        store.client.close()


def test_page_labels_preserve_legacy_start_and_new_ranges():
    hit = SearchHit(0.9, "a passage", "KEY", 4, 0, "source.pdf", citation_key="Source")
    assert hit.short_reference() == "[Source, from PDF p.4]"
    assert replace(hit, page_end=4).short_reference() == "[Source, PDF p.4]"
    assert replace(hit, page_end=5).short_reference() == "[Source, PDF pp.4–5]"
