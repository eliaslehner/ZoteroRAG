import json
from dataclasses import replace
from unittest.mock import Mock

import fitz
import numpy as np
import pytest
from qdrant_client.models import PointStruct

from indexer.build_index import build_index
from indexer.config import ChunkingConfig, Config, PathsConfig
from indexer.store import VectorStore


@pytest.fixture
def cfg(tmp_path):
    settings = Config.load("config.example.toml")
    storage = tmp_path / "storage"
    storage.mkdir()
    return replace(
        settings,
        paths=PathsConfig(zotero_storage=storage, qdrant_path=tmp_path / "index",
                          better_bibtex_json=None, hf_cache=None),
        embedding=replace(settings.embedding, embed_dim=2),
        chunking=ChunkingConfig(chunk_size=55, chunk_overlap=0, min_chunk_chars=2),
    )


@pytest.fixture
def encoder():
    model = Mock()
    model.embed_documents.side_effect = lambda texts, **kwargs: np.tile([0.6, 0.8], (len(texts), 1))
    return model


@pytest.fixture
def store(cfg):
    vector_store = VectorStore.from_config(cfg)
    try:
        yield vector_store
    finally:
        vector_store.client.close()


def write_paper(cfg, key):
    folder = cfg.paths.zotero_storage / key
    folder.mkdir()
    path = folder / "test.pdf"
    with fitz.open() as pdf:
        page = pdf.new_page()
        page.insert_text((50, 50), "This is the first chunk of a test attachment.\n"
                         "This is the second chunk of the same attachment.")
        pdf.save(path)
    return path


def test_complete_scan_prunes_missing_papers_even_after_last_pdf_is_removed(cfg, store, encoder):
    first = write_paper(cfg, "AAAA0001")
    second = write_paper(cfg, "AAAA0002")
    assert build_index(cfg, store, encoder)["added"] == 2
    first.unlink()
    for limit in (0, 1):
        assert build_index(cfg, store, encoder, limit=limit)["removed"] == 0
        assert set(store.get_indexed_papers()) == {"AAAA0001", "AAAA0002"}
    assert build_index(cfg, store, encoder)["removed"] == 1
    second.unlink()
    assert build_index(cfg, store, encoder)["removed"] == 1
    assert store.count() == 0


def test_unreadable_storage_does_not_prune(cfg, store, encoder):
    write_paper(cfg, "AAAA0001")
    build_index(cfg, store, encoder)
    unavailable = replace(cfg, paths=replace(cfg.paths, zotero_storage=cfg.paths.zotero_storage / "missing"))
    with pytest.raises(FileNotFoundError):
        build_index(unavailable, store, encoder)
    assert "AAAA0001" in store.get_indexed_papers()


def test_failed_reembedding_keeps_previous_passages_until_successful_retry(cfg, store, encoder):
    cfg = replace(cfg, embedding=replace(cfg.embedding, indexing_batch_size=1))
    pdf = write_paper(cfg, "AAAA0001")
    build_index(cfg, store, encoder)
    original = store.get_indexed_hashes()
    with fitz.open(pdf) as document:
        document.new_page().insert_text((50, 50), "New searchable text.")
        changed_pdf = document.tobytes()
    pdf.write_bytes(changed_pdf)
    broken = Mock()
    broken.embed_documents.side_effect = [
        np.array([[1.0, 0.0]]), RuntimeError("Embedding interrupted"),
    ]
    with pytest.raises(RuntimeError, match="Embedding interrupted"):
        build_index(cfg, store, broken)
    assert store.get_indexed_hashes() == original
    assert build_index(cfg, store, encoder)["reindexed"] == 1
    assert store.get_indexed_hashes() != original


def test_changed_metadata_updates_every_payload_without_touching_vectors(cfg, store, encoder):
    key = "AAAA0001"
    write_paper(cfg, key)
    assert build_index(cfg, store, encoder)["chunks"] > 1
    collection = cfg.qdrant.collection_name
    before, _ = store.client.scroll(collection, with_vectors=True)
    export = cfg.paths.zotero_storage.parent / "export.json"
    export.write_text(json.dumps([{"id": key, "title": "Synthetic study", "citation-key": "test-key",
                                   "issued": {"date-parts": [[2024]]}}]), encoding="utf-8")
    enriched = replace(cfg, paths=replace(cfg.paths, better_bibtex_json=export))
    encoder.embed_documents.side_effect = AssertionError("Unexpected re-embedding")
    assert build_index(enriched, store, encoder)["updated_metadata"] == 1
    after, _ = store.client.scroll(collection, with_vectors=True)
    for old, new in zip(before, after, strict=True):
        assert old.id == new.id and old.vector == new.vector
        assert old.payload["text"] == new.payload["text"]
        assert new.payload["year"] == 2024
        assert new.payload["citation_key"] == "test-key"
        assert old.payload["metadata_hash"] != new.payload["metadata_hash"]
    # A partially completed payload update must retry across all chunks.
    store.client.set_payload(collection, {"metadata_hash": "interrupted"}, [after[0].id])
    assert build_index(enriched, store, encoder)["updated_metadata"] == 1
    assert build_index(enriched, store, encoder)["unchanged"] == 1
    assert build_index(cfg, store, encoder)["updated_metadata"] == 1
    cleared, _ = store.client.scroll(collection)
    assert {point.id for point in cleared} == {point.id for point in after}
    for point in cleared:
        # Qdrant may omit optional fields after their values are cleared.
        assert point.payload.get("year") is None
        assert point.payload.get("citation_key") is None


@pytest.mark.parametrize("change", [{"chunk_size": 60}, {"chunk_overlap": 1}, {"min_chunk_chars": 3}])
def test_changed_chunking_rejected_even_on_adoption(cfg, change):
    store = VectorStore.from_config(cfg)
    store.client.close()
    changed = replace(cfg, chunking=replace(cfg.chunking, **change))
    with pytest.raises(ValueError, match="chunking settings"):
        VectorStore.from_config(changed, adopt_legacy=True)


def test_legacy_chunking_adoption_requires_rebuilding_old_text(cfg, encoder):
    write_paper(cfg, "AAAA0001")
    collection = cfg.qdrant.collection_name
    old = VectorStore(cfg.paths.qdrant_path, cfg.qdrant, 2, identity=cfg.embedding.index_identity())
    old.client.upsert(collection, [PointStruct(
        id=1, vector=[1.0, 0.0], payload={"zotero_key": "AAAA0001", "paper_hash": "old-stat-hash"}
    )])
    old.client.close()
    with pytest.raises(ValueError, match="adopt-legacy-index"):
        VectorStore.from_config(cfg)
    adopted = VectorStore.from_config(cfg, adopt_legacy=True)
    try:
        assert adopted.count() == 1
        assert build_index(cfg, adopted, encoder)["reindexed"] == 1
        assert build_index(cfg, adopted, encoder)["unchanged"] == 1
        points, _ = adopted.client.scroll(collection)
        assert all(point.id != 1 for point in points)
    finally:
        adopted.client.close()
