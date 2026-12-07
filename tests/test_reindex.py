import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import fitz
import numpy as np

from indexer.config import ChunkingConfig, Config
from mcp_server import server
from mcp_server.reindex import ReindexJob
from mcp_server.search import SearchEngine


def test_search_can_complete_while_reindex_runs(monkeypatch):
    entered, finish = threading.Event(), threading.Event()
    calls = []

    def build(cfg, store, embedder):
        calls.append((cfg, store, embedder))
        entered.set()
        assert finish.wait(5)
        return {"indexed": 2}

    monkeypatch.setattr("mcp_server.reindex.build_index", build)
    job = ReindexJob("config", "open store", "shared embedder")
    monkeypatch.setattr(server, "reindex_job", job, raising=False)

    class Engine:
        def search(self, **kwargs):
            return []

    monkeypatch.setattr(server, "engine", Engine(), raising=False)

    async def call(name, args):
        result = await server.call_tool(name, args)
        return json.loads(result[0].text)

    async def exercise():
        assert "reindex" in {tool.name for tool in await server.list_tools()}
        assert await call("reindex", {"status_only": True}) == {"status": "idle"}
        try:
            assert await call("reindex", {}) == {"status": "running"}
            assert entered.wait(1)
            assert await call("reindex", {}) == {"status": "running"}
            assert (await call("search_papers", {"query": "evidence"}))["results_count"] == 0
        finally:
            finish.set()
        assert job._job.result(timeout=2) == {"indexed": 2}
        assert (await call("reindex", {"status_only": True}))["status"] == "completed"
        assert calls == [("config", "open store", "shared embedder")]

    asyncio.run(exercise())


def test_failed_build_can_be_retried(monkeypatch):
    def fail(*args):
        raise ValueError("storage unavailable")

    monkeypatch.setattr("mcp_server.reindex.build_index", fail)
    job = ReindexJob(None, None, None)
    job.run()
    assert isinstance(job._job.exception(timeout=2), ValueError)
    assert job.run(status_only=True) == {"status": "failed", "error": "storage unavailable"}
    monkeypatch.setattr("mcp_server.reindex.build_index", lambda *args: {"indexed": 0})
    job.run()
    assert job._job.result(timeout=2) == {"indexed": 0}


def test_background_build_writes_to_the_search_clients_collection(tmp_path, monkeypatch):
    class Encoder:
        def __init__(self, *args, **kwargs):
            pass

        def embed_documents(self, texts, **kwargs):
            return np.tile([1.0, 0.0], (len(texts), 1))

        def embed_query(self, query):
            return np.array([1.0, 0.0])

    monkeypatch.setattr("mcp_server.search.Embedder", Encoder)
    cfg = Config.load("config.example.toml")
    cfg.paths = replace(cfg.paths, zotero_storage=tmp_path / "storage", zotero_sqlite=None,
                        better_bibtex_json=None, qdrant_path=tmp_path / "db")
    cfg.embedding = replace(cfg.embedding, embed_dim=2)
    cfg.chunking = ChunkingConfig(100, 0, 5)
    folder = cfg.paths.zotero_storage / "TEST0001"
    folder.mkdir(parents=True)
    with fitz.open() as pdf:
        pdf.new_page().insert_text((50, 50), "A passage in a test paper.")
        pdf.save(folder / "sample.pdf")
    engine = SearchEngine(cfg)
    try:
        job = ReindexJob(cfg, engine.store, engine.embedder)
        job.run()
        assert job._job.result(timeout=10)["added"] == 1
        with ThreadPoolExecutor(max_workers=1) as pool:
            hit, = pool.submit(engine.search, "question", 1).result(timeout=5)
        assert hit.zotero_key == "TEST0001"
        assert hit.page == 1
    finally:
        engine.store.close()
