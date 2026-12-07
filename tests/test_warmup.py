from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest

from indexer.config import EmbeddingConfig
from indexer.embed import Embedder


@pytest.mark.parametrize("fail", [False, True])
def test_search_and_index_share_warmup(monkeypatch, fail):
    cfg = EmbeddingConfig("test", "cpu", "float32", 2, 1, "", prompt_profile="plain")
    embedder = Embedder(cfg)
    loading, release = Event(), Event()
    model = Mock()
    model.encode.return_value = np.array([[0.6, 0.8]])
    error = RuntimeError("model unavailable")

    def load():
        loading.set()
        assert release.wait(5)
        if fail:
            raise error
        return model

    loader = Mock(side_effect=load)
    monkeypatch.setattr(embedder, "_load_model", loader)
    pending = embedder.warmup()
    assert loading.wait(5)
    assert not pending.done()
    with ThreadPoolExecutor(max_workers=2) as pool:
        query = pool.submit(embedder.embed_query, "Question")
        document = pool.submit(embedder.embed_documents, ["Document"])
        try:
            assert embedder.warmup() is pending
            assert not query.done() and not document.done()
        finally:
            release.set()
        if fail:
            for result in (query, document, pending):
                assert result.exception(timeout=5) is error
            with pytest.raises(RuntimeError, match="model unavailable"):
                embedder.embed_query("Retry")
        else:
            np.testing.assert_array_equal(query.result(timeout=5), [0.6, 0.8])
            np.testing.assert_array_equal(document.result(timeout=5), [[0.6, 0.8]])
            assert embedder.model is model
    loader.assert_called_once_with()


def test_server_starts_model_loading_before_serving(monkeypatch):
    from mcp_server import server

    engine = Mock()
    monkeypatch.setattr(server, "SearchEngine", lambda cfg: engine)
    monkeypatch.setattr(server.threading, "Thread", Mock())
    def serve(coroutine):
        coroutine.close()
        engine.embedder.warmup.assert_called_once_with()
    monkeypatch.setattr(server.asyncio, "run", serve)
    monkeypatch.setattr(server, "engine", None, raising=False)
    monkeypatch.setattr(server, "reindex_job", None, raising=False)
    server.main()
