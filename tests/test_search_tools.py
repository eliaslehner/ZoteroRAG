import asyncio
import json
import tomllib
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from packaging.requirements import Requirement
from qdrant_client.models import PointStruct

from indexer.config import Config
from mcp_server import server
from mcp_server.search import SearchEngine


def test_mcp_requirement_excludes_incompatible_sdk_releases():
    # Check what a fresh installation can select, even in a working development venv.
    with (Path(__file__).resolve().parents[1] / "pyproject.toml").open("rb") as stream:
        dependencies = tomllib.load(stream)["project"]["dependencies"]
    mcp, = (dep for dep in map(Requirement, dependencies) if dep.name == "mcp")
    assert version("mcp") in mcp.specifier
    assert "1.3.0" not in mcp.specifier  # Fails to import with current Pydantic.
    assert "2.3.0" not in mcp.specifier  # Server no longer has the tool decorators.


@pytest.fixture
def engine(tmp_path, monkeypatch):
    cfg = Config.load("config.example.toml")
    cfg.paths = replace(cfg.paths, qdrant_path=tmp_path / "store")
    cfg.embedding = replace(cfg.embedding, embed_dim=2, device="cpu")
    search_engine = SearchEngine(cfg)
    monkeypatch.setattr(search_engine.embedder, "embed_query", lambda _: np.array([1.0, 0.0]))
    monkeypatch.setattr(server, "engine", search_engine, raising=False)
    try:
        yield search_engine
    finally:
        search_engine.store.close()


def call(name, arguments):
    content, = asyncio.run(server.call_tool(name, arguments))
    return json.loads(content.text)


@pytest.mark.parametrize(("tool", "args"), [
    ("verify_claim", {"zotero_key": "KEY", "claim": "claim"}),
    ("search_papers", {"query": "query"}),
])
@pytest.mark.parametrize(("requested", "expected"), [(-2, 1), (0, 1), (2, 2), (100, 4)])
def test_search_tools_clamp_result_count(tool, args, requested, expected, monkeypatch):
    fake = Mock()
    fake.search.return_value = []
    monkeypatch.setattr(server, "engine", fake, raising=False)
    monkeypatch.setattr(server.cfg.mcp, "max_top_k", 4)
    call(tool, {**args, "top_k": requested})
    assert fake.search.call_args.kwargs["top_k"] == expected


def test_context_reads_every_scroll_page_then_orders_by_chunk_index(engine):
    # Reverse IDs so the first chunk lives on the last scroll page.
    points = [
        PointStruct(id=1005 - i, vector=[1.0, 0.0],
                    payload={"zotero_key": "KEY", "page": i + 1, "chunk_idx": i})
        for i in range(1006)
    ]
    points.append(PointStruct(id=2000, vector=[0.0, 1.0],
                              payload={"zotero_key": "OTHER", "page": 2, "chunk_idx": 1}))
    engine.store.client.upsert(engine.cfg.qdrant.collection_name, points)
    for location in ({"page": 2}, {"chunk_idx": 1}):
        response = call("get_paper_context", {"zotero_key": "KEY", **location, "radius": 1})
        assert [hit["chunk_idx"] for hit in response["chunks"]] == [0, 1, 2]
        assert all(hit["zotero_key"] == "KEY" for hit in response["chunks"])


def test_year_filter_distinguishes_missing_years_from_out_of_range(engine):
    collection = engine.cfg.qdrant.collection_name
    engine.store.client.upsert(collection, [
        PointStruct(id=1, vector=[1.0, 0.0], payload={"zotero_key": "A", "year": None}),
        PointStruct(id=2, vector=[1.0, 0.0], payload={"zotero_key": "B"}),
    ])
    args = {"query": "example", "year_min": 2020}
    undated = call("search_papers", args)
    assert undated["hits"] == []
    assert "No indexed paper has a recorded publication year." in undated["message"]
    assert call("search_papers", {"query": "example"})["results_count"] == 2
    engine.store.client.set_payload(collection, {"year": 2019}, [1])
    outside_range = call("search_papers", args)
    assert outside_range["results_count"] == 0
    assert "message" not in outside_range
    inside_range = call("search_papers", {"query": "example", "year_max": 2019})
    assert [hit["zotero_key"] for hit in inside_range["hits"]] == ["A"]
