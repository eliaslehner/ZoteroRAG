import sys
from unittest.mock import Mock

import pytest

from mcp_server.search import SearchHit
from scripts import test_search as cli


@pytest.mark.parametrize("citation_key", ["Smith2020", None])
def test_search_prints_attachment_key_pages_and_full_passage(citation_key, monkeypatch, capsys):
    passage = "A sentence from the first page. " * 22 + "\nThe conclusion is on the next page."
    hit = SearchHit(
        score=0.9, text=passage, zotero_key="ABCD1234", page=2, page_end=3,
        chunk_idx=4, filename="study.pdf", citation_key=citation_key, display_name="Smith (2020)",
    )
    engine = Mock()
    engine.search.return_value = [hit]
    monkeypatch.setattr(cli, "SearchEngine", lambda cfg: engine)
    monkeypatch.setenv("ZOTERO_RAG_CONFIG", "config.example.toml")
    monkeypatch.setattr(sys, "argv", ["test_search", "What did the study conclude?"])

    cli.main()

    output = capsys.readouterr().out
    assert f"[{citation_key or hit.display_name}, PDF pp.2–3]" in output
    assert "Attachment key: ABCD1234" in output
    assert passage in output
