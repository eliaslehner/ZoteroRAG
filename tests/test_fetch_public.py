import hashlib
import io
import json
from unittest.mock import Mock

import pytest

from evaluation import fetch_public


PDF = b"%PDF-1.7\nexample fixture"


def manifest(directory, content=PDF, **changes):
    doc = {
        "filename": "study.pdf",
        "download_url": "https://example.org/study.pdf",
        "sha256": hashlib.sha256(content).hexdigest(),
        **changes,
    }
    path = directory / "manifest.json"
    path.write_text(json.dumps({"documents": [doc]}), encoding="utf-8")
    return path


def test_download_verifies_before_replacing_and_reuses_cache(tmp_path, monkeypatch):
    opener = Mock()
    opener.open.return_value = io.BytesIO(PDF)
    monkeypatch.setattr(fetch_public, "build_opener", lambda handler: opener)
    path = manifest(tmp_path)
    fetch_public.fetch(path)
    fetch_public.fetch(path)
    opener.open.assert_called_once()
    cached = tmp_path / "pdfs" / "study.pdf"
    assert cached.read_bytes() == PDF

    opener.open.return_value = io.BytesIO(b"interrupted download")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        fetch_public.fetch(path, refresh=True)
    assert cached.read_bytes() == PDF
    assert list(cached.parent.iterdir()) == [cached]


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"filename": "../study.pdf"}, "filename"),
        ({"filename": "D:\\tmp\\study.pdf"}, "filename"),
        ({"download_url": "http://example.org/study.pdf"}, "HTTPS"),
        ({"sha256": "short"}, "SHA-256"),
    ],
)
def test_invalid_manifest_is_rejected_before_fetching(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        fetch_public.fetch(manifest(tmp_path, **changes))


def test_redirect_requires_https():
    with pytest.raises(ValueError, match="HTTPS"):
        fetch_public.HTTPSRedirects().redirect_request(
            None, None, 302, "", {}, "http://example.org/file.pdf"
        )


def test_non_pdf_does_not_replace_cache(tmp_path, monkeypatch):
    content = b"<html>not a PDF</html>"
    opener = Mock()
    opener.open.return_value = io.BytesIO(content)
    monkeypatch.setattr(fetch_public, "build_opener", lambda handler: opener)
    with pytest.raises(ValueError, match="PDF content"):
        fetch_public.fetch(manifest(tmp_path, content))
    assert not (tmp_path / "pdfs" / "study.pdf").exists()


def test_distributed_dataset_matches_public_manifest():
    entries = json.loads(fetch_public.MANIFEST.read_text(encoding="utf-8"))["documents"]
    dataset = json.loads(fetch_public.MANIFEST.with_name("dataset.json").read_text(encoding="utf-8"))
    assert {row["id"]: f"pdfs/{row['filename']}" for row in entries} == {
        row["id"]: row["pdf"] for row in dataset["documents"]
    }
    assert all(row["license_url"] and row["authors"] and row["doi"] for row in entries)
    queries = dataset["queries"]
    assert len({q["id"] for q in queries}) == len(queries) == 20
    assert all(q["query"].strip() and q["evidence"] for q in queries)
    cited_documents = {item["document"] for q in queries for item in q["evidence"]}
    assert cited_documents == {entry["id"] for entry in entries}
