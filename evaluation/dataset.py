"""Build one fixed corpus and locate manually verified evidence in it."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from indexer.config import ChunkingConfig


@dataclass(frozen=True)
class Passage:
    document: str
    page: int
    page_end: int
    chunk_idx: int
    text: str


@dataclass(frozen=True)
class Query:
    id: str
    text: str
    relevant: frozenset[int]


@dataclass
class Dataset:
    passages: list[Passage]
    queries: list[Query]
    chunking: ChunkingConfig
    fingerprint: str


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _page(value: object) -> int:
    if type(value) is not int or value < 1:
        raise ValueError("page must be a positive, one-based PDF page number")
    return value


def _normalize(text: str) -> str:
    from indexer.extract import clean_text

    return " ".join(clean_text(text).split())


def load_dataset(path: Path) -> Dataset:
    from indexer.chunk import chunk_paper_pages
    from indexer.extract import PageText, extract_pdf_pages

    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    chunking = ChunkingConfig(**raw["chunking"])
    if not (
        0 <= chunking.chunk_overlap < chunking.chunk_size
        and 1 <= chunking.min_chunk_chars <= chunking.chunk_size
    ):
        raise ValueError("Invalid chunk size, overlap or minimum length")

    source_pages: dict[str, dict[int, str]] = {}
    passages: list[Passage] = []
    for doc in raw["documents"]:
        doc_id = _text(doc["id"], "document id")
        if doc_id in source_pages:
            raise ValueError(f"Duplicate document id: {doc_id}")
        if ("pdf" in doc) == ("pages" in doc):
            raise ValueError(f"{doc_id}: provide exactly one of pdf or pages")
        if "pdf" in doc:
            pages = extract_pdf_pages(path.parent / _text(doc["pdf"], "PDF path"))
        else:
            pages = [
                PageText(_page(item["page"]), _text(item["text"], "page text"))
                for item in doc["pages"]
            ]
        page_numbers = [item.page for item in pages]
        if not pages or page_numbers != sorted(set(page_numbers)):
            raise ValueError(f"{doc_id}: expected text pages with unique ascending page numbers")
        source_pages[doc_id] = {item.page: _normalize(item.text) for item in pages}
        chunks = chunk_paper_pages(pages, **asdict(chunking))
        if not chunks:
            raise ValueError(f"{doc_id}: no passages survived chunking")
        passages.extend(
            Passage(doc_id, chunk.page, chunk.page_end or chunk.page, chunk.chunk_idx, chunk.text)
            for chunk in chunks
        )

    normalized = [_normalize(passage.text) for passage in passages]
    queries: list[Query] = []
    query_ids: set[str] = set()
    for row in raw["queries"]:
        qid = _text(row["id"], "query id")
        if qid in query_ids or not row["evidence"]:
            raise ValueError(f"{qid}: queries need a unique id and at least one gold quote")
        query_ids.add(qid)
        relevant: set[int] = set()
        for item in row["evidence"]:
            doc_id = _text(item["document"], "evidence document")
            page = _page(item["page"])
            quote = _normalize(_text(item["quote"], "gold quote"))
            if not quote or quote not in source_pages.get(doc_id, {}).get(page, ""):
                raise ValueError(f"{qid}: gold quote missing from {doc_id}, PDF page {page}")
            relevant.update(
                idx
                for idx, passage in enumerate(passages)
                if passage.document == doc_id
                and passage.page <= page <= passage.page_end
                and quote in normalized[idx]
            )
        queries.append(Query(qid, _text(row["query"], "query"), frozenset(relevant)))
    if not passages or not queries:
        raise ValueError("The dataset needs passages and queries")

    # Include extracted text so an updated local PDF cannot silently change a comparison.
    fingerprint = hashlib.sha256()
    for item in [raw["chunking"], raw["queries"], *(asdict(p) for p in passages)]:
        fingerprint.update(json.dumps(item, sort_keys=True).encode())
        fingerprint.update(b"\n")
    return Dataset(passages, queries, chunking, fingerprint.hexdigest())
