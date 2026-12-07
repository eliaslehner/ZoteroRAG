"""Chunk papers into embedding-sized pieces while preserving page info."""

from __future__ import annotations

import logging
from bisect import bisect_right
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .extract import PageText, clean_text

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """One chunk of text ready for embedding."""

    text: str
    page: int  # Page where this chunk starts
    chunk_idx: int  # Order within the paper
    page_end: int | None = None  # Inclusive end, in one-based PDF pages


def chunk_paper_pages(
    pages: list[PageText],
    chunk_size: int,
    chunk_overlap: int,
    min_chunk_chars: int,
) -> list[Chunk]:
    """Chunk a paper while tracking page origin of each chunk.

    Map the splitter's character offsets back to inclusive physical PDF page ranges.
    """
    if not pages:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
        keep_separator=True,
        add_start_index=True,
    )

    full_text_parts: list[str] = []
    starts: list[int] = []
    offset = 0
    for p in pages:
        cleaned = clean_text(p.text)
        starts.append(offset)
        full_text_parts.append(cleaned)
        offset += len(cleaned) + 2
    documents = splitter.create_documents(["\n\n".join(full_text_parts)])

    chunks: list[Chunk] = []
    for document in documents:
        text = document.page_content
        if len(text) < min_chunk_chars:
            continue
        start = document.metadata["start_index"]
        if start < 0:
            raise ValueError("Could not locate a chunk in the extracted PDF text")
        page = pages[bisect_right(starts, start) - 1].page
        page_end = pages[bisect_right(starts, start + len(text) - 1) - 1].page
        chunks.append(Chunk(text=text, page=page, chunk_idx=len(chunks), page_end=page_end))

    return chunks
