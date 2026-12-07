"""Resolve PDF attachment metadata from Zotero, CSL exports and filenames."""

from __future__ import annotations

import logging
import re
import shutil
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from .config import PathsConfig
from .extract import (
    _FILENAME_PATTERN,
    _parse_authors,
    _parse_year,
    _resolve_citation_key,
    Paper,
    load_bibtex_metadata,
)

logger = logging.getLogger(__name__)


def _file_versions(source: Path) -> dict[Path, tuple[int, int, int]]:
    versions = {}
    for path in (source, Path(f"{source}-journal"), Path(f"{source}-wal")):
        try:
            stat = path.stat()
        except FileNotFoundError:
            if path == source:
                raise
            continue
        versions[path] = stat.st_ino, stat.st_size, stat.st_mtime_ns
    return versions


@contextmanager
def _snapshot(source: Path):
    """Read a disposable snapshot, including transactions still in Zotero's WAL."""
    for _ in range(3):
        with tempfile.TemporaryDirectory(prefix="zotero-rag-") as directory:
            snapshot = Path(directory) / source.name
            versions = _file_versions(source)
            try:
                for path in versions:
                    shutil.copyfile(path, snapshot.with_name(path.name))
            except FileNotFoundError:
                continue  # Zotero may have checkpointed and removed a sidecar.
            if _file_versions(source) != versions:
                continue
            if Path(f"{snapshot}-journal").exists():
                # SQLite needs write access to roll back a hot journal on the copy.
                with closing(sqlite3.connect(snapshot)) as recovery:
                    recovery.execute("SELECT count(*) FROM sqlite_schema").fetchone()
            with closing(sqlite3.connect(snapshot.as_uri() + "?mode=ro", uri=True)) as db:
                yield db
            return
    raise RuntimeError("The Zotero database changed during all snapshot attempts. Retry the build.")


@dataclass
class _Parent:
    key: str
    fields: dict[str, str] = field(default_factory=dict)
    authors: list[str] = field(default_factory=list)


def _read_parents(path: Path) -> dict[str, _Parent]:
    with _snapshot(path) as db:
        attachments = {}
        parents = {}
        for key, parent_id, parent_key in db.execute("""
            SELECT child.key, parent.itemID, parent.key FROM itemAttachments AS attachment
            JOIN items AS child ON child.itemID = attachment.itemID
            JOIN items AS parent ON parent.itemID = attachment.parentItemID
        """):
            if parent_id not in parents:
                parents[parent_id] = _Parent(parent_key)
            attachments[key] = parents[parent_id]
        for item_id, name, value in db.execute("""
            SELECT d.itemID, f.fieldName, v.value FROM itemData AS d
            JOIN fields AS f USING (fieldID)
            JOIN itemDataValues AS v USING (valueID)
            WHERE f.fieldName IN ('title', 'date', 'DOI', 'extra', 'citationKey')
        """):
            if item_id in parents and value:
                parents[item_id].fields[name] = value
        for item_id, first, last in db.execute("""
            SELECT ic.itemID, c.firstName, c.lastName FROM itemCreators AS ic
            JOIN creators AS c USING (creatorID)
            JOIN creatorTypes AS t USING (creatorTypeID)
            WHERE t.creatorType = 'author'
            ORDER BY ic.itemID, ic.orderIndex
        """):
            name = ", ".join(part for part in (last, first) if part)
            if item_id in parents and name:
                parents[item_id].authors.append(name)
    return attachments


def _sqlite_citation_key(fields: dict[str, str]) -> str | None:
    if key := fields.get("citationKey"):
        return key
    pinned = re.search(r"^Citation Key:[ \t]*(\S+)[ \t]*\r?$", fields.get("extra", ""), re.I | re.M)
    return pinned[1] if pinned else None


def enrich_papers(papers: list[Paper], paths: PathsConfig) -> dict[str, int]:
    """Fill each field in priority order and count papers by their first matching source."""
    parents = {}
    if paths.zotero_sqlite:
        if paths.zotero_sqlite.is_file():
            parents = _read_parents(paths.zotero_sqlite)
        else:
            logger.warning("Zotero SQLite database not found. Using CSL and filename metadata.")
    csl = load_bibtex_metadata(paths.better_bibtex_json) if paths.better_bibtex_json else None
    counts = dict.fromkeys(("sqlite", "csl", "filename"), 0)
    for paper in papers:
        parent = parents.get(paper.zotero_key)
        fields = parent.fields if parent else {}
        authors = parent.authors if parent else []
        key = parent.key if parent else paper.zotero_key
        record = csl.lookup(key, paper.filename) if csl else None
        record = record or {}

        title = fields.get("title")
        date = re.search(r"\b([1-9]\d{3})\b", fields.get("date", ""))
        doi = fields.get("DOI")
        citekey = _sqlite_citation_key(fields)
        if any((title, authors, date, doi, citekey)):
            counts["sqlite"] += 1
        elif record:
            counts["csl"] += 1
        else:
            counts["filename"] += 1

        filename = _FILENAME_PATTERN.fullmatch(paper.filename)
        file_title = filename["title"] if filename else Path(paper.filename).stem
        paper.title = title or record.get("title") or file_title
        paper.authors = authors or _parse_authors(record)
        paper.year = int(date[1]) if date else _parse_year(record)
        if paper.year is None and filename:
            paper.year = int(filename["year"])
        paper.doi = doi or record.get("DOI")
        # A plain CSL id can be its parent item key even after a fuzzy match.
        cid = record.get("id")
        if isinstance(cid, str) and csl and cid in csl.by_zotero_key:
            key = cid
        paper.citation_key = citekey or _resolve_citation_key(record, key)
    logger.info("Paper metadata sources: %d sqlite, %d CSL, %d filename",
                counts["sqlite"], counts["csl"], counts["filename"])
    return counts
