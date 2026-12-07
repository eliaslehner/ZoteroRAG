"""Extract text from PDFs in the Zotero storage directory.

Zotero organizes PDFs as:
    <zotero_storage>/<8-char-key>/<filename>.pdf

If a CSL JSON export is provided, we enrich each paper with
title/author/year metadata. Two matching strategies in priority order:

    1. Exact match on the 8-char Zotero item key embedded in the CSL `id` /
       `uri` field. This is what "Better CSL JSON" (Better BibTeX plugin)
       and future native Zotero exports provide.
    2. Fuzzy fallback on (first-author-lastname, year, title) parsed from
       Zotero's auto-generated PDF filename. This lets plain "CSL JSON"
       exports (no Zotero key preserved) still enrich metadata.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

import fitz  # pymupdf

logger = logging.getLogger(__name__)


# Zotero auto-renames attachments to: "Author et al. - 2024 - Title.pdf"
_FILENAME_PATTERN = re.compile(
    r"^(?P<authors>.+?)\s*-\s*(?P<year>\d{4})\s*-\s*(?P<title>.+?)\.pdf$",
    re.IGNORECASE,
)


@dataclass
class Paper:
    """One paper in the library."""

    zotero_key: str
    pdf_path: Path
    filename: str
    # Optional metadata from CSL JSON
    title: str | None = None
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    doi: str | None = None
    citation_key: str | None = None  # BibTeX citation key

    @property
    def display_name(self) -> str:
        """Short human-readable reference."""
        if self.citation_key:
            return self.citation_key
        if self.authors and self.year:
            first_author = self.authors[0].split(",")[0] if self.authors else "Unknown"
            return f"{first_author}{self.year}"
        return self.zotero_key


@dataclass
class PageText:
    """Text content of one page."""

    page: int
    text: str


@dataclass
class BibMetadata:
    """CSL JSON index with both exact-key and fuzzy-filename lookup paths."""

    by_zotero_key: dict[str, dict]
    by_author_year: dict[tuple[str, int], list[dict]]

    def lookup(self, zotero_key: str, filename: str) -> dict | None:
        """Return the best CSL item for this folder+PDF, or None."""
        # Strategy 1: exact Zotero-key match (Better CSL JSON, future native)
        if zotero_key in self.by_zotero_key:
            return self.by_zotero_key[zotero_key]

        # Strategy 2: fuzzy match on filename
        parsed = _parse_filename(filename)
        if parsed is None:
            return None
        first_author, year, title = parsed
        candidates = self.by_author_year.get((first_author, year), [])
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]
        # Multiple items share (first-author, year) — tiebreak by title similarity
        best_item, best_score = None, 0.0
        for item in candidates:
            item_title = (item.get("title") or "").lower()
            score = SequenceMatcher(None, title, item_title).ratio()
            if score > best_score:
                best_item, best_score = item, score
        return best_item if best_score >= 0.3 else None


def _first_author_token(item: dict) -> str | None:
    """Lowercased first token of the first author's last name. None if unavailable."""
    authors = item.get("author", [])
    if not authors:
        return None
    a = authors[0]
    name = a.get("family") or a.get("literal") or ""
    if not name:
        return None
    # "Lopes da Silva" → "lopes"; "Smith" → "smith"
    return name.strip().split()[0].lower()


def _parse_filename(filename: str) -> tuple[str, int, str] | None:
    """Parse Zotero's auto-filename into (first_author_token, year, title_lowercase)."""
    m = _FILENAME_PATTERN.match(filename)
    if not m:
        return None
    authors_part = m.group("authors").strip()
    # Strip trailing "et al." / split on " and " so we keep just the first author
    first = re.split(r"\s+(?:and|et\s+al\.?)\b", authors_part, maxsplit=1)[0]
    first = first.strip(",. ")
    first_token = first.split()[0].lower() if first else ""
    return first_token, int(m.group("year")), m.group("title").strip().lower()


def _parse_authors(item: dict) -> list[str]:
    """Extract author list from a CSL-JSON item."""
    authors = []
    for a in item.get("author", []):
        if "family" in a:
            name = a["family"]
            if "given" in a:
                name = f"{name}, {a['given']}"
            authors.append(name)
        elif "literal" in a:
            authors.append(a["literal"])
    return authors


def _parse_year(item: dict) -> int | None:
    issued = item.get("issued", {})
    if isinstance(issued, dict):
        date_parts = issued.get("date-parts", [])
        if date_parts and date_parts[0]:
            try:
                return int(date_parts[0][0])
            except (ValueError, TypeError):
                return None
    return None


def _resolve_citation_key(meta: dict, zotero_key: str) -> str | None:
    """Pick a usable citation key from a CSL item, or None.

    Order: Better-BibTeX `citation-key` → `id` if it's a plain identifier
    (not a URL, not the 8-char Zotero key).
    """
    ckey = meta.get("citation-key")
    if ckey:
        return ckey
    cid = meta.get("id")
    if isinstance(cid, str) and "/" not in cid and cid != zotero_key:
        return cid
    return None


def load_bibtex_metadata(json_path: Path) -> BibMetadata:
    """Load a CSL JSON export and build both exact-key and fuzzy indexes.

    Supports:
      - Better CSL JSON (has Zotero keys in `id` or `uri`) → exact match
      - Plain CSL JSON (no keys)                          → filename fuzzy match
    """
    if not json_path.exists():
        logger.warning("BibTeX JSON not found: %s", json_path)
        return BibMetadata({}, {})

    with json_path.open(encoding="utf-8") as f:
        data = json.load(f)

    # Better CSL JSON wraps items in {"items": [...]} or is just an array
    if isinstance(data, dict) and "items" in data:
        items = data["items"]
    else:
        items = data

    by_key: dict[str, dict] = {}
    by_author_year: dict[tuple[str, int], list[dict]] = {}

    for item in items:
        # --- Strategy 1 index: Zotero item key from id / URI ----------------
        zkey: str | None = None
        cid = item.get("id", "")
        if isinstance(cid, str):
            if re.fullmatch(r"[A-Z0-9]{8}", cid):
                zkey = cid
            else:
                m = re.search(r"/items/([A-Z0-9]{8})", cid)
                if m:
                    zkey = m.group(1)
        for uri_field in ("uri", "URI"):
            if not zkey and uri_field in item:
                uris = item[uri_field]
                if isinstance(uris, str):
                    uris = [uris]
                for uri in uris:
                    m = re.search(r"/items/([A-Z0-9]{8})", uri)
                    if m:
                        zkey = m.group(1)
                        break
        if zkey:
            by_key[zkey] = item

        # --- Strategy 2 index: (first-author, year) for filename fuzzy -----
        first_token = _first_author_token(item)
        year = _parse_year(item)
        if first_token and year is not None:
            by_author_year.setdefault((first_token, year), []).append(item)

    logger.info(
        "Loaded %d CSL entries — %d with Zotero keys, %d indexed by (author, year) for filename fallback",
        len(items), len(by_key), sum(len(v) for v in by_author_year.values()),
    )
    return BibMetadata(by_key, by_author_year)


def collect_papers(
    zotero_storage: Path,
    bibtex_metadata: BibMetadata | None = None,
) -> list[Paper]:
    """Collect one PDF per attachment, in stable Zotero key and filename order."""
    if not zotero_storage.exists():
        raise FileNotFoundError(
            f"Zotero storage directory not found: {zotero_storage}\n"
            "Check your config.local.toml → [paths] zotero_storage"
        )

    papers: list[Paper] = []
    exact_hits = 0
    fuzzy_hits = 0

    for item_dir in sorted(zotero_storage.iterdir()):
        if not item_dir.is_dir():
            continue
        # Zotero keys are 8 chars A-Z0-9
        if not re.fullmatch(r"[A-Z0-9]{8}", item_dir.name):
            continue

        pdfs = sorted(
            (path for path in item_dir.iterdir() if path.suffix.casefold() == ".pdf" and path.is_file()),
            key=lambda path: (path.name.casefold(), path.name),
        )
        if not pdfs:
            continue
        pdf = pdfs[0]
        if len(pdfs) > 1:
            logger.warning(
                "Attachment %s contains %d PDFs. Using %s.", item_dir.name, len(pdfs), pdf.name
            )

        paper = Paper(
            zotero_key=item_dir.name,
            pdf_path=pdf,
            filename=pdf.name,
        )

        # Enrich with CSL metadata if available
        if bibtex_metadata is not None:
            meta = bibtex_metadata.lookup(paper.zotero_key, paper.filename)
            if meta is not None:
                paper.title = meta.get("title")
                paper.authors = _parse_authors(meta)
                paper.year = _parse_year(meta)
                paper.doi = meta.get("DOI")
                paper.citation_key = _resolve_citation_key(meta, paper.zotero_key)
                if paper.zotero_key in bibtex_metadata.by_zotero_key:
                    exact_hits += 1
                else:
                    fuzzy_hits += 1

        papers.append(paper)

    if bibtex_metadata is not None:
        logger.info(
            "Found %d papers in %s — metadata: %d exact-key, %d filename-fuzzy, %d unmatched",
            len(papers), zotero_storage, exact_hits, fuzzy_hits,
            len(papers) - exact_hits - fuzzy_hits,
        )
    else:
        logger.info("Found %d papers in %s (no CSL metadata configured)", len(papers), zotero_storage)
    return papers


def extract_pdf_pages(pdf_path: Path) -> list[PageText]:
    """Extract text page-by-page using PyMuPDF."""
    pages: list[PageText] = []
    try:
        with fitz.open(pdf_path) as doc:
            for i, page in enumerate(doc, start=1):
                text = page.get_text("text")
                if text and text.strip():
                    pages.append(PageText(page=i, text=text))
    except Exception as e:
        logger.error("Failed to extract %s: %s", pdf_path, e)
    return pages


def _join_wrapped_word(match: re.Match[str]) -> str:
    stem, following = match.groups()
    if not stem or not following.isalnum():
        return (stem or "") + "- "
    # Keep a visible compound separator, as in "state-of-the-art".
    if "-" not in stem and stem[-1].islower() and following.islower():
        return stem
    return stem + "-"


def clean_text(text: str) -> str:
    """Normalize PDF line wraps and ligatures for chunking and quote matching."""
    # Normalize whitespace
    text = re.sub(r"[ \t]+", " ", text)
    # Only join across a single line ending so paragraph boundaries survive.
    text = re.sub(r"(\b\w+(?:-\w+)*)?-[ \t]*\r?\n[ \t]*(?=(\S))", _join_wrapped_word, text)
    # Collapse triple+ newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Ligatures (pymupdf usually handles these, but just in case)
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("ﬀ", "ff")
    text = text.replace("ﬃ", "ffi").replace("ﬄ", "ffl")
    return text.strip()
