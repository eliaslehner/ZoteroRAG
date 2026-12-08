"""Incrementally index Zotero attachments and synchronize their metadata."""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import asdict

import numpy as np
from tqdm import tqdm

from .chunk import chunk_paper_pages
from .config import Config
from .embed import Embedder
from .extract import collect_papers, extract_pdf_pages
from .metadata import enrich_papers
from .store import VectorStore, compute_paper_hash, paper_metadata

log = logging.getLogger("build_index")


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def build_index(
    cfg: Config, store: VectorStore, embedder: Embedder, *,
    force: bool = False, limit: int | None = None,
) -> dict[str, int]:
    """Synchronize the library using an already opened store and embedding model."""
    if limit is not None and limit < 0:
        raise ValueError("limit must be zero or greater")

    papers = collect_papers(cfg.paths.zotero_storage)
    if limit is not None:
        papers = papers[:limit]
        log.info("Limited to %d papers", len(papers))
    if papers:
        enrich_papers(papers, cfg.paths)

    existing = store.get_indexed_papers()
    counts = dict(added=0, reindexed=0, updated_metadata=0, unchanged=0, removed=0,
                  failed=0, chunks=0)
    started = time.monotonic()
    for paper in tqdm(papers, desc="Checking papers"):
        previous = existing.get(paper.zotero_key)
        paper_hash = compute_paper_hash(paper.pdf_path)
        if not force and previous is not None and previous.paper_hash == paper_hash:
            metadata = paper_metadata(paper)
            if previous.metadata_hash != metadata["metadata_hash"]:
                store.update_paper_metadata(paper.zotero_key, metadata)
                counts["updated_metadata"] += 1
            else:
                counts["unchanged"] += 1
            continue

        pages = extract_pdf_pages(paper.pdf_path)
        if not pages:
            log.warning("No text extracted from %s. Skipping.", paper.filename)
            counts["failed"] += 1
            continue
        chunks = chunk_paper_pages(pages, **asdict(cfg.chunking))
        if not chunks:
            # Extraction succeeded, but the new text has no searchable chunks.
            if previous is not None and limit is None:
                store.delete_paper(paper.zotero_key)
                counts["removed"] += 1
            log.info("No chunks meet the minimum size in %s", paper.filename)
            continue
        # Release the shared model between batches so searches can run during long papers.
        batch_size = cfg.embedding.indexing_batch_size
        batches = []
        for start in range(0, len(chunks), batch_size):
            texts = [chunk.text for chunk in chunks[start:start + batch_size]]
            batches.append(embedder.embed_documents(texts, show_progress=False))
        embeddings = np.concatenate(batches)
        store.upsert_paper_chunks(paper, chunks, embeddings, paper_hash)
        counts["added" if previous is None else "reindexed"] += 1
        counts["chunks"] += len(chunks)

    # An empty, successfully scanned library also removes its last indexed paper.
    if limit is None:
        missing = existing.keys() - {paper.zotero_key for paper in papers}
        for key in sorted(missing):
            store.delete_paper(key)
        counts["removed"] += len(missing)
    log.info(
        "Papers: %d added, %d reindexed, %d metadata updates, %d unchanged, %d removed, "
        "%d failed. Wrote %d chunks in %.1fs.",
        counts["added"], counts["reindexed"], counts["updated_metadata"], counts["unchanged"],
        counts["removed"], counts["failed"], counts["chunks"], time.monotonic() - started,
    )
    return counts


def main():
    parser = argparse.ArgumentParser(description="Build the Zotero RAG index.")
    parser.add_argument("--force", action="store_true", help="Re-index even unchanged papers")
    parser.add_argument("--limit", type=int, help="Process only the first N papers and skip pruning")
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--config", type=str, default=None, help="Path to config TOML")
    parser.add_argument(
        "--adopt-legacy-index", action="store_true",
        help="Record the original model and chunking on a legacy collection, then exit",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be zero or greater")
    setup_logging(args.verbose)
    cfg = Config.load(args.config)
    store = VectorStore.from_config(cfg, adopt_legacy=args.adopt_legacy_index)
    try:
        if args.adopt_legacy_index:
            log.info("Recorded model and chunking for collection %s. Run the build to refresh chunks.",
                     cfg.qdrant.collection_name)
            return
        embedder = Embedder(cfg.embedding, hf_cache=cfg.paths.hf_cache)
        build_index(cfg, store, embedder, force=args.force, limit=args.limit)
    finally:
        store.client.close()


if __name__ == "__main__":
    main()
