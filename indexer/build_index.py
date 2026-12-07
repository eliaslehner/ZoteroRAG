"""Main indexing pipeline.

Usage:
    python -m indexer.build_index           # Full incremental build
    python -m indexer.build_index --force   # Force rebuild everything
    python -m indexer.build_index --limit 5 # Only index first 5 papers (testing)
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

from tqdm import tqdm

from .chunk import chunk_paper_pages
from .config import Config
from .embed import Embedder
from .extract import (
    collect_papers,
    extract_pdf_pages,
    load_bibtex_metadata,
)
from .store import VectorStore, compute_paper_hash


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main():
    parser = argparse.ArgumentParser(description="Build the Zotero RAG index.")
    parser.add_argument(
        "--force", action="store_true",
        help="Force re-index all papers, even if already indexed with same hash",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Only process first N papers (for testing)",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--config", type=str, default=None, help="Path to config TOML")
    parser.add_argument(
        "--adopt-legacy-index", action="store_true",
        help="Record the original model for an existing unlabelled collection, then exit",
    )
    args = parser.parse_args()

    setup_logging(args.verbose)
    log = logging.getLogger("build_index")

    cfg = Config.load(args.config)
    log.info("Loaded config from %s", cfg.paths.qdrant_path.parent)
    if args.adopt_legacy_index:
        store = VectorStore(
            cfg.paths.qdrant_path, cfg.qdrant, cfg.embedding.embed_dim,
            identity=cfg.embedding.index_identity(), adopt_legacy=True,
        )
        log.info("Collection %s is associated with %s", cfg.qdrant.collection_name,
                 cfg.embedding.model_name)
        store.client.close()
        return

    # 1. Load BibTeX metadata if configured
    bibtex_metadata = None
    if cfg.paths.better_bibtex_json:
        log.info("Loading BetterBibTeX metadata from %s", cfg.paths.better_bibtex_json)
        bibtex_metadata = load_bibtex_metadata(cfg.paths.better_bibtex_json)

    # 2. Collect papers
    papers = collect_papers(cfg.paths.zotero_storage, bibtex_metadata)
    if args.limit:
        papers = papers[: args.limit]
        log.info("Limited to %d papers", len(papers))

    if not papers:
        log.error("No papers found. Check zotero_storage path in config.")
        sys.exit(1)

    # 3. Initialize embedder (lazy-loads model)
    embedder = Embedder(cfg.embedding, hf_cache=cfg.paths.hf_cache)

    # 4. Initialize vector store
    store = VectorStore(
        cfg.paths.qdrant_path, cfg.qdrant, cfg.embedding.embed_dim,
        identity=cfg.embedding.index_identity(),
    )
    log.info("Vector store: %d points currently indexed", store.count())

    # 5. Figure out what needs (re-)indexing
    existing = store.get_indexed_hashes()

    to_index: list[tuple] = []  # (paper, paper_hash)
    skipped = 0
    changed = 0
    new = 0

    for paper in papers:
        current_hash = compute_paper_hash(paper.pdf_path)
        existing_hash = existing.get(paper.zotero_key)

        if not args.force and existing_hash == current_hash:
            skipped += 1
            continue

        if existing_hash is not None:
            changed += 1
        else:
            new += 1
        to_index.append((paper, current_hash))

    log.info(
        "Papers: %d new, %d changed, %d unchanged (skipped)",
        new, changed, skipped,
    )

    if not to_index:
        log.info("Nothing to do. Exiting.")
        return

    # 6. Process papers one by one (keep memory low, allow partial progress)
    t_start = time.time()
    total_chunks = 0

    for paper, paper_hash in tqdm(to_index, desc="Indexing papers"):
        # Extract
        pages = extract_pdf_pages(paper.pdf_path)
        if not pages:
            log.warning("No text extracted from %s — skipping", paper.filename)
            continue

        # Chunk
        chunks = chunk_paper_pages(
            pages,
            chunk_size=cfg.chunking.chunk_size,
            chunk_overlap=cfg.chunking.chunk_overlap,
            min_chunk_chars=cfg.chunking.min_chunk_chars,
        )
        if not chunks:
            log.warning("No chunks generated for %s — skipping", paper.filename)
            continue

        # Embed
        texts = [c.text for c in chunks]
        embeddings = embedder.embed_documents(texts, show_progress=False)

        # Upsert
        store.upsert_paper_chunks(paper, chunks, embeddings, paper_hash)
        total_chunks += len(chunks)

    elapsed = time.time() - t_start
    log.info(
        "Done! Indexed %d papers → %d chunks in %.1fs (%.1f papers/min)",
        len(to_index),
        total_chunks,
        elapsed,
        len(to_index) / (elapsed / 60) if elapsed > 0 else 0,
    )
    log.info("Total points in store: %d", store.count())


if __name__ == "__main__":
    main()
