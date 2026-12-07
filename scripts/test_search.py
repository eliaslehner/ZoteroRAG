"""Quick smoke test — query the index from the CLI without MCP overhead.

Usage:
    python -m scripts.test_search "your query here"
    python -m scripts.test_search "CSP LDA" --top-k 10
    python -m scripts.test_search "Riemannian geometry" --paper ABCD1234
"""

from __future__ import annotations

import argparse
import sys

from indexer.config import Config
from mcp_server.search import SearchEngine


def main():
    parser = argparse.ArgumentParser(description="Test the RAG search from the CLI.")
    parser.add_argument("query", help="Search query")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--paper", type=str, default=None,
        help="Filter by Zotero key (simulates verify_claim)",
    )
    parser.add_argument("--year-min", type=int, default=None)
    parser.add_argument("--year-max", type=int, default=None)
    args = parser.parse_args()

    cfg = Config.load()
    engine = SearchEngine(cfg)

    hits = engine.search(
        query=args.query,
        top_k=args.top_k,
        zotero_key=args.paper,
        year_min=args.year_min,
        year_max=args.year_max,
    )

    if not hits:
        print("No results.")
        return

    print(f"\nQuery: {args.query}")
    if args.paper:
        print(f"Filtered to paper: {args.paper}")
    print(f"Found {len(hits)} hits.\n")
    print("=" * 80)

    for i, hit in enumerate(hits, 1):
        print(f"\n[{i}] Score: {hit.score:.4f}  {hit.short_reference()}")
        if hit.title:
            print(f"    Title: {hit.title}")
        if hit.authors:
            auth = ", ".join(hit.authors[:3])
            if len(hit.authors) > 3:
                auth += f" et al. ({len(hit.authors)} authors)"
            print(f"    Authors: {auth}")
        print(f"    File: {hit.filename}  (chunk {hit.chunk_idx})")
        print(f"    ---")
        # Wrap text at reasonable width
        snippet = hit.text[:600].replace("\n", " ")
        if len(hit.text) > 600:
            snippet += "…"
        print(f"    {snippet}")
        print()


if __name__ == "__main__":
    main()
