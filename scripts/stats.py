"""Print stats about the current index."""

from __future__ import annotations

from collections import Counter

from indexer.config import Config
from mcp_server.search import SearchEngine


def main():
    cfg = Config.load()
    engine = SearchEngine(cfg)

    papers = engine.list_papers()
    total_chunks = engine.store.count()

    print(f"Collection: {cfg.qdrant.collection_name}")
    print(f"Embedding model: {cfg.embedding.model_name}")
    print(f"Dimension: {cfg.embedding.embed_dim}")
    print()
    print(f"Total papers: {len(papers)}")
    print(f"Total chunks: {total_chunks}")
    if papers:
        print(f"Avg chunks/paper: {total_chunks / len(papers):.1f}")
    print()

    # Year distribution
    years = Counter(p.get("year") for p in papers if p.get("year"))
    if years:
        print("Papers by year:")
        for year in sorted(years):
            print(f"  {year}: {'█' * years[year]} ({years[year]})")
        print()

    # Top first authors
    first_authors: list[str] = []
    for p in papers:
        authors = p.get("authors") or []
        if authors:
            first = authors[0].split(",")[0].strip()
            first_authors.append(first)

    if first_authors:
        ac = Counter(first_authors)
        print("Top first authors:")
        for author, count in ac.most_common(10):
            print(f"  {count}× {author}")


if __name__ == "__main__":
    main()
