"""Compare local embedding models against evidence checked in the source PDFs."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from evaluation.dataset import Dataset, load_dataset
from evaluation.retrieval import (
    BM25_B, BM25_K1, MODES, RRF_CONSTANT, TOKENS, BM25Index, normalized_documents, rank_passages,
)
from indexer.config import Config, EmbeddingConfig, resolve_device
from indexer.embed import Embedder


BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 42


def summarize_results(rows: list[dict], k: int) -> dict:
    """Report retrieval quality and latency across all evaluated queries."""
    ranks = np.array([row["first_evidence_rank"] or 0 for row in rows])
    ranks, counts = np.unique(ranks, return_counts=True)
    reciprocal = np.divide(1., ranks, out=np.zeros(len(ranks)), where=ranks > 0)
    contributions = np.column_stack((ranks == 1, ranks > 0, reciprocal))
    metrics = (counts @ contributions) / len(rows)

    # Sampling rank frequencies is equivalent to resampling queries with replacement.
    # Queries with the same first matching rank contribute identically to all three metrics.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.multinomial(len(rows), counts / len(rows), size=BOOTSTRAP_RESAMPLES)
    estimates = (draws @ contributions) / len(rows)
    intervals = np.percentile(estimates, [2.5, 97.5], axis=0).T
    names = ("hit_rate@1", f"hit_rate@{k}", f"mrr@{k}")
    median, p95 = np.percentile([row["latency_ms"] for row in rows], [50, 95])
    return {
        "query_count": len(rows),
        "metrics": dict(zip(names, metrics.tolist())),
        "confidence_intervals": dict(zip(names, intervals.tolist())),
        "bootstrap": {"method": "query percentile", "confidence": 0.95,
                      "resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED},
        "query_latency_ms": {"median": float(median), "p95": float(p95)},
        "queries": rows,
    }


def rank_queries(dataset: Dataset, embedder: Embedder, documents: np.ndarray, k: int) -> dict:
    """Score dense retrieval over a caller-supplied set of document embeddings."""
    dataset.require_scorable()
    vectors = normalized_documents(documents)
    texts = [p.text for p in dataset.passages]

    def retrieve(text):
        return rank_passages(text, embedder.embed_query(text), vectors, texts, k)

    return _score_queries(dataset, k, retrieve)


def _score_queries(dataset, k, retrieve):
    results = []
    for query in dataset.queries:
        started = time.perf_counter()
        ranked = retrieve(query.text)
        latency_ms = (time.perf_counter() - started) * 1000
        hits = []
        first = None
        for rank, (idx, scores) in enumerate(ranked, 1):
            passage = dataset.passages[idx]
            matched = idx in query.relevant
            if first is None and matched:
                first = rank
            hits.append(
                {
                    "document": passage.document,
                    "page": passage.page,
                    "page_end": passage.page_end,
                    "chunk_idx": passage.chunk_idx,
                    **scores,
                    "matched": matched,
                }
            )
        results.append({"id": query.id, "latency_ms": latency_ms,
                        "first_evidence_rank": first, "hits": hits})
    return summarize_results(results, k)


def load_embedding_config(path: Path | None) -> tuple[EmbeddingConfig, Path | None]:
    if path is not None:
        with path.open("rb") as stream:
            raw = tomllib.load(stream)
        if set(raw) == {"embedding"}:
            return EmbeddingConfig(**raw["embedding"]), None
    config = Config.load(path)
    return config.embedding, config.paths.hf_cache


def benchmark(dataset: Dataset, config: Path | None, k: int) -> dict:
    return benchmark_modes(dataset, config, k, ["dense"])[0]


def benchmark_modes(
    dataset: Dataset, config: Path | None, k: int, modes: list[str], rerank_top_n: int = 20,
) -> list[dict]:
    dataset.require_scorable()
    if k < 1 or not modes or set(modes) - set(MODES):
        raise ValueError("Provide a positive top k and valid retrieval modes")
    if "hybrid+rerank" in modes and rerank_top_n < k:
        raise ValueError("--rerank-top-n must be at least --top-k")
    # Load before importing torch or sentence-transformers so each model uses its own HF cache.
    cfg, hf_cache = load_embedding_config(config)
    import torch

    device = resolve_device(cfg.device)
    cuda = device.startswith("cuda")
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    texts = [p.text for p in dataset.passages]
    start = time.perf_counter()
    embedder = Embedder(cfg, hf_cache=hf_cache)
    documents = normalized_documents(embedder.embed_documents(texts, show_progress=False))
    if cuda:
        torch.cuda.synchronize(device)
    dense_seconds = time.perf_counter() - start
    index_peak = torch.cuda.max_memory_allocated(device) if cuda else 0
    lexical = None
    lexical_seconds = 0.
    results = []
    # Run the cross-encoder last so its weights never affect other modes' VRAM.
    for mode in MODES:
        if mode not in modes:
            continue
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        parameters = {}
        if mode != "dense":
            if lexical is None:
                start = time.perf_counter()
                lexical = BM25Index(texts)
                lexical_seconds = time.perf_counter() - start
            parameters = {
                "bm25_k1": BM25_K1, "bm25_b": BM25_B, "token_pattern": TOKENS.pattern,
                "rrf_constant": RRF_CONSTANT, "fusion_window": "all dense and positive BM25 hits",
            }
        reranker = None
        reranker_seconds = 0.
        if mode == "hybrid+rerank":
            from evaluation.reranker import PassageReranker

            start = time.perf_counter()
            reranker = PassageReranker(device, cache_folder=hf_cache / "hub" if hf_cache else None)
            if cuda:
                torch.cuda.synchronize(device)
            reranker_seconds = time.perf_counter() - start
            parameters["rerank_top_n"] = rerank_top_n

        def retrieve(text):
            hits = rank_passages(
                text, embedder.embed_query(text), documents, texts, k, lexical=lexical,
                reranker=reranker, rerank_top_n=rerank_top_n,
            )
            if cuda:
                torch.cuda.synchronize(device)
            return hits

        start = time.perf_counter()
        retrieve(dataset.queries[0].text)
        warmup_seconds = time.perf_counter() - start
        result = _score_queries(dataset, k, retrieve)
        result.update({
            "mode": mode, "retrieval": parameters,
            "embedding": asdict(cfg), "device": device,
            "model_load_and_corpus_seconds": round(dense_seconds, 3),
            "lexical_index_seconds": round(lexical_seconds, 3),
            "index_seconds": round(dense_seconds + lexical_seconds, 3),
            "reranker": reranker.identity if reranker else None,
            "reranker_load_seconds": round(reranker_seconds, 3),
            "warmup_seconds": round(warmup_seconds, 3),
            "query_and_rank_seconds": round(sum(q["latency_ms"] for q in result["queries"]) / 1000, 3),
            "peak_torch_allocated_mib": None,
        })
        if cuda:
            result["gpu"] = torch.cuda.get_device_name(device)
            peak = max(index_peak, torch.cuda.max_memory_allocated(device))
            result["peak_torch_allocated_mib"] = round(peak / 2**20)
        results.append(result)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path, help="Benchmark JSON")
    parser.add_argument(
        "--config",
        type=Path,
        action="append",
        help="Embedding preset or full project TOML (repeat for additional models)",
    )
    parser.add_argument("--top-k", type=int, default=3, help="Number of ranked passages to inspect")
    parser.add_argument("--mode", action="append", choices=MODES,
                        help="Retrieval mode (repeat to compare modes, default dense)")
    parser.add_argument("--rerank-top-n", type=int, default=20,
                        help="Hybrid candidates passed to the cross-encoder (default 20)")
    parser.add_argument("--validate-only", action="store_true", help="Check corpus and gold quotes")
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow the model loader to fetch missing model files from Hugging Face",
    )
    parser.add_argument(
        "--output", type=Path, help="Save JSON report to this path (default: stdout)"
    )
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    modes = args.mode or ["dense"]
    if "hybrid+rerank" in modes and args.rerank_top_n < args.top_k:
        parser.error("--rerank-top-n must be at least --top-k")
    if not args.allow_download:
        os.environ["HF_HUB_OFFLINE"] = "1"

    try:
        dataset = load_dataset(args.dataset)
        report = {
            "dataset_sha256": dataset.fingerprint,
            "documents": len({p.document for p in dataset.passages}),
            "passages": len(dataset.passages),
            "queries": len(dataset.queries),
            "chunking": asdict(dataset.chunking),
            "queries_without_matching_chunks": [q.id for q in dataset.queries if not q.relevant],
            "unmatched_evidence": dataset.unmatched_evidence,
            "unverified_queries": [q.id for q in dataset.queries if not q.verified],
            "top_k": args.top_k,
            "models": [],
        }
        if not args.validate_only:
            dataset.require_scorable()
            for config in args.config or [None]:
                # Isolate model caches and release all GPU memory before the next model loads.
                with ProcessPoolExecutor(
                    max_workers=1, mp_context=multiprocessing.get_context("spawn")
                ) as worker:
                    report["models"].extend(
                        worker.submit(benchmark_modes, dataset, config, args.top_k, modes,
                                      args.rerank_top_n).result()
                    )
        output = json.dumps(report, ensure_ascii=False, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(output + "\n", encoding="utf-8")
        else:
            print(output)
        if dataset.unmatched_evidence:
            parser.exit(1, "Validation failed: gold evidence is absent from the chunks. "
                        "See unmatched_evidence in the report.\n")
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Benchmark failed: {exc}\n")


if __name__ == "__main__":
    main()
