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
    """Rank the same passages by float32 cosine, including models returning fp16."""
    dataset.require_scorable()
    documents = np.asarray(documents, dtype=np.float32)
    norms = np.linalg.norm(documents, axis=1, keepdims=True)
    documents = documents / np.where(norms > 0, norms, 1)
    results = []
    for query in dataset.queries:
        started = time.perf_counter()
        vector = np.asarray(embedder.embed_query(query.text), dtype=np.float32)
        scores = documents @ (vector / (np.linalg.norm(vector) or 1))
        if not np.all(np.isfinite(scores)):
            raise ValueError(f"{query.id}: non-finite similarity scores")
        ranked = np.argsort(-scores, kind="stable")[:k]
        latency_ms = (time.perf_counter() - started) * 1000
        hits = []
        first = None
        for rank, idx in enumerate(ranked, 1):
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
                    "cosine": float(scores[idx]),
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
    dataset.require_scorable()
    # Load before importing torch or sentence-transformers so each model uses its own HF cache.
    cfg, hf_cache = load_embedding_config(config)
    import torch

    device = resolve_device(cfg.device)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)

    start = time.perf_counter()
    embedder = Embedder(cfg, hf_cache=hf_cache)
    documents = embedder.embed_documents([p.text for p in dataset.passages], show_progress=False)
    encoded = time.perf_counter()
    result = rank_queries(dataset, embedder, documents, k)
    result.update(
        {
            "embedding": asdict(cfg),
            "device": device,
            "model_load_and_corpus_seconds": round(encoded - start, 3),
            "query_and_rank_seconds": round(sum(q["latency_ms"] for q in result["queries"]) / 1000, 3),
        }
    )
    if device.startswith("cuda"):
        result["gpu"] = torch.cuda.get_device_name(device)
        result["peak_torch_allocated_mib"] = round(torch.cuda.max_memory_allocated(device) / 2**20)
    return result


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
                    report["models"].append(
                        worker.submit(benchmark, dataset, config, args.top_k).result()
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
