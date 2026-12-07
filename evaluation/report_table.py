"""Generate one aggregate Markdown comparison from evaluation.run result JSON files."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path


MODES = ("dense", "hybrid", "hybrid+rerank")
# Local presets can contain private directory or project names. Publish only
# the known public model IDs, even when a user adds their own preset file.
PUBLIC_MODELS = {
    "Qwen/Qwen3-Embedding-4B",
    "ibm-granite/granite-embedding-311m-multilingual-r2",
    "microsoft/harrier-oss-v1-270m",
    "nvidia/Nemotron-3-Embed-1B-BF16",
}


def _comparison(report: dict) -> tuple[str, dict, int]:
    fingerprint = report["dataset_sha256"]
    if not isinstance(fingerprint, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", fingerprint):
        raise ValueError("Invalid dataset_sha256")
    k = report["top_k"]
    if type(k) is not int or k < 1:
        raise ValueError("Invalid top_k")
    chunking = report["chunking"]
    size, overlap, minimum = (
        chunking[key] for key in ("chunk_size", "chunk_overlap", "min_chunk_chars")
    )
    if not all(type(v) is int for v in (size, overlap, minimum)) or not (
        0 <= overlap < size and 1 <= minimum <= size
    ):
        raise ValueError("Invalid chunking")
    if any(
        report.get(key)
        for key in ("queries_without_matching_chunks", "unmatched_evidence", "unverified_queries")
    ):
        raise ValueError("Only runs with verified and reachable evidence can be compared")
    return fingerprint.lower(), chunking, k


def _measure(value: object, name: str, maximum: float = math.inf) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= maximum:
        raise ValueError(f"Invalid {name}")
    return value


def _quality(row: dict, key: str) -> str:
    estimate = _measure(row["metrics"][key], key, 1)
    interval = row["confidence_intervals"][key]
    if not isinstance(interval, list) or len(interval) != 2:
        raise ValueError(f"Invalid confidence interval for {key}")
    low, high = (_measure(value, key, 1) for value in interval)
    if low > high:
        raise ValueError(f"Reversed confidence interval for {key}")
    if key.startswith("hit_rate"):
        return f"{100 * estimate:.1f} [{100 * low:.1f}, {100 * high:.1f}]"
    return f"{estimate:.3f} [{low:.3f}, {high:.3f}]"


def _result_cells(row: dict, mode: str, metrics: list[str]) -> list[str]:
    if row["bootstrap"]["confidence"] != 0.95:
        raise ValueError("The table requires 95% confidence intervals")
    if "index_seconds" in row:
        seconds = row["index_seconds"]
    elif mode == "dense":
        # Older dense runs recorded the same measurement under this name.
        seconds = row["model_load_and_corpus_seconds"]
    else:
        raise ValueError("Hybrid results require index_seconds including lexical indexing")
    seconds = _measure(seconds, "index_seconds")
    latency = _measure(row["query_latency_ms"]["median"], "median query latency")
    device = row["device"]
    if not isinstance(device, str) or not re.fullmatch(r"(?:cpu|mps|cuda)(?::\d+)?", device):
        raise ValueError("Invalid device")
    peak = "n/a"
    if device.startswith("cuda"):
        memory = _measure(row["peak_torch_allocated_mib"], "peak PyTorch memory")
        peak = f"{memory:,.0f}"
    return [_quality(row, key) for key in metrics] + [f"{seconds:.3f}", f"{latency:.2f}", peak]


def render_table(paths: list[Path]) -> str:
    comparison = None
    rows = {}
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8-sig"))
        signature = _comparison(report)
        if comparison is not None and signature != comparison:
            raise ValueError("All reports must use the same dataset_sha256, chunking and top_k")
        comparison = signature
        k = signature[2]
        metrics = ["hit_rate@1"] + ([f"hit_rate@{k}"] if k != 1 else []) + [f"mrr@{k}"]
        if not isinstance(report["models"], list) or not report["models"]:
            raise ValueError("Each report must contain at least one measured model run")
        for row in report["models"]:
            name = row["embedding"]["model_name"]
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Missing model name")
            mode = row.get("mode", "dense")
            if mode not in MODES:
                raise ValueError("Unknown retrieval mode")
            if (name, mode) in rows:
                raise ValueError("Duplicate model and mode in the comparison")
            rows[name, mode] = _result_cells(row, mode, metrics)
    if not rows:
        raise ValueError("Supply at least one result file")

    headings = ["Model", "Mode", "Hit@1 % (95% CI)"]
    if k != 1:
        headings.append(f"Hit@{k} % (95% CI)")
    headings.extend(
        [f"MRR@{k} (95% CI)", "Index (s)", "Median query (ms)", "Peak PyTorch VRAM (MiB)"]
    )
    table = [headings, ["---", "---"] + ["---:"] * (len(headings) - 2)]
    for name, mode in sorted(rows, key=lambda pair: (pair[0], MODES.index(pair[1]))):
        label = (
            name
            if name in PUBLIC_MODELS
            else "Custom model " + hashlib.sha256(name.encode()).hexdigest()[:10]
        )
        table.append([label, mode, *rows[name, mode]])
    return "\n".join("| " + " | ".join(cells) + " |" for cells in table) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path, help="Result JSONs for the same dataset")
    parser.add_argument("--output", type=Path, help="Write Markdown to this file (default: stdout)")
    args = parser.parse_args()
    try:
        table = render_table(args.reports)
        if args.output:
            if args.output.resolve() in (p.resolve() for p in args.reports):
                raise ValueError("Choose an output file separate from the input reports")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(table, encoding="utf-8")
        else:
            print(table, end="")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Cannot generate table: {exc}\n")


if __name__ == "__main__":
    main()
