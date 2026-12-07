"""Score candidate passages with the English MS MARCO MiniLM cross-encoder."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from indexer.config import resolve_device


MODEL_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"
MODEL_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
MAX_TOKENS = 512


class PassageReranker:
    """Load one pinned model and return relevance logits in candidate order."""

    def __init__(self, device: str, cache_folder: Path | str | None = None):
        from sentence_transformers import CrossEncoder
        from torch.nn import Identity

        offline = os.environ.get("HF_HUB_OFFLINE", "").upper() in {"1", "TRUE", "YES", "ON"}
        self._encoder = CrossEncoder(
            MODEL_ID,
            revision=MODEL_REVISION,
            device=resolve_device(device),
            cache_folder=str(cache_folder) if cache_folder is not None else None,
            local_files_only=offline,
            trust_remote_code=False,
            model_kwargs={"use_safetensors": True, "dtype": "float32"},
            max_length=MAX_TOKENS,
            activation_fn=Identity(),
        )

    @property
    def identity(self) -> dict:
        return {
            "model": MODEL_ID,
            "revision": MODEL_REVISION,
            "max_tokens": MAX_TOKENS,
            "dtype": "float32",
            "score": "logit",
        }

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        """Return one score per passage. Higher scores indicate higher relevance."""
        if not passages:
            return np.empty(0, dtype=np.float32)
        pairs = [(query, passage) for passage in passages]
        logits = self._encoder.predict(pairs, show_progress_bar=False, convert_to_numpy=True)
        scores = np.asarray(logits, dtype=np.float32)
        if scores.shape != (len(passages),) or not np.isfinite(scores).all():
            raise ValueError("The reranker must return one finite logit per passage.")
        return scores
