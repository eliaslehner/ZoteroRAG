"""Dense embedding model wrapper with retrieval-specific prompts."""

from __future__ import annotations

import logging
from concurrent.futures import Future
from pathlib import Path
from threading import Lock, Thread

import numpy as np

from .config import EmbeddingConfig, resolve_device

logger = logging.getLogger(__name__)


class Embedder:
    """Encode queries and documents with the selected model's retrieval prompts."""

    def __init__(self, cfg: EmbeddingConfig, *, hf_cache: Path | None = None):
        self.cfg = cfg
        self._cache_folder = str(hf_cache / "hub") if hf_cache is not None else None
        self._query_prefix, self._doc_prefix = cfg.prefixes()
        self._load_lock = Lock()
        self._encode_lock = Lock()
        self._model_future: Future | None = None

    def warmup(self) -> Future:
        """Start loading once. Both encoders wait on the same result or error."""
        with self._load_lock:
            if self._model_future is None:
                future = Future()
                future.set_running_or_notify_cancel()
                loader = Thread(target=self._load_into, args=(future,), name="model-loader",
                                daemon=True)
                loader.start()
                self._model_future = future
            return self._model_future

    def _load_into(self, future: Future) -> None:
        try:
            model = self._load_model()
        except BaseException as exc:
            logger.exception("Could not load embedding model %s", self.cfg.model_name)
            future.set_exception(exc)
        else:
            future.set_result(model)

    @property
    def model(self):
        return self.warmup().result()

    @model.setter
    def model(self, value):
        with self._load_lock:
            self._model_future = Future()
            self._model_future.set_result(value)

    def _load_model(self):
        import torch
        from sentence_transformers import SentenceTransformer

        device = resolve_device(self.cfg.device)
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        dtype = dtype_map[self.cfg.dtype]

        # MPS doesn't support float16 for all ops — use float32 fallback
        if device == "mps" and dtype == torch.float16:
            logger.info("MPS detected — using float32 (MPS has limited fp16 support)")
            dtype = torch.float32

        logger.info("Loading %s on %s (%s)...", self.cfg.model_name, device, dtype)
        model = SentenceTransformer(
            self.cfg.model_name,
            device=device,
            revision=self.cfg.revision,
            cache_folder=self._cache_folder,
            model_kwargs={"dtype": dtype},
        )
        # Truncate to desired Matryoshka dim if smaller than native
        native_dim = model.get_embedding_dimension()
        if self.cfg.embed_dim < native_dim:
            logger.info("Truncating embeddings from %d → %d", native_dim, self.cfg.embed_dim)
        elif self.cfg.embed_dim > native_dim:
            raise ValueError(
                f"Requested embed_dim {self.cfg.embed_dim} > native {native_dim}. "
                f"Can only truncate, not expand."
            )
        return model

    def embed_documents(
        self,
        texts: list[str],
        show_progress: bool = True,
    ) -> np.ndarray:
        """Embed passages with the model's document prefix."""
        return self._encode(texts, self._doc_prefix, show_progress=show_progress)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a search query with the model's query prefix."""
        return self._encode([query], self._query_prefix, show_progress=False)[0]

    def _encode(self, texts: list[str], prompt: str, *, show_progress: bool) -> np.ndarray:
        model = self.model
        with self._encode_lock:
            embeddings = model.encode(
                texts,
                prompt=prompt,
                batch_size=self.cfg.indexing_batch_size,
                show_progress_bar=show_progress,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
        return self._truncate(embeddings)

    def _truncate(self, embeddings: np.ndarray) -> np.ndarray:
        """Truncate to Matryoshka dimension and re-normalize."""
        if embeddings.shape[-1] == self.cfg.embed_dim:
            return embeddings
        truncated = embeddings[..., : self.cfg.embed_dim]
        # Re-normalize after truncation
        norms = np.linalg.norm(truncated, axis=-1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        return truncated / norms
