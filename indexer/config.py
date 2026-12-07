"""Config loading and validation for the Zotero RAG pipeline."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass
class PathsConfig:
    zotero_storage: Path
    better_bibtex_json: Path | None
    qdrant_path: Path
    hf_cache: Path | None
    zotero_sqlite: Path | None = None


@dataclass
class EmbeddingConfig:
    model_name: str
    device: str
    dtype: str
    embed_dim: int
    indexing_batch_size: int
    query_instruction: str
    revision: str | None = None
    prompt_profile: str = "auto"

    def __post_init__(self):
        if self.embed_dim < 1 or self.indexing_batch_size < 1:
            raise ValueError("embed_dim and indexing_batch_size must be positive")
        if self.dtype not in {"float16", "bfloat16", "float32"}:
            raise ValueError("dtype must be float16, bfloat16 or float32")

    def prefixes(self) -> tuple[str, str]:
        """Return the query and document prefixes used for dense retrieval."""
        profile = self.prompt_profile
        if profile == "auto":
            name = self.model_name.lower()
            if name.startswith("qwen/qwen3-embedding-") or name == "microsoft/harrier-oss-v1-270m":
                profile = "instruct"
            elif name in {"baai/bge-m3", "ibm-granite/granite-embedding-311m-multilingual-r2"}:
                profile = "plain"
            elif name == "nvidia/nemotron-3-embed-1b-bf16":
                profile = "query_passage"
            else:
                raise ValueError(
                    f"No automatic prompt profile for {self.model_name!r}. "
                    "Set embedding.prompt_profile to match its model card."
                )
        if profile == "instruct":
            return f"Instruct: {self.query_instruction}\nQuery: ", ""
        if profile == "plain":
            return "", ""
        if profile == "query_passage":
            return "query: ", "passage: "
        raise ValueError(f"Unknown embedding prompt_profile: {profile!r}")

    def index_identity(self) -> dict:
        """Settings that identify the indexed document vectors."""
        return {
            "model": self.model_name,
            "revision": self.revision,
            "dimension": self.embed_dim,
            "document_prefix": self.prefixes()[1],
        }


@dataclass
class ChunkingConfig:
    chunk_size: int
    chunk_overlap: int
    min_chunk_chars: int


@dataclass
class QdrantConfig:
    collection_name: str
    distance: str
    retrieval_mode: str = "dense"

    def __post_init__(self):
        if self.retrieval_mode not in {"dense", "hybrid", "hybrid+rerank"}:
            raise ValueError("qdrant.retrieval_mode must be dense, hybrid or hybrid+rerank")
        if self.retrieval_mode != "dense" and self.distance != "Cosine":
            raise ValueError("Hybrid retrieval requires qdrant.distance = 'Cosine'")


@dataclass
class MCPConfig:
    default_top_k: int
    max_top_k: int
    verify_top_k: int
    rerank_top_n: int = 20

    def __post_init__(self):
        if type(self.rerank_top_n) is not int or self.rerank_top_n < 1:
            raise ValueError("mcp.rerank_top_n must be a positive integer")


@dataclass
class Config:
    paths: PathsConfig
    embedding: EmbeddingConfig
    chunking: ChunkingConfig
    qdrant: QdrantConfig
    mcp: MCPConfig

    @classmethod
    def load(cls, path: str | Path | None = None) -> Config:
        """Load config. Tries (in order): $ZOTERO_RAG_CONFIG, config.local.toml, config.example.toml."""
        if path is None:
            path = os.environ.get("ZOTERO_RAG_CONFIG")
        if path is None:
            root = Path(__file__).resolve().parent.parent
            local = root / "config.local.toml"
            example = root / "config.example.toml"
            path = local if local.exists() else example

        path = Path(path).resolve()
        if not path.exists():
            raise FileNotFoundError(
                f"Config not found at {path}. "
                f"Copy config.example.toml to config.local.toml and edit it."
            )

        with path.open("rb") as f:
            raw = tomllib.load(f)

        project_root = path.parent

        def resolve(p: str) -> Path:
            p = os.path.expanduser(p)
            pth = Path(p)
            return pth if pth.is_absolute() else (project_root / pth).resolve()

        paths_raw = raw["paths"]
        sqlite_path = paths_raw.get("zotero_sqlite", "~/Zotero/zotero.sqlite")
        paths = PathsConfig(
            zotero_storage=resolve(paths_raw["zotero_storage"]),
            zotero_sqlite=resolve(sqlite_path) if sqlite_path else None,
            better_bibtex_json=(
                resolve(paths_raw["better_bibtex_json"])
                if paths_raw.get("better_bibtex_json")
                else None
            ),
            qdrant_path=resolve(paths_raw["qdrant_path"]),
            hf_cache=(
                resolve(paths_raw["hf_cache"]) if paths_raw.get("hf_cache") else None
            ),
        )

        embedding = EmbeddingConfig(**raw["embedding"])
        chunking = ChunkingConfig(**raw["chunking"])
        qdrant = QdrantConfig(**raw["qdrant"])
        mcp = MCPConfig(**raw["mcp"])

        # Apply HF cache env if set
        if paths.hf_cache is not None:
            os.environ["HF_HOME"] = str(paths.hf_cache)

        return cls(
            paths=paths,
            embedding=embedding,
            chunking=chunking,
            qdrant=qdrant,
            mcp=mcp,
        )


def resolve_device(setting: str) -> str:
    """Resolve device setting to actual torch device string."""
    if setting != "auto":
        return setting

    try:
        import torch
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


if __name__ == "__main__":
    # Quick sanity check
    cfg = Config.load()
    print("Config loaded successfully:")
    print(f"  Zotero storage: {cfg.paths.zotero_storage}")
    print(f"    exists: {cfg.paths.zotero_storage.exists()}")
    print(f"  Qdrant path:    {cfg.paths.qdrant_path}")
    print(f"  Model:          {cfg.embedding.model_name}")
    print(f"  Device:         {cfg.embedding.device} -> {resolve_device(cfg.embedding.device)}")
    print(f"  Chunk size:     {cfg.chunking.chunk_size} (overlap: {cfg.chunking.chunk_overlap})")
