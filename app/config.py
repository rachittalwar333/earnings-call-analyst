"""Runtime settings from the environment (and `.env`)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass(frozen=True)
class Settings:
    chat_model: str = field(default_factory=lambda: _env("OPENAI_CHAT_MODEL", "gpt-4.1-mini"))
    embedding_model: str = field(default_factory=lambda: _env("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"))
    reranker_model: str = field(default_factory=lambda: _env("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"))
    temperature: float = 0.0

    raw_dir: Path = field(default_factory=lambda: Path(_env("RAW_DIR", str(ROOT / "data" / "raw"))))
    index_dir: Path = field(default_factory=lambda: Path(_env("INDEX_DIR", str(ROOT / "data" / "index"))))

    # Chosen by evals/chunking_experiment.py; "structure" until the experiment has been run.
    chunk_strategy: str = field(default_factory=lambda: _env("CHUNK_STRATEGY", "structure"))
    chunk_size: int = int(_env("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(_env("CHUNK_OVERLAP", "100"))

    fetch_k: int = 20  # candidates from hybrid search
    top_n: int = 5     # kept after cross-encoder re-ranking

    cache_threshold: float = float(_env("CACHE_THRESHOLD", "0.95"))
    cache_ttl_s: int = int(_env("CACHE_TTL_S", str(24 * 3600)))


def get_settings() -> Settings:
    return Settings()
