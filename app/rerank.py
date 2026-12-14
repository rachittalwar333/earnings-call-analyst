"""Second-stage re-ranking: fetch 20 candidates cheaply, then score each (query, passage) pair
jointly with a cross-encoder and keep the best 5.

A bi-encoder (the embedding model) scores query and passage separately; a cross-encoder reads
them together, which is far more accurate but too slow to run over the whole index.
"""

from __future__ import annotations

from typing import Protocol

from app.chunking import Chunk


class Reranker(Protocol):
    def rerank(self, query: str, chunks: list[Chunk], top_n: int) -> list[Chunk]: ...


class NoReranker:
    """Keeps the hybrid-search order. Used for the latency comparison."""

    def rerank(self, query: str, chunks: list[Chunk], top_n: int) -> list[Chunk]:
        return chunks[:top_n]


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model = None  # loaded on first use (~90 MB download the first time)

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, chunks: list[Chunk], top_n: int) -> list[Chunk]:
        if not chunks:
            return []
        scores = self._load().predict([(query, c.text) for c in chunks], show_progress_bar=False)
        ranked = sorted(zip(chunks, scores), key=lambda cs: -float(cs[1]))
        return [c for c, _ in ranked[:top_n]]
