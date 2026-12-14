"""Hybrid retrieval (Chroma dense + BM25 sparse, merged with Reciprocal Rank Fusion) with metadata filters.

Same pattern as the equity-research-copilot, extended with company / quarter / doc-type filters,
which both rankers apply before fusion so one company's call can never leak into another's answer.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from rank_bm25 import BM25Okapi

from app.chunking import Chunk

RRF_K = 60
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def rrf_fuse(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def chroma_client(path: Path | None = None):
    settings = ChromaSettings(anonymized_telemetry=False)
    return chromadb.EphemeralClient(settings=settings) if path is None else chromadb.PersistentClient(str(path), settings=settings)


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(c)) + "\n" for c in chunks))


def load_chunks(path: Path) -> list[Chunk]:
    return [Chunk(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


def _where(filters: dict) -> dict | None:
    conds = [{k: v} for k, v in filters.items() if v]
    if not conds:
        return None
    return conds[0] if len(conds) == 1 else {"$and": conds}


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embeddings, collection) -> None:
        self.chunks = {c.id: c for c in chunks}
        self._order = [c.id for c in chunks]
        self._bm25 = BM25Okapi([tokenize(c.text) for c in chunks]) if chunks else None
        self.embeddings = embeddings
        self.collection = collection

    @classmethod
    def build(cls, chunks: list[Chunk], embeddings, client, name: str, batch: int = 64) -> "HybridRetriever":
        try:
            client.delete_collection(name)
        except Exception:
            pass
        col = client.create_collection(name, metadata={"hnsw:space": "cosine"})
        for i in range(0, len(chunks), batch):
            b = chunks[i : i + batch]
            col.add(ids=[c.id for c in b], documents=[c.text for c in b], metadatas=[c.metadata() for c in b],
                    embeddings=embeddings.embed_documents([c.text for c in b]))
        return cls(chunks, embeddings, col)

    @classmethod
    def load(cls, index_dir: Path, strategy: str, embeddings) -> "HybridRetriever":
        path = index_dir / f"chunks_{strategy}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"No index for strategy {strategy!r} in {index_dir}. Run `python -m app.ingest`.")
        col = chroma_client(index_dir / "chroma").get_collection(f"chunks_{strategy}")
        return cls(load_chunks(path), embeddings, col)

    def companies(self) -> set[str]:
        return {c.company for c in self.chunks.values()}

    def quarters(self, company: str) -> list[str]:
        from app.documents import quarter_sort_key

        return sorted({c.quarter for c in self.chunks.values() if c.company == company.upper()}, key=quarter_sort_key)

    def _matches(self, c: Chunk, filters: dict) -> bool:
        return all(getattr(c, k) == v for k, v in filters.items() if v)

    def search(self, query: str, company: str | None = None, quarter: str | None = None,
               doc_type: str | None = None, k: int = 20) -> list[Chunk]:
        filters = {"company": company.upper() if company else None, "quarter": quarter, "doc_type": doc_type}
        dense = self.collection.query(
            query_embeddings=[self.embeddings.embed_query(query)], n_results=k, where=_where(filters)
        )["ids"][0]
        sparse: list[str] = []
        if self._bm25 is not None:
            scores = self._bm25.get_scores(tokenize(query))
            ranked = sorted(zip(self._order, scores), key=lambda kv: -kv[1])
            sparse = [cid for cid, s in ranked if s > 0 and self._matches(self.chunks[cid], filters)][:k]
        fused = rrf_fuse([dense, sparse])
        return [self.chunks[cid] for cid, _ in fused[:k] if cid in self.chunks]
