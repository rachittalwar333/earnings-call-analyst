"""Semantic answer cache.

A cached answer is reused only when ALL of these hold:
  1. same company AND same quarter (namespaced: a near-identical question about another
     company or quarter is a different question, however similar the embeddings are),
  2. cosine similarity of the question embeddings >= threshold (default 0.95),
  3. the entry is younger than the TTL.
Questions without a company and quarter are never cached.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


@dataclass
class CacheEntry:
    vector: np.ndarray
    question: str
    value: Any
    created_at: float


@dataclass(frozen=True)
class CacheHit:
    value: Any
    similarity: float
    question: str


class SemanticCache:
    def __init__(self, threshold: float = 0.95, ttl_s: float = 24 * 3600,
                 max_entries_per_ns: int = 500, clock: Callable[[], float] = time.time) -> None:
        self.threshold = threshold
        self.ttl_s = ttl_s
        self.max_entries = max_entries_per_ns
        self.clock = clock
        self._ns: dict[tuple[str, str], OrderedDict[str, CacheEntry]] = {}
        self.hits = self.misses = 0

    @staticmethod
    def _unit(v) -> np.ndarray:
        a = np.asarray(v, dtype=np.float32)
        n = np.linalg.norm(a)
        return a / n if n else a

    def _namespace(self, company: str, quarter: str) -> OrderedDict[str, CacheEntry]:
        return self._ns.setdefault((company.upper(), quarter.upper()), OrderedDict())

    def get(self, vector, company: str | None, quarter: str | None) -> CacheHit | None:
        if not (company and quarter):
            return None
        ns = self._namespace(company, quarter)
        now, q = self.clock(), self._unit(vector)
        best: CacheHit | None = None
        for key in list(ns):
            e = ns[key]
            if now - e.created_at > self.ttl_s:
                del ns[key]  # lazy expiry
                continue
            sim = float(q @ e.vector)
            if sim >= self.threshold and (best is None or sim > best.similarity):
                best = CacheHit(e.value, sim, e.question)
        if best:
            self.hits += 1
        else:
            self.misses += 1
        return best

    def put(self, vector, company: str | None, quarter: str | None, question: str, value: Any) -> None:
        if not (company and quarter):
            return
        ns = self._namespace(company, quarter)
        ns[question] = CacheEntry(self._unit(vector), question, value, self.clock())
        ns.move_to_end(question)
        while len(ns) > self.max_entries:
            ns.popitem(last=False)

    def clear(self) -> None:
        self._ns.clear()
        self.hits = self.misses = 0
