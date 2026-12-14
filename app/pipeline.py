"""The fixed RAG pipeline: (cache) -> hybrid retrieve 20 -> cross-encoder re-rank to 5 -> generate.

Deliberately NOT an agent. Every question needs the same steps in the same order, so a
planner/tool loop would only add LLM calls, latency and run-to-run variation. The pipeline
is cheap to reason about: each stage can be timed, cached and evaluated on its own.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from langchain_core.messages import HumanMessage, SystemMessage

from app import prompts
from app.cache import SemanticCache
from app.chunking import Chunk
from app.guardrails import DISCLAIMER, REFUSAL, extract_citations, is_advice_request
from app.rerank import NoReranker, Reranker
from app.retrieval import HybridRetriever


@dataclass
class Answer:
    answer: str
    citations: list[str]
    contexts: list[str]
    sources: list[str]  # labels of the passages given to the model
    cached: bool = False
    refused: bool = False
    timings_ms: dict[str, float] = field(default_factory=dict)


def format_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"{c.label}\n{c.text}" for c in chunks) or "(no passages found)"


def _text(content) -> str:
    return content if isinstance(content, str) else "".join(
        p.get("text", "") if isinstance(p, dict) else str(p) for p in content
    )


class RAGPipeline:
    def __init__(self, retriever: HybridRetriever, llm, embeddings, reranker: Reranker | None = None,
                 cache: SemanticCache | None = None, fetch_k: int = 20, top_n: int = 5) -> None:
        self.retriever = retriever
        self.llm = llm
        self.embeddings = embeddings
        self.reranker = reranker or NoReranker()
        self.cache = cache
        self.fetch_k = fetch_k
        self.top_n = top_n

    def retrieve(self, question: str, company: str | None = None, quarter: str | None = None,
                 doc_type: str | None = None, use_rerank: bool = True) -> list[Chunk]:
        candidates = self.retriever.search(question, company, quarter, doc_type, k=self.fetch_k)
        ranker = self.reranker if use_rerank else NoReranker()
        return ranker.rerank(question, candidates, self.top_n)

    def ask(self, question: str, company: str | None = None, quarter: str | None = None,
            use_cache: bool = True, use_rerank: bool = True) -> Answer:
        t: dict[str, float] = {}
        t0 = time.perf_counter()

        if is_advice_request(question):
            return Answer(REFUSAL, [], [], [], refused=True, timings_ms={"total": 0.0})

        company = company.upper() if company else None
        vec = None
        if use_cache and self.cache is not None and company and quarter:
            s = time.perf_counter()
            vec = self.embeddings.embed_query(question)
            hit = self.cache.get(vec, company, quarter)
            t["cache_lookup"] = (time.perf_counter() - s) * 1000
            if hit:
                a: Answer = hit.value
                t["total"] = (time.perf_counter() - t0) * 1000
                return Answer(a.answer, a.citations, a.contexts, a.sources, cached=True, timings_ms=t)

        s = time.perf_counter()
        candidates = self.retriever.search(question, company, quarter, k=self.fetch_k)
        t["retrieve"] = (time.perf_counter() - s) * 1000

        s = time.perf_counter()
        chunks = (self.reranker if use_rerank else NoReranker()).rerank(question, candidates, self.top_n)
        t["rerank"] = (time.perf_counter() - s) * 1000

        s = time.perf_counter()
        msg = self.llm.invoke([
            SystemMessage(prompts.ANSWER_SYSTEM),
            HumanMessage(prompts.ANSWER_USER.format(context=format_context(chunks), question=question)),
        ])
        t["generate"] = (time.perf_counter() - s) * 1000

        text = _text(msg.content).strip()
        sources = [c.label for c in chunks]
        known = set(sources)
        citations = [c for c in dict.fromkeys(extract_citations(text)) if c in known]
        if DISCLAIMER not in text:
            text += f"\n\n_{DISCLAIMER}_"
        answer = Answer(text, citations, [c.text for c in chunks], sources)

        if vec is not None:
            self.cache.put(vec, company, quarter, question, answer)
        t["total"] = (time.perf_counter() - t0) * 1000
        answer.timings_ms = t
        return answer


def build_default_pipeline(use_cross_encoder: bool = True) -> RAGPipeline:
    from app.config import get_settings
    from app.llm import get_chat_model, get_embeddings
    from app.rerank import CrossEncoderReranker

    s = get_settings()
    emb = get_embeddings(s)
    return RAGPipeline(
        retriever=HybridRetriever.load(s.index_dir, s.chunk_strategy, emb),
        llm=get_chat_model(s),
        embeddings=emb,
        reranker=CrossEncoderReranker(s.reranker_model) if use_cross_encoder else None,
        cache=SemanticCache(s.cache_threshold, s.cache_ttl_s),
        fetch_k=s.fetch_k,
        top_n=s.top_n,
    )
