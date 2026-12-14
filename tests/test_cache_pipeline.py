from app.cache import SemanticCache
from app.guardrails import DISCLAIMER
from app.pipeline import RAGPipeline
from tests.conftest import KeywordReranker, TableEmbeddings, fake_chat, unit_at_angle


def test_cache_threshold_namespace_and_ttl():
    now = [1000.0]
    cache = SemanticCache(threshold=0.95, ttl_s=60, clock=lambda: now[0])
    base = unit_at_angle(1.0)
    cache.put(base, "ACME", "Q2FY27", "What is FY27 guidance?", "answer-1")

    assert cache.get(unit_at_angle(0.97), "ACME", "Q2FY27").value == "answer-1"   # similar enough
    assert cache.get(unit_at_angle(0.90), "ACME", "Q2FY27") is None               # below threshold
    assert cache.get(base, "ACME", "Q1FY27") is None                              # other quarter
    assert cache.get(base, "BETA", "Q2FY27") is None                              # other company
    assert cache.get(base, None, None) is None                                    # never without a key

    now[0] += 61
    assert cache.get(base, "ACME", "Q2FY27") is None                              # expired


def _pipeline(retriever, llm, reranker=None, cache=None, emb=None):
    return RAGPipeline(retriever, llm, emb or retriever.embeddings, reranker=reranker, cache=cache, fetch_k=20, top_n=5)


def test_pipeline_fetches_20_reranks_to_5_and_keeps_only_real_citations(retriever):
    llm = fake_chat("Guidance was raised to 3% to 4% CC [ACME Q2FY27 transcript p.2]. "
                    "Also see [ACME Q2FY27 transcript p.9].")
    reranker = KeywordReranker()
    a = _pipeline(retriever, llm, reranker).ask("FY27 revenue growth guidance", "ACME", "Q2FY27", use_cache=False)

    assert reranker.seen and reranker.seen[0] <= 20
    assert len(a.sources) <= 5 and all("ACME Q2FY27" in s for s in a.sources)
    assert a.citations == ["[ACME Q2FY27 transcript p.2]"]  # p.9 was never retrieved
    assert DISCLAIMER in a.answer
    assert set(a.timings_ms) >= {"retrieve", "rerank", "generate", "total"}


def test_repeated_question_is_served_from_cache_without_llm_call(retriever):
    q, para = "What is ACME's FY27 revenue guidance?", "ACME FY27 revenue growth outlook?"
    emb = TableEmbeddings({q: unit_at_angle(1.0), para: unit_at_angle(0.96)})
    llm = fake_chat("3% to 4% [ACME Q2FY27 transcript p.2]")
    pipe = _pipeline(retriever, llm, cache=SemanticCache(threshold=0.95), emb=emb)

    first = pipe.ask(q, "ACME", "Q2FY27")
    second = pipe.ask(para, "acme", "Q2FY27")

    assert not first.cached and second.cached
    assert second.answer == first.answer
    assert llm.calls == 1


def test_advice_question_is_refused(retriever):
    llm = fake_chat()
    a = _pipeline(retriever, llm).ask("Should I buy ACME after these results?", "ACME", "Q2FY27")
    assert a.refused and llm.calls == 0
