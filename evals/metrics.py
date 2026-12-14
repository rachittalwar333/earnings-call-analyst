"""Metric helpers shared by the eval scripts. Pure functions, unit-tested offline."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from app.extraction import GUIDANCE_FIELDS, Guidance

HERE = Path(__file__).resolve().parent
QA_PATH = HERE / "qa.jsonl"
LABELS_PATH = HERE / "guidance_labels.jsonl"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip() and not l.startswith("//")]


def labelled_qa(path: Path = QA_PATH) -> list[dict]:
    """Only items whose reference answer has been written from the source documents."""
    return [q for q in load_jsonl(path) if q.get("reference", "").strip()]


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, max(0, round(pct / 100 * (len(s) - 1))))]


def page_recall(reference_pages: list[str], retrieved_labels: list[str]) -> float | None:
    """Non-LLM proxy for context recall: share of the hand-marked source pages that were retrieved."""
    if not reference_pages:
        return None
    got = set(retrieved_labels)
    return sum(p in got for p in reference_pages) / len(reference_pages)


# ---------------------------------------------------------------- extraction P/R/F1

def _close(a: float | None, b: float | None, unit: str) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if unit == "%":
        return abs(a - b) <= 0.5  # percentage points
    return abs(a - b) <= 0.05 * max(abs(b), 1e-9)


def field_matches(pred: dict | None, gold: dict | None) -> bool:
    if pred is None or gold is None:
        return False
    return (pred["unit"] == gold["unit"]
            and _close(pred.get("low"), gold.get("low"), gold["unit"])
            and _close(pred.get("high"), gold.get("high"), gold["unit"]))


def field_prf(preds: list[Guidance], golds: list[dict]) -> dict:
    """Field-level precision/recall/F1.

    For each (company, quarter, field): a correct value is a TP; a predicted value where the
    label has none is an FP; a missed value is an FN; a wrong value counts as both FP and FN.
    """
    by_key = {(g.company, g.quarter): g.model_dump() for g in preds}
    counts = {f: {"tp": 0, "fp": 0, "fn": 0} for f in GUIDANCE_FIELDS}
    for gold in golds:
        pred = by_key.get((gold["company"], gold["quarter"]), {})
        for f in GUIDANCE_FIELDS:
            p, g = pred.get(f), gold.get(f)
            c = counts[f]
            if p is not None and g is not None:
                if field_matches(p, g):
                    c["tp"] += 1
                else:
                    c["fp"] += 1
                    c["fn"] += 1
            elif p is not None:
                c["fp"] += 1
            elif g is not None:
                c["fn"] += 1

    def prf(tp, fp, fn):
        p = tp / (tp + fp) if tp + fp else None
        r = tp / (tp + fn) if tp + fn else None
        f1 = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
        return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}

    per_field = {f: prf(**c) for f, c in counts.items()}
    tot = {k: sum(c[k] for c in counts.values()) for k in ("tp", "fp", "fn")}
    return {"micro": prf(**tot), "per_field": per_field}


# ---------------------------------------------------------------- RAGAS

def ragas_models():
    """RAGAS 0.4 judge LLM + embeddings (OpenAI)."""
    from openai import AsyncOpenAI
    from ragas.embeddings import OpenAIEmbeddings
    from ragas.llms import llm_factory

    from app.config import get_settings

    s = get_settings()
    client = AsyncOpenAI()
    return llm_factory(s.chat_model, client=client), OpenAIEmbeddings(client=client, model=s.embedding_model)


async def _score_all(metric, inputs: list[dict], concurrency: int = 4) -> list[float | None]:
    sem = asyncio.Semaphore(concurrency)

    async def one(kw):
        async with sem:
            try:
                return float((await metric.ascore(**kw)).value)
            except Exception as exc:  # a judge failure is recorded as missing, not as 0
                print(f"  {metric.name} failed: {exc}")
                return None

    return await asyncio.gather(*(one(kw) for kw in inputs))


def ragas_context_recall(samples: list[dict]) -> list[float | None]:
    """samples: {user_input, retrieved_contexts, reference}"""
    from ragas.metrics.collections import ContextRecall

    llm, _ = ragas_models()
    return asyncio.run(_score_all(ContextRecall(llm=llm), samples))


def ragas_full(samples: list[dict]) -> dict[str, list[float | None]]:
    """samples: {user_input, response, retrieved_contexts, reference}"""
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecisionWithReference, ContextRecall, Faithfulness

    llm, emb = ragas_models()
    pick = lambda keys: [{k: s[k] for k in keys} for s in samples]  # noqa: E731
    return {
        "faithfulness": asyncio.run(_score_all(Faithfulness(llm=llm), pick(["user_input", "response", "retrieved_contexts"]))),
        "answer_relevancy": asyncio.run(_score_all(AnswerRelevancy(llm=llm, embeddings=emb), pick(["user_input", "response"]))),
        "context_precision": asyncio.run(_score_all(ContextPrecisionWithReference(llm=llm), pick(["user_input", "reference", "retrieved_contexts"]))),
        "context_recall": asyncio.run(_score_all(ContextRecall(llm=llm), pick(["user_input", "retrieved_contexts", "reference"]))),
    }


def mean(xs: list[float | None]) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def save(name: str, payload: dict) -> Path:
    from datetime import datetime

    out = HERE / "results" / f"{datetime.now():%Y%m%d-%H%M%S}_{name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=str))
    return out
