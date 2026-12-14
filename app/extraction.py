"""Structured guidance extraction per company-quarter, and the quarter-over-quarter change table."""

from __future__ import annotations

import json
import re
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError

from app import prompts
from app.documents import quarter_sort_key
from app.pipeline import RAGPipeline, _text, format_context

GUIDANCE_FIELDS = ("revenue_growth", "operating_margin", "capex", "headcount")

# Fixed queries: the same evidence is gathered for every company-quarter (a pipeline, not an agent).
EXTRACTION_QUERIES = {
    "revenue_growth": "revenue growth guidance outlook for the full year constant currency",
    "operating_margin": "operating margin EBIT EBITDA margin guidance band target range",
    "capex": "capital expenditure capex plan investment outlay for the year",
    "headcount": "headcount hiring net additions freshers employees plan",
    "commentary": "demand outlook environment management commentary next quarters",
}


class GuidedRange(BaseModel):
    low: float | None = Field(None, description="Lower bound (number only)")
    high: float | None = Field(None, description="Upper bound; equals low for a point value; null if open-ended")
    unit: Literal["%", "INR crore", "INR billion", "USD million", "USD billion", "employees"]
    basis: str | None = Field(None, description="e.g. 'constant currency', 'reported', 'FY26', 'EBIT'")
    quote: str = Field(..., description="Management's words, verbatim")
    citation: str | None = Field(None, description="Passage label, e.g. [TCS Q2FY26 transcript p.4]")

    def midpoint(self) -> float | None:
        vals = [v for v in (self.low, self.high) if v is not None]
        return sum(vals) / len(vals) if vals else None


class Guidance(BaseModel):
    company: str
    quarter: str
    revenue_growth: GuidedRange | None = None
    operating_margin: GuidedRange | None = None
    capex: GuidedRange | None = None
    headcount: GuidedRange | None = None
    commentary: str = ""
    warnings: list[str] = Field(default_factory=list, description="Filled by the pipeline, not the model")


class ExtractionError(RuntimeError):
    pass


def _parse(raw: str, company: str, quarter: str) -> Guidance:
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        raise ValueError("no JSON object found")
    data = json.loads(m.group(0))
    data["company"], data["quarter"] = company, quarter  # never trust the model for the key
    data.pop("warnings", None)
    return Guidance.model_validate(data)


def gather_evidence(pipeline: RAGPipeline, company: str, quarter: str) -> list:
    seen, chunks = set(), []
    for query in EXTRACTION_QUERIES.values():
        for c in pipeline.retrieve(query, company=company, quarter=quarter, use_rerank=True):
            if c.id not in seen:
                seen.add(c.id)
                chunks.append(c)
    return chunks


def extract_guidance(pipeline: RAGPipeline, company: str, quarter: str, max_repairs: int = 1) -> Guidance:
    company = company.upper()
    chunks = gather_evidence(pipeline, company, quarter)
    labels = {c.label for c in chunks}
    messages = [
        SystemMessage(prompts.EXTRACT_SYSTEM.format(schema=json.dumps(Guidance.model_json_schema()))),
        HumanMessage(prompts.EXTRACT_USER.format(company=company, quarter=quarter, context=format_context(chunks))),
    ]

    for attempt in range(max_repairs + 1):
        raw = _text(pipeline.llm.invoke(messages).content)
        try:
            g = _parse(raw, company, quarter)
            break
        except (ValueError, ValidationError) as exc:  # json.JSONDecodeError is a ValueError
            if attempt == max_repairs:
                raise ExtractionError(f"{company} {quarter}: invalid output after repair: {exc}") from exc
            messages += [AIMessage(raw), HumanMessage(prompts.REPAIR.format(error=str(exc)[:500]))]

    # A value whose citation isn't one of the passages we supplied can't be verified: drop it.
    for name in GUIDANCE_FIELDS:
        field = getattr(g, name)
        if field is not None and field.citation not in labels:
            g.warnings.append(f"{name}: citation {field.citation!r} not in retrieved passages; value dropped")
            setattr(g, name, None)
    return g


# ---------------------------------------------------------------- quarter-over-quarter

def describe(r: GuidedRange | None) -> str:
    if r is None:
        return "not guided"
    if r.low is not None and r.high is not None and r.low != r.high:
        v = f"{r.low:g}-{r.high:g}"
    elif r.low is not None and r.high is None:
        v = f">= {r.low:g}"
    else:
        v = f"{(r.low if r.low is not None else r.high):g}"
    return f"{v} {r.unit}" + (f" ({r.basis})" if r.basis else "")


def change(prev: GuidedRange | None, curr: GuidedRange | None) -> str:
    if prev is None and curr is None:
        return "not guided"
    if prev is None:
        return "new"
    if curr is None:
        return "dropped"
    if prev.unit != curr.unit:
        return "changed basis"
    p, c = prev.midpoint(), curr.midpoint()
    if p is None or c is None or abs(c - p) < 1e-9:
        return "unchanged" if (prev.low, prev.high) == (curr.low, curr.high) else "range changed"
    return "raised" if c > p else "lowered"


def qoq_table(guidances: list[Guidance]) -> list[dict]:
    ordered = sorted(guidances, key=lambda g: quarter_sort_key(g.quarter))
    rows = []
    for prev, curr in zip(ordered, ordered[1:]):
        for name in GUIDANCE_FIELDS:
            p, c = getattr(prev, name), getattr(curr, name)
            rows.append({
                "field": name, "from_quarter": prev.quarter, "to_quarter": curr.quarter,
                "from": describe(p), "to": describe(c), "change": change(p, c),
                "citation": c.citation if c else (p.citation if p else None),
            })
    return rows
