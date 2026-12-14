"""FastAPI service.

    uvicorn app.api:app --reload
    POST /ask                      {"question": "...", "company": "TCS", "quarter": "Q2FY26"}
    GET  /guidance/{company}       ?quarters=Q1FY26&quarters=Q2FY26  (default: all indexed quarters)
"""

from __future__ import annotations

from functools import lru_cache
from typing import Callable

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, field_validator

from app.documents import normalize_quarter
from app.extraction import ExtractionError, Guidance, extract_guidance, qoq_table
from app.guardrails import DISCLAIMER
from app.pipeline import RAGPipeline


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    company: str | None = Field(None, description="NSE symbol, e.g. TCS")
    quarter: str | None = Field(None, description="e.g. Q2FY26")
    use_cache: bool = True
    use_rerank: bool = True

    @field_validator("quarter")
    @classmethod
    def _q(cls, v):
        return normalize_quarter(v) if v else v


class AskResponse(BaseModel):
    answer: str
    citations: list[str]
    sources: list[str]
    cached: bool
    refused: bool
    timings_ms: dict[str, float]


class GuidanceResponse(BaseModel):
    company: str
    quarters: list[Guidance]
    changes: list[dict]
    disclaimer: str = DISCLAIMER


def create_app(pipeline_factory: Callable[[], RAGPipeline] | None = None) -> FastAPI:
    app = FastAPI(title="Earnings Call Analyst", version="0.1.0",
                  description=f"Q&A and guidance extraction over Indian earnings calls. {DISCLAIMER}")

    @lru_cache(maxsize=1)
    def get_pipeline() -> RAGPipeline:
        if pipeline_factory is not None:
            return pipeline_factory()
        from app.pipeline import build_default_pipeline

        return build_default_pipeline()

    guidance_memo: dict[tuple[str, str], Guidance] = {}

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest, pipeline: RAGPipeline = Depends(get_pipeline)):
        a = pipeline.ask(req.question, req.company, req.quarter, use_cache=req.use_cache, use_rerank=req.use_rerank)
        return AskResponse(answer=a.answer, citations=a.citations, sources=a.sources,
                           cached=a.cached, refused=a.refused, timings_ms=a.timings_ms)

    @app.get("/guidance/{company}", response_model=GuidanceResponse)
    def guidance(company: str, quarters: list[str] | None = Query(None),
                 pipeline: RAGPipeline = Depends(get_pipeline)):
        company = company.upper()
        if company not in pipeline.retriever.companies():
            raise HTTPException(404, f"No documents indexed for {company}")
        try:
            qs = [normalize_quarter(q) for q in quarters] if quarters else pipeline.retriever.quarters(company)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        results = []
        for q in qs:
            if (company, q) not in guidance_memo:
                try:
                    guidance_memo[(company, q)] = extract_guidance(pipeline, company, q)
                except ExtractionError as exc:
                    raise HTTPException(502, str(exc)) from exc
            results.append(guidance_memo[(company, q)])
        return GuidanceResponse(company=company, quarters=results, changes=qoq_table(results))

    return app


app = create_app()
