# Earnings Call Analyst

Question answering and **guidance extraction** over Indian listed companies' earnings-call
transcripts and quarterly results releases, built as an **advanced RAG pipeline**: speaker-turn
chunking, hybrid search, cross-encoder re-ranking, a semantic cache, and structured extraction
with Pydantic, evaluated with RAGAS and field-level F1.

> **Disclaimer:** research/education only, not investment advice. No buy/sell/hold views,
> price targets or forecasts.

## Why this is a pipeline, not an agent

Every question goes through the same steps in the same order: retrieve, re-rank, answer.
Nothing depends on what an earlier step found. An agent would add planning calls, latency
and run-to-run variation, and buy nothing. A fixed pipeline makes each stage separately
**timeable, cacheable and testable**, which is what the latency and chunking experiments rely on.
(Compare the [Equity Research Copilot](https://github.com/rachittalwar333/equity-research-copilot),
where the steps *do* depend on intermediate results, so an agent earns its cost.)

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        PDF[Transcripts +<br/>results PDFs] --> P[Parse pages<br/>company · quarter · doc type]
        P --> CH{Chunking<br/>fixed · recursive · structure}
        CH --> V[(Chroma)]
        CH --> B[(BM25)]
    end

    Q([Question +<br/>company + quarter]) --> G{Advice<br/>guardrail}
    G --> SC{Semantic cache<br/>sim ≥ 0.95 AND<br/>same company+quarter<br/>AND within TTL}
    SC -- hit --> A([Cached answer])
    SC -- miss --> H[Hybrid search<br/>dense + BM25 → RRF<br/>fetch 20, filtered]
    V -.-> H
    B -.-> H
    H --> R[Cross-encoder re-rank<br/>keep 5]
    R --> L[LLM answer<br/>cited, temperature 0]
    L --> CV[Keep only citations<br/>that were retrieved]
    CV --> A2([Answer + citations])
    CV -.store.-> SC

    R --> X[Guidance extraction<br/>Pydantic schema,<br/>repair once on bad JSON]
    X --> QQ[QoQ change table<br/>raised · lowered · new · dropped]
```

| Stage | File | Notes |
|---|---|---|
| Parsing | `app/documents.py` | `COMPANY_Q2FY26_transcript.pdf` / `_results.pdf`; page numbers kept for citations |
| Chunking | `app/chunking.py` | **fixed** windows · **recursive** splitter · **structure**: speaker turns for transcripts (a question stays with its answer when they fit), headings for results releases |
| Retrieval | `app/retrieval.py` | Chroma + BM25 fused with RRF; company / quarter / doc-type filters applied to *both* rankers |
| Re-ranking | `app/rerank.py` | `cross-encoder/ms-marco-MiniLM-L-6-v2`, fetch 20 → keep 5 |
| Cache | `app/cache.py` | cosine ≥ 0.95 **and** same company + quarter **and** not expired; never caches un-scoped questions |
| Answering | `app/pipeline.py` | cited answer; citations not among the retrieved passages are dropped |
| Extraction | `app/extraction.py` | revenue growth, operating margin, capex, headcount (+ quote, citation), commentary; QoQ table |
| API | `app/api.py` | FastAPI `POST /ask`, `GET /guidance/{company}` |

## Setup

Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add OPENAI_API_KEY
```

Download public transcripts and results releases (company investor-relations pages, or the
filings on NSE/BSE) into `data/raw/`, named:

```
INFY_Q2FY27_transcript.pdf    INFY_Q2FY27_results.pdf
HCLTECH_Q1FY27_transcript.pdf ...
```

Planned coverage: 4 IT-services companies (INFY, HCLTECH, WIPRO, TCS) × 4 quarters. They suit
guidance extraction because several give explicit growth and margin bands. PDFs and indexes
are git-ignored.

```bash
python -m app.ingest --strategy all     # builds fixed, recursive and structure indexes
```

## Usage

```bash
uvicorn app.api:app --reload
```

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What FY27 revenue growth guidance did Infosys give?", "company": "INFY", "quarter": "Q2FY27"}'

curl -s 'localhost:8000/guidance/INFY?quarters=Q1FY27&quarters=Q2FY27'
```

`/guidance` returns one structured record per quarter and a quarter-over-quarter table, e.g.
`revenue_growth: Q1FY27 "x-y %" → Q2FY27 "x-y %" : raised`. Every value carries management's
verbatim quote and a page citation. Values whose citation isn't among the retrieved passages
are dropped and reported in `warnings`.

Docker:

```bash
docker build -t earnings-call-analyst .
docker run --rm -p 8000:8000 --env-file .env -v "$PWD/data:/app/data" earnings-call-analyst
```

## Evaluation

| Script | What it measures |
|---|---|
| `evals/chunking_experiment.py` | RAGAS context recall (and page recall, no LLM) for each chunking strategy; picks the winner |
| `evals/run_ragas.py` | RAGAS faithfulness, answer relevancy, context precision, context recall |
| `evals/extraction_eval.py` | field-level precision / recall / F1 against hand-labelled guidance |
| `evals/latency.py` | P50 / P95 with and without the re-ranker and the cache (cache measured on paraphrased repeats) |

Inputs: `evals/qa.jsonl` (question, paraphrase, `reference` answer and `reference_pages`
written from the documents) and `evals/guidance_labels.jsonl` (hand-labelled guidance per
company-quarter; only rows with `"labelled": true` are scored). Unlabelled items are skipped.

### Results

**Not run yet.** The documents haven't been downloaded and the labels haven't been written.
Every number here will come from the scripts above.

| Experiment | Result |
|---|---|
| Chunking: context recall (fixed / recursive / structure) | n/a / n/a / n/a |
| Winner | n/a |
| RAGAS faithfulness / answer relevancy | n/a / n/a |
| RAGAS context precision / recall | n/a / n/a |
| Guidance extraction field-level F1 (micro) | n/a |
| P95 latency: re-rank, no cache → cache hit | n/a → n/a |

## Tests

```bash
pytest -q
```

Offline, using synthetic documents for made-up companies ("ACME", "BETA"), fake chat models,
fake embeddings and a keyword stand-in for the cross-encoder. Covered:
- speaker-turn and heading chunking, size limits and page mapping for all three strategies;
- metadata filters that keep companies and quarters apart;
- fetch 20 → re-rank → 5, and dropping fabricated citations;
- cache threshold, company/quarter namespacing, TTL expiry, and a paraphrase hit that skips the LLM;
- the advice refusal;
- JSON repair and dropping unverifiable values in extraction;
- the QoQ table, both API endpoints, and the F1 / percentile metrics.

## Design decisions

- **Speaker-turn chunking** keeps "who said it" attached. In a call, an analyst's question
  and the CFO's answer belong together, and fixed windows routinely cut guidance sentences in half.
- **Filters on both rankers**: a BM25 hit from another company's call would otherwise be fused
  in by RRF.
- **Cache scoped to company + quarter**: "What's the margin guidance?" about INFY Q1 and HCLTECH
  Q2 embed almost identically. Similarity alone would serve the wrong company's answer.
- **Extraction never trusts the model's key or citations**: company and quarter come from the
  request, and a value with an unknown citation is dropped, not kept.
- **Temperature 0 and pinned model names** for repeatable evals.

## Roadmap

- [ ] Download 4 companies × 4 quarters; label 20–30 QA pairs and 16 guidance rows
- [ ] Run the chunking experiment; set `CHUNK_STRATEGY` to the winner
- [ ] RAGAS, extraction F1 and latency runs; fill the results table
- [ ] Table-aware parsing for results releases (segment tables are currently flattened text)
- [ ] Persist the cache (Redis) for multi-worker deployment

## Related projects

- [equity-research-copilot](https://github.com/rachittalwar333/equity-research-copilot): multi-agent research copilot (LangGraph, hybrid RAG, MCP, human-in-the-loop)
