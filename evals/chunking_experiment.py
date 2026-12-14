"""Compare the three chunking strategies by context recall on the labelled QA set.

Prerequisite:  python -m app.ingest --strategy all
Run:           python -m evals.chunking_experiment

Same retriever, re-ranker (fetch 20 -> keep 5) and questions for every strategy; only the
chunking changes. Primary metric: RAGAS context recall. Also reported: page recall (share of
hand-marked source pages retrieved; no LLM involved) and chunk count.
"""

from __future__ import annotations

from app.chunking import STRATEGIES
from app.config import get_settings
from app.llm import get_embeddings
from app.pipeline import RAGPipeline
from app.rerank import CrossEncoderReranker
from app.retrieval import HybridRetriever
from evals.metrics import labelled_qa, mean, page_recall, ragas_context_recall, save


def main() -> None:
    s = get_settings()
    qa = labelled_qa()
    if not qa:
        raise SystemExit("No labelled questions in evals/qa.jsonl (fill `reference` from the documents first).")
    emb, reranker = get_embeddings(s), CrossEncoderReranker(s.reranker_model)

    rows = {}
    for strategy in STRATEGIES:
        retriever = HybridRetriever.load(s.index_dir, strategy, emb)
        pipe = RAGPipeline(retriever, llm=None, embeddings=emb, reranker=reranker, fetch_k=s.fetch_k, top_n=s.top_n)
        samples, page_scores = [], []
        for q in qa:
            chunks = pipe.retrieve(q["question"], q["company"], q["quarter"])
            samples.append({"user_input": q["question"], "retrieved_contexts": [c.text for c in chunks],
                             "reference": q["reference"]})
            page_scores.append(page_recall(q.get("reference_pages", []), [c.label for c in chunks]))
        recall = ragas_context_recall(samples)
        rows[strategy] = {"context_recall": mean(recall), "page_recall": mean(page_scores),
                          "n_chunks": len(retriever.chunks), "per_question": recall}
        print(f"{strategy:10s} context_recall={rows[strategy]['context_recall']} "
              f"page_recall={rows[strategy]['page_recall']} chunks={rows[strategy]['n_chunks']}")

    scored = {k: v for k, v in rows.items() if v["context_recall"] is not None}
    winner = max(scored, key=lambda k: scored[k]["context_recall"]) if scored else None
    print(f"\nWinner by context recall: {winner}  (set CHUNK_STRATEGY={winner})")
    print(f"Saved {save('chunking', {'n_questions': len(qa), 'winner': winner, 'strategies': rows})}")


if __name__ == "__main__":
    main()
