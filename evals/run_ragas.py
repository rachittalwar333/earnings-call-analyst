"""End-to-end answer quality with RAGAS: faithfulness, answer relevancy, context precision/recall.

    python -m evals.run_ragas --label baseline
"""

from __future__ import annotations

import argparse

from app.pipeline import build_default_pipeline
from evals.metrics import labelled_qa, mean, ragas_full, save


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="ragas")
    args = ap.parse_args()

    qa = labelled_qa()
    if not qa:
        raise SystemExit("No labelled questions in evals/qa.jsonl.")
    pipe = build_default_pipeline()

    samples, answers = [], []
    for q in qa:
        a = pipe.ask(q["question"], q["company"], q["quarter"], use_cache=False)
        answers.append({"id": q["id"], "answer": a.answer, "citations": a.citations, "sources": a.sources})
        samples.append({"user_input": q["question"], "response": a.answer,
                        "retrieved_contexts": a.contexts, "reference": q["reference"]})
        print(f"answered {q['id']}")

    scores = ragas_full(samples)
    summary = {k: mean(v) for k, v in scores.items()}
    print(summary)
    print(f"Saved {save(args.label, {'summary': summary, 'scores': scores, 'answers': answers})}")


if __name__ == "__main__":
    main()
