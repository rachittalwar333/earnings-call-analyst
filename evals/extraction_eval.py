"""Field-level precision / recall / F1 of guidance extraction against hand-labelled values.

    python -m evals.extraction_eval

Labels live in evals/guidance_labels.jsonl, one company-quarter per line; only rows with
"labelled": true are scored. A field is null when management gave no guidance for it.
"""

from __future__ import annotations

from app.extraction import ExtractionError, extract_guidance
from app.pipeline import build_default_pipeline
from evals.metrics import LABELS_PATH, field_prf, load_jsonl, save


def main() -> None:
    golds = [g for g in load_jsonl(LABELS_PATH) if g.get("labelled")]
    if not golds:
        raise SystemExit("No labelled rows in evals/guidance_labels.jsonl.")
    pipe = build_default_pipeline()

    preds, failures = [], []
    for g in golds:
        try:
            preds.append(extract_guidance(pipe, g["company"], g["quarter"]))
            print(f"extracted {g['company']} {g['quarter']}")
        except ExtractionError as exc:
            failures.append(str(exc))
            print(f"FAILED {exc}")

    report = field_prf(preds, golds)
    print(report["micro"])
    for f, m in report["per_field"].items():
        print(f"  {f:18s} P={m['precision']} R={m['recall']} F1={m['f1']}")
    print(f"Saved {save('extraction', {'report': report, 'failures': failures, 'predictions': [p.model_dump() for p in preds]})}")


if __name__ == "__main__":
    main()
