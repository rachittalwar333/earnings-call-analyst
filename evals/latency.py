"""P50/P95 end-to-end latency with and without the re-ranker and the semantic cache.

    python -m evals.latency

Configs, each starting from an empty cache:
  no_rerank        hybrid top-5 straight to the LLM
  rerank           hybrid top-20 -> cross-encoder -> top-5
  rerank+cache     as above; pass 1 fills the cache, pass 2 asks each question's
                   `paraphrase` (or the same question if none is labelled) and is timed separately

The cross-encoder is warmed up first so model loading isn't counted.
"""

from __future__ import annotations

from app.pipeline import build_default_pipeline
from evals.metrics import labelled_qa, percentile, save


def _timed(pipe, items, key, use_cache, use_rerank):
    lat, hits = [], 0
    for q in items:
        a = pipe.ask(q.get(key) or q["question"], q["company"], q["quarter"], use_cache=use_cache, use_rerank=use_rerank)
        lat.append(a.timings_ms["total"] / 1000)
        hits += a.cached
    return {"p50_s": percentile(lat, 50), "p95_s": percentile(lat, 95), "cache_hits": hits, "n": len(lat)}


def main() -> None:
    qa = labelled_qa()
    if not qa:
        raise SystemExit("No labelled questions in evals/qa.jsonl.")
    pipe = build_default_pipeline()
    pipe.retrieve("warm up", use_rerank=True)

    out = {}
    pipe.cache.clear()
    out["no_rerank"] = _timed(pipe, qa, "question", use_cache=False, use_rerank=False)
    out["rerank"] = _timed(pipe, qa, "question", use_cache=False, use_rerank=True)
    pipe.cache.clear()
    out["rerank+cache cold"] = _timed(pipe, qa, "question", use_cache=True, use_rerank=True)
    out["rerank+cache warm (paraphrases)"] = _timed(pipe, qa, "paraphrase", use_cache=True, use_rerank=True)

    for k, v in out.items():
        print(f"{k:34s} p50={v['p50_s']:.2f}s p95={v['p95_s']:.2f}s cache_hits={v['cache_hits']}/{v['n']}")
    print(f"Saved {save('latency', out)}")


if __name__ == "__main__":
    main()
