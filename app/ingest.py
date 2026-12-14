"""Parse PDFs in data/raw, chunk them with one or all strategies, and build the hybrid indexes.

    python -m app.ingest                       # the strategy in CHUNK_STRATEGY (default: structure)
    python -m app.ingest --strategy all        # all three (needed for the chunking experiment)
"""

from __future__ import annotations

import argparse
import sys

from app.chunking import STRATEGIES, chunk_documents
from app.config import get_settings
from app.documents import load_all
from app.retrieval import HybridRetriever, chroma_client, save_chunks


def main(argv: list[str] | None = None) -> None:
    s = get_settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default=s.chunk_strategy, choices=[*STRATEGIES, "all"])
    args = ap.parse_args(argv)

    docs = load_all(s.raw_dir)
    if not docs:
        sys.exit(f"No PDFs in {s.raw_dir}. Name them like TCS_Q2FY26_transcript.pdf / TCS_Q2FY26_results.pdf.")
    for d in docs:
        print(f"{d.company} {d.quarter} {d.doc_type}: {len(d.pages)} pages")

    from app.llm import get_embeddings

    emb = get_embeddings(s)
    client = chroma_client(s.index_dir / "chroma")
    for strategy in STRATEGIES if args.strategy == "all" else [args.strategy]:
        chunks = chunk_documents(docs, strategy, s.chunk_size, s.chunk_overlap)
        HybridRetriever.build(chunks, emb, client, f"chunks_{strategy}")
        save_chunks(chunks, s.index_dir / f"chunks_{strategy}.jsonl")
        print(f"{strategy}: {len(chunks)} chunks indexed")


if __name__ == "__main__":
    main()
