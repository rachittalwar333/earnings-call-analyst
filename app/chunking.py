"""Three chunking strategies, compared by evals/chunking_experiment.py.

- fixed      : fixed-size character windows with overlap. The naive baseline.
- recursive  : split on paragraph -> line -> sentence -> word boundaries (LangChain's recursive splitter).
- structure  : follow the document's own structure. Transcripts are split at speaker turns
               (an analyst's question stays with its answer when they fit together); results
               releases are split at section headings. Oversized turns/sections fall back to
               recursive splitting, with the speaker or heading repeated as a prefix so the
               piece keeps its context.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.documents import Document

STRATEGIES = ("fixed", "recursive", "structure")

# "Moderator:", "K. Krithivasan:", "Ankur Rudra - JP Morgan:" at the start of a line.
SPEAKER = re.compile(
    r"^(?P<speaker>[A-Z][\w.'&-]*\.?(?:\s+[A-Z][\w.'&-]*\.?){0,5})\s*(?:[-–]\s*[^:\n]{1,60})?:\s",
    re.MULTILINE,
)
NOT_SPEAKERS = {"Note", "Disclaimer", "Safe Harbor", "Source", "Q", "A", "Website", "Email", "Date", "Time"}


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    company: str
    quarter: str
    doc_type: str
    page: int
    strategy: str
    speaker: str | None = None

    @property
    def label(self) -> str:
        return f"[{self.company} {self.quarter} {self.doc_type} p.{self.page}]"

    def metadata(self) -> dict:
        md = {"company": self.company, "quarter": self.quarter, "doc_type": self.doc_type,
              "page": self.page, "strategy": self.strategy}
        if self.speaker:
            md["speaker"] = self.speaker
        return md


def _make(doc: Document, strategy: str, pieces: list[tuple[int, str, str | None]]) -> list[Chunk]:
    starts = doc.page_starts()
    out = []
    for i, (offset, text, speaker) in enumerate(pieces):
        text = text.strip()
        if text:
            out.append(Chunk(
                id=f"{doc.company}-{doc.quarter}-{doc.doc_type}-{strategy}-{i}",
                text=text, company=doc.company, quarter=doc.quarter, doc_type=doc.doc_type,
                page=doc.page_at(offset, starts), strategy=strategy, speaker=speaker,
            ))
    return out


def _recursive_pieces(text: str, size: int, overlap: int, base: int = 0) -> list[tuple[int, str]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, add_start_index=True, keep_separator="end",
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return [(base + d.metadata["start_index"], d.page_content) for d in splitter.create_documents([text])]


# ---------------------------------------------------------------- strategies

def fixed_size(doc: Document, size: int = 1000, overlap: int = 100) -> list[Chunk]:
    text, step = doc.text, max(1, size - overlap)
    pieces = [(i, text[i : i + size], None) for i in range(0, max(len(text), 1), step)]
    return _make(doc, "fixed", pieces)


def recursive(doc: Document, size: int = 1000, overlap: int = 100) -> list[Chunk]:
    return _make(doc, "recursive", [(o, t, None) for o, t in _recursive_pieces(doc.text, size, overlap)])


def _speaker_segments(text: str) -> list[tuple[int, str, str | None]]:
    marks = [m for m in SPEAKER.finditer(text) if m["speaker"].strip() not in NOT_SPEAKERS]
    if not marks:
        return [(0, text, None)]
    segs = [(0, text[: marks[0].start()], None)] if marks[0].start() > 0 else []
    for m, nxt in zip(marks, marks[1:] + [None]):
        end = nxt.start() if nxt else len(text)
        segs.append((m.start(), text[m.start() : end], m["speaker"].strip()))
    return segs


def _is_heading(line: str) -> bool:
    s = line.strip()
    if not (3 <= len(s) <= 80) or s.endswith((".", ",", ";")):
        return False
    letters = [c for c in s if c.isalpha()]
    digits = sum(c.isdigit() for c in s)
    if len(letters) < 3 or digits / len(s) > 0.2:
        return False
    words = [w for w in re.split(r"\s+", s) if w[:1].isalpha()]
    capitalised = sum(w[0].isupper() for w in words) / max(len(words), 1)
    return s.isupper() or capitalised >= 0.6


def _heading_segments(text: str) -> list[tuple[int, str, str | None]]:
    segs: list[tuple[int, str, str | None]] = []
    start, heading, pos = 0, None, 0
    for line in text.splitlines(keepends=True):
        if _is_heading(line) and pos > start:
            segs.append((start, text[start:pos], heading))
            start, heading = pos, line.strip()
        elif _is_heading(line) and pos == start:
            heading = line.strip()
        pos += len(line)
    segs.append((start, text[start:], heading))
    return segs


def structure(doc: Document, size: int = 1000, overlap: int = 100) -> list[Chunk]:
    text = doc.text
    segments = _speaker_segments(text) if doc.doc_type == "transcript" else _heading_segments(text)

    pieces: list[tuple[int, str, str | None]] = []
    buf_start, buf, buf_label = 0, "", None

    def flush():
        nonlocal buf, buf_label
        if buf.strip():
            pieces.append((buf_start, buf, buf_label))
        buf, buf_label = "", None

    for offset, seg, label in segments:
        if len(seg) > size:  # oversize turn/section: split it, keep its label as a prefix
            flush()
            prefix = f"{label}: " if label and doc.doc_type == "transcript" else (f"{label}\n" if label else "")
            for i, (o, t) in enumerate(_recursive_pieces(seg, size - len(prefix), overlap, base=offset)):
                pieces.append((o, t if i == 0 else prefix + t, label))
        elif len(buf) + len(seg) <= size:  # merge short turns: keeps a question with its answer
            if not buf:
                buf_start, buf_label = offset, label
            elif buf_label is None:  # preamble merged with a first real turn/section: label by that
                buf_label = label
            buf += seg
        else:
            flush()
            buf_start, buf, buf_label = offset, seg, label
    flush()
    return _make(doc, "structure", pieces)


CHUNKERS: dict[str, Callable[..., list[Chunk]]] = {"fixed": fixed_size, "recursive": recursive, "structure": structure}


def chunk_documents(docs: list[Document], strategy: str, size: int = 1000, overlap: int = 100) -> list[Chunk]:
    if strategy not in CHUNKERS:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    return [c for d in docs for c in CHUNKERS[strategy](d, size, overlap)]
