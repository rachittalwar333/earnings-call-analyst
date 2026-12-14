"""Load earnings-call transcripts and quarterly-results PDFs with their metadata.

File naming:  data/raw/{COMPANY}_{QUARTER}_{DOCTYPE}.pdf
    e.g.      TCS_Q2FY26_transcript.pdf, TCS_Q2FY26_results.pdf
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass
from pathlib import Path

DOC_TYPES = ("transcript", "results")
_NAME = re.compile(r"^(?P<company>[A-Z0-9&-]+)_(?P<quarter>Q[1-4]FY\d{2})_(?P<doc_type>transcript|results)$", re.I)
_QUARTER = re.compile(r"^Q([1-4])FY(\d{2})$", re.I)


@dataclass(frozen=True)
class Document:
    company: str
    quarter: str
    doc_type: str
    pages: tuple[str, ...]  # pages[0] is page 1

    @property
    def text(self) -> str:
        return "\n\n".join(self.pages)

    def page_starts(self) -> list[int]:
        """Character offset in `text` where each page starts."""
        starts, pos = [], 0
        for p in self.pages:
            starts.append(pos)
            pos += len(p) + 2
        return starts

    def page_at(self, offset: int, starts: list[int] | None = None) -> int:
        """1-based page number containing character `offset` of `text`."""
        starts = starts or self.page_starts()
        return max(1, bisect.bisect_right(starts, offset))


def normalize_quarter(q: str) -> str:
    m = _QUARTER.match(q.strip())
    if not m:
        raise ValueError(f"quarter must look like Q2FY26, got {q!r}")
    return f"Q{m[1]}FY{m[2]}"


def quarter_sort_key(q: str) -> tuple[int, int]:
    m = _QUARTER.match(q)
    return (int(m[2]), int(m[1])) if m else (0, 0)


def parse_filename(path: Path) -> tuple[str, str, str]:
    m = _NAME.match(path.stem)
    if not m:
        raise ValueError(f"{path.name}: expected COMPANY_Q2FY26_transcript.pdf or COMPANY_Q2FY26_results.pdf")
    return m["company"].upper(), normalize_quarter(m["quarter"]), m["doc_type"].lower()


def clean(text: str) -> str:
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf(path: Path) -> Document:
    from pypdf import PdfReader

    company, quarter, doc_type = parse_filename(path)
    pages = tuple(clean(p.extract_text() or "") for p in PdfReader(str(path)).pages)
    return Document(company, quarter, doc_type, pages)


def load_all(raw_dir: Path) -> list[Document]:
    return [load_pdf(p) for p in sorted(raw_dir.glob("*.pdf"))]
