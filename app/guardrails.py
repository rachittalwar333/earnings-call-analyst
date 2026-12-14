"""No investment advice; every citation must come from the retrieved passages."""

from __future__ import annotations

import re

DISCLAIMER = "Research/education only, not investment advice."
REFUSAL = (
    "I can't give buy/sell/hold recommendations, price targets or forecasts. I can tell you what "
    "management said on the call and what the results release reports, with citations. " + DISCLAIMER
)

_ADVICE = re.compile("|".join([
    r"\bshould\s+(i|we)\s+(buy|sell|hold|invest|exit|short|accumulate|add)\b",
    r"\b(is|are)\s+\S+(\s+\S+)?\s+a\s+(good|great|bad|safe)\s+(buy|investment|stock|bet)\b",
    r"\b(buy|sell|hold)\s+(or|/)\s+(buy|sell|hold)\b",
    r"\b(recommend|suggest)\w*\b.*\b(stock|share|buy|sell|portfolio|invest)",
    r"\btarget\s+price\b|\bprice\s+target\b",
    r"\bwhere\s+will\b.*\b(price|stock|share|trade)\b",
    r"\b(will|is)\s+\S+\s+(stock|share)s?\s+(go|going)\s+(up|down)\b",
]), re.IGNORECASE)

CITATION = re.compile(r"\[[A-Z0-9&-]+ Q[1-4]FY\d{2} (?:transcript|results) p\.\d+\]")


def is_advice_request(question: str) -> bool:
    return bool(_ADVICE.search(question))


def extract_citations(text: str) -> list[str]:
    return CITATION.findall(text)
