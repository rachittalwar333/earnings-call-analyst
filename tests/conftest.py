"""Offline fixtures. All documents are synthetic: "ACME" and "BETA" are made-up companies."""

from __future__ import annotations

import uuid

import numpy as np
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app.chunking import chunk_documents
from app.documents import Document
from app.retrieval import HybridRetriever, chroma_client

ACME_Q2_TRANSCRIPT = Document("ACME", "Q2FY27", "transcript", (
    "ACME Ltd Q2 FY27 Earnings Conference Call\n\n"
    "Moderator: Ladies and gentlemen, welcome to the ACME earnings call.\n\n"
    "Priya Rao: Thank you. Revenue grew 3.1% sequentially in constant currency.",
    "Rahul Mehta - Example Securities: What is your revenue growth guidance for FY27?\n\n"
    "Priya Rao: We are raising our FY27 revenue growth guidance to 3% to 4% in constant currency. "
    "Operating margin guidance remains 20% to 22%.",
    "Anita Shah - Sample Capital: What about hiring and capex?\n\n"
    "Vikram Iyer: We plan to add about 15,000 freshers this year. Capex will be around INR 2,500 crore. "
    "Attrition was 12.9%.",
))

ACME_Q1_TRANSCRIPT = Document("ACME", "Q1FY27", "transcript", (
    "Moderator: Welcome to the ACME Q1 FY27 call.\n\n"
    "Priya Rao: Our FY27 revenue growth guidance is 1% to 3% in constant currency. "
    "Operating margin guidance is 20% to 22%.",
))

BETA_Q2_RESULTS = Document("BETA", "Q2FY27", "results", (
    "BETA LIMITED\nPRESS RELEASE\n\nRevenue rose 5% year on year to INR 9,000 crore.\n\n"
    "Outlook\nWe expect revenue growth of 4% to 5% for FY27.\n\n"
    "Segment Performance\nBanking grew 6%. Retail grew 2%.",
))

DOCS = [ACME_Q2_TRANSCRIPT, ACME_Q1_TRANSCRIPT, BETA_Q2_RESULTS]


class FakeChat(GenericFakeChatModel):
    calls: int = 0

    def _generate(self, *args, **kwargs):
        self.calls += 1
        return super()._generate(*args, **kwargs)


def fake_chat(*outputs: str) -> FakeChat:
    return FakeChat(messages=iter(AIMessage(content=o) for o in outputs))


class TableEmbeddings:
    """Embeddings from a lookup table (for exact cosine-similarity tests); unknown text -> hashed vector."""

    def __init__(self, table: dict[str, list[float]], dim: int = 3):
        self.table, self.dim = table, dim
        self._fallback = DeterministicFakeEmbedding(size=dim)

    def embed_query(self, text: str) -> list[float]:
        return self.table.get(text) or self._fallback.embed_query(text)

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


def unit_at_angle(cos: float) -> list[float]:
    return [cos, float(np.sqrt(max(0.0, 1 - cos**2))), 0.0]


class KeywordReranker:
    """Stand-in for the cross-encoder: ranks by query-word overlap. Records what it saw."""

    def __init__(self):
        self.seen: list[int] = []

    def rerank(self, query, chunks, top_n):
        self.seen.append(len(chunks))
        words = set(query.lower().split())
        return sorted(chunks, key=lambda c: -len(words & set(c.text.lower().split())))[:top_n]


@pytest.fixture
def embeddings():
    return DeterministicFakeEmbedding(size=64)


@pytest.fixture
def retriever(embeddings):
    chunks = chunk_documents(DOCS, "structure", size=400, overlap=40)
    return HybridRetriever.build(chunks, embeddings, chroma_client(None), f"t_{uuid.uuid4().hex[:8]}")
