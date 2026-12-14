"""Model factories; everything else takes models as arguments so tests can inject fakes."""

from __future__ import annotations

from app.config import Settings, get_settings


def get_chat_model(settings: Settings | None = None):
    from langchain_openai import ChatOpenAI

    s = settings or get_settings()
    return ChatOpenAI(model=s.chat_model, temperature=s.temperature)


def get_embeddings(settings: Settings | None = None):
    from langchain_openai import OpenAIEmbeddings

    s = settings or get_settings()
    return OpenAIEmbeddings(model=s.embedding_model)
