from __future__ import annotations

import os
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from src.config import get_settings


def _ensure_hf_env() -> None:
    settings = get_settings()
    if settings.hf_endpoint:
        os.environ.setdefault("HF_ENDPOINT", settings.hf_endpoint)


@lru_cache
def get_embedding_model() -> SentenceTransformer:
    _ensure_hf_env()
    settings = get_settings()
    return SentenceTransformer(settings.embedding_model)


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = get_embedding_model()
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return vectors.tolist()


def embed_query(query: str) -> list[float]:
    model = get_embedding_model()
    vector = model.encode(query, normalize_embeddings=True, show_progress_bar=False)
    return vector.tolist()
