from __future__ import annotations

import os
from functools import lru_cache

from sentence_transformers import CrossEncoder

from src.config import get_settings
from src.rag.embeddings import _ensure_hf_env
from src.rag.vector_store import RetrievedChunk


@lru_cache
def get_reranker() -> CrossEncoder:
    _ensure_hf_env()
    settings = get_settings()
    return CrossEncoder(settings.rerank_model)


class Reranker:
    def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int | None = None) -> list[RetrievedChunk]:
        if not chunks:
            return []
        cfg = get_settings().rag_config()
        final_k = top_k or cfg.get("top_k_final", 5)
        min_score = cfg.get("min_rerank_score", 0.15)

        model = get_reranker()
        pairs = [[query, c.text] for c in chunks]
        scores = model.predict(pairs, show_progress_bar=False)

        reranked: list[RetrievedChunk] = []
        for chunk, score in zip(chunks, scores):
            reranked.append(
                RetrievedChunk(
                    text=chunk.text,
                    metadata=chunk.metadata,
                    score=float(score),
                    chunk_id=chunk.chunk_id,
                )
            )

        reranked.sort(key=lambda c: c.score, reverse=True)
        filtered = [c for c in reranked if c.score >= min_score]
        return (filtered or reranked)[:final_k]
