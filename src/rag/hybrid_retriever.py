from __future__ import annotations

from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from src.config import get_settings
from src.rag.vector_store import RetrievedChunk, VectorStore, tokenize_chinese


@dataclass
class HybridRetriever:
    vector_store: VectorStore

    def _keyword_search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        corpus = self.vector_store.get_all_documents()
        if not corpus:
            return []
        texts = [doc for doc, _ in corpus]
        metas = [meta for _, meta in corpus]
        tokenized = [tokenize_chinese(t) for t in texts]
        bm25 = BM25Okapi(tokenized)
        query_tokens = tokenize_chinese(query)
        if not query_tokens:
            return []
        scores = bm25.get_scores(query_tokens)
        ranked = sorted(
            enumerate(scores),
            key=lambda x: x[1],
            reverse=True,
        )[:top_k]
        max_score = max((s for _, s in ranked), default=1.0) or 1.0
        results: list[RetrievedChunk] = []
        for idx, score in ranked:
            if score <= 0:
                continue
            norm = float(score) / max_score
            results.append(
                RetrievedChunk(
                    text=texts[idx],
                    metadata=metas[idx],
                    score=norm,
                    chunk_id=f"bm25_{idx}",
                )
            )
        return results

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        cfg = get_settings().rag_config()
        top_k_vector = cfg.get("top_k_vector", 10)
        top_k_keyword = cfg.get("top_k_keyword", 10)
        alpha = cfg.get("hybrid_alpha", 0.65)

        vector_hits = self.vector_store.vector_search(query, top_k=top_k_vector)
        keyword_hits = self._keyword_search(query, top_k=top_k_keyword)

        merged: dict[str, RetrievedChunk] = {}

        def _merge_key(chunk: RetrievedChunk) -> str:
            return chunk.text[:120]

        for hit in vector_hits:
            key = _merge_key(hit)
            merged[key] = RetrievedChunk(
                text=hit.text,
                metadata=hit.metadata,
                score=alpha * hit.score,
                chunk_id=hit.chunk_id,
            )

        for hit in keyword_hits:
            key = _merge_key(hit)
            if key in merged:
                existing = merged[key]
                merged[key] = RetrievedChunk(
                    text=existing.text,
                    metadata=existing.metadata,
                    score=existing.score + (1 - alpha) * hit.score,
                    chunk_id=existing.chunk_id,
                )
            else:
                merged[key] = RetrievedChunk(
                    text=hit.text,
                    metadata=hit.metadata,
                    score=(1 - alpha) * hit.score,
                    chunk_id=hit.chunk_id,
                )

        ranked = sorted(merged.values(), key=lambda c: c.score, reverse=True)
        return ranked[: cfg.get("top_k_final", 5) * 2]
