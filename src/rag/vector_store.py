from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import chromadb
import jieba
from chromadb.config import Settings as ChromaSettings

from src.config import get_settings
from src.rag.chunking import DocumentChunk, split_documents
from src.rag.embeddings import embed_texts


@dataclass
class RetrievedChunk:
    text: str
    metadata: dict[str, Any]
    score: float
    chunk_id: str


class VectorStore:
    def __init__(self) -> None:
        settings = get_settings()
        settings.chroma_path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(settings.chroma_path),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name="psy_knowledge",
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def count(self) -> int:
        return self._collection.count()

    def add_chunks(self, chunks: list[DocumentChunk]) -> int:
        if not chunks:
            return 0
        texts = [c.text for c in chunks]
        ids = [c.chunk_id for c in chunks]
        metadatas = [c.metadata for c in chunks]
        embeddings = embed_texts(texts)
        self._collection.add(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        return len(chunks)

    def vector_search(self, query: str, top_k: int = 10) -> list[RetrievedChunk]:
        from src.rag.embeddings import embed_query

        if self.count == 0:
            return []
        query_vec = embed_query(query)
        result = self._collection.query(
            query_embeddings=[query_vec],
            n_results=min(top_k, self.count),
            include=["documents", "metadatas", "distances"],
        )
        chunks: list[RetrievedChunk] = []
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        dists = result.get("distances", [[]])[0]
        ids = result.get("ids", [[]])[0]
        for doc_id, text, meta, dist in zip(ids, docs, metas, dists):
            score = max(0.0, 1.0 - float(dist))
            chunks.append(
                RetrievedChunk(
                    text=text,
                    metadata=meta or {},
                    score=score,
                    chunk_id=doc_id,
                )
            )
        return chunks

    def get_all_documents(self) -> list[tuple[str, dict[str, Any]]]:
        if self.count == 0:
            return []
        result = self._collection.get(include=["documents", "metadatas"])
        docs = result.get("documents", [])
        metas = result.get("metadatas", [])
        return list(zip(docs, metas or [{}] * len(docs)))

    def reset(self) -> None:
        self._client.delete_collection("psy_knowledge")
        self._collection = self._client.get_or_create_collection(
            name="psy_knowledge",
            metadata={"hnsw:space": "cosine"},
        )


def tokenize_chinese(text: str) -> list[str]:
    tokens = list(jieba.cut_for_search(text.lower()))
    return [t.strip() for t in tokens if t.strip() and not re.match(r"^\W+$", t)]


def ingest_raw_documents(
    texts: list[str],
    metadatas: list[dict[str, Any]],
    store: VectorStore | None = None,
) -> int:
    chunks = split_documents(texts, metadatas)
    vs = store or VectorStore()
    return vs.add_chunks(chunks)
