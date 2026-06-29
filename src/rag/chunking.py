from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import get_settings


@dataclass
class DocumentChunk:
    text: str
    metadata: dict[str, Any]
    chunk_id: str


def create_text_splitter() -> RecursiveCharacterTextSplitter:
    cfg = get_settings().rag_config()
    return RecursiveCharacterTextSplitter(
        chunk_size=cfg.get("chunk_size", 512),
        chunk_overlap=cfg.get("chunk_overlap", 64),
        separators=["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )


def split_documents(
    texts: list[str],
    metadatas: list[dict[str, Any]],
) -> list[DocumentChunk]:
    splitter = create_text_splitter()
    chunks: list[DocumentChunk] = []
    for doc_idx, (text, meta) in enumerate(zip(texts, metadatas)):
        parts = splitter.split_text(text.strip())
        for part_idx, part in enumerate(parts):
            if not part.strip():
                continue
            chunk_meta = {**meta, "doc_index": doc_idx, "chunk_index": part_idx}
            chunks.append(
                DocumentChunk(
                    text=part.strip(),
                    metadata=chunk_meta,
                    chunk_id=f"{meta.get('source', 'doc')}_{doc_idx}_{part_idx}",
                )
            )
    return chunks
