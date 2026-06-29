#!/usr/bin/env python3
"""构建心理学垂直领域知识库：读取 data/knowledge 下文本 → 分块 → Embedding → ChromaDB。"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# 国内网络优先使用 HuggingFace 镜像
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from src.config import get_settings
from src.rag.vector_store import VectorStore, ingest_raw_documents


def load_knowledge_files(knowledge_dir: Path) -> tuple[list[str], list[dict]]:
    texts: list[str] = []
    metadatas: list[dict] = []

    for path in sorted(knowledge_dir.rglob("*.md")):
        content = path.read_text(encoding="utf-8").strip()
        if not content:
            continue
        rel = path.relative_to(knowledge_dir)
        category = rel.parts[0] if len(rel.parts) > 1 else "general"
        texts.append(content)
        metadatas.append(
            {
                "source": str(rel),
                "category": category,
                "filename": path.name,
            }
        )
    return texts, metadatas


def main() -> None:
    parser = argparse.ArgumentParser(description="构建心理咨询知识库")
    parser.add_argument("--reset", action="store_true", help="清空已有向量库后重建")
    args = parser.parse_args()

    settings = get_settings()
    knowledge_dir = settings.knowledge_path
    if not knowledge_dir.exists():
        print(f"知识目录不存在: {knowledge_dir}")
        sys.exit(1)

    texts, metadatas = load_knowledge_files(knowledge_dir)
    if not texts:
        print("未找到 .md 知识文件")
        sys.exit(1)

    store = VectorStore()
    if args.reset:
        print("清空向量库...")
        store.reset()

    before = store.count
    added = ingest_raw_documents(texts, metadatas, store=store)
    after = store.count
    print(f"处理文档: {len(texts)} 篇")
    print(f"新增分块: {added}")
    print(f"向量库总量: {after} (之前 {before})")
    print(f"持久化路径: {settings.chroma_path}")


if __name__ == "__main__":
    main()
