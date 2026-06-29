from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"
    hf_endpoint: str = "https://hf-mirror.com"
    embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False
    chroma_persist_dir: str = "data/chroma_db"
    knowledge_dir: str = "data/knowledge"

    yaml_config: dict[str, Any] = Field(default_factory=dict, exclude=True)

    @property
    def chroma_path(self) -> Path:
        return PROJECT_ROOT / self.chroma_persist_dir

    @property
    def knowledge_path(self) -> Path:
        return PROJECT_ROOT / self.knowledge_dir

    def rag_config(self) -> dict[str, Any]:
        return self.yaml_config.get("rag", {})

    def agent_config(self) -> dict[str, Any]:
        return self.yaml_config.get("agent", {})

    def safety_config(self) -> dict[str, Any]:
        return self.yaml_config.get("safety", {})


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    yaml_path = PROJECT_ROOT / "config" / "settings.yaml"
    if yaml_path.exists():
        with yaml_path.open(encoding="utf-8") as f:
            settings.yaml_config = yaml.safe_load(f) or {}
    return settings
