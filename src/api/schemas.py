from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    history: list[ChatMessage] = Field(default_factory=list)
    session_id: str | None = None


class SourceInfo(BaseModel):
    index: int
    source: str
    category: str = ""
    score: float = 0.0
    excerpt: str = ""


class ChatResponse(BaseModel):
    reply: str
    tool_used: str | None = None
    tool_result: str | None = None
    sources: list[SourceInfo] = Field(default_factory=list)
    safety_level: str = "safe"
    latency_ms: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str
    version: str
    knowledge_chunks: int = 0
    ollama: dict[str, Any] = Field(default_factory=dict)
