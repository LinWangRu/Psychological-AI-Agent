from __future__ import annotations

from fastapi import APIRouter, HTTPException

from src import __version__
from src.agent.orchestrator import CounselingAgent
from src.api.schemas import ChatRequest, ChatResponse, HealthResponse, SourceInfo
from src.llm.ollama_client import OllamaClient
from src.rag.vector_store import VectorStore

router = APIRouter()
_agent: CounselingAgent | None = None


def get_agent() -> CounselingAgent:
    global _agent
    if _agent is None:
        _agent = CounselingAgent()
    return _agent


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    store = VectorStore()
    ollama = OllamaClient().health_check()
    status = "ok" if ollama.get("status") == "ok" else "degraded"
    return HealthResponse(
        status=status,
        version=__version__,
        knowledge_chunks=store.count,
        ollama=ollama,
    )


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    try:
        agent = get_agent()
        history = [{"role": m.role, "content": m.content} for m in req.history]
        result = agent.chat(req.message, history=history, session_id=req.session_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent error: {exc}") from exc

    return ChatResponse(
        reply=result.reply,
        tool_used=result.tool_used,
        tool_result=result.tool_result,
        sources=[SourceInfo(**s) for s in result.sources],
        safety_level=result.safety_level,
        latency_ms=result.latency_ms,
        metadata=result.metadata,
    )
