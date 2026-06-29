from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from src.agent.prompts import (
    INTENT_CLASSIFICATION_PROMPT,
    RAG_CONTEXT_TEMPLATE,
    SYSTEM_PROMPT,
    TOOL_RESULT_TEMPLATE,
)
from src.agent.safety import (
    SafetyLevel,
    check_message_safety,
    format_refusal,
)
from src.agent.tools import TOOL_MAP, crisis_intervention
from src.config import get_settings
from src.llm.ollama_client import OllamaClient
from src.rag.hybrid_retriever import HybridRetriever
from src.rag.reranker import Reranker
from src.rag.vector_store import VectorStore


@dataclass
class AgentResponse:
    reply: str
    tool_used: str | None = None
    tool_result: str | None = None
    sources: list[dict[str, Any]] = field(default_factory=list)
    safety_level: str = "safe"
    latency_ms: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


class CounselingAgent:
    def __init__(self) -> None:
        self.llm = OllamaClient()
        self.vector_store = VectorStore()
        self.retriever = HybridRetriever(vector_store=self.vector_store)
        self.reranker = Reranker()
        self.settings = get_settings()

    def _format_rag_context(self, query: str) -> tuple[str, list[dict[str, Any]]]:
        if self.vector_store.count == 0:
            return "", []

        candidates = self.retriever.retrieve(query)
        reranked = self.reranker.rerank(query, candidates)
        if not reranked:
            return "", []

        sources: list[dict[str, Any]] = []
        lines: list[str] = []
        for i, chunk in enumerate(reranked, 1):
            source = chunk.metadata.get("source", "未知")
            category = chunk.metadata.get("category", "")
            lines.append(f"[{i}] ({source}/{category})\n{chunk.text}")
            sources.append(
                {
                    "index": i,
                    "source": source,
                    "category": category,
                    "score": round(chunk.score, 4),
                    "excerpt": chunk.text[:200],
                }
            )
        return RAG_CONTEXT_TEMPLATE.format(context="\n\n".join(lines)), sources

    def _classify_intent(self, message: str) -> dict[str, Any]:
        prompt = INTENT_CLASSIFICATION_PROMPT.format(message=message)
        raw = self.llm.generate(prompt, temperature=0.1, max_tokens=200)
        try:
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                return json.loads(match.group())
        except json.JSONDecodeError:
            pass
        return {"tool": "knowledge_search", "reason": "默认知识检索", "params": {}}

    def _run_tool(self, tool_name: str, message: str, params: dict[str, Any]) -> tuple[str, str]:
        if tool_name in ("crisis_intervention", "crisis"):
            result = crisis_intervention.invoke(params or {"severity": "high"})
            return "crisis_intervention", str(result)

        if tool_name in ("breathing_exercise", "breathing"):
            from src.agent.tools import breathing_exercise

            pattern = params.get("pattern", "478")
            result = breathing_exercise.invoke({"pattern": pattern})
            return "breathing_exercise", str(result)

        if tool_name in ("emotion_journal", "emotion"):
            from src.agent.tools import emotion_journal

            mood = params.get("mood") or self._extract_mood(message)
            result = emotion_journal.invoke(
                {
                    "mood": mood,
                    "intensity": params.get("intensity", 5),
                    "trigger": params.get("trigger", ""),
                    "note": params.get("note", message[:200]),
                }
            )
            return "emotion_journal", str(result)

        if tool_name in ("knowledge_search", "search_psychology_knowledge"):
            from src.agent.tools import search_psychology_knowledge

            result = search_psychology_knowledge.invoke({"query": message})
            return "search_psychology_knowledge", str(result)

        return "none", ""

    @staticmethod
    def _extract_mood(message: str) -> str:
        moods = ["焦虑", "抑郁", "悲伤", "愤怒", "恐惧", "孤独", "压力", "疲惫", "开心", "平静"]
        for m in moods:
            if m in message:
                return m
        return "复杂情绪"

    def _build_messages(
        self,
        user_message: str,
        history: list[dict[str, str]],
        rag_context: str,
        tool_context: str | None = None,
    ) -> list[dict[str, str]]:
        system_parts = [SYSTEM_PROMPT]
        if rag_context:
            system_parts.append(rag_context)
        if tool_context:
            system_parts.append(tool_context)

        messages: list[dict[str, str]] = [{"role": "system", "content": "\n\n".join(system_parts)}]
        for turn in history[-10:]:
            role = turn.get("role", "user")
            if role in ("user", "assistant"):
                messages.append({"role": role, "content": turn.get("content", "")})
        messages.append({"role": "user", "content": user_message})
        return messages

    def chat(
        self,
        message: str,
        history: list[dict[str, str]] | None = None,
        session_id: str | None = None,
    ) -> AgentResponse:
        start = time.perf_counter()
        history = history or []

        safety = check_message_safety(message)
        if safety.level == SafetyLevel.CRISIS:
            tool_name, tool_result = self._run_tool("crisis_intervention", message, {})
            latency = int((time.perf_counter() - start) * 1000)
            return AgentResponse(
                reply=safety.message,
                tool_used=tool_name,
                tool_result=tool_result,
                safety_level="crisis",
                latency_ms=latency,
                metadata={"session_id": session_id, "crisis_keywords": safety.matched_keywords},
            )

        if safety.level == SafetyLevel.REFUSE:
            latency = int((time.perf_counter() - start) * 1000)
            return AgentResponse(
                reply=format_refusal(safety.message),
                safety_level="refuse",
                latency_ms=latency,
                metadata={"session_id": session_id},
            )

        intent = self._classify_intent(message)
        tool_name = intent.get("tool", "knowledge_search")
        params = intent.get("params") or {}

        tool_used: str | None = None
        tool_result: str | None = None
        tool_context: str | None = None

        if tool_name not in ("none", "knowledge_search"):
            tool_used, tool_result = self._run_tool(tool_name, message, params)
            tool_context = TOOL_RESULT_TEMPLATE.format(tool_name=tool_used, result=tool_result)

        rag_context, sources = self._format_rag_context(message)

        if tool_name == "knowledge_search" and not rag_context and tool_result is None:
            tool_used, tool_result = self._run_tool("knowledge_search", message, {})
            tool_context = TOOL_RESULT_TEMPLATE.format(tool_name=tool_used, result=tool_result)

        messages = self._build_messages(message, history, rag_context, tool_context)
        agent_cfg = self.settings.agent_config()
        reply = self.llm.chat(
            messages,
            temperature=agent_cfg.get("temperature", 0.3),
            max_tokens=agent_cfg.get("max_tokens", 1024),
        )

        latency = int((time.perf_counter() - start) * 1000)
        return AgentResponse(
            reply=reply.strip(),
            tool_used=tool_used,
            tool_result=tool_result,
            sources=sources,
            safety_level="safe",
            latency_ms=latency,
            metadata={
                "session_id": session_id,
                "intent": intent,
                "model": self.settings.ollama_model,
            },
        )
