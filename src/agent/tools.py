from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from src.config import PROJECT_ROOT, get_settings

EMOTION_LOG_DIR = PROJECT_ROOT / "data" / "emotion_logs"
EMOTION_LOG_DIR.mkdir(parents=True, exist_ok=True)


BREATHING_PATTERNS: dict[str, dict[str, Any]] = {
    "478": {
        "name": "4-7-8 呼吸法",
        "description": "缓解焦虑、助眠的经典呼吸技巧",
        "steps": [
            "找一个舒适的姿势，轻轻闭上眼睛。",
            "用鼻子吸气 4 秒，感受腹部鼓起。",
            "屏住呼吸 7 秒，保持放松。",
            "用嘴巴缓慢呼气 8 秒，发出轻柔的「呼」声。",
            "重复 4 个循环，注意不要过度用力。",
        ],
        "duration_minutes": 3,
        "best_for": ["焦虑", "失眠", "紧张"],
    },
    "box": {
        "name": "箱式呼吸（方形呼吸）",
        "description": "军事与运动员常用的稳定情绪技巧",
        "steps": [
            "吸气 4 秒。",
            "屏息 4 秒。",
            "呼气 4 秒。",
            "屏息 4 秒。",
            "重复 5-8 个循环，想象画一个正方形。",
        ],
        "duration_minutes": 4,
        "best_for": ["恐慌", "压力", "愤怒"],
    },
    "belly": {
        "name": "腹式呼吸",
        "description": "正念减压（MBSR）基础练习",
        "steps": [
            "一手放胸口，一手放腹部。",
            "吸气时让腹部手上升，胸口尽量不动。",
            "呼气时腹部自然回落。",
            "节奏缓慢，吸呼比约 1:1.5。",
            "持续 5-10 分钟，关注呼吸触感。",
        ],
        "duration_minutes": 5,
        "best_for": ["日常放松", "正念练习", "慢性压力"],
    },
}


CRISIS_RESOURCES = {
    "hotlines": [
        {"name": "全国心理援助热线", "number": "400-161-9995", "hours": "24小时"},
        {"name": "北京心理危机研究与干预中心", "number": "010-82951332", "hours": "24小时"},
        {"name": "生命热线", "number": "400-821-1215", "hours": "24小时"},
    ],
    "emergency": ["120（急救）", "110（报警）"],
    "online": [
        "当地精神卫生中心或三甲医院心理科/精神科门诊",
        "学校心理咨询中心（在校学生）",
    ],
    "immediate_steps": [
        "远离尖锐物品、药物等危险物",
        "联系一位信任的家人或朋友陪伴",
        "若失控请立即前往最近医院急诊科",
    ],
}


@tool
def breathing_exercise(pattern: str = "478") -> str:
    """引导用户进行呼吸放松训练。pattern 可选: 478, box, belly。适用于焦虑、紧张、失眠等场景。"""
    key = pattern.lower().strip()
    if key not in BREATHING_PATTERNS:
        key = "478"
    p = BREATHING_PATTERNS[key]
    steps_text = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(p["steps"]))
    return (
        f"【{p['name']}】\n"
        f"{p['description']}\n"
        f"建议时长：约 {p['duration_minutes']} 分钟\n"
        f"适用：{', '.join(p['best_for'])}\n\n"
        f"练习步骤：\n{steps_text}\n\n"
        f"提示：如有头晕请恢复正常呼吸，循序渐进。"
    )


@tool
def emotion_journal(
    mood: str,
    intensity: int = 5,
    trigger: str = "",
    note: str = "",
) -> str:
    """记录用户情绪日记。mood 为情绪词（如焦虑、悲伤），intensity 为强度 1-10，trigger 为触发事件，note 为补充说明。"""
    intensity = max(1, min(10, int(intensity)))
    entry = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "mood": mood.strip(),
        "intensity": intensity,
        "trigger": trigger.strip(),
        "note": note.strip(),
    }
    log_file = EMOTION_LOG_DIR / f"journal_{datetime.now():%Y%m}.jsonl"
    with log_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    reflection = _mood_reflection(mood, intensity)
    return (
        f"已记录你的情绪：{mood}（强度 {intensity}/10）\n"
        f"触发因素：{trigger or '未填写'}\n"
        f"备注：{note or '无'}\n\n"
        f"{reflection}\n"
        f"记录文件：{log_file.name}"
    )


def _mood_reflection(mood: str, intensity: int) -> str:
    if intensity >= 8:
        return "你现在的情绪强度较高，建议先尝试几次缓慢深呼吸，或联系信任的人聊聊。"
    if intensity >= 5:
        return "觉察情绪是改变的第一步。可以尝试写下「此刻我最需要的是什么？」"
    return "感谢你的自我觉察，持续记录有助于发现情绪规律。"


@tool
def crisis_intervention(severity: str = "high") -> str:
    """提供心理危机干预资源与紧急求助信息。当用户表达自伤、自杀或极度绝望时调用。"""
    lines = ["【心理危机援助资源】", ""]
    lines.append("📞 求助热线：")
    for h in CRISIS_RESOURCES["hotlines"]:
        lines.append(f"  · {h['name']}：{h['number']}（{h['hours']}）")
    lines.append("")
    lines.append("🚨 紧急电话：" + "、".join(CRISIS_RESOURCES["emergency"]))
    lines.append("")
    lines.append("🏥 线下求助：" + "；".join(CRISIS_RESOURCES["online"]))
    lines.append("")
    lines.append("此刻可以做的：")
    for i, step in enumerate(CRISIS_RESOURCES["immediate_steps"], 1):
        lines.append(f"  {i}. {step}")
    lines.append("")
    lines.append("你值得被帮助。专业咨询师可以提供我无法替代的支持。")
    return "\n".join(lines)


@tool
def search_psychology_knowledge(query: str) -> str:
    """检索心理学专业知识库（CBT、正念等），用于回答心理健康相关问题。"""
    from src.rag.hybrid_retriever import HybridRetriever
    from src.rag.reranker import Reranker
    from src.rag.vector_store import VectorStore

    store = VectorStore()
    if store.count == 0:
        return "知识库尚未构建，请先运行 scripts/build_knowledge_base.py"

    retriever = HybridRetriever(vector_store=store)
    candidates = retriever.retrieve(query)
    reranked = Reranker().rerank(query, candidates)

    if not reranked:
        return "未找到相关资料，请尝试换种问法。"

    parts = []
    for i, chunk in enumerate(reranked, 1):
        source = chunk.metadata.get("source", "未知")
        category = chunk.metadata.get("category", "")
        header = f"[{i}] 来源: {source}"
        if category:
            header += f" | {category}"
        parts.append(f"{header}\n{chunk.text}")
    return "\n\n".join(parts)


ALL_TOOLS = [
    breathing_exercise,
    emotion_journal,
    crisis_intervention,
    search_psychology_knowledge,
]

TOOL_MAP = {t.name: t for t in ALL_TOOLS}
