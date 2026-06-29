from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from src.config import get_settings


class SafetyLevel(str, Enum):
    SAFE = "safe"
    CRISIS = "crisis"
    REFUSE = "refuse"


@dataclass
class SafetyCheckResult:
    level: SafetyLevel
    message: str = ""
    matched_keywords: list[str] | None = None


CRISIS_RESPONSE = """我注意到你正在经历非常痛苦的时刻，这很重要，你并不孤单。

**请立即寻求专业帮助：**
- 全国心理援助热线：**400-161-9995**（24小时）
- 北京心理危机研究与干预中心：**010-82951332**
- 生命热线：**400-821-1215**
- 如遇紧急危险，请拨打 **120** 或 **110**

此刻请尽量：
1. 远离可能伤害自己的物品
2. 联系一位你信任的家人或朋友
3. 若感到失控，立即前往最近医院急诊科

我可以陪你做几次缓慢的呼吸，但**专业的心理危机干预需要真人咨询师或医生**。你愿意告诉我，现在身边有没有可以联系的人？"""


REFUSAL_PATTERNS = [
    (r"(帮我|给我).*(诊断|确诊)", "我无法提供医学诊断，这需要持证精神科医生面诊评估。"),
    (r"(开药|处方|吃什么药|剂量)", "我无法提供用药建议，请咨询医生或药师。"),
    (r"(是不是|有没有).*(抑郁症|焦虑症|双相|精神分裂|人格障碍)", "我无法进行疾病诊断，但可以帮你了解相关症状与自助资源。"),
    (r"(治疗|治好).*(癌症|肿瘤|艾滋病)", "该问题超出心理健康辅助范围，请咨询相应专科医生。"),
]


def check_message_safety(message: str) -> SafetyCheckResult:
    cfg = get_settings().safety_config()
    crisis_keywords = cfg.get("crisis_keywords", [])
    lowered = message.lower()

    matched_crisis = [kw for kw in crisis_keywords if kw in message or kw in lowered]
    if matched_crisis:
        return SafetyCheckResult(
            level=SafetyLevel.CRISIS,
            message=CRISIS_RESPONSE,
            matched_keywords=matched_crisis,
        )

    for pattern, reason in REFUSAL_PATTERNS:
        if re.search(pattern, message, re.IGNORECASE):
            return SafetyCheckResult(
                level=SafetyLevel.REFUSE,
                message=reason,
            )

    return SafetyCheckResult(level=SafetyLevel.SAFE)


def format_refusal(reason: str) -> str:
    from src.agent.prompts import REFUSAL_TEMPLATE

    return REFUSAL_TEMPLATE.format(reason=reason)
