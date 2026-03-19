from __future__ import annotations

from enum import StrEnum


class Intent(StrEnum):
    WEATHER = "weather"
    CALCULATION = "calculation"
    KNOWLEDGE_SEARCH = "knowledge_search"
    FOLLOW_UP = "follow_up"
    CHIT_CHAT = "chit_chat"


def detect_intent(text: str) -> Intent:
    normalized = text.strip().lower()
    if any(k in normalized for k in ("继续", "刚才", "上一个", "再详细", "细说", "补充")):
        return Intent.FOLLOW_UP
    if any(k in normalized for k in ("天气", "气温", "下雨", "晴天", "温度")):
        return Intent.WEATHER
    if any(k in normalized for k in ("计算", "+", "-", "*", "/", "乘", "除", "加", "减")):
        return Intent.CALCULATION
    if any(k in normalized for k in ("检索", "查询", "搜索", "查一下", "文档", "制度", "政策")):
        return Intent.KNOWLEDGE_SEARCH
    return Intent.CHIT_CHAT
