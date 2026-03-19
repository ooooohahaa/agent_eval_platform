from __future__ import annotations

import re


def weather_tool(query: str) -> str:
    return f"天气工具返回：已查询“{query}”，当前为晴，气温 26°C。"


def knowledge_retriever_tool(query: str) -> str:
    return f"知识检索工具返回：已检索“{query}”，命中 3 条制度文档。"


def calculator_tool(query: str) -> str:
    nums = re.findall(r"\d+", query)
    if len(nums) >= 2:
        a, b = int(nums[0]), int(nums[1])
        return f"计算工具返回：{a} * {b} = {a * b}"
    return f"计算工具返回：无法从“{query}”中解析可计算表达式。"
