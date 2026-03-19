from __future__ import annotations

import time
from dataclasses import dataclass
from random import randint

from .models import AgentRunResult, EvalSample


@dataclass(slots=True)
class DemoAgent:
    name: str = "demo-agent"

    def run(self, sample: EvalSample) -> AgentRunResult:
        start = time.perf_counter()
        answer = f"问题：{sample.question}\n回答：这是用于评测流程演示的答案。"
        tools_used = ["retriever"] if "检索" in sample.question else ["calculator"]
        if "天气" in sample.question:
            tools_used = ["web_search"]
        latency_ms = (time.perf_counter() - start) * 1000 + randint(50, 200)
        token_input = max(10, len(sample.question) // 2)
        token_output = max(20, len(answer) // 2)
        return AgentRunResult(
            answer=answer,
            tools_used=tools_used,
            latency_ms=latency_ms,
            token_input=token_input,
            token_output=token_output,
            error=None,
        )
