from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class EvalSample:
    sample_id: str
    question: str
    reference_answer: str | None = None
    expected_tools: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AgentRunResult:
    answer: str
    tools_used: list[str]
    latency_ms: float
    token_input: int
    token_output: int
    error: str | None = None


@dataclass(slots=True)
class SampleEvaluation:
    sample: EvalSample
    run_result: AgentRunResult
    metric_scores: dict[str, float]
