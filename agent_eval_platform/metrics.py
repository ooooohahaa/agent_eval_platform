from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .models import AgentRunResult, EvalSample


MetricFn = Callable[[EvalSample, AgentRunResult], float]


def exact_match(sample: EvalSample, result: AgentRunResult) -> float:
    if not sample.reference_answer:
        return 0.0
    return 1.0 if sample.reference_answer.strip() == result.answer.strip() else 0.0


def tool_selection_accuracy(sample: EvalSample, result: AgentRunResult) -> float:
    expected = set(sample.expected_tools)
    actual = set(result.tools_used)
    if not expected:
        return 1.0
    return len(expected & actual) / len(expected)


def latency_score(_: EvalSample, result: AgentRunResult) -> float:
    if result.latency_ms <= 400:
        return 1.0
    if result.latency_ms >= 4000:
        return 0.0
    return max(0.0, 1.0 - (result.latency_ms - 400) / 3600)


def cost_efficiency(_: EvalSample, result: AgentRunResult) -> float:
    total_tokens = result.token_input + result.token_output
    if total_tokens <= 300:
        return 1.0
    if total_tokens >= 4000:
        return 0.0
    return max(0.0, 1.0 - (total_tokens - 300) / 3700)


@dataclass(frozen=True, slots=True)
class MetricDefinition:
    name: str
    description: str
    source: str
    fn: MetricFn | None = None


AVAILABLE_METRICS: dict[str, MetricDefinition] = {
    "task_success": MetricDefinition("task_success", "任务完成度（Phoenix LLM评测）", "phoenix_llm"),
    "answer_relevance": MetricDefinition("answer_relevance", "问题-回答相关度（Phoenix LLM评测）", "phoenix_llm"),
    "hallucination_risk": MetricDefinition("hallucination_risk", "低幻觉风险得分（Phoenix LLM评测）", "phoenix_llm"),
    "exact_match": MetricDefinition("exact_match", "答案精确匹配", "deterministic", exact_match),
    "tool_selection_accuracy": MetricDefinition("tool_selection_accuracy", "工具选择准确率", "deterministic", tool_selection_accuracy),
    "latency_score": MetricDefinition("latency_score", "时延得分", "deterministic", latency_score),
    "cost_efficiency": MetricDefinition("cost_efficiency", "token成本效率", "deterministic", cost_efficiency),
}

PHOENIX_LLM_METRICS: set[str] = {
    name for name, metric in AVAILABLE_METRICS.items() if metric.source == "phoenix_llm"
}

DETERMINISTIC_METRICS: dict[str, MetricDefinition] = {
    name: metric for name, metric in AVAILABLE_METRICS.items() if metric.source == "deterministic"
}
