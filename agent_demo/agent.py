from __future__ import annotations

import time
from dataclasses import dataclass, field
from random import randint

from agent_eval_platform.models import AgentRunResult, EvalSample

from .intents import Intent, detect_intent
from .tracing import RuntimeTracer
from .tools import calculator_tool, knowledge_retriever_tool, weather_tool


@dataclass(slots=True)
class DialogueTurn:
    user: str
    assistant: str
    intent: str
    tool_used: str | None


@dataclass(slots=True)
class MultiTurnIntentToolAgent:
    name: str = "multi-turn-intent-tool-agent"
    max_history_turns: int = 6
    sessions: dict[str, list[DialogueTurn]] = field(default_factory=dict)
    tracer: RuntimeTracer | None = None

    def _session_id(self, sample: EvalSample) -> str:
        raw = sample.metadata.get("session_id", "")
        return str(raw).strip() or f"default-{sample.sample_id}"

    def _pick_tool(self, intent: Intent, text: str, history: list[DialogueTurn]) -> tuple[str | None, str]:
        if intent == Intent.WEATHER:
            return self._call_tool("weather_tool", weather_tool, text)
        if intent == Intent.CALCULATION:
            return self._call_tool("calculator_tool", calculator_tool, text)
        if intent == Intent.KNOWLEDGE_SEARCH:
            return self._call_tool("knowledge_retriever_tool", knowledge_retriever_tool, text)
        if intent == Intent.FOLLOW_UP:
            if history:
                last = history[-1]
                if last.tool_used == "weather_tool":
                    return self._call_tool("weather_tool", weather_tool, text)
                if last.tool_used == "calculator_tool":
                    return self._call_tool("calculator_tool", calculator_tool, text)
                if last.tool_used == "knowledge_retriever_tool":
                    return self._call_tool("knowledge_retriever_tool", knowledge_retriever_tool, text)
            return None, "这是延续问题，但当前没有可复用的前文工具结果。"
        return None, "这是闲聊意图，无需调用工具。"

    def _call_tool(self, tool_name: str, tool_fn, text: str) -> tuple[str, str]:
        if self.tracer:
            with self.tracer.span(
                name=f"tool.{tool_name}",
                span_kind="TOOL",
                attributes={"input.value": text, "metadata.tool_name": tool_name},
            ):
                output = tool_fn(text)
        else:
            output = tool_fn(text)
        return tool_name, output

    def run(self, sample: EvalSample) -> AgentRunResult:
        session_id = self._session_id(sample)
        if self.tracer:
            with self.tracer.root_span(
                name="agent.run",
                session_id=session_id,
                sample_id=sample.sample_id,
                input_value=sample.question,
            ):
                return self._run_single_sample(sample)
        return self._run_single_sample(sample)

    def _run_single_sample(self, sample: EvalSample) -> AgentRunResult:
        start = time.perf_counter()
        session_id = self._session_id(sample)
        history = self.sessions.setdefault(session_id, [])
        if self.tracer:
            with self.tracer.span(name="agent.detect_intent", attributes={"input.value": sample.question}):
                intent = detect_intent(sample.question)
        else:
            intent = detect_intent(sample.question)
        tool_used, tool_output = self._pick_tool(intent, sample.question, history)
        if self.tracer:
            with self.tracer.span(name="agent.compose_answer", attributes={"metadata.intent": intent.value}):
                context_hint = ""
                if history:
                    context_hint = f" 上一轮意图为 {history[-1].intent}。"
                answer = (
                    f"会话:{session_id}\n"
                    f"识别意图:{intent.value}\n"
                    f"工具输出:{tool_output}\n"
                    f"回复:已基于当前问题完成处理。{context_hint}"
                )
        else:
            context_hint = ""
            if history:
                context_hint = f" 上一轮意图为 {history[-1].intent}。"
            answer = (
                f"会话:{session_id}\n"
                f"识别意图:{intent.value}\n"
                f"工具输出:{tool_output}\n"
                f"回复:已基于当前问题完成处理。{context_hint}"
            )
        history.append(DialogueTurn(user=sample.question, assistant=answer, intent=intent.value, tool_used=tool_used))
        self.sessions[session_id] = history[-self.max_history_turns :]
        latency_ms = (time.perf_counter() - start) * 1000 + randint(40, 120)
        token_input = max(12, len(sample.question) // 2)
        token_output = max(24, len(answer) // 2)
        return AgentRunResult(
            answer=answer,
            tools_used=[tool_used] if tool_used else [],
            latency_ms=latency_ms,
            token_input=token_input,
            token_output=token_output,
            error=None,
        )
