from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .agent import DemoAgent
from .metrics import AVAILABLE_METRICS, DETERMINISTIC_METRICS
from .models import EvalSample, SampleEvaluation


class EvaluationEngine:
    def __init__(self, metric_names: list[str], agent: DemoAgent | None = None) -> None:
        missing = [m for m in metric_names if m not in AVAILABLE_METRICS]
        if missing:
            raise ValueError(f"未知指标: {missing}")
        self.metric_names = metric_names
        self.agent = agent or DemoAgent()

    @staticmethod
    def load_samples(dataset_path: Path) -> list[EvalSample]:
        samples: list[EvalSample] = []
        with dataset_path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                raw = json.loads(line)
                samples.append(
                    EvalSample(
                        sample_id=str(raw.get("sample_id", idx)),
                        question=raw["question"],
                        reference_answer=raw.get("reference_answer"),
                        expected_tools=raw.get("expected_tools", []),
                        metadata=raw.get("metadata", {}),
                    )
                )
        return samples

    def evaluate(self, samples: list[EvalSample]) -> list[SampleEvaluation]:
        rows: list[SampleEvaluation] = []
        for sample in samples:
            run_result = self.agent.run(sample)
            scores = {
                metric_name: DETERMINISTIC_METRICS[metric_name].fn(sample, run_result)
                for metric_name in self.metric_names
                if metric_name in DETERMINISTIC_METRICS
            }
            rows.append(SampleEvaluation(sample=sample, run_result=run_result, metric_scores=scores))
        return rows

    @staticmethod
    def to_dataframe(rows: list[SampleEvaluation]) -> pd.DataFrame:
        records: list[dict] = []
        for row in rows:
            base = {
                "sample_id": row.sample.sample_id,
                "session_id": str(row.sample.metadata.get("session_id", row.sample.sample_id)),
                "question": row.sample.question,
                "answer": row.run_result.answer,
                "reference_answer": row.sample.reference_answer,
                "tools_used": ",".join(row.run_result.tools_used),
                "expected_tools": ",".join(row.sample.expected_tools),
                "latency_ms": row.run_result.latency_ms,
                "token_input": row.run_result.token_input,
                "token_output": row.run_result.token_output,
                "error": row.run_result.error or "",
            }
            base.update(row.metric_scores)
            records.append(base)
        return pd.DataFrame(records)
