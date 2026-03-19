from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import uuid

import pandas as pd
import phoenix as px
from phoenix.trace.span_evaluations import SpanEvaluations
from phoenix.trace.trace_dataset import TraceDataset

from .metrics import AVAILABLE_METRICS


@dataclass(slots=True)
class PhoenixSessionInfo:
    ui_url: str
    output_dir: Path


def launch_phoenix() -> PhoenixSessionInfo:
    import os
    os.environ["PHOENIX_HOST"] = "127.0.0.1"
    os.environ["PHOENIX_PORT"] = "6018"
    os.environ["PHOENIX_GRPC_HOST"] = "127.0.0.1"
    os.environ["PHOENIX_GRPC_PORT"] = "4322"
    session = px.launch_app()
    ui_url = session.url if session else "http://127.0.0.1:6018"
    return PhoenixSessionInfo(ui_url=ui_url, output_dir=Path.cwd() / "eval_outputs")


def create_client() -> px.Client:
    return px.Client(endpoint="http://127.0.0.1:6018")


def publish_dataframe(df: pd.DataFrame, client: px.Client, dataset_name: str) -> None:
    client.upload_dataset(dataset_name=dataset_name, dataframe=df)
    trace_df = _build_trace_dataframe(df=df, dataset_name=dataset_name)
    log_trace_dataframe(client=client, trace_df=trace_df, trace_name=dataset_name)
    for span_eval in _build_span_evaluations(df=df, trace_df=trace_df):
        client.log_evaluations(span_eval)


def log_trace_dataframe(client: px.Client, trace_df: pd.DataFrame, trace_name: str) -> None:
    if trace_df.empty:
        return
    client.log_traces(TraceDataset(trace_df, name=trace_name))


def _build_trace_dataframe(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    now = datetime.now(timezone.utc)
    rows: list[dict[str, object]] = []
    for idx, row in enumerate(df.to_dict(orient="records")):
        sample_id = str(row.get("sample_id", idx))
        session_id = str(row.get("session_id", sample_id))
        trace_id = uuid.uuid5(uuid.NAMESPACE_URL, f"{dataset_name}:{session_id}").hex
        span_id = uuid.uuid5(uuid.NAMESPACE_URL, f"{dataset_name}:{sample_id}").hex[:16]
        latency_ms = float(row.get("latency_ms", 0.0) or 0.0)
        latency_ms = max(1.0, latency_ms)
        start_time = now + timedelta(milliseconds=idx * 2)
        end_time = start_time + timedelta(milliseconds=latency_ms)
        status_code = "ERROR" if str(row.get("error", "")).strip() else "OK"
        rows.append(
            {
                "name": "agent.eval.sample",
                "context.trace_id": trace_id,
                "context.span_id": span_id,
                "span_kind": "EVALUATOR",
                "parent_id": None,
                "start_time": start_time,
                "end_time": end_time,
                "status_code": status_code,
                "status_message": str(row.get("error", "")),
                "attributes.input.value": str(row.get("question", "")),
                "attributes.output.value": str(row.get("answer", "")),
                "attributes.metadata.sample_id": sample_id,
                "attributes.metadata.session_id": session_id,
                "attributes.metadata.tools_used": str(row.get("tools_used", "")),
            }
        )
    return pd.DataFrame(rows)


def _build_span_evaluations(df: pd.DataFrame, trace_df: pd.DataFrame) -> list[SpanEvaluations]:
    span_ids = trace_df["context.span_id"].astype(str).tolist()
    metric_names = [name for name in AVAILABLE_METRICS if name in df.columns]
    evaluations: list[SpanEvaluations] = []
    for metric_name in metric_names:
        score_series = pd.to_numeric(df[metric_name], errors="coerce")
        eval_df = pd.DataFrame({"span_id": span_ids, "score": score_series.astype(float)})
        eval_df = eval_df.dropna(subset=["score"])
        if eval_df.empty:
            continue
        evaluations.append(SpanEvaluations(eval_name=metric_name, dataframe=eval_df))
    return evaluations


def persist_results(df: pd.DataFrame, output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_csv = output_dir / "evaluation_report.csv"
    report_json = output_dir / "evaluation_report.json"
    summary_json = output_dir / "evaluation_summary.json"
    df.to_csv(report_csv, index=False)
    df.to_json(report_json, orient="records", force_ascii=False, indent=2)
    summary = {
        "sample_count": int(len(df)),
        "metric_means": {
            col: float(df[col].mean())
            for col in df.columns
            if col not in {"sample_id", "question", "answer", "reference_answer", "tools_used", "expected_tools", "error"}
            and pd.api.types.is_numeric_dtype(df[col])
        },
    }
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"csv": report_csv, "json": report_json, "summary": summary_json}
