from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
import uuid

import pandas as pd


@dataclass(slots=True)
class SpanRecord:
    name: str
    span_kind: str
    trace_id: str
    span_id: str
    parent_id: str | None
    start_time: datetime
    end_time: datetime | None
    status_code: str
    status_message: str
    attributes: dict[str, str]


class RuntimeTracer:
    def __init__(self) -> None:
        self._records: list[SpanRecord] = []
        self._stack: ContextVar[tuple[SpanRecord, ...]] = ContextVar("runtime_trace_stack", default=())
        self._trace_id: ContextVar[str | None] = ContextVar("runtime_trace_id", default=None)

    @contextmanager
    def root_span(
        self,
        *,
        name: str,
        session_id: str,
        sample_id: str,
        input_value: str,
    ):
        trace_id = uuid.uuid4().hex
        token = self._trace_id.set(trace_id)
        attributes = {
            "metadata.session_id": session_id,
            "metadata.sample_id": sample_id,
            "input.value": input_value,
        }
        try:
            with self.span(name=name, span_kind="AGENT", attributes=attributes):
                yield
        finally:
            self._trace_id.reset(token)

    @contextmanager
    def span(
        self,
        *,
        name: str,
        span_kind: str = "CHAIN",
        attributes: dict[str, object] | None = None,
    ):
        trace_id = self._trace_id.get() or uuid.uuid4().hex
        stack = self._stack.get()
        parent_id = stack[-1].span_id if stack else None
        record = SpanRecord(
            name=name,
            span_kind=span_kind,
            trace_id=trace_id,
            span_id=uuid.uuid4().hex[:16],
            parent_id=parent_id,
            start_time=datetime.now(timezone.utc),
            end_time=None,
            status_code="OK",
            status_message="",
            attributes={k: str(v) for k, v in (attributes or {}).items()},
        )
        self._records.append(record)
        token = self._stack.set(stack + (record,))
        try:
            yield
        except Exception as exc:
            record.status_code = "ERROR"
            record.status_message = str(exc)
            raise
        finally:
            record.end_time = datetime.now(timezone.utc)
            self._stack.reset(token)

    def to_trace_dataframe(self) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for record in self._records:
            row: dict[str, object] = {
                "name": record.name,
                "context.trace_id": record.trace_id,
                "context.span_id": record.span_id,
                "parent_id": record.parent_id,
                "span_kind": record.span_kind,
                "start_time": record.start_time,
                "end_time": record.end_time or record.start_time,
                "status_code": record.status_code,
                "status_message": record.status_message,
            }
            for key, value in record.attributes.items():
                row[f"attributes.{key}"] = value
            rows.append(row)
        return pd.DataFrame(rows)
