from __future__ import annotations

from dataclasses import dataclass
import os

import pandas as pd
from dotenv import load_dotenv
from phoenix.evals import (
    HALLUCINATION_PROMPT_TEMPLATE,
    OpenAIModel,
    QA_PROMPT_TEMPLATE,
    RAG_RELEVANCY_PROMPT_TEMPLATE,
    llm_classify,
)


@dataclass(frozen=True, slots=True)
class LLMProviderConfig:
    api_key: str
    base_url: str | None
    model: str
    concurrency: int

    @classmethod
    def from_env(cls) -> "LLMProviderConfig":
        """从环境变量或 .env 文件中读取配置"""
        load_dotenv()

        api_key = os.getenv("PHOENIX_EVAL_API_KEY", "").strip()
        model = os.getenv("PHOENIX_EVAL_MODEL", "").strip()
        base_url = os.getenv("PHOENIX_EVAL_BASE_URL", "").strip() or None
        concurrency_raw = os.getenv("PHOENIX_EVAL_CONCURRENCY", "4").strip()
        if not api_key:
            raise ValueError("缺少环境变量 PHOENIX_EVAL_API_KEY")
        if not model:
            raise ValueError("缺少环境变量 PHOENIX_EVAL_MODEL")
        concurrency = int(concurrency_raw) if concurrency_raw else 4
        return cls(api_key=api_key, base_url=base_url, model=model, concurrency=max(1, concurrency))


def _build_model(config: LLMProviderConfig) -> OpenAIModel:
    return OpenAIModel(
        api_key=config.api_key,
        base_url=config.base_url,
        model=config.model,
        temperature=0.0,
        default_concurrency=config.concurrency,
    )


def _map_score(series: pd.Series, mapping: dict[str, float]) -> pd.Series:
    return series.astype(str).str.lower().map(mapping).fillna(0.0)


def _run_relevance(df: pd.DataFrame, model: OpenAIModel) -> pd.DataFrame:
    input_df = pd.DataFrame(
        {
            "input": df["question"].fillna(""),
            "reference": df["answer"].fillna(""),
        }
    )
    result = llm_classify(
        data=input_df,
        model=model,
        template=RAG_RELEVANCY_PROMPT_TEMPLATE,
        rails=list(RAG_RELEVANCY_PROMPT_TEMPLATE.rails),
        provide_explanation=True,
        include_exceptions=True,
        exit_on_error=False,
    )
    result = result.rename(
        columns={
            "label": "answer_relevance_label",
            "explanation": "answer_relevance_explanation",
        }
    )
    result["answer_relevance"] = _map_score(
        result["answer_relevance_label"],
        {"relevant": 1.0, "unrelated": 0.0},
    )
    return result


def _run_task_success(df: pd.DataFrame, model: OpenAIModel) -> pd.DataFrame:
    result = pd.DataFrame(index=df.index)
    mask = df["reference_answer"].fillna("").astype(str).str.strip().ne("")
    result["task_success_label"] = "not_evaluated"
    result["task_success_explanation"] = "缺少reference_answer"
    result["task_success"] = 0.0
    if mask.any():
        input_df = pd.DataFrame(
            {
                "input": df.loc[mask, "question"].fillna(""),
                "reference": df.loc[mask, "reference_answer"].fillna(""),
                "output": df.loc[mask, "answer"].fillna(""),
            },
            index=df.loc[mask].index,
        )
        eval_df = llm_classify(
            data=input_df,
            model=model,
            template=QA_PROMPT_TEMPLATE,
            rails=list(QA_PROMPT_TEMPLATE.rails),
            provide_explanation=True,
            include_exceptions=True,
            exit_on_error=False,
        )
        eval_df = eval_df.rename(
            columns={
                "label": "task_success_label",
                "explanation": "task_success_explanation",
            }
        )
        eval_df["task_success"] = _map_score(
            eval_df["task_success_label"],
            {"correct": 1.0, "incorrect": 0.0},
        )
        for col in ("task_success_label", "task_success_explanation", "task_success"):
            result.loc[mask, col] = eval_df[col]
    return result


def _run_hallucination(df: pd.DataFrame, model: OpenAIModel) -> pd.DataFrame:
    result = pd.DataFrame(index=df.index)
    mask = df["reference_answer"].fillna("").astype(str).str.strip().ne("")
    result["hallucination_risk_label"] = "not_evaluated"
    result["hallucination_risk_explanation"] = "缺少reference_answer"
    result["hallucination_risk"] = 0.5
    if mask.any():
        input_df = pd.DataFrame(
            {
                "input": df.loc[mask, "question"].fillna(""),
                "reference": df.loc[mask, "reference_answer"].fillna(""),
                "output": df.loc[mask, "answer"].fillna(""),
            },
            index=df.loc[mask].index,
        )
        eval_df = llm_classify(
            data=input_df,
            model=model,
            template=HALLUCINATION_PROMPT_TEMPLATE,
            rails=list(HALLUCINATION_PROMPT_TEMPLATE.rails),
            provide_explanation=True,
            include_exceptions=True,
            exit_on_error=False,
        )
        eval_df = eval_df.rename(
            columns={
                "label": "hallucination_risk_label",
                "explanation": "hallucination_risk_explanation",
            }
        )
        eval_df["hallucination_risk"] = _map_score(
            eval_df["hallucination_risk_label"],
            {"factual": 1.0, "hallucinated": 0.0},
        )
        for col in ("hallucination_risk_label", "hallucination_risk_explanation", "hallucination_risk"):
            result.loc[mask, col] = eval_df[col]
    return result


def apply_phoenix_llm_metrics(
    df: pd.DataFrame,
    metric_names: list[str],
    config: LLMProviderConfig,
) -> pd.DataFrame:
    model = _build_model(config)
    scored = df.copy()
    if "answer_relevance" in metric_names:
        relevance_df = _run_relevance(scored, model)
        for column in relevance_df.columns:
            scored[column] = relevance_df[column]
    if "task_success" in metric_names:
        success_df = _run_task_success(scored, model)
        for column in success_df.columns:
            scored[column] = success_df[column]
    if "hallucination_risk" in metric_names:
        hallucination_df = _run_hallucination(scored, model)
        for column in hallucination_df.columns:
            scored[column] = hallucination_df[column]
    return scored
