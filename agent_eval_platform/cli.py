from __future__ import annotations

from datetime import datetime
from pathlib import Path
import time

import typer
from rich.console import Console
from rich.table import Table

from .evaluator import EvaluationEngine
from .metrics import AVAILABLE_METRICS, PHOENIX_LLM_METRICS
from .phoenix_llm_eval import LLMProviderConfig, apply_phoenix_llm_metrics
from .phoenix_platform import create_client, launch_phoenix, persist_results, publish_dataframe

app = typer.Typer(help="基于 Arize Phoenix 的 Agent 评测平台")
console = Console()


@app.command()
def metrics() -> None:
    table = Table(title="可选评测指标")
    table.add_column("指标名", style="cyan")
    table.add_column("说明", style="green")
    table.add_column("实现", style="magenta")
    for name, definition in AVAILABLE_METRICS.items():
        table.add_row(name, definition.description, definition.source)
    console.print(table)


@app.command()
def run(
    dataset: Path = typer.Option(..., exists=True, readable=True, help="JSONL 数据集文件路径"),
    metrics: str = typer.Option(
        "task_success,answer_relevance,tool_selection_accuracy,latency_score,cost_efficiency",
        help="逗号分隔的指标名列表",
    ),
    launch_ui: bool = typer.Option(True, help="是否启动 Phoenix 本地 UI"),
) -> None:
    metric_names = [item.strip() for item in metrics.split(",") if item.strip()]
    engine = EvaluationEngine(metric_names=metric_names)
    samples = engine.load_samples(dataset)
    rows = engine.evaluate(samples)
    df = engine.to_dataframe(rows)
    llm_metric_names = [name for name in metric_names if name in PHOENIX_LLM_METRICS]
    if llm_metric_names:
        try:
            provider_config = LLMProviderConfig.from_env()
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        df = apply_phoenix_llm_metrics(df=df, metric_names=llm_metric_names, config=provider_config)
    artifacts = persist_results(df, Path.cwd() / "eval_outputs")

    summary = Table(title="评测结果总览")
    summary.add_column("指标", style="cyan")
    summary.add_column("平均分", style="magenta")
    for metric in metric_names:
        score = float(df[metric].mean()) if metric in df.columns else 0.0
        summary.add_row(metric, f"{score:.4f}")
    console.print(summary)
    console.print(f"[green]报告已生成：[/green]{artifacts['csv']}")
    console.print(f"[green]报告已生成：[/green]{artifacts['json']}")
    console.print(f"[green]报告已生成：[/green]{artifacts['summary']}")

    if launch_ui:
        session = launch_phoenix()
        client = create_client()
        dataset_name = f"Agent_Evaluation_{datetime.now().strftime('%H%M%S')}"
        publish_dataframe(df=df, client=client, dataset_name=dataset_name)
        console.print(f"[green]已同步到 Datasets、Tracing、Evaluators：[/green]{dataset_name}")
        console.print(f"[bold blue]Phoenix UI 已启动：[/bold blue]{session.ui_url}")
        console.print("[yellow]按 Ctrl+C 结束进程。[/yellow]")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            console.print("[green]已退出 Phoenix UI。[/green]")


if __name__ == "__main__":
    app()
