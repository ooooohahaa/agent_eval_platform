import time
from datetime import datetime
from pathlib import Path
import typer

from agent_eval_platform.evaluator import EvaluationEngine
from agent_eval_platform.phoenix_platform import create_client, launch_phoenix, log_trace_dataframe, persist_results, publish_dataframe
from agent_eval_platform.phoenix_llm_eval import apply_phoenix_llm_metrics, LLMProviderConfig
from agent_eval_platform.metrics import PHOENIX_LLM_METRICS

from agent_demo.agent import MultiTurnIntentToolAgent
from agent_demo.tracing import RuntimeTracer

app = typer.Typer()


@app.command()
def main(no_ui: bool = typer.Option(False, "--no-ui", help="仅运行评测，不启动 UI 服务")) -> None:
    """
    运行 Agent Demo 的评测流程。
    包括：运行 Agent -> 计算基础指标 -> (可选) 计算 LLM 指标 -> 生成报告 -> 启动可视化 UI。
    """
    # 1. 加载配置
    try:
        llm_config = LLMProviderConfig.from_env()
        has_llm = True
    except ValueError:
        print("未检测到 LLM 配置 (PHOENIX_EVAL_API_KEY)，跳过 LLM 评测指标。")
        has_llm = False
        llm_config = None

    # 2. 设置指标
    metrics = ["tool_selection_accuracy", "latency_score", "cost_efficiency", "exact_match"]
    if has_llm:
        metrics.extend(["task_success", "answer_relevance", "hallucination_risk"])

    # 3. 运行 Agent 并计算基础指标
    print("正在运行 Agent 并计算基础指标...")
    runtime_tracer = RuntimeTracer()
    engine = EvaluationEngine(metric_names=metrics, agent=MultiTurnIntentToolAgent(tracer=runtime_tracer))
    dataset = Path(__file__).parent / "datasets" / "multi_turn_eval.jsonl"
    samples = engine.load_samples(dataset)
    rows = engine.evaluate(samples)
    df = engine.to_dataframe(rows)
    runtime_trace_df = runtime_tracer.to_trace_dataframe()

    # 4. 运行 LLM 评测指标 (Phoenix)
    if has_llm and llm_config:
        print("正在运行 LLM 评测指标 (Phoenix)...")
        # 仅筛选 LLM 指标
        llm_metrics = [m for m in metrics if m in PHOENIX_LLM_METRICS]
        df = apply_phoenix_llm_metrics(df, llm_metrics, llm_config)

    # 5. 保存结果
    artifacts = persist_results(df, Path.cwd() / "eval_outputs" / "agent_demo")
    print("评测完成")
    print(f"CSV: {artifacts['csv']}")
    print(f"JSON: {artifacts['json']}")
    print(f"Summary: {artifacts['summary']}")

    # 6. 启动 Phoenix UI (如果未禁用)
    if not no_ui:
        print("正在启动 Phoenix UI...")
        session = launch_phoenix()

        client = create_client()
        try:
            dataset_name = f"Agent_Demo_Evaluation_{datetime.now().strftime('%H%M%S')}"
            publish_dataframe(df=df, client=client, dataset_name=dataset_name)
            log_trace_dataframe(client=client, trace_df=runtime_trace_df, trace_name=f"{dataset_name}_runtime")
            print(f"已成功将评测数据上传至 Phoenix UI 的 Datasets、Tracing 和 Evaluators (数据集名称: {dataset_name})。")
        except Exception as e:
            print(f"上传数据到 Phoenix UI 失败: {e}")

        print(f"Phoenix UI 已启动: {session.ui_url}")
        print("按 Ctrl+C 停止服务...")
        
        # 保持运行以便访问 UI
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("已停止")
    else:
        print("UI 启动已跳过 (--no-ui)")


if __name__ == "__main__":
    app()
