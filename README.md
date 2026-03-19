# Arize Phoenix 学习项目：Agent 评测平台与链路追踪演示

这是一个专门用于学习和实践 [Arize Phoenix](https://phoenix.arize.com/) 的本地实战项目。本项目由两个核心模块构成：一个功能完整的 **本地 Agent 评测平台 (`agent_eval_platform`)**，以及一个用于演示 **真实 Agent 链路追踪 (`agent_demo`)** 的应用实例。

通过本项目，你可以学习到如何利用 Phoenix 强大的 LLM 评测功能和 Trace（链路追踪）功能，对 AI Agent 的运行过程进行白盒化监控与结构化评估。

## 🌟 核心模块介绍

### 模块一：评测平台 (`agent_eval_platform`)
基于 `arize-phoenix` 构建的标准评测脚手架。
- **丰富的评测指标**：
  - **Phoenix LLM 评测**：`task_success`（任务完成度）、`answer_relevance`（回答相关度）、`hallucination_risk`（低幻觉风险得分）。
  - **规则类评测**：`tool_selection_accuracy`（工具选择准确率）、`latency_score`（时延得分）、`cost_efficiency`（成本效率）、`exact_match`（精确匹配）。
- **灵活的数据接入**：支持 JSONL 格式数据集，自动生成 CSV/JSON 格式的评估报告与汇总信息。
- **一键可视化**：可直接在本地启动 Phoenix UI，在图形界面中查看评测明细。

### 模块二：Agent 演示与追踪 (`agent_demo`)
内置了一个具有意图识别、工具调用能力的多轮对话 Agent，演示了如何将 Phoenix 侵入性极低地集成到现有业务代码中。
- **最小侵入式 Tracing**：通过 Python 上下文管理器 (`ContextVar`) 自动维护 Trace ID 和 Span ID 树状结构，避免了在每一层业务代码中手动传递 ID。
- **关键节点监控**：演示了如何对 Agent 的工具调用、意图识别、结果组装等核心节点打点（Span）。
- **双重视图上传**：运行评测时，不仅上传最终的评测打分视图，还会同步上传运行时的完整链路（Runtime Trace），让 Agent 的"思考过程"在 Phoenix 中一览无余。

---

## 🚀 安装指南

项目使用 `uv` 进行依赖管理：

```bash
uv sync
```

---

## 📖 模块一：运行评测平台

### 1. 配置 LLM 评测 API

如果你需要运行依赖大模型的评测指标（如 `task_success`, `answer_relevance`, `hallucination_risk`），需要配置模型 API。项目支持原生 OpenAI 或任何兼容 OpenAI 接口的第三方供应商。

1. 项目中包含一个 `.env.example` 模板文件。
2. 将其复制为 `.env` 文件。
3. 填入你的模型供应商配置：

```env
# 你的第三方供应商API Key (必填)
PHOENIX_EVAL_API_KEY="sk-your-api-key"

# 供应商模型名 (必填)
PHOENIX_EVAL_MODEL="gpt-4o"

# OpenAI兼容的接口地址 (选填，第三方必填)
PHOENIX_EVAL_BASE_URL="https://api.your-provider.com/v1"

# 并发请求数 (选填，默认: 4)
PHOENIX_EVAL_CONCURRENCY="4"
```
*(注意：如果只跑规则类指标，则无需配置上述环境变量)*

### 2. 查看与运行评测

**查看可选的评测指标：**
```bash
uv run agent-eval metrics
```

**运行综合评测（包含 LLM 指标与规则指标）并启动 UI：**
```bash
uv run agent-eval run \
  --dataset datasets/demo_eval.jsonl \
  --metrics task_success,answer_relevance,hallucination_risk,tool_selection_accuracy,latency_score,cost_efficiency \
  --launch-ui
```

**仅运行规则指标（无需 LLM API）：**
```bash
uv run agent-eval run \
  --dataset datasets/demo_eval.jsonl \
  --metrics tool_selection_accuracy,latency_score,cost_efficiency,exact_match \
  --no-launch-ui
```

运行完成后，可以在 `eval_outputs/` 目录下找到生成的报告（CSV/JSON 格式）。

---

## 🕵️‍♂️ 模块二：运行 Agent 演示与链路追踪

想了解如何对真实的 Agent 运行全流程进行白盒观测，可以直接运行 `agent_demo`。

### 1. 运行 Demo 评测

```bash
uv run python -m agent_demo.run_eval
```

### 2. 在 Phoenix UI 中观测

Demo 运行完毕后，会自动在浏览器打开 Phoenix 界面。你会在数据集中看到两类关键的 Tracing 数据：

1. **评测汇总视图 (`Agent_Demo_Evaluation_<时间戳>`)**：
   - 包含了对数据集每一行测试用例的评测打分（例如：是否成功调用了期望的工具、耗时得分等）。
2. **运行时调用链视图 (`Agent_Demo_Evaluation_<时间戳>_runtime`)**：
   - 记录了 Agent 处理该问题的完整生命周期。
   - 点开任意一条 Trace，你可以清晰地看到类似如下的 Span 树：
     - `AGENT: intent_recognition` (意图识别)
     - `TOOL: tool.retriever` (工具调用详情与出入参)
     - `AGENT: assemble_answer` (组装最终回答)

这正是 Phoenix 最核心的价值：**不仅告诉你最终结果是对是错，还能让你通过 Trace 树清楚地定位到是哪一步的工具调用或大模型思考出了问题。**

---

## 📝 数据集格式要求

如果你想接入自己的评测数据，请准备如下格式的 JSONL 文件（每行一个 JSON 对象）：

```json
{
  "sample_id": "1",
  "question": "问题内容",
  "reference_answer": "参考答案(用于exact_match或task_success比对)",
  "expected_tools": ["retriever", "calculator"]
}
```