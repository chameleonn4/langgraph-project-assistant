# LangGraph 本地项目学习助手

这是一个面向代码库深度精读、主动认知检验与组会讲解的 LangGraph 全栈项目。
- `main.py` 用最小单节点图展示 `State`、节点与状态更新；
- `llm_demo.py` 提供本地只读 MCP 工具调用、缺口驱动多轮检索、引用审计、SQLite 会话 Checkpoint、滚动摘要、长期记忆与固定间隔网关重试；
- `web_app.py` 配合 `repo_map.py`、`learning_engine.py`、`interview_engine.py` 与 React 前端组成**本机单用户项目学习工作台**，围绕任意本地代码仓库提供「引导式学习 + 自由源码问答 + 项目深挖面试演练 + 可审计认知账本」闭环。

详细的四大工程支柱与 M1–M4 全栈架构说明见 [ARCHITECTURE.md](ARCHITECTURE.md)，版本演进记录见 [RELEASE_NOTES.md](RELEASE_NOTES.md)。

## 项目结构

```text
main.py                  最小 StateGraph 教学示例
llm_demo.py              完整问答图、引用审计器、固定间隔网关重试与 CLI 入口
web_app.py               本机 FastAPI 工作台服务、四层 SQLite 注册表与 SSE 流式接口
repo_map.py              AST/导入符号依赖图、双模 Personalized PageRank、符号门禁与智能锚点自愈
learning_engine.py       前置 Hidden Rubric 出题器与有界费曼追问验证状态机（M3）
interview_probes.py      六大工程切面探针矩阵与初/高级评估量表（M4）
interview_engine.py      本地源码事实 × 岗位 JD 偏置双源正交面试状态机与三维复盘报告（M4）
memory.py                长期记忆存储（支持检索、CRUD 与软删除；向量按模型标记，换模型自动重算）
project_docs.py          只读 MCP 项目资料搜索、读取、源码切片与安全目录边界
repo_search.py           多语言 AST/符号分块、BM25 索引与 BM25 × 向量 RRF + Rerank 混合代码检索
retrieval_models.py      硅基流动 bge-m3 Embedding 与 bge-reranker-v2-m3 Rerank 客户端（限流退避重试）
request_budget.py        成对工具历史保护的模型请求上下文预算裁剪模块
experiments/swe_qa_pro/  SWE-QA-Pro 检索对照实验代码
  prepare.py             准备固定版本的问题集、源码快照和官方评分提示词
  runner.py              运行、评分和配对比较检索实验
  local_rag.py           本地 Qwen 向量检索与重排实验
  local_embedding.py     实验专用的本地 SentenceTransformers Embedding 加载器（应用本身不使用）
  io.py                  实验 JSONL 读写校验
  retry.py               实验模型请求错误分类与重试
  trace.py               记录实验模型请求与响应诊断
frontend/                React 19 / TypeScript / Vite 本地工作台界面与组件测试
  src/components/        Sidebar、LearningWorkbench、PracticeCard、ConversationPane、
                         EvidenceInspector（支持拖拽拉宽与增高）、MasteryDrawer、MemoryDrawer、InterviewPane
tests/app/
  test_llm_demo.py       助手状态图、记忆、MCP 和会话持久化测试
  test_web_app.py        本机 Web API 访问边界、工作区和会话重跑测试
  test_learning_workbench.py  M1–M4 全栈机制、混合代码检索、重试与断流恢复离线测试
tests/shared/
  test_repo_search.py    项目源码分块、检索和证据预算测试
  test_request_budget.py 模型请求上下文预算测试
tests/swe_qa_pro/        基准数据准备、实验运行、本地 RAG、JSONL、重试与诊断测试
README.md                安装、运行、工作台能力、开发约束与实验说明
ARCHITECTURE.md          全栈四大工程支柱与 M1–M4 架构验收文档
RELEASE_NOTES.md         版本变更记录与验证边界
.env.example             无密钥环境变量配置模板
requirements.txt         Python 依赖范围
```

运行时生成的 `memory/`、模型缓存 `models/`、`benchmark_data/`、虚拟环境、前端依赖和构建目录均由 `.gitignore` 排除；工作区源码扫描同样自动排除上述非项目目录与 `.gitignore` 忽略目录，避免实验快照或构建产物污染项目分析。

## 核心工作台能力概览

1. **引导式学习（M2 + M3）**：
   - **零幻觉浅层架构图**：基于 AST / 模块导入关系构建有向依赖图，通过无偏 PageRank 识别零入度系统入口与核心枢纽模块，并经符号表门禁（Symbol-Table Gate）拦截幻觉路径。
   - **防漂移 CodeTour 分步导览**：支持「了解项目全貌 / 追踪一个功能 / 深入一个概念」，使用带种子偏置的 Personalized PageRank 切出最小调用子图；每步绑定 `SmartAnchor(path, symbol, start_line, end_line, content_hash)`，代码行号平移时自动自愈重定位，函数逻辑重构时显式标记「代码已演进」。
   - **边读边练与认知掌握账本**：服务端先基于真实源码锁定前端不可见的 `HiddenRubric`，提供两级防剧透代码线索、最多 2 轮有界追问与概念混淆归因；评估结果写入关系型掌握账本（支持查看依据、检测代码漂移与手动覆盖纠错）。
2. **源码优先自由问答与诚实引用审计（M1）**：
   - **多语言混合代码检索**：在 Python AST、Markdown、YAML 分块基础上扩展 TypeScript/JavaScript/Go/Rust/Java/C++ 符号分块，融合 SQLite FTS5 BM25 与硅基流动 `BAAI/bge-m3` 稠密向量（本地缓存）做 RRF 排序，再用 `BAAI/bge-reranker-v2-m3` 对前 40 个候选重排，优先保障源码槽位并限制单文件首轮霸榜（`max_per_file_first_pass = 3`）。
   - **后置三态引用审计与全链路兜底输出**：纯代码核验回答中的 `[EVIDENCE:<id>]`（区分 `LOCATED` 可定位、`TRUNCATED_SOURCE` 预算截断提示、`UNGROUNDED_ID` 幻觉剥离）；开启 `guarantee_output=True` 与中断会话自动恢复，任何网关波动下均保证返回可读的源码依据总结。
   - **可调节代码核查栏**：右侧代码依据与原文件上下文窗口支持鼠标拖拽左边界自由拉宽、一键宽屏切换与窗口增高。
3. **双源正交项目深挖面试演练（M4）**：
   - **本地源码事实 × 工程探针矩阵**：内置并发锁边界、持久化一致性、安全路径隔离、LLM 上下文控制、检索评测统计、前端流式容错六大工程切面；以本地仓库真实代码作为唯一事实判据（Ground Truth），可选岗位 JD 仅作为选题权重偏置，一次一题有界追问并输出三维复盘报告（薄弱项直接回链导览步）。

## 环境安装

项目使用 Python 3.13（记录于 `.python-version`），Web 前端使用 Node.js 24 LTS 和 npm。

```powershell
git clone https://github.com/chameleonn4/langgraph-project-assistant.git
cd langgraph-project-assistant
py -3.13 -m venv .venv313
.\.venv313\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
Copy-Item .env.example .env
```

真实模型调用需在本地 `.env` 中配置 `OPENAI_API_KEY`、`OPENAI_BASE_URL` 和 `OPENAI_MODEL`（切勿提交 `.env`）。

代码检索与长期记忆使用硅基流动的免费模型 `BAAI/bge-m3`（Embedding）与 `BAAI/bge-reranker-v2-m3`（Rerank），需在 `.env` 中填写 `SILICONFLOW_API_KEY`（免费模型需先在硅基流动完成实名认证）。应用不再加载本地 Embedding 模型，也不需要 GPU。

> [!NOTE]
> 启用后，工作区源码片段、检索问题与长期记忆文本会发送到硅基流动计算向量与相关度；代码块向量缓存在本机 `memory/code_vectors.sqlite`，同一代码块只上传计算一次。远程调用失败时自动降级：向量不可用则仅用 BM25，Rerank 不可用则沿用 RRF 排序，60 秒后再重试，本轮回答不受影响。

## 运行方式

### 1. 命令行示例与交互助手

最小 StateGraph 示例（无需模型 API Key）：

```powershell
python main.py "观察一次节点如何更新状态"
```

完整命令行助手（支持单次提问与多轮交互）：

```powershell
python llm_demo.py "项目中的 checkpoint 保存什么？"
python llm_demo.py --thread-id alice-chat --user-id alice
```

交互模式输入 `quit` 退出。相同 `thread_id` 恢复 SQLite 中的会话历史；`user_id` 用于隔离跨会话长期记忆。

### 2. 本机可视化 Web 学习工作台

先构建前端静态资源，再从项目根目录启动本机 FastAPI 服务：

```powershell
cd frontend
npm ci
npm run build
cd ..
.\.venv313\Scripts\python.exe -m uvicorn web_app:app --host 127.0.0.1 --port 8000
```

浏览器访问 `http://127.0.0.1:8000` 即可进入工作台（在终端按 `Ctrl + C` 停止服务）。前端热更新开发可在另一终端运行 `cd frontend && npm run dev`，并在 `.env` 设置 `WEB_ALLOWED_ORIGINS=http://127.0.0.1:5173` 后重启后端。

**本机安全与工作区边界**：
- 服务仅接受本机 Loopback（`127.0.0.1` / `localhost` / `::1`）与受控同源请求。
- 选择学习项目通过运行 Python 服务的本机原生 Tk 文件夹对话框完成，后端不接受前端传入任意绝对路径。
- 每个聊天会话固定绑定创建时的 `workspace_id`；切换默认项目仅作用于新会话与当前学习视图。

## 问答状态图与网关容错

```mermaid
flowchart TD
    S([START]) --> P["prepare_turn：识别当前问题并重置本轮瞬态字段"]
    P --> M["retrieve_memory：按工作区 / user_id 检索长期记忆"]
    M --> A["analyze：直接回复，或结合仓库符号地图规划 MCP 工具调用"]
    A -->|"普通交流 / 无需资料"| U["summarize：按阈值滚动压缩较早历史"]
    A -->|"发起工具调用"| T["execute_tools：幂等去重校验并执行只读 MCP 工具"]
    T --> E["assess_evidence：结构化核查源码充分性与缺失项"]
    E -->|"证据充足 / 达轮数上限 / 强制收敛"| F["final_answer：综合源码生成带引用回答并执行 CitationAuditor"]
    E -->|"证据不足且尚可补查"| R["plan_followup：针对缺失项规划补充检索"]
    R -->|"发起补充工具"| T
    R -->|"不再调用新工具"| F
    F --> U
    U --> X["extract_memory：受控提取用户长期偏好"]
    X --> Z([END])
```

- **固定间隔网关重试**：工作台与 CLI 默认使用 `FixedIntervalRetryLLM`（底层 SDK 指数退避关闭），遇到 `408`、`409`、`429`、`5xx` 或网络超时连接错误时，固定间隔 **`10` 秒**重试、上限 **`6` 次**（单次请求超时默认 `120` 秒）；遇到 `401`/`403` 鉴权错误或上下文超限则立即返回。
- **全链路输出兜底**：在 `guarantee_output=True` 模式下，即使网关在中途评估或最终生成阶段连续异常，也会基于已命中的真实源码片段自动合成带行号与引用 ID 的可读摘要；历史中断会话在重新打开时同样会自动恢复依据摘要，并支持从任意历史提问处分叉重跑（同步清理被替代分支的旧快照）。

## 本地 MCP 资料工具与检索配置

`project_docs.py` 通过进程内 FastMCP 暴露两个只读工具 `search_project_docs(query)` 与 `read_project_doc(doc_id)`，不提供任何文件写入、删除或命令执行能力：

| 运行场景 | 检索范围与引擎 | 单次返回条数上限 | 单次证据预算 |
|---|---|---|---|
| **CLI 默认模式** | `ALLOWED_DOCS` 固定白名单 + `HybridCodeRepositorySearch`（BM25 × 硅基流动 `BAAI/bge-m3` 向量 RRF 融合 → `BAAI/bge-reranker-v2-m3` 重排） | `5` 个证据块 | `4,000` 模型 tokens |
| **SWE-QA-Pro 评测** | 固定 commit 仓库快照 + 对照策略（`baseline` / `fts5_bm25` / `local_*`） | 默认 `5`（可配） | 默认 `4,000` tokens（可配） |
| **Web 学习工作台** | 工作区安全源码文件 + `HybridCodeRepositorySearch`（BM25 × 硅基流动 `BAAI/bge-m3` 向量 RRF 融合 → `BAAI/bge-reranker-v2-m3` 重排 + 源码槽位优先 + 单文件首轮上限 3） | 默认 `16` 个证据块（`WEB_SEARCH_MAX_RESULTS`） | 默认 `8,000` 模型 tokens（`WEB_EVIDENCE_TOKENS_PER_TOOL_CALL`） |

## 四层正交本地存储

1. **L1 本轮瞬态状态**：每次 `prepare_turn` 重置，由 `request_budget.py` 在超限时按成对工具消息组安全裁减。
2. **L2 会话 Checkpoint（`memory/checkpoints.sqlite`）**：`AsyncSqliteSaver` 按 `thread_id` 持久化对话消息与会话摘要。
3. **L3 语义偏好长期记忆（`memory/long_term_memory.sqlite`）**：基于硅基流动 `BAAI/bge-m3` 向量存储跨会话用户背景与偏好，支持工作台内查看、新增、编辑、软删除与「自动提取开关」。
4. **L4 工作台与认知掌握账本（`memory/workbench.sqlite`）**：结构化存储工作区、会话元数据、每轮证据快照 `turn_runs`、仓库拓扑缓存 `repo_maps`、学习路线 `learning_plans`/`learning_steps`、费曼练习 `practice_challenges`、掌握记录 `mastery_records` 与面试演练 `interview_sessions`。代码块向量缓存独立保存在 `memory/code_vectors.sqlite`（按模型名 + 证据 ID 增量复用，每批写入后立即落盘）。

## SWE-QA-Pro 检索对照实验

实验准备脚本从固定 revision 的 `TIGER-Lab/SWE-QA-Pro-Bench` 抽取 26 个仓库共 52 道开发题与 208 道互斥留出题，并下载对应 commit 的源码快照至被忽略的 `benchmark_data/swe_qa_pro/`：

```powershell
python -m experiments.swe_qa_pro.prepare
python -m experiments.swe_qa_pro.runner run --strategy both
```

本地 Qwen 稠密/混合重排策略需先构建实验索引再分别运行（实验索引构建要求可用 CUDA）：

```powershell
python -m experiments.swe_qa_pro.local_rag prepare
python -m experiments.swe_qa_pro.runner run --strategy local_dense_rerank
python -m experiments.swe_qa_pro.runner run --strategy local_hybrid_rerank
```

使用官方固定 revision Judge 提示词评分并生成配对 Bootstrap 比较报告：

```powershell
python -m experiments.swe_qa_pro.runner judge --input benchmark_data/swe_qa_pro/runs/baseline.jsonl --output benchmark_data/swe_qa_pro/runs/baseline.judged.jsonl
python -m experiments.swe_qa_pro.runner judge --input benchmark_data/swe_qa_pro/runs/fts5_bm25.jsonl --output benchmark_data/swe_qa_pro/runs/fts5_bm25.judged.jsonl
python -m experiments.swe_qa_pro.runner compare --baseline benchmark_data/swe_qa_pro/runs/baseline.judged.jsonl --treatment benchmark_data/swe_qa_pro/runs/fts5_bm25.judged.jsonl --output benchmark_data/swe_qa_pro/runs/comparison.json
```

评测专用重试器 `experiments/swe_qa_pro/retry.py` 保持冻结实验设置（每次请求超时 60 秒、固定间隔 10 秒、最多重试 5 次），不受 Web 工作台默认参数调整影响，确保历史实验结果严格可复现。

## 开发与安全约束

- **本机访问与只读工具边界**：保持 `web_app.py` 的 Loopback + Origin 校验与原生 Tk 目录选择器，禁止接收前端任意绝对路径；`project_docs.py` 严格维持只读 `search_project_docs` / `read_project_doc` 契约，不开放写入、删除或命令执行。
- **敏感配置与产物隔离**：严禁读取打印或提交 `.env` 密钥；`memory/`、`models/`、`benchmark_data/`、`frontend/node_modules/`、`frontend/dist/` 与 `deliverables/` 保持 `.gitignore` 隔离。
- **离线单测与中文版本规范**：所有新增单元测试须基于 Fake LLM、Fake Embedder 与临时 SQLite 100% 离线通过；Git 提交说明、标签、PR 与发布记录统一使用简体中文。

## 离线验证清单

后端全量离线单测、语法编译与依赖一致性检查（全程无需 API Key 或外部网络）：

```powershell
python -m unittest discover -v
python -m compileall -q main.py llm_demo.py memory.py project_docs.py repo_search.py retrieval_models.py request_budget.py repo_map.py learning_engine.py interview_probes.py interview_engine.py web_app.py experiments tests
python -m pip check
python main.py "StateGraph 更新示例"
```

前端组件单测与生产构建检查：

```powershell
cd frontend
npm ci
npm test
npm run build
```

版本演进与发布边界说明见 [RELEASE_NOTES.md](RELEASE_NOTES.md)。
