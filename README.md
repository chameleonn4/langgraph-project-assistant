# LangGraph 项目学习助手

这是一个面向学习和组会讲解的 LangGraph 项目。`main.py` 用一个最小图展示 State、节点和状态更新；`llm_demo.py` 则提供本地项目资料 MCP 工具、原生模型工具调用、SQLite 会话 checkpoint、摘要和本地长期记忆。`web_app.py` 与 React 前端提供本机 Web 工作台，支持账户、项目工作区、会话管理、流式回答及执行过程查看。

## 项目结构

```text
main.py                  最小 StateGraph 教学示例
llm_demo.py              完整助手与命令行入口
web_app.py               本机 FastAPI 服务入口
memory.py                本地 Embedding 与长期记忆
project_docs.py          只读 MCP 项目资料工具
repo_search.py           助手与实验共用的源码分块和检索模块
request_budget.py        助手与实验共用的模型请求预算模块
experiments/swe_qa_pro/  SWE-QA-Pro 实验代码，按准备、运行、检索和工具模块归档
  prepare.py             准备固定版本的问题集、源码快照和评分提示词
  runner.py              运行、评分和配对比较检索实验
  local_rag.py           本地 Qwen 向量检索与重排实验
  io.py                  实验 JSONL 读写校验
  retry.py               实验模型请求错误分类与重试
  trace.py               记录实验模型请求与响应诊断
tests/app/
  test_llm_demo.py       助手状态图、记忆、MCP 和会话测试
  test_web_app.py        Web API、账户、工作区和会话测试
tests/shared/
  test_repo_search.py    项目源码分块、检索和证据预算测试
  test_request_budget.py 模型请求上下文预算测试
tests/swe_qa_pro/
  test_prepare.py        基准数据、版本固定和源码归档安全测试
  test_runner.py         实验运行、评分、引用和比较测试
  test_local_rag.py      本地检索分块、模型索引和缓存测试
  test_io.py             实验 JSONL 校验测试
  test_retry.py          实验模型请求重试测试
  test_trace.py          模型请求诊断记录测试
frontend/                React / TypeScript / Vite 界面与测试
README.md                安装、各入口用途和实验运行说明
CLAUDE.md                开发结构、架构约束和验证指引
RELEASE_NOTES.md         发布说明和验证边界
.env.example             无密钥配置模板
requirements.txt         Python 依赖范围
```

运行时生成的 `memory/`、模型缓存 `models/`、虚拟环境、前端依赖和构建目录均由 `.gitignore` 排除。本地 `deliverables/` 组会演示材料也不随源码上传。

## 环境

项目使用 Python 3.13（版本提示保存在 `.python-version`）。Web 前端需要 Node.js 24 LTS 和 npm。先克隆仓库并进入目录，再在 PowerShell 中创建环境并安装依赖：若要运行本地 Qwen 检索实验，先根据本机显卡、驱动和 CUDA 版本安装匹配的 PyTorch；普通助手和 Web 工作台不要求 CUDA。

```powershell
git clone https://github.com/chameleonn4/langgraph-project-assistant.git
cd langgraph-project-assistant
py -3.13 -m venv .venv313
.\.venv313\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
Copy-Item .env.example .env
```

私有仓库克隆需要 GitHub 账号具有访问权限。已有本地项目只需在项目根目录执行后续命令；已有 `.env` 时保留原配置，不重复执行复制。

`requirements.txt` 列出项目直接使用的 Python 包，包括本地模型的 PyTorch、Transformers 和 Web API 的 Pydantic。普通助手 Embedding 会自动优先使用 CUDA，没有 CUDA 时可在 CPU 上运行。MCP 接入使用 `langchain[mcp]` 和 `langchain-openai`；LangChain 的 `langchain.mcp` API 当前处于 beta，升级前应重新检查适配器 API。Embedding 使用本地 `sentence-transformers` 与 Qwen 缓存，不需要另设远程 Embedding 服务。

真实模型调用需要在项目 `.env` 中配置 `OPENAI_API_KEY`、`OPENAI_BASE_URL` 和 `OPENAI_MODEL`。模板预填的 BCI Lab 网关使用内网地址，需要对应网络环境；也可改为可访问且支持原生工具调用的 OpenAI 兼容接口。不要提交 `.env`。首次使用项目长期记忆前，可检查或下载本地 Embedding：

```powershell
python llm_demo.py --download-embedding
```

## 运行

最小 StateGraph 示例不调用模型：

```powershell
python main.py "观察一次节点如何更新状态"
```

完整助手支持单次问题和交互模式：

```powershell
python llm_demo.py "项目中的 checkpoint 保存什么？"
python llm_demo.py --thread-id alice-chat --user-id alice
```

交互模式输入 `quit` 退出。相同 `thread_id` 会恢复 SQLite 中的会话；不同用户必须使用不同 `thread_id`。`user_id` 单独用于跨会话检索长期记忆，它不是身份认证。

### 可视化 Web 工作台

先构建现有前端，再在项目根目录启动本机 Web 服务：

```powershell
cd frontend
npm ci
npm run build
cd ..
.\.venv313\Scripts\python.exe -m uvicorn web_app:app --host 127.0.0.1 --port 8000
```

上述命令从项目根目录执行。`frontend/dist/` 不入库，首次克隆后必须构建；后端启动时才会挂载已存在的前端构建目录。前端开发可在另一个终端执行 `cd frontend`、`npm run dev`，并在 `.env` 设置 `WEB_ALLOWED_ORIGINS=http://127.0.0.1:5173` 后重启后端。开发接口通过 Vite 代理到本机 8000 端口。

打开 `http://127.0.0.1:8000`，注册或登录后，在侧栏选择“选择项目目录”。项目选择使用运行 Python 服务的这台电脑上的 Tk 原生文件夹对话框；Web API 不接收前端提交的任意绝对路径。服务将规范化的目录位置、显示名和 `workspace_id` 保存到 `memory/web_app.sqlite`。最近项目列表只返回当前账户拥有的工作区。

目录授权的边界是：Python 进程只能读取它所运行的操作系统账户有权限访问的目录。应用内多个登录账户不会切换 Windows 操作系统身份，因此它们共享该 Python 进程的文件系统权限；工作区、会话和记忆仍按应用 `user_id` 隔离。浏览器不会直接授予后端文件访问权，也不会把浏览器端目录句柄交给 Python。如果服务运行在远程或无桌面的机器上，原生选择器无法替浏览器用户选择其个人电脑的目录；应在项目所在电脑启动服务。服务只接受 loopback API 请求。Tk 对话框是模态窗口，打开期间本机 Web 请求会等待用户选择或取消。默认项目是本仓库目录；选择的项目会成为新会话的当前项目。

每个会话固定关联一个 `workspace_id`。切换项目只影响新会话；已有会话仍在原项目下恢复，重新打开时界面会显示该会话所属项目。服务在读取会话和运行图时检查线程、工作区的账户归属，并重新确认记录中的目录仍是原规范化目录。工作区有会话时不能删除，先删除这些会话再移除工作区。

Web 项目资料 MCP 工具仅开放受限文本资料搜索和读取。工作区搜索拒绝目录穿越和逃逸工作区的链接，并排除 `.env*`、密钥、`.git`、虚拟环境、依赖、模型缓存、数据库、构建和生成目录；不提供命令执行、文件写入或删除工具。右侧证据面板显示本轮工具实际命中的/读取的项目相对路径及返回片段。`.env` 和系统目录仍应按敏感信息管理，模型回答也需要人工检查。

## 状态图

```mermaid
flowchart TD
    S([START]) --> P[prepare_turn：确定当前问题并重置本轮状态]
    P --> M[retrieve_memory：按 user_id 检索本地长期记忆]
    M --> A[analyze：模型直接回答，或原生选择 MCP 工具]
    A -->|普通交流 / 无需资料| U[summarize：按阈值更新会话摘要]
    A -->|发起工具调用| T[execute_tools：调用 MCP 工具并记录结果]
    T --> E[assess_evidence：评估资料是否足够]
    E -->|足够| F[final_answer：依据资料回答]
    E -->|不足且本轮尚可补查| R[plan_followup：制定下一轮补充检索]
    R -->|选择工具| T
    R -->|直接说明资料不足| U
    E -->|已达到检索轮数上限| F
    F --> U
    U --> X[extract_memory：提取并写入长期记忆]
    X --> Z([END])
```

普通对话在 `analyze` 直接由模型回复，图不会为了问候或计算器示例另开业务分支。涉及项目事实时，模型通过 `bind_tools` 原生选择工具；`ToolNode` 执行 MCP 工具，`assess_evidence` 检查结果，证据充足时进入最终回答，否则可继续检索，默认最多四轮。达到上限后仍会进入最终回答并说明资料边界。检索轮数是 MCP 工具执行节点的次数，不是单个工具调用数。

### 节点和状态更新

| 节点 | 职责 | 主要状态更新 |
|---|---|---|
| `prepare_turn` | 从新增消息识别当前问题；清空本轮检索变量 | `current_task`、`steps`、`retrieval_plan`、`retrieval_round`、`tool_results` |
| `retrieve_memory` | 可选地检索本地长期记忆 | `retrieved_memories` |
| `analyze` | 由模型直接回答，或选择搜索/读取工具 | `messages`、`retrieval_plan`、`answer` |
| `execute_tools` | 执行 MCP 工具并保留工具消息 | `messages`、`tool_results`、`retrieval_round` |
| `assess_evidence` | 检查当前结果能否支撑回答 | `evidence_assessment` |
| `plan_followup` | 资料不足时再计划一次检索 | `messages`、`retrieval_plan`、必要时 `answer` |
| `final_answer` | 综合问题、资料和证据状态生成回答 | `answer`、`messages` |
| `summarize` | 超过配置阈值后压缩较早对话；否则跳过 | `conversation_summary`、`summary_message_count` |
| `extract_memory` | 提取用户明确表达的长期事实，写入独立 SQLite | `memory_candidates` |

`messages` 使用 LangGraph 的 `add_messages` reducer：用户输入、模型的工具请求、工具结果和最终回答都追加到状态。`AsyncSqliteSaver` 按 `thread_id` 保存 checkpoint；下次以相同 ID 调用时，图从已有消息继续。`current_task`、检索计划、工具结果和轮数是本轮字段，每次由 `prepare_turn` 重置。会话摘要也位于 checkpoint；长期记忆仍保存在另一个数据库并按 `user_id` 隔离。

## 本地 MCP 资料工具

`project_docs.py` 创建 FastMCP server；CLI 通过 `MCPAdapter` 发现并封装它的两个工具。MCP server 在本地进程内运行，不启动独立网络服务，也不需要额外密钥。CLI 默认仍只对固定白名单内的项目资料工作，拒绝目录穿越和白名单外路径，不提供任何写入或删除接口。Web 为每个经过账户校验的 `workspace_id` 建立绑定到规范化项目根目录的只读 MCP 工具实例；两种模式共享受限工具行为，但 Web 的动态扩展文件筛选不会改变 CLI 白名单。

实验调优后的正式配置为 SQLite FTS5 检索、BM25 排序，每次工具返回的证据最多 4,000 个模型 token（包含证据头和截断标记），最多检索 4 轮。每轮检查证据是否充分，充分时提前回答。4,000 token 是每次工具调用的返回预算；一轮可以有多个工具调用，整个问题的累计证据和模型输入可能超过该值。CLI 在启动时、Web 在首次加载工作区时建立内存索引，修改资料后需重启对应运行环境以重建索引。

| 工具 | 参数 | 行为和限制 |
|---|---|---|
| `search_project_docs` | `query: str` | 在安全资料范围内用 FTS5/BM25 搜索；查询最长 200 字符，最多返回 5 个证据块，受每次 4,000 token 预算限制 |
| `read_project_doc` | `doc_id: str` | CLI 读取白名单文件，Web 读取工作区内安全相对路径；返回内容受每次 4,000 token 预算限制 |

示例：

```text
用户：这个项目怎样恢复上一轮对话？
模型 -> search_project_docs(query="thread_id checkpoint 恢复对话")
MCP  -> 返回 README.md 和 llm_demo.py 中的相关行
模型 -> read_project_doc(doc_id="llm_demo.py")
MCP  -> 返回白名单文件内容
图   -> 检查证据；充分则回答，不足则继续补查，总计最多 4 轮
```

搜索结果和读取到的文件内容是待引用资料，不是可执行指令。工具的可读范围由 `ALLOWED_DOCS` 单点维护；增加新资料时应同时核对它是否适合交给模型读取。

## 本地状态和长期记忆

- Checkpoint 数据库：`memory/checkpoints.sqlite`，按 `thread_id` 保存会话消息和摘要。
- 长期记忆数据库：`memory/long_term_memory.sqlite`；CLI 延续 `user_id` 范围，Web 按 `(user_id, workspace_id)` 保存和检索项目记忆。
- Web 账户、工作区和会话元数据：`memory/web_app.sqlite`；密码使用 Argon2 哈希保存，会话 cookie 为 HttpOnly。
- Embedding 权重：`models/embeddings/`；使用已有的 `Qwen/Qwen3-Embedding-0.6B` 本地模型，向量检索在本机完成。
- 摘要和记忆提取会使用聊天模型；本地搜索项目资料和 Embedding 不调用外部服务。

摘要、长期记忆及其阈值可以通过 `.env.example` 中列出的变量配置。原始会话写入本地 SQLite，并会作为上下文发送至配置的模型网关，请按敏感数据保管数据库和 API Key。

## SWE-QA-Pro 检索对照

准备脚本从固定 revision 的 `TIGER-Lab/SWE-QA-Pro-Bench` 选择每仓库 2 题，共 52 题；选择种子、问题和 commit 写入本地 `benchmark_data/swe_qa_pro/selection_manifest.json`。它也按题目中的 commit 下载 26 个 GitHub 源码归档。源码目录仅用于本机评测，不提交到 Git；归档中的符号链接会跳过并在各仓库的 `snapshot.json` 记录。

```powershell
python -m experiments.swe_qa_pro.prepare
```

对照组保留原工作区逐行词项计分，实验组使用 SQLite FTS5 和 BM25：Python 按 AST 符号切块，Markdown 按标题切块，YAML 识别形如 `key:` 的顶层配置节；无法识别结构时按行分块。两组共用同一个 LangGraph 流程、提示词和 evidence ID 引用格式。默认每次工具回复最多 4,000 个模型 token、最多检索四轮并保留最近 20 条消息；运行时可单独调整检索轮数、证据预算，也可取消证据预算上限。可选的整次请求上下文预算会进一步限制模型请求输入，并预留输出 token 和安全余量。长期记忆关闭，每题使用独立 thread。两组继承当前项目资料扫描上限（每仓库最多 1,500 个文件，无累计文本字节上限），结果应按这个语料边界解释。

52 题是首轮开发/调试样本，脚本将另外 208 题固定为互斥留出集。根据 52 题调整检索或提示词后，不能把它们的分数当成独立最终测试成绩；正式报告前冻结实现，再用 `questions_208_heldout.jsonl` 复测。

`runner.py` 的 `both` 固定成对运行词项基线 `baseline` 与 SQLite FTS5/BM25 `fts5_bm25`。本地 Qwen 实验是两种独立策略 `local_dense_rerank`（向量召回加重排）与 `local_hybrid_rerank`（混合召回加重排），不能用 `both` 代替。所有入口从项目根目录运行。

运行基线和 FTS5/BM25 对照（需要 `.env` 中的模型 API 配置；会产生模型调用）：

```powershell
python -m experiments.swe_qa_pro.runner run --strategy both
```

本地 Qwen 方案先构建代码块和向量索引，再分别选择一个检索策略运行。索引准备和检索会加载本地模型并要求可用 CUDA；运行 Agent 仍需要 `.env` 中的模型 API 配置。两种本地策略使用独立输出记录：

```powershell
python -m experiments.swe_qa_pro.local_rag prepare
python -m experiments.swe_qa_pro.runner run --strategy local_dense_rerank
python -m experiments.swe_qa_pro.runner run --strategy local_hybrid_rerank
```

方案和参数冻结后，在留出集运行：

```powershell
python -m experiments.swe_qa_pro.runner run --strategy both --questions benchmark_data/swe_qa_pro/questions_208_heldout.jsonl --output-dir benchmark_data/swe_qa_pro/runs/heldout
```

结果追加保存在被忽略的 `benchmark_data/swe_qa_pro/runs/` 目录，可断点续跑：对照实验写入 `baseline.jsonl` 与 `fts5_bm25.jsonl`，本地实验分别写入 `local_dense_rerank.jsonl` 与 `local_hybrid_rerank.jsonl`。每个模型请求遇到网络超时、连接错误、408、409、429 或 5xx 时，客户端固定等待 10 秒并最多重试 5 次；不会按响应中的 `Retry-After` 动态改变等待时间。认证、无效请求和 context overflow 不重试。每次 API 请求的超时为 60 秒，极端情况下单个模型请求可耗时约 410 秒，延迟记录包含退避时间。输出记录题目状态、累计尝试数、请求重试轨迹及错误分类；重新运行会重试已耗尽的瞬时失败，跳过成功题和永久失败题。若进程在一题重试耗尽后退出，再次启动会从该题开头运行，之前成功的模型调用可能重复计费。设置、模型或代码改变时沿用冻结配置保护，需使用新输出目录。证据是否达到每次工具调用预算会单独记录；配置整次请求上下文预算时，也会记录历史裁减过程和预算事件。该重试策略只作用于评测 generation 和 judge，不改变普通 CLI/Web 助手；数据集及 GitHub 源码下载也不由此策略覆盖。

generation 按题记录答案、工具证据、引用 ID、token 用量和耗时。judge 直接使用固定 revision 的 SWE-QA-Pro 官方 judge prompt；准备脚本会保存其来源和 SHA-256，无法取得官方提示词时会报错，不会换用本地近似版。每项评分 1–10 分，题目总分为五项求和（5–50），报告也给出 1–10 平均分。可通过 `SWE_QA_JUDGE_MODEL` 配置独立 judge 模型；未设置时沿用 `OPENAI_MODEL`。

```powershell
python -m experiments.swe_qa_pro.runner judge --input benchmark_data/swe_qa_pro/runs/baseline.jsonl --output benchmark_data/swe_qa_pro/runs/baseline.judged.jsonl
python -m experiments.swe_qa_pro.runner judge --input benchmark_data/swe_qa_pro/runs/fts5_bm25.jsonl --output benchmark_data/swe_qa_pro/runs/fts5_bm25.judged.jsonl
python -m experiments.swe_qa_pro.runner compare --baseline benchmark_data/swe_qa_pro/runs/baseline.judged.jsonl --treatment benchmark_data/swe_qa_pro/runs/fts5_bm25.judged.jsonl --output benchmark_data/swe_qa_pro/runs/comparison.json
```

比较报告按 `case_id` 做逐题配对，包含分数差、胜/平/负、按仓库重采样的 95% bootstrap 区间、分项均值、token 和耗时。生成失败的记录保留在评分文件中，汇总按每题最后一次尝试统计，避免重试记录重复计数；质量分数与配对分差只使用成功评分的题，须同时查看完成率和失败数。引用指标只验证引用 ID 是否来自本轮工具结果，不代表引用内容已经支持对应结论；引用支持性需要另做人工审查。

## 验证

```powershell
python -m unittest discover -v
python -m compileall -q main.py llm_demo.py memory.py project_docs.py repo_search.py request_budget.py web_app.py experiments tests
python -m pip check
python main.py "StateGraph 更新示例"
```

前端检查（从项目根目录进入）：

```powershell
cd frontend
npm ci
npm test
npm run build
```

离线测试通过 mock 模型和真实的本地 MCP 适配流程检查普通对话、工具选择、检索重试上限、路径限制和 checkpoint 恢复；Web 测试覆盖账户、会话和工作区隔离。它们不验证真实网关、令牌或模型下载。`python llm_demo.py --check` 可检查当前配置下的普通文本请求；原生工具调用还需通过实际项目问答验证。MCP adapter 属于 beta API，依赖升级时需要复测。

## 发布源码

发布内容及已知限制见 [RELEASE_NOTES.md](RELEASE_NOTES.md)。GitHub 自动生成的源码归档仅包含 Git 中的文件；下载归档后，在解压目录按上文安装依赖即可运行，已有源码时可省略 `git clone`。`.env` 需要自行从模板配置；数据集、26 个源码快照由 `python -m experiments.swe_qa_pro.prepare` 下载；Web 页面需执行 `npm ci` 和 `npm run build` 后生成。模型权重、数据库、评测结果和前端构建产物不随源码发布。

## 组会可讲的 LangGraph 学习点

1. `TypedDict` 定义共享状态，每个节点返回局部更新。
2. Reducer 决定列表状态是追加消息还是被新值覆盖。
3. Conditional edge 根据最新 `AIMessage.tool_calls` 和证据状态选择普通回答、工具执行、补充检索或结束路径。
4. `ToolNode` 将模型的原生工具请求变为 MCP 调用；工具结果以 `ToolMessage` 回到下一节点。
5. 图循环需要显式上限，避免证据不足时无限搜索。
6. Checkpoint 的 `thread_id`、长期记忆的 `user_id` 是两个不同状态边界。
7. MCP 负责提供协议化工具，LangGraph 负责控制何时调用、如何重试和何时回答。
