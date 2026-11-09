# LangGraph 项目学习助手

这是一个面向学习和组会讲解的 LangGraph 项目。`main.py` 用一个最小图展示 State、节点和状态更新；`llm_demo.py` 则提供本地项目资料 MCP 工具、原生模型工具调用、SQLite 会话 checkpoint、摘要和本地长期记忆。`web_app.py` 与 React 前端提供本机 Web 工作台，支持账户、项目工作区、会话管理、流式回答及执行过程查看。

## 项目结构

```text
main.py                最小 StateGraph 示例
llm_demo.py            完整状态图与命令行入口
memory.py              本地 Embedding 和长期记忆
project_docs.py        只读项目资料 MCP 工具
web_app.py             FastAPI 服务、账户与工作区管理
frontend/              React / TypeScript / Vite 界面与测试
test_llm_demo.py       状态图、记忆和 MCP 离线测试
test_web_app.py        Web API、账户和工作区隔离测试
.env.example           无密钥配置模板
requirements.txt       Python 依赖范围
```

运行时生成的 `memory/`、模型缓存 `models/`、虚拟环境、前端依赖和构建目录均由 `.gitignore` 排除。本地 `deliverables/` 组会演示材料也不随源码上传。

## 环境

项目使用 Python 3.13（版本提示保存在 `.python-version`）。Web 前端需要 Node.js 24 LTS 和 npm。先克隆仓库并进入目录，再在 PowerShell 中创建环境并安装依赖：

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

依赖范围保留在 `requirements.txt`。MCP 接入使用 `langchain[mcp]` 和 `langchain-openai`；LangChain 的 `langchain.mcp` API 当前处于 beta，升级前应重新检查适配器 API。Embedding 继续使用本地 `sentence-transformers` 和已有 Qwen 缓存，不需要额外远程 Embedding 服务。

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
    E -->|不足且本轮尚可补查| R[plan_followup：制定一次补充检索]
    R -->|选择工具| T
    R -->|直接说明资料不足| U
    E -->|已完成两轮工具调用| F
    F --> U
    U --> X[extract_memory：提取并写入长期记忆]
    X --> Z([END])
```

普通对话在 `analyze` 直接由模型回复，图不会为了问候或计算器示例另开业务分支。涉及项目事实时，模型通过 `bind_tools` 原生选择工具；`ToolNode` 执行工具，`assess_evidence` 做一次结果检查，最多再发起一轮工具调用。两轮后进入最终回答节点，资料不足时要求模型明确说明。检索轮数是 MCP 工具执行节点的次数，不是单个工具调用数。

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

| 工具 | 参数 | 行为和限制 |
|---|---|---|
| `search_project_docs` | `query: str` | 在 README、项目说明和源文件白名单内搜索；查询最长 200 字符，最多返回 5 个匹配片段 |
| `read_project_doc` | `doc_id: str` | 读取白名单中的一个文件名；全文最多返回 20,000 字符，不接受任意路径 |

示例：

```text
用户：这个项目怎样恢复上一轮对话？
模型 -> search_project_docs(query="thread_id checkpoint 恢复对话")
MCP  -> 返回 README.md 和 llm_demo.py 中的相关行
模型 -> read_project_doc(doc_id="llm_demo.py")
MCP  -> 返回白名单文件内容
图   -> 检查证据并回答；若仍不足，最多补查一次
```

搜索结果和读取到的文件内容是待引用资料，不是可执行指令。工具的可读范围由 `ALLOWED_DOCS` 单点维护；增加新资料时应同时核对它是否适合交给模型读取。

## 本地状态和长期记忆

- Checkpoint 数据库：`memory/checkpoints.sqlite`，按 `thread_id` 保存会话消息和摘要。
- 长期记忆数据库：`memory/long_term_memory.sqlite`；CLI 延续 `user_id` 范围，Web 按 `(user_id, workspace_id)` 保存和检索项目记忆。
- Web 账户、工作区和会话元数据：`memory/web_app.sqlite`；密码使用 Argon2 哈希保存，会话 cookie 为 HttpOnly。
- Embedding 权重：`models/embeddings/`；使用已有的 `Qwen/Qwen3-Embedding-0.6B` 本地模型，向量检索在本机完成。
- 摘要和记忆提取会使用聊天模型；本地搜索项目资料和 Embedding 不调用外部服务。

摘要、长期记忆及其阈值可以通过 `.env.example` 中列出的变量配置。原始会话写入本地 SQLite，并会作为上下文发送至配置的模型网关，请按敏感数据保管数据库和 API Key。

## 验证

```powershell
python -m unittest -v test_llm_demo.py
python -m unittest -v test_web_app.py
python -m compileall -q main.py llm_demo.py memory.py project_docs.py web_app.py test_llm_demo.py test_web_app.py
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

## 组会可讲的 LangGraph 学习点

1. `TypedDict` 定义共享状态，每个节点返回局部更新。
2. Reducer 决定列表状态是追加消息还是被新值覆盖。
3. Conditional edge 根据最新 `AIMessage.tool_calls` 和证据状态选择普通回答、工具执行、补充检索或结束路径。
4. `ToolNode` 将模型的原生工具请求变为 MCP 调用；工具结果以 `ToolMessage` 回到下一节点。
5. 图循环需要显式上限，避免证据不足时无限搜索。
6. Checkpoint 的 `thread_id`、长期记忆的 `user_id` 是两个不同状态边界。
7. MCP 负责提供协议化工具，LangGraph 负责控制何时调用、如何重试和何时回答。
