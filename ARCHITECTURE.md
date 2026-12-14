# LangGraph 本地项目学习助手：全栈工程架构说明

- **技术栈**：Python 3.13 / FastAPI / LangGraph / FastMCP / SQLite + React 19 / TypeScript / Vite + 离线测试套件
- **当前状态**：**M1 → M4 全栈垂直切片、多语言混合代码检索、扩容分散度预算与全链路容错保障已全部落地并通过双端验收**
- **文档定位**：本文由早期过渡用的交接说明正式收敛为仓库长期维护的**全栈工程架构参考文档**；快速安装、运行命令与开发约束见 [README.md](README.md)。

> [!IMPORTANT]
> 本计划已由原先「前后端分治 + 前端假数据过渡原型」切换为**全栈垂直切片迭代（M1 → M4）**。每一阶段直接打通「SQLite 模式 → 确定性静态分析 / LangGraph 编排 → FastAPI 接口 → React 交互 → 离线单测」，不在正式工作台中制造空按钮或假掌握度数据。

---

## 一、产品目标与工程差异化定位

### 1. 要解决的核心用户问题
面对陌生或中大型代码库时，开发者往往卡在三件事：**不知道从哪个入口看起**、**读完长篇解释产生“假性理解”（合上提示讲不出调用因果）**、**在答辩或面试中被深挖设计动机与故障边界时答不上来**。

本工作台将现有偏内部调试视角的「Agent 节点观察台」升级为**「带着用户读懂真实代码库，并验证其能否独立讲清的项目学习工作台」**：
- **主线能力**：轻量目标/基础诊断 → 零幻觉浅层架构图与分步代码导览 → 关键处边读边练与具体缺口归因 → 可审计、可纠错的掌握账本。
- **并行能力**：随时可用的自由项目问答（带精确源码定位与诚实引用审计）+ 用户主动开启的「基于当前仓库证据的项目深挖面试演练」。

### 2. 对标 GitHub 标杆开源项目的取舍与融合
为避免把系统做成“角色扮演 Prompt 套壳”，架构设计吸收了多款开源工程工具的核心算法，并针对它们的短板做了机制补齐：

| 借鉴来源 | 吸收的工程精华 | 补齐的短板（本项目差异化设计） |
| :--- | :--- | :--- |
| **`Aider-AI/aider`** (RepoMap) | AST 符号定义/引用有向图 + **Personalized PageRank (PPR)** 中心度排序 + 预算内骨架折叠 | 不止服务于代码补全上下文压缩，进一步驱动「冷启动全局架构提取」与「单功能最小调用链切片」 |
| **`PocketFlow-TCK`** & **`DeepWiki`** & **`CodeBoarding`** | 从文件树升维到 **5–8 个核心抽象（Core Abstractions）**、模块关系图与教学拓扑排序 | 破除纯静态长文带来的“假性看懂”，把静态章节转化为带主动检验闭环的渐进式导览 |
| **`microsoft/codetour`** × **`Swimm`** × **`RepoAgent`** | 分步调用链导览交互（CodeTour）+ **符号级智能锚点（Smart Anchor）与代码漂移检测** | 绑定 `(path, symbol, content_hash)`：本地代码行平移时自动重定位行号；逻辑重构时标记导览步与掌握记录 `代码已演进` |
| **`potpie-ai/potpie`** & **LangGraph Socratic Agents** | 同一份底层代码图谱支撑多专用状态机 + 服务端结构化评分路由 | 出题前先基于真实源码证据锁定**前端不可见的 Hidden Rubric**，实现防剧透渐进提示与有界追问 |
| **`system-design-primer`** & **`tech-interview-handbook`** | 规范的工程权衡切面与职级能力评估量表（MIT / CC-BY） | 拒绝塞入野生通用八股面经库做粗暴 RAG（防跨栈语境污染），采用**「本地源码事实 × 结构化工程探针矩阵」双源正交机制** |

---

## 二、四大核心工程设计支柱

```mermaid
flowchart TB
    subgraph Pillar1["支柱 1：确定性代码图谱与防漂移底座"]
        AST["AST 与跨文件引用提取"]
        PPR["双模 Personalized PageRank"]
        ANCHOR["Swimm 式符号智能锚点与 Merkle 漂移检测"]
        GATE["符号表门禁校验"]
        AST --> PPR --> GATE
        AST --> ANCHOR
    end

    subgraph Pillar2["支柱 2：受控状态机与双源深挖协议"]
        QA_GRAPH["缺口驱动检索图 + 工具幂等去重"]
        RUBRIC["前置锁定隐藏评分锚点 Hidden Rubric"]
        TUTOR["有界费曼验证状态机"]
        INTERVIEW["双源正交面试状态机：源码事实 x 工程探针"]
        RUBRIC --> TUTOR
        RUBRIC --> INTERVIEW
    end

    subgraph Pillar3["支柱 3：诚实证据审计与双层预算"]
        BUDGET["Web 单次 16 条 / 8k 预算 + 整轮配对消息预算"]
        AUDITOR["后置引用审计器：可定位 / 截断提示 / 幻觉剥离"]
        QA_GRAPH --> BUDGET --> AUDITOR
    end

    subgraph Pillar4["支柱 4：四层正交状态隔离"]
        S1["L1 本轮瞬态内存"]
        S2["L2 会话 Checkpoint 与分叉对齐"]
        S3["L3 工作区语义偏好记忆 bge-m3 Embedding"]
        S4["L4 结构化认知掌握账本 workbench.sqlite"]
    end

    GATE --> QA_GRAPH
    GATE --> RUBRIC
    ANCHOR --> S4
    AUDITOR --> S2
    TUTOR --> S4
    INTERVIEW --> S4
```

### 支柱 1：Aider 式「符号引用图 + Personalized PageRank」双模仓库地图
- **确定性静态拓扑（零模型开销）**：在 [repo_search.py](repo_search.py) 现有 AST / Markdown / YAML 分块基础上，提取文件级与符号级导入/引用有向边，结合安全文件列表的 Merkle 指纹缓存（目录未变更时直接命中）。
- **双模排序策略**：
  - **全局概览模式（了解项目全貌）**：运行无偏 PageRank + 入度/出度识别，确定性定位「零入度入口点（CLI、路由入口）」与「高中心度核心枢纽模块」，交由 LLM 归纳核心抽象并生成浅层架构 Mermaid 图。
  - **焦点切片模式（追踪某功能 / 深入某概念）**：以检索命中的种子文件/符号注入偏置概率运行 PPR，自动切出最小高相关调用子图，生成按依赖拓扑排序的分步学习路线。
- **符号表门禁（Symbol-Table Gate）**：LLM 生成的架构图节点与学习步骤所绑定的相对路径和符号，必须经后端索引表确定性反查存在，拦截任何幻觉路径。

### 支柱 2：CodeTour 交互导览 × Swimm 式「符号智能锚点与代码漂移自愈」
- **智能锚点结构**：在 [repo_search.py](repo_search.py) 已有的 `EvidenceChunk` 基础上，为导览步骤、引用快照与掌握记录保存 `(path, symbol, start_line, end_line, content_hash)`。
- **两级漂移处理（Drift Resolution）**：
  - **行号平移自愈**：若目标文件上方增删代码但目标 `symbol` 的 `content_hash` 未变，自动刷新为最新 `start_line–end_line`，导览高亮不断裂。
  - **逻辑演进告警**：若目标 `symbol` 已删除或 `content_hash` 变化，将该导览步或掌握记录标记为 `drifted`（前端以橙色徽标 + 文字提示「关联源码已变更，建议复核」），不静默误导用户。

### 支柱 3：前置隐藏 Rubric 的有界费曼验证 &「双源正交」项目深挖面试引擎
- **前置锁定隐藏评分锚点（Pre-Grounded Hidden Rubric）**：
  - 无论在学习关键点出理解题，还是在面试演练中发问，服务端**先读取目标模块真实源码块**，生成并持久化前端不可见的 `HiddenRubric`（含 `target_evidence_ids`、`must_cover_points`、`common_misconceptions`、`progressive_hints`），前端仅接收题干。
- **有界状态转移协议（Bounded Probing State Machine）**：
  - 卡住求助 → 按级下发 `progressive_hints`（先提示责任模块/函数名，再提示局部代码片段），禁止直接剧透标准答案；
  - 回答含糊 → 触发针对性追问（严格限制单题最多追问 `2` 轮，达到判断目的即收敛）；
  - 评估收敛 → 输出结构化缺口诊断：**讲对了哪点**、**混淆了哪两个概念**、**一键回看对应源码行区间**。
- **面试演练的「双源正交机制」（防八股退化与语境污染）**：
  - **内置结构化工程探针矩阵（Probe & Rubric Matrix）**：提炼自开源系统设计与工程能力框架（覆盖**并发与锁边界、持久化与状态一致性、安全与路径隔离、LLM 上下文与成本控制、检索评测与统计偏差、前端状态同步与流式容错**六大工程切面 × 初级/高级职级梯度）。
  - **严格主次隔离（Source Role Separation）**：
    1. **本地仓库源码 = 唯一事实判据（Ground Truth）**：先由静态图谱抽取出仓库真实技术特征（如 `sqlite_wal + asyncio_lock + sse`），再匹配对应探针生成紧贴代码的深挖问题；
    2. **岗位 JD / 用户补充资料 = 选题权重偏置（Topic Bias）**：用户粘贴的 JD 仅用于调整 PPR 抽题权重（优先考察仓库中与岗位要求交集最大的模块），绝不用外部通用八股答案覆盖本仓库真实实现。

### 支柱 4：诚实证据链审计、混合代码检索与全链路容错输出
- **多语言混合代码检索与多文件分散度控制**：[repo_search.py](repo_search.py) 新增 `HybridCodeRepositorySearch`，支持多语言 AST/大括号符号分块、SQLite FTS5 BM25 × 硅基流动 `BAAI/bge-m3` 向量（本地缓存）RRF 融合排序、`BAAI/bge-reranker-v2-m3` 对前 40 个候选重排（远程失败时分级降级并冷却 60 秒重试，见 [retrieval_models.py](retrieval_models.py)）、源码槽位优先分配与单文件首轮最多 `3` 块的分散度约束；Web 工作台单次检索扩容至 `16` 条 / `8,000` tokens（CLI 与 SWE-QA-Pro 保持 `5` 条 / `4,000` tokens 基线不变）。
- **缺口驱动闭环、固定间隔网关重试与全链路兜底输出**：升级 [llm_demo.py](llm_demo.py) 的 `assess_evidence` 输出结构化 `missing_information` 并拦截工具重复调用；内置 `FixedIntervalRetryLLM`（网关瞬时错误按固定 `10s` 间隔、最多重试 `6` 次）；启用 `guarantee_output=True` 与中断会话自动恢复，确保任何网关异常下均能输出带真实源码引用的可读总结。
- **后置确定性引用审计器（Citation Auditor）**：回答生成后用纯代码核对正文中所有 `[EVIDENCE:<id>]`，标记三态：
  - `LOCATED`：证据 ID 存在于本轮工具结果，精确反查文件、行号与符号（UI 标为**「代码来源可定位」**，不夸大为「结论已验证」）；
  - `TRUNCATED_SOURCE`：引用的证据块曾受 Token 预算截断，提示可展开原文件上下文核对；
  - `UNGROUNDED_ID`：模型编造的无效 ID，自动剥离并记录诊断标记。
- **四层正交状态隔离与时间旅行对齐**：
  1. **L1 本轮瞬态**：`prepare_turn` 归零，受 [request_budget.py](request_budget.py) 消息组配对裁减保护；
  2. **L2 会话 Checkpoint（`checkpoints.sqlite`）**：按 `thread_id` 存对话与滚动摘要；当用户触发旧消息分叉重跑（`repeat_message_index`）时，同步按 `turn_index` 归档/清理后续被替换分支的证据快照，消除状态残留；
  3. **L3 工作区语义偏好记忆（`long_term_memory.sqlite`）**：[memory.py](memory.py) bge-m3 向量去重存储（向量按模型标记，换模型自动重算），补齐列表查看、手动新增、纠错编辑、软删除与「自动提取开关」；
  4. **L4 结构化认知掌握账本（`workbench.sqlite` 关系表）**：独立存储模块/概念掌握状态、Rubric 判断依据、智能锚点与用户手动覆盖，坚决不混入向量库。
- **前端三图解耦**：视觉与交互上严格区分 **① 项目架构图**（代码怎么跑）、**② 学习路线导览图**（下一步学什么、哪块已掌握/已漂移）、**③ 本轮执行与预算轨迹**（StateGraph 节点进度与证据命中）。

---

## 三、架构红线与兼容约束

> [!WARNING]
> 以下安全与工程边界在全栈改造中必须全程保持，不得破坏：
> 1. **本机访问与目录边界**：保持 [web_app.py](web_app.py) 的 Loopback + Origin 校验与原生 Tk 模态目录选择器，绝不开放前端提交任意绝对路径；源码片段定位接口必须复用 [project_docs.py](project_docs.py) 的 `_safe_workspace_doc_path` 安全防线。
> 2. **MCP 只读工具契约与评测兼容**：`project_docs.py` 严格维持只读工具边界，CLI 保持 `ALLOWED_DOCS` 固定白名单；对 `llm_demo.py`、`repo_search.py` 的扩展保持默认签名兼容，不破坏 `experiments/swe_qa_pro/` 评测复现。
> 3. **零外部依赖测试与中文版本规范**：所有单元测试必须使用 Fake LLM、临时 SQLite 与 Fake Embedding 离线通过（无需 `.env` 密钥或网络）；所有 Git 提交记录与版本说明统一使用简体中文。

---

## 四、分阶段实施路线（M1 → M4 垂直切片）

### 里程碑 1（M1）：工作台底座重塑 + 诚实证据链审计 + 长期记忆可控管理
**核心交付**：将现有界面彻底改造为高可读性的「项目学习工作台」，打通结构化源码证据定位、按轮证据归档、分叉重跑对齐与长期记忆管理。

1. **后端改造**
   - **证据结构化与审计**（[llm_demo.py](llm_demo.py)、[project_docs.py](project_docs.py)、[web_app.py](web_app.py)）：
     - 工具调用幂等去重拦截；`assess_evidence` 支持返回 `sufficient`、`supported_evidence_ids`、`missing_information`；
     - Web 图默认启用证据 ID 引用并接入后置确定性 `CitationAuditor`；
     - 在 `workbench.sqlite` 新增 `turn_runs` 表，按 `(thread_id, turn_index)` 归档每轮结构化证据块、引用审计结果与节点轨迹；旧提问重跑时自动清理 `turn_index` 之后的快照；
     - 新增只读安全源码上下文读取接口 `GET /api/workspaces/{workspace_id}/snippet?path=...&start=...&end=...`。
   - **长期记忆 CRUD 与自动提取开关**（[memory.py](memory.py)、[web_app.py](web_app.py)）：
     - `LongTermMemoryStore` 新增 `list_memories`、`add_memory`、`update_memory`、`delete_memory`（软删除 `active = 0`）；
     - `workbench` 表新增 `auto_extract_memory` 布尔开关（默认开启；关闭后跳过自动写入但保留检索与手动维护），暴露 `/api/workspaces/{workspace_id}/memories` 与设置接口。
2. **前端改造**（`frontend/src/`）
   - **模块化拆分与排版升级**：将 [frontend/src/App.tsx](frontend/src/App.tsx) 拆分为 `Sidebar`、`ConversationPane`、`EvidenceInspector`、`MemoryDrawer` 等独立组件；修正 [frontend/src/styles.css](frontend/src/styles.css) 中 7–9px 过小字号（正文提升至 15–16px，辅助路径/标签提升至 12–13px），强化代码块、表格与 Mermaid 可读性。
   - **三态与通用引导**：清理重复按钮与无响应装饰元素；首屏提供适配任意仓库的任务入口（「了解项目全貌」「追踪一个功能」「解释一个概念」）；清晰区分历史会话固定项目与新会话默认项目；补齐 SSE 未收到终止事件的断流告警。
   - **代码依据优先面板**：右侧首屏优先展示结构化文件/行号卡片与回答内 `[EVIDENCE:...]` 点击高亮联动，准确区分「尚未提问 / 正在查找 / 未使用项目资料 / 模型判断资料不足 / 正在补查」；StateGraph 轨迹与会话摘要收拢为可展开技术细节；接入长期记忆管理面板。

---

### 里程碑 2（M2）：PPR 双模仓库地图 + Swimm 式防漂移 CodeTour 学习导览
**核心交付**：解决首次打开陌生仓库的冷启动迷茫，提供零幻觉浅层架构图与分步可交互代码导览。

1. **后端改造**
   - 新建 `repo_map.py`：基于 AST / 模块导入关系构建有向符号依赖图，实现无偏 PageRank（识别入口与核心枢纽）与带种子偏置的 Personalized PageRank（切功能调用链），附带 Merkle 目录指纹缓存与符号表门禁校验器。
   - 新建或扩展学习路线存储（`workbench.sqlite` 中新增 `repo_maps`、`learning_plans`、`learning_steps` 表）：每步保存 `SmartAnchor(path, symbol, start_line, end_line, content_hash)`，读取时自动执行行号平移自愈或 `drifted` 标记。
   - 新增 API：项目浅层架构概览生成/刷新、轻量「学习目标 + 已有认知」诊断建路线、学习步骤状态更新（完成 / 跳过 / 聚焦讲解）。
2. **前端改造**
   - 主工作区增加「引导学习」与「自由问答」无缝切换顶栏（不阻挡随时直接提问）。
   - 实现轻量目标/基础选择卡、可点击节点的项目浅层架构图，以及 `CodeTour` 式分步导览条（上一步 / 下一步联动右侧源码上下文高亮，橙色提示已漂移步骤）。

---

### 里程碑 3（M3）：前置隐藏 Rubric 费曼验证状态机 + L4 结构化认知掌握账本
**核心交付**：实现「边读边验证」闭环，精确指出概念混淆点并沉淀可纠错掌握记录。

1. **后端改造**
   - 新建 `learning_engine.py`（显式 LangGraph 子图/协议状态机）：
     - 出题节点：基于当前学习步源码块生成题干（预测下一步 / 找责任模块 / 无术语复述因果）并持久化服务端 `HiddenRubric`；
     - 交互评估节点：支持请求渐进式代码线索（`Hint 1: 模块/符号` → `Hint 2: 关键代码段`）、歧义有界追问（最多 2 轮）与最终结构化缺口诊断（参考得分、讲对点、混淆概念对、回看证据锚点）。
   - 在 `workbench.sqlite` 新增独立的 `mastery_records` 与 `practice_attempts` 表：记录每个核心模块/概念的掌握状态、判断依据、关联代码 `content_hash`（代码重构自动标待复核）及用户手动纠错覆盖接口。
2. **前端改造**
   - 在学习导览步中嵌入交互式「理解检验卡」（申请线索、提交复述、追问对话、结构化缺口对照卡与一键跳源码）。
   - 侧栏与项目页接入「从薄弱处继续学习」快捷入口与「项目掌握账本」抽屉（展示判断依据并支持一键手动覆盖纠错）。

---

### 里程碑 4（M4）：双源正交（源码事实 × 工程探针矩阵）项目深挖面试演练
**核心交付**：提供主动开启的真实工程深挖模拟面试与三维结题复盘报告。

1. **后端改造**
   - 新建 `interview_engine.py` 与结构化探针配置 `interview_probes.py`（内置六大工程切面探针与初/高级评估量表）：
     - 场景初始化：接收目标岗位、级别与可选 JD，利用 JD 对仓库 PPR 图做选题权重偏置，抽取高相关真实代码模块匹配工程探针；
     - 单题逐轮追问状态机：一次只问一道，围绕仓库真实实现按「设计动机 → 边界/故障场景 → 工程权衡」追问（每题上限 2 轮追问），复用 `HiddenRubric` 防剧透与客观锚定；
     - 结题汇总报告：按「事实准确性（对照仓库源码）」「工程推理深度」「表达结构清晰度」输出三维评价，并将薄弱项映射回 `learning_steps` / `mastery_records`。
2. **前端改造**
   - 新增由用户主动进入的「面试演练」模式配置面板（岗位、级别、可选粘贴 JD，默认不打断正常学习）。
   - 实现专注的单题面试问答流、实时题目进度指示与结题复盘报告卡片（点击薄弱项直接跳转到对应代码模块或学习导览步骤复习）。

---

## 五、全链路验证方案

每个里程碑合入前均执行以下双端验证清单：

1. **后端离线回归与编译检查**（使用项目 Python 3.13 环境，全程断网无 API Key 可跑通）：
   ```powershell
   python -m unittest discover -v
   python -m compileall -q main.py llm_demo.py memory.py project_docs.py repo_search.py retrieval_models.py request_budget.py repo_map.py learning_engine.py interview_probes.py interview_engine.py web_app.py experiments tests
   python -m pip check
   ```
   - 专项单测覆盖：PPR 图排序确定性、符号表门禁拦截幻觉路径、代码行平移自愈与哈希漂移检测、工具重复调用幂等拦截、`CitationAuditor` 三态分类、Checkpoint 分叉重跑快照清理、`HiddenRubric` 追问轮数上限与防泄露、双源面试探针隔离。
2. **前端单测与生产构建检查**（`frontend/` 目录）：
   ```powershell
   npm.cmd test
   npm.cmd run build
   ```
   - 专项组件单测覆盖：Markdown/Mermaid/引用标签渲染、三态证据面板文案准确性、导览锚点状态展示与掌握账本交互。
3. **本机真实工作台端到端走查**：
   - 覆盖首次选目录（含取消）、切换项目、旧会话跨项目标识、长回答代码/表格/Mermaid 排版、窄屏抽屉、理解题线索到评估闭环、面试演练到回链复习全流程。
