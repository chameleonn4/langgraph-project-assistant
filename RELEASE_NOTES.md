# SWE-QA-Pro 评测与 FTS5/BM25 检索

本次版本补齐“当前逐行词项检索 baseline”和“SQLite FTS5/BM25 分块检索”的对照评测流程，可准备数据、运行两组 Agent、评分和输出逐题比较报告。

## 本次内容

- 增加 Python AST、Markdown 标题、YAML 顶层配置节分块；无法结构化解析的文本按行分块，长块有重叠窗口。
- SQLite FTS5 建立内存索引，使用其 BM25 函数排序；两组共用 LangGraph 流程、最多两轮工具执行、每次工具回复 4,000 token 预算和证据 ID 引用。
- 固定 SWE-QA-Pro 数据集 revision 和官方仓库 revision。开发集为每仓库 2 题，共 52 题；另有 208 题互斥留出集，准备 26 个指定 commit 的源码快照。
- 使用官方 judge prompt 的五项 1–10 分评分，总分 5–50；输出逐题分差、胜平负、按仓库重采样的 95% bootstrap 区间、token 用量和耗时。
- 按题保存答案、工具轨迹、引用和模型调用用量；生成与评分支持断点续跑，并检查冻结配置（含 judge 接口地址），避免混合不同设置的结果。保留生成失败记录，统计时按每题最后一次尝试去重。
- 对评测 generation 和 judge 的模型请求，网络超时、连接错误、408、409、429 和 5xx 固定等待 10 秒，最多重试 5 次；不采用响应中的 `Retry-After` 值。认证、无效请求和上下文超限不重试。重新运行会恢复已耗尽的瞬时失败，跳过成功和永久失败题；进程重启后会从该题开头运行，可能重复先前成功调用。证据截断作为质量标记，不视为 API 失败。本策略不覆盖 Hugging Face/GitHub 数据下载，也不改变普通 CLI/Web 助手。
- 清理本地近似 judge、重复配置调用、无调用方的检索读取包装和重复测试定义；评分提示词下载失败时直接报错。

## 获取与运行

需要 Python 3.13；Web 前端需要 Node.js 24 和 npm。源码归档解压后，按 [README](README.md#环境) 创建环境、安装 `requirements.txt`，从 `.env.example` 配置本地 `.env`。先运行离线测试：

```powershell
python -m unittest discover -v
python -m pip check
```

准备和运行评测：

```powershell
python swe_qa_eval.py
python swe_qa_runner.py run --strategy both
python swe_qa_runner.py judge --input benchmark_data/swe_qa_pro/runs/baseline.jsonl --output benchmark_data/swe_qa_pro/runs/baseline.judged.jsonl
python swe_qa_runner.py judge --input benchmark_data/swe_qa_pro/runs/fts5_bm25.jsonl --output benchmark_data/swe_qa_pro/runs/fts5_bm25.judged.jsonl
python swe_qa_runner.py compare --baseline benchmark_data/swe_qa_pro/runs/baseline.judged.jsonl --treatment benchmark_data/swe_qa_pro/runs/fts5_bm25.judged.jsonl --output benchmark_data/swe_qa_pro/runs/comparison.json
```

准备阶段需要访问 Hugging Face 和 GitHub。生成与 judge 使用自行配置的模型接口，会产生 API 调用。模板中的内网网关需要相应网络环境，可替换为自己的 OpenAI 兼容服务。更多命令和留出集运行方法见 [评测说明](README.md#swe-qa-pro-检索对照)。

## 验证与限制

- 本地 Python 离线回归 122 项通过，前端测试 2 项通过，TypeScript 检查及 Vite 构建通过，`pip check` 和 diff 空白检查通过。
- 已校验 52/208 题互斥、26 个仓库的源码快照 commit 元数据和官方 prompt 哈希。数据及快照只保存在本地，不进入发布归档。
- 本次交付评测能力，尚未执行真实模型的两组跑分，没有质量提升或 token 节省的实验结论。
- 每仓库语料最多扫描 1,500 个文件、30 MB 文本；不支持的文件类型、符号链接和不符合安全访问规则的文件不进入语料。
- 52 题用于开发调优；最终结论需要冻结方案后在 208 题留出集复测。模型 temperature 为 0 也不保证远端服务逐字确定。
- 引用指标验证 ID 是否来自本轮工具结果，尚不判断引用是否支持具体论断。
- 新增评测和检索模块的函数 CRAP 均低于 10；原有图和 MCP 工具入口仍有高复杂度函数。检索 mutation testing 杀死 87/93 个变异（93.5%），剩余 6 个仅改变空区间或空前缀计算，不改变返回证据，未计为杀死。
- 新增 `llm_retry.py` 的函数 CRAP 均低于 10，mutation testing 39/39 全部杀死；本次修改的 runner 函数 CRAP 也均低于 10。
- Vite 构建存在 Mermaid 等依赖产生的大文件提示；构建成功，首次加载体积仍可优化。

## 发布范围

源码、测试、依赖声明与文档进入 Git。`.env`、`benchmark_data/`、模型缓存、数据库、coverage、`.metrics/`、`target/`、虚拟环境、`node_modules/` 和 `dist/` 均排除。GitHub Release 创建、tag 和 push 等待审核。
