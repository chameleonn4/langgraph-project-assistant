# Project guide

A Chinese-language learning project for LangGraph and MCP with a local authenticated Web workbench. Use Python 3.13; `.python-version` records the intended runtime. The full assistant is `llm_demo.py`; `main.py` remains a tiny one-node StateGraph example. `web_app.py` serves the API and the built React frontend.

## Current architecture

`llm_demo.py` compiles a custom `StateGraph` with these paths:

- Ordinary conversation: `prepare_turn → retrieve_memory → analyze → summarize → extract_memory → END`. The model answers directly from `analyze`; no greeting or calculator branches exist.
- Project question: `analyze → execute_tools → assess_evidence → final_answer → summarize → extract_memory → END`.
- Insufficient evidence: after assessment, `plan_followup` may select the next tools. The graph reassesses after each round, stops early on sufficient evidence, and uses `MAX_RETRIEVAL_ROUNDS = 4` as the upper bound.

`project_docs.py` exposes precisely `search_project_docs(query)` and `read_project_doc(doc_id)` through FastMCP. `ALLOWED_DOCS` is the file allowlist. Both tools are read-only, reject paths outside the allowlist, and bound result size. Do not add arbitrary path or write tools.

Production CLI and Web tools use `tuned_project_docs_server`: SQLite FTS5 with BM25 ranking and a 4,000 model-token budget per tool reply. CLI indexes only `ALLOWED_DOCS`; Web indexes safe workspace files. The server context owns and closes its in-memory index. Benchmark defaults share the same evidence budget; the baseline remains available for comparisons.

The CLI connects the in-process FastMCP server through `langchain.mcp.MCPAdapter`, binds its tools to `ChatOpenAI`, and uses LangGraph `ToolNode` to execute tool calls. The `langchain.mcp` namespace is beta. Keep the explicit graph; do not replace it with a large agent abstraction, vector database, UI, or external MCP service without a new requirement.

## State and persistence

`ConversationState` is the graph schema. `messages` uses LangGraph `add_messages`; model responses, tool calls, tool results and final answers append to conversation history. `prepare_turn` sets `current_task` and resets per-turn fields (`steps`, `retrieval_plan`, `retrieval_round`, `tool_results`, and `retrieved_memories`). `execute_tools` stores tool results and increments the retrieval round. `assess_evidence` sets the evidence status.

`AsyncSqliteSaver` checkpoints by `thread_id` in `memory/checkpoints.sqlite`. This store is not bound to `user_id`; never share a thread ID across users. `LongTermMemoryStore` is separate, uses local Qwen embeddings and SQLite, and is keyed by `user_id`. Summary text and `summary_message_count` live in checkpointed graph state. Keep these scopes distinct.

## Files and runtime data

- `main.py`: minimal single-node graph lesson.
- `llm_demo.py`: full assistant model, graph, async CLI and state updates.
- `project_docs.py`: local read-only MCP server and file-access boundary.
- `memory.py`: local embedding wrapper and long-term memory store.
- `web_app.py`: local FastAPI service, accounts, workspaces, threads and streaming runs.
- `repo_search.py` and `request_budget.py`: shared repository search and model-request budgeting used by the assistant and SWE-QA-Pro experiments.
- `experiments/swe_qa_pro/prepare.py`: pinned benchmark question, source-snapshot and judge-prompt preparation.
- `experiments/swe_qa_pro/runner.py`: benchmark generation, judging and paired comparison. `both` runs only `baseline` and `fts5_bm25`; local retrieval strategies are selected separately.
- `experiments/swe_qa_pro/local_rag.py`: VLM code chunking, local Qwen index preparation, dense/hybrid retrieval and reranking.
- `experiments/swe_qa_pro/io.py`, `retry.py` and `trace.py`: benchmark JSONL validation, model retry and request diagnostics.
- `frontend/`: React / TypeScript / Vite UI; Node.js 24 LTS and npm.
- `tests/app/`: offline assistant graph, MCP, checkpoint, API and account tests.
- `tests/shared/`: shared repository search and request-budget tests.
- `tests/swe_qa_pro/`: benchmark preparation, run, RAG, JSONL, retry and trace tests.
- `README.md`: setup, graph diagram, tool contract, state explanation and learning points.
- `.env.example`: configuration reference. Never read or print `.env` values into tool output or commit them.
- `memory/`, `models/`, `.venv*/`, `.pip-cache/`, `.test-tmp/`, `frontend/node_modules/`, `frontend/dist/`, `deliverables/`: ignored runtime data, environments or generated outputs.

## Validation

From the project directory with the Python 3.13 environment active:

```powershell
python -m unittest discover -v
python -m compileall -q main.py llm_demo.py memory.py project_docs.py repo_search.py request_budget.py web_app.py experiments tests
python -m pip check
```

From `frontend/`, run `npm ci`, `npm test`, and `npm run build`. Build before starting the backend to enable the Web UI. Web workspace tools bind to each authenticated user's selected canonical root; the CLI retains the fixed `ALLOWED_DOCS` allowlist. Web memory is scoped by `(user_id, workspace_id)`.

Tests should use a fake chat model, temporary SQLite databases and fake embedding vectors. They must not require a gateway key, network calls, or a model download. Also validate the graph's ordinary direct-answer path, tool loop limit, MCP path allowlist, and persistence across graph instances.
