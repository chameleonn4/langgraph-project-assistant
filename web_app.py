# 文件用途：运行本机 FastAPI 工作台、工作区、会话和流式图调用。
"""Single-user local web interface for the LangGraph learning assistant."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import os
import sqlite3
import uuid
from contextlib import AsyncExitStack
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable
from urllib.parse import urlsplit

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain.mcp import MCPAdapter
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel, Field

from llm_demo import _visible_messages, build_graph, create_llm, project_path
from memory import LocalEmbeddingModel, LongTermMemoryStore
from project_docs import tuned_project_docs_server

logger = logging.getLogger("langgraph_web")
LOCAL_USER_ID = "local-web"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Registry:
    """Store local projects and thread metadata; LangGraph stores messages."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS workspaces (
                    workspace_id TEXT PRIMARY KEY,
                    canonical_path TEXT NOT NULL UNIQUE,
                    display_name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    last_used_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS threads (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id),
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS workbench (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    active_workspace_id TEXT REFERENCES workspaces(workspace_id)
                );
                INSERT OR IGNORE INTO workbench(singleton) VALUES (1);
                CREATE INDEX IF NOT EXISTS idx_threads_workspace ON threads(workspace_id);
                """
            )

    @contextmanager
    def _connection(self):
        connection = sqlite3.connect(str(self.path), timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=15000")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    _workspace_query = (
        "SELECT workspaces.*, "
        "(SELECT COUNT(*) FROM threads WHERE threads.workspace_id = workspaces.workspace_id) AS thread_count "
        "FROM workspaces"
    )
    _thread_query = (
        "SELECT threads.*, workspaces.display_name AS workspace_name "
        "FROM threads JOIN workspaces USING (workspace_id)"
    )

    def create_thread(self, title: str, workspace_id: str) -> dict[str, str] | None:
        thread_id = str(uuid.uuid4())
        now = utc_now()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            workspace = connection.execute(
                "SELECT display_name FROM workspaces WHERE workspace_id = ?", (workspace_id,)
            ).fetchone()
            if workspace is None:
                return None
            connection.execute(
                "INSERT INTO threads(id, workspace_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (thread_id, workspace_id, title, now, now),
            )
            connection.execute("UPDATE workspaces SET last_used_at = ? WHERE workspace_id = ?", (now, workspace_id))
        return {
            "id": thread_id, "workspace_id": workspace_id, "workspace_name": workspace["display_name"],
            "title": title, "created_at": now, "updated_at": now,
        }

    def list_threads(self) -> list[dict[str, str]]:
        with self._connection() as connection:
            rows = connection.execute(self._thread_query + " ORDER BY threads.updated_at DESC").fetchall()
        return [dict(row) for row in rows]

    def get_thread(self, thread_id: str) -> dict[str, str] | None:
        with self._connection() as connection:
            row = connection.execute(self._thread_query + " WHERE threads.id = ?", (thread_id,)).fetchone()
        return dict(row) if row is not None else None

    def touch_thread(self, thread_id: str, first_message: str) -> None:
        with self._connection() as connection:
            connection.execute(
                "UPDATE threads SET title = CASE WHEN title = '新对话' THEN ? ELSE title END, updated_at = ? WHERE id = ?",
                (first_message[:42], utc_now(), thread_id),
            )
            connection.execute(
                "UPDATE workspaces SET last_used_at = ? WHERE workspace_id = (SELECT workspace_id FROM threads WHERE id = ?)",
                (utc_now(), thread_id),
            )

    def delete_thread(self, thread_id: str) -> None:
        with self._connection() as connection:
            connection.execute("DELETE FROM threads WHERE id = ?", (thread_id,))

    def list_workspaces(self) -> dict[str, Any]:
        with self._connection() as connection:
            rows = connection.execute(self._workspace_query + " ORDER BY last_used_at DESC").fetchall()
            active = connection.execute("SELECT active_workspace_id FROM workbench WHERE singleton = 1").fetchone()
        return {
            "items": [dict(row) for row in rows],
            "active_workspace_id": active["active_workspace_id"],
        }

    @staticmethod
    def _set_active_workspace(connection: sqlite3.Connection, workspace_id: str) -> None:
        connection.execute("UPDATE workbench SET active_workspace_id = ? WHERE singleton = 1", (workspace_id,))

    def add_workspace(self, canonical_path: Path) -> dict[str, Any]:
        path_text = os.path.normcase(str(canonical_path))
        now = utc_now()
        with self._connection() as connection:
            saved = connection.execute(
                "INSERT INTO workspaces(workspace_id, canonical_path, display_name, created_at, last_used_at) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT(canonical_path) DO UPDATE SET last_used_at = excluded.last_used_at "
                "RETURNING *",
                (str(uuid.uuid4()), path_text, canonical_path.name or path_text, now, now),
            ).fetchone()
            self._set_active_workspace(connection, saved["workspace_id"])
            row = connection.execute(self._workspace_query + " WHERE workspace_id = ?", (saved["workspace_id"],)).fetchone()
        return dict(row)

    def get_workspace(self, workspace_id: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(self._workspace_query + " WHERE workspace_id = ?", (workspace_id,)).fetchone()
        return dict(row) if row is not None else None

    def get_active_workspace(self) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                self._workspace_query + " JOIN workbench ON workspaces.workspace_id = workbench.active_workspace_id"
            ).fetchone()
        return dict(row) if row is not None else None

    def activate_workspace(self, workspace_id: str) -> str | None:
        now = utc_now()
        with self._connection() as connection:
            updated = connection.execute(
                "UPDATE workspaces SET last_used_at = ? WHERE workspace_id = ?", (now, workspace_id)
            )
            if not updated.rowcount:
                return None
            self._set_active_workspace(connection, workspace_id)
        return now

    def delete_workspace(self, workspace_id: str) -> str:
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(self._workspace_query + " WHERE workspace_id = ?", (workspace_id,)).fetchone()
            if row is None:
                return "missing"
            if row["thread_count"]:
                return "in_use"
            connection.execute(
                "UPDATE workbench SET active_workspace_id = ("
                "SELECT workspace_id FROM workspaces WHERE workspace_id != ? ORDER BY last_used_at DESC LIMIT 1"
                ") WHERE active_workspace_id = ?",
                (workspace_id, workspace_id),
            )
            connection.execute("DELETE FROM workspaces WHERE workspace_id = ?", (workspace_id,))
        return "deleted"


class ThreadInput(BaseModel):
    title: str = Field(default="新对话", min_length=1, max_length=100)
    workspace_id: str | None = Field(default=None, min_length=1, max_length=64)


class RunInput(BaseModel):
    message: str = Field(min_length=1, max_length=6000)
    repeat_message_index: int | None = Field(default=None, ge=0)


@asynccontextmanager
async def _default_runtime(data_dir: Path) -> AsyncIterator[dict[str, Any]]:
    llm = create_llm()
    checkpoint_path = project_path(os.getenv("LANGGRAPH_CHECKPOINT_DB", "memory/checkpoints.sqlite"))
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    memory_path = project_path(os.getenv("LANGGRAPH_MEMORY_DB", "memory/long_term_memory.sqlite"))
    embedding_name = os.getenv("EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B").strip()
    embedding_cache = project_path(os.getenv("EMBEDDING_CACHE_DIR", "models/embeddings"))
    memory_store = LongTermMemoryStore(
        memory_path,
        LocalEmbeddingModel(embedding_name, cache_dir=embedding_cache),
        top_k=int(os.getenv("MEMORY_TOP_K", "5")),
        min_similarity=float(os.getenv("MEMORY_MIN_SIMILARITY", "0.25")),
    )
    try:
        async with AsyncSqliteSaver.from_conn_string(str(checkpoint_path)) as checkpointer:
            graph_cache: dict[str, Any] = {}
            adapter_stacks: dict[str, AsyncExitStack] = {}
            graph_lock = asyncio.Lock()

            async def graph_for_workspace(workspace: dict[str, Any]):
                workspace_id = workspace["workspace_id"]
                async with graph_lock:
                    if workspace_id in graph_cache:
                        return graph_cache[workspace_id]
                    stack = AsyncExitStack()
                    await stack.__aenter__()
                    try:
                        server = stack.enter_context(tuned_project_docs_server(
                            workspace["canonical_path"], dynamic=True,
                            token_counter=llm.get_num_tokens,
                        ))
                        adapter = await stack.enter_async_context(
                            MCPAdapter(server)
                        )
                        graph = build_graph(
                            llm,
                            tools=await adapter.list_tools(),
                            checkpointer=checkpointer,
                            max_history_messages=int(os.getenv("MEMORY_MAX_MESSAGES", "12")),
                            memory_store=memory_store,
                            summary_trigger_messages=int(os.getenv("SUMMARY_TRIGGER_MESSAGES", "12")),
                            summary_recent_messages=int(os.getenv("SUMMARY_RECENT_MESSAGES", "12")),
                        )
                    except Exception:
                        await stack.aclose()
                        raise
                    graph_cache[workspace_id] = graph
                    adapter_stacks[workspace_id] = stack
                    return graph

            async def discard_workspace(workspace_id: str):
                async with graph_lock:
                    graph_cache.pop(workspace_id, None)
                    stack = adapter_stacks.pop(workspace_id, None)
                    if stack:
                        await stack.aclose()

            try:
                yield {
                    "graph_for_workspace": graph_for_workspace,
                    "discard_workspace": discard_workspace,
                    "checkpointer": checkpointer,
                    "memory_store": memory_store,
                }
            finally:
                for stack in adapter_stacks.values():
                    await stack.aclose()
    finally:
        memory_store.close()
        llm.root_client.close()


def _event(name: str, payload: dict[str, Any]) -> str:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"event: {name}\ndata: {data}\n\n"


def _safe_node_payload(node: str, update: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {"node": node}
    for key in ("answer", "retrieval_plan", "retrieval_round", "evidence_assessment", "steps"):
        if key in update:
            payload[key] = update[key]
    if "retrieved_memories" in update:
        payload["retrieved_memories"] = [
            {key: memory.get(key) for key in ("content", "score")}
            for memory in update["retrieved_memories"][:5]
        ]
    if "tool_results" in update:
        payload["tool_results"] = [
            {
                "name": result.get("name", "tool"),
                "content": str(result.get("content", ""))[:2400],
                "file_paths": result.get("file_paths", [])[:20],
            }
            for result in update["tool_results"][-4:]
        ]
    if "conversation_summary" in update:
        payload["conversation_summary"] = str(update["conversation_summary"])[:3000]
    if "memory_candidates" in update:
        payload["memory_candidates"] = [str(item)[:500] for item in update["memory_candidates"][:8]]
    return payload


async def _repeat_message_checkpoint(graph: Any, config: dict[str, Any], message_index: int):
    """Find the checkpoint immediately before a visible user message."""

    snapshot = await graph.aget_state(config)
    visible = _visible_messages((snapshot.values or {}).get("messages", []))
    if message_index >= len(visible) or visible[message_index]["role"] != "user":
        raise HTTPException(status_code=409, detail="要重复运行的提问已不在当前会话中。")
    prompt = visible[message_index]["content"]
    prefix = visible[:message_index]
    async for candidate in graph.aget_state_history(config):
        candidate_messages = _visible_messages((candidate.values or {}).get("messages", []))
        if candidate_messages == prefix:
            return prompt, candidate.config
    raise HTTPException(status_code=409, detail="找不到该提问之前的会话状态，请重新打开会话后再试。")


def _pick_local_directory() -> str | None:
    """Open the Python host's native directory chooser; no browser path is accepted."""

    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    try:
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(
            parent=root,
            title="选择要分析的本地项目目录",
            mustexist=True,
        )
        return selected or None
    finally:
        root.destroy()


_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host.casefold() == "localhost"


def _origin_allowed(origin: str, host: str, allowed_origins: set[str]) -> bool:
    try:
        parsed = urlsplit(origin)
    except ValueError:
        return False
    if (parsed.hostname or "").casefold() not in _LOCAL_HOSTS:
        return False
    return parsed.netloc.casefold() == host.casefold() or origin.rstrip("/").casefold() in allowed_origins


def _ensure_local_api_request(request: Request, allowed_origins: set[str]) -> None:
    if (request.url.hostname or "").casefold() not in _LOCAL_HOSTS:
        raise HTTPException(status_code=403, detail="本地工作台仅允许通过本机地址使用。")
    client_host = request.client.host if request.client else ""
    if not _is_loopback(client_host):
        raise HTTPException(status_code=403, detail="本地工作台仅允许本机请求。")
    origin = request.headers.get("origin")
    if origin and not _origin_allowed(origin, request.headers.get("host", ""), allowed_origins):
        raise HTTPException(status_code=403, detail="工作台请求来源不匹配。")


def _canonical_directory(value: str | Path) -> Path:
    try:
        path = Path(value).resolve(strict=True)
        if not path.is_dir():
            raise ValueError("所选位置不是可访问的目录。")
        with os.scandir(path) as entries:
            next(entries, None)
    except (OSError, RuntimeError):
        raise ValueError("所选目录不存在或当前服务进程无法读取。") from None
    return path


def _revalidate_workspace(workspace: dict[str, Any]) -> Path:
    try:
        stored = Path(workspace["canonical_path"])
        current = stored.resolve(strict=True)
        if not current.is_dir() or os.path.normcase(str(current)) != os.path.normcase(str(stored)):
            raise ValueError
        with os.scandir(current) as entries:
            next(entries, None)
        return current
    except (KeyError, OSError, RuntimeError, ValueError):
        raise HTTPException(status_code=409, detail="项目目录已移动或不可读取，请重新选择项目。") from None


def create_app(
    *,
    data_dir: Path | None = None,
    runtime_factory: Callable[[], Any] | None = None,
    directory_picker: Callable[[], str | Path | None] | None = None,
) -> FastAPI:
    """Build the API; runtime_factory keeps route behavior testable without a model."""

    base_dir = Path(__file__).resolve().parent
    chosen_data_dir = data_dir or Path(os.getenv("WEB_DATA_DIR", "memory"))
    if not chosen_data_dir.is_absolute():
        chosen_data_dir = base_dir / chosen_data_dir
    registry_path = chosen_data_dir / "workbench.sqlite"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.registry = Registry(registry_path)
        manager = runtime_factory() if runtime_factory else _default_runtime(chosen_data_dir)
        async with manager as resources:
            app.state.graph = resources.get("graph")
            app.state.graph_for_workspace = resources.get("graph_for_workspace")
            app.state.discard_workspace_graph = resources.get("discard_workspace")
            app.state.checkpointer = resources.get(
                "checkpointer", getattr(app.state.graph, "checkpointer", None)
            )
            app.state.memory_store = resources.get("memory_store")
            app.state.thread_locks = {}
            yield

    app = FastAPI(title="LangGraph Lab", version="1.0.0", lifespan=lifespan)
    origins = {
        origin.strip().rstrip("/").casefold()
        for origin in os.getenv("WEB_ALLOWED_ORIGINS", "").split(",")
        if origin.strip()
    }

    @app.middleware("http")
    async def restrict_remote_api(request: Request, call_next):
        if request.url.path == "/api" or request.url.path.startswith("/api/"):
            try:
                _ensure_local_api_request(request, origins)
            except HTTPException as exc:
                return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
        return await call_next(request)

    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=sorted(origins),
            allow_methods=["GET", "POST", "PUT", "DELETE"],
            allow_headers=["Content-Type"],
        )

    @app.get("/api/health")
    async def health(request: Request):
        ready = (
            getattr(request.app.state, "graph", None) is not None
            or getattr(request.app.state, "graph_for_workspace", None) is not None
        )
        return Response(
            content=json.dumps({"status": "ready" if ready else "starting"}),
            media_type="application/json",
            status_code=200 if ready else 503,
        )

    @app.get("/api/workspaces")
    async def list_workspaces(request: Request):
        registry: Registry = request.app.state.registry
        return registry.list_workspaces()

    @app.post("/api/workspaces/select", status_code=201)
    async def select_workspace(request: Request):
        picker = directory_picker or _pick_local_directory
        try:
            # Tk must be created on the Python process' UI/main thread. The
            # local modal picker intentionally pauses other requests until it closes.
            selected = picker()
        except Exception:
            logger.exception("Native project directory chooser failed")
            raise HTTPException(
                status_code=503,
                detail="无法打开本机目录选择器。请在有桌面的本机 Python 服务中重试。",
            ) from None
        if not selected:
            return JSONResponse({"cancelled": True}, status_code=200)
        try:
            canonical = _canonical_directory(selected)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        registry: Registry = request.app.state.registry
        workspace = registry.add_workspace(canonical)
        return workspace

    @app.put("/api/workspaces/{workspace_id}/active")
    async def activate_workspace(
        workspace_id: str,
        request: Request,
    ):
        registry: Registry = request.app.state.registry
        workspace = registry.get_workspace(workspace_id)
        if workspace is None:
            raise HTTPException(status_code=404, detail="项目不存在。")
        _revalidate_workspace(workspace)
        last_used = registry.activate_workspace(workspace_id)
        if last_used is None:
            raise HTTPException(status_code=404, detail="项目不存在。")
        workspace["last_used_at"] = last_used
        return workspace

    @app.delete("/api/workspaces/{workspace_id}", status_code=204)
    async def delete_workspace(
        workspace_id: str,
        request: Request,
    ):
        registry: Registry = request.app.state.registry
        result = registry.delete_workspace(workspace_id)
        if result == "missing":
            raise HTTPException(status_code=404, detail="项目不存在。")
        if result == "in_use":
            raise HTTPException(status_code=409, detail="该项目仍关联聊天会话，请先删除相关会话。")
        discard = getattr(request.app.state, "discard_workspace_graph", None)
        if discard:
            await discard(workspace_id)
        return Response(status_code=204)

    @app.get("/api/threads")
    async def list_threads(request: Request):
        registry: Registry = request.app.state.registry
        return registry.list_threads()

    @app.post("/api/threads", status_code=201)
    async def create_thread(
        data: ThreadInput,
        request: Request,
    ):
        registry: Registry = request.app.state.registry
        workspace = (
            registry.get_workspace(data.workspace_id)
            if data.workspace_id
            else registry.get_active_workspace()
        )
        if workspace is None:
            status = 404 if data.workspace_id else 409
            raise HTTPException(status_code=status, detail="请先选择一个可用的分析项目。")
        _revalidate_workspace(workspace)
        thread = registry.create_thread(data.title.strip(), workspace["workspace_id"])
        if not thread:
            raise HTTPException(status_code=409, detail="请先选择一个可用的分析项目。")
        return thread

    async def verified_workspace(request: Request, thread: dict[str, Any]):
        workspace = request.app.state.registry.get_workspace(thread["workspace_id"])
        if workspace is None:
            raise HTTPException(status_code=404, detail="会话关联的项目不存在。")
        _revalidate_workspace(workspace)
        return workspace

    async def graph_for_workspace(request: Request, workspace: dict[str, Any]):
        factory = getattr(request.app.state, "graph_for_workspace", None)
        if factory:
            try:
                return await factory(workspace)
            except Exception:
                logger.exception("Could not initialize a workspace graph")
                raise HTTPException(status_code=409, detail="无法访问当前项目，请重新选择项目。") from None
        graph = getattr(request.app.state, "graph", None)
        if graph is None:
            raise HTTPException(status_code=503, detail="Agent 服务尚未就绪。")
        return graph

    @app.get("/api/threads/{thread_id}")
    async def get_thread(
        thread_id: str,
        request: Request,
    ):
        registry: Registry = request.app.state.registry
        thread = registry.get_thread(thread_id)
        if thread is None:
            raise HTTPException(status_code=404, detail="会话不存在。")
        workspace = await verified_workspace(request, thread)
        graph = await graph_for_workspace(request, workspace)
        snapshot = await graph.aget_state(
            {"configurable": {"thread_id": thread_id}}
        )
        state = snapshot.values or {}
        return {
            **thread,
            "workspace_path": workspace["canonical_path"],
            "messages": _visible_messages(state.get("messages", [])),
            "conversation_summary": state.get("conversation_summary", ""),
            "steps": state.get("steps", []),
            "retrieval_plan": state.get("retrieval_plan", []),
            "evidence_assessment": state.get("evidence_assessment"),
            "retrieved_memories": [
                {key: item.get(key) for key in ("content", "score")}
                for item in state.get("retrieved_memories", [])[:5]
            ],
            "tool_results": [
                {
                    "name": item.get("name", "tool"),
                    "content": str(item.get("content", ""))[:2400],
                    "file_paths": item.get("file_paths", [])[:20],
                }
                for item in state.get("tool_results", [])[-4:]
            ],
            "memory_candidates": state.get("memory_candidates", [])[:8],
        }

    @app.delete("/api/threads/{thread_id}", status_code=204)
    async def delete_thread(
        thread_id: str,
        request: Request,
    ):
        registry: Registry = request.app.state.registry
        thread = registry.get_thread(thread_id)
        if thread is None:
            raise HTTPException(status_code=404, detail="会话不存在。")
        checkpointer = request.app.state.checkpointer or getattr(request.app.state.graph, "checkpointer", None)
        if checkpointer is not None:
            await checkpointer.adelete_thread(thread_id)
        registry.delete_thread(thread_id)
        return Response(status_code=204)

    @app.post("/api/threads/{thread_id}/runs")
    async def run_thread(
        thread_id: str,
        data: RunInput,
        request: Request,
    ):
        registry: Registry = request.app.state.registry
        thread = registry.get_thread(thread_id)
        if thread is None:
            raise HTTPException(status_code=404, detail="会话不存在。")
        workspace = await verified_workspace(request, thread)
        root = _revalidate_workspace(workspace)
        message = data.message.strip()
        if data.repeat_message_index is None and not message:
            raise HTTPException(status_code=422, detail="消息不能为空。")
        lock = request.app.state.thread_locks.setdefault(thread_id, asyncio.Lock())
        graph = await graph_for_workspace(request, workspace)
        context = {
            "user_id": LOCAL_USER_ID,
            "workspace_id": workspace["workspace_id"],
            "workspace_name": workspace["display_name"],
            "project_root": str(root),
        }
        config = {"configurable": {"thread_id": thread_id}}

        async def stream():
            async with lock:
                try:
                    run_message = message
                    run_config = config
                    if data.repeat_message_index is not None:
                        run_message, run_config = await _repeat_message_checkpoint(
                            graph, config, data.repeat_message_index
                        )
                        if message != run_message:
                            raise HTTPException(
                                status_code=409,
                                detail="会话内容已变化，请刷新会话后再重复运行。",
                            )
                    registry.touch_thread(thread_id, run_message)
                    yield _event("run_started", {"thread_id": thread_id})
                    async for chunk in graph.astream(
                        {"messages": [{"role": "user", "content": run_message}], "thread_id": thread_id},
                        config=run_config,
                        context=context,
                        stream_mode="updates",
                    ):
                        if await request.is_disconnected():
                            return
                        for node, update in chunk.items():
                            yield _event("node_update", _safe_node_payload(node, update))
                    snapshot = await graph.aget_state(config)
                    state = snapshot.values or {}
                    yield _event(
                        "done",
                        {
                            "answer": state.get("answer", ""),
                            "steps": state.get("steps", []),
                            "conversation_summary": state.get("conversation_summary", ""),
                            "retrieved_memories": [
                                {key: item.get(key) for key in ("content", "score")}
                                for item in state.get("retrieved_memories", [])[:5]
                            ],
                            "tool_results": [
                                {
                                    "name": result.get("name", "tool"),
                                    "content": str(result.get("content", ""))[:2400],
                                    "file_paths": result.get("file_paths", [])[:20],
                                }
                                for result in state.get("tool_results", [])[-4:]
                            ],
                            "memory_candidates": state.get("memory_candidates", [])[:8],
                        },
                    )
                except asyncio.CancelledError:
                    raise
                except HTTPException as exc:
                    yield _event("error", {"message": exc.detail})
                except Exception:
                    logger.exception("Graph run failed for thread %s", thread_id)
                    yield _event("error", {"message": "本轮运行失败，请检查服务状态后重试。"})

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    dist_dir = base_dir / "frontend" / "dist"
    assets_dir = dist_dir / "assets"
    index_file = dist_dir / "index.html"
    if assets_dir.is_dir() and index_file.is_file():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="frontend-assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def frontend_fallback(full_path: str):
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Not found")
            candidate = dist_dir / full_path
            if full_path and candidate.is_file() and dist_dir in candidate.resolve().parents:
                return FileResponse(candidate)
            return FileResponse(index_file)

    return app


load_dotenv(Path(__file__).with_name(".env"), override=False)
app = create_app()
