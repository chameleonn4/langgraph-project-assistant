# 文件用途：运行本机 FastAPI 工作台、账户、工作区、会话和流式图调用。
"""Local authenticated web interface for the LangGraph learning assistant."""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import logging
import os
import re
import secrets
import sqlite3
import uuid
from contextlib import AsyncExitStack
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable
from urllib.parse import urlsplit

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain.mcp import MCPAdapter
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel, Field
from pwdlib import PasswordHash

from llm_demo import _visible_messages, build_graph, create_llm, project_path
from memory import LocalEmbeddingModel, LongTermMemoryStore
from project_docs import tuned_project_docs_server

logger = logging.getLogger("langgraph_web")
SESSION_COOKIE = "langgraph_session"
SESSION_TTL_SECONDS = 7 * 24 * 60 * 60
EMAIL_PATTERN = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
PASSWORD_HASHER = PasswordHash.recommended()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Registry:
    """Own users, workspaces and thread metadata; LangGraph stores messages."""

    def __init__(self, path: Path, default_project: Path):
        self.path = path
        self.default_project = Path(os.path.normcase(str(default_project.resolve())))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA foreign_keys=ON;
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    active_workspace_id TEXT
                );
                CREATE TABLE IF NOT EXISTS workspaces (
                    workspace_id TEXT PRIMARY KEY,
                    owner_user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    canonical_path TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    last_used_at TEXT NOT NULL,
                    UNIQUE(owner_user_id, canonical_path)
                );
                CREATE TABLE IF NOT EXISTS threads (
                    id TEXT PRIMARY KEY,
                    owner_user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    workspace_id TEXT REFERENCES workspaces(workspace_id),
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    expires_at INTEGER NOT NULL
                );
                """
            )
            self._migrate(connection)
            self._ensure_user_workspaces(connection)
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_threads_owner_updated "
                "ON threads(owner_user_id, updated_at DESC)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_threads_workspace "
                "ON threads(workspace_id)"
            )

    def _migrate(self, connection: sqlite3.Connection) -> None:
        user_columns = {row[1] for row in connection.execute("PRAGMA table_info(users)")}
        if "active_workspace_id" not in user_columns:
            connection.execute("ALTER TABLE users ADD COLUMN active_workspace_id TEXT")
        thread_columns = {row[1] for row in connection.execute("PRAGMA table_info(threads)")}
        if "workspace_id" not in thread_columns:
            connection.execute("ALTER TABLE threads ADD COLUMN workspace_id TEXT")
        legacy_users = connection.execute(
            "SELECT DISTINCT owner_user_id FROM threads WHERE workspace_id IS NULL"
        ).fetchall()
        for (owner_user_id,) in legacy_users:
            workspace_id = str(uuid.uuid4())
            now = utc_now()
            display_name = self.default_project.name or str(self.default_project)
            connection.execute(
                "INSERT INTO workspaces(workspace_id, owner_user_id, canonical_path, display_name, created_at, last_used_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (workspace_id, owner_user_id, str(self.default_project), display_name, now, now),
            )
            connection.execute(
                "UPDATE threads SET workspace_id = ? WHERE owner_user_id = ? AND workspace_id IS NULL",
                (workspace_id, owner_user_id),
            )
            connection.execute(
                "UPDATE users SET active_workspace_id = COALESCE(active_workspace_id, ?) WHERE id = ?",
                (workspace_id, owner_user_id),
            )

    def _ensure_user_workspaces(self, connection: sqlite3.Connection) -> None:
        users = connection.execute(
            "SELECT id, active_workspace_id FROM users"
        ).fetchall()
        for user in users:
            if user["active_workspace_id"]:
                owned = connection.execute(
                    "SELECT 1 FROM workspaces WHERE workspace_id = ? AND owner_user_id = ?",
                    (user["active_workspace_id"], user["id"]),
                ).fetchone()
                if owned:
                    continue
            existing = connection.execute(
                "SELECT workspace_id FROM workspaces WHERE owner_user_id = ? "
                "ORDER BY last_used_at DESC LIMIT 1",
                (user["id"],),
            ).fetchone()
            workspace_id = existing["workspace_id"] if existing else str(uuid.uuid4())
            if existing is None:
                now = utc_now()
                connection.execute(
                    "INSERT INTO workspaces(workspace_id, owner_user_id, canonical_path, display_name, created_at, last_used_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        workspace_id,
                        user["id"],
                        str(self.default_project),
                        self.default_project.name or str(self.default_project),
                        now,
                        now,
                    ),
                )
            connection.execute(
                "UPDATE users SET active_workspace_id = ? WHERE id = ?",
                (workspace_id, user["id"]),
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

    @staticmethod
    def _user(row: sqlite3.Row | None) -> dict[str, str] | None:
        if row is None:
            return None
        return {"id": row["id"], "email": row["email"]}

    @staticmethod
    def _thread(row: sqlite3.Row | None) -> dict[str, str] | None:
        if row is None:
            return None
        return {
            "id": row["id"],
            "title": row["title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "workspace_id": row["workspace_id"],
            "workspace_name": row["workspace_name"],
        }

    @staticmethod
    def _workspace(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        return {
            "workspace_id": row["workspace_id"],
            "canonical_path": row["canonical_path"],
            "display_name": row["display_name"],
            "created_at": row["created_at"],
            "last_used_at": row["last_used_at"],
            "thread_count": row["thread_count"] if "thread_count" in row.keys() else 0,
        }

    def create_user(self, email: str, password: str) -> dict[str, str]:
        user_id = str(uuid.uuid4())
        now = utc_now()
        workspace_id = str(uuid.uuid4())
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO users(id, email, password_hash, created_at, active_workspace_id) "
                "VALUES (?, ?, ?, ?, ?)",
                (user_id, email, PASSWORD_HASHER.hash(password), now, workspace_id),
            )
            connection.execute(
                "INSERT INTO workspaces(workspace_id, owner_user_id, canonical_path, display_name, created_at, last_used_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    workspace_id,
                    user_id,
                    str(self.default_project),
                    self.default_project.name or str(self.default_project),
                    now,
                    now,
                ),
            )
        return {"id": user_id, "email": email}

    def get_user(self, user_id: str) -> dict[str, str] | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT id, email FROM users WHERE id = ?", (user_id,)
            ).fetchone()
        return self._user(row)

    def create_session(self, user_id: str, token: str) -> None:
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        expiry = int(datetime.now(timezone.utc).timestamp()) + SESSION_TTL_SECONDS
        with self._connection() as connection:
            connection.execute("DELETE FROM sessions WHERE expires_at <= ?", (int(datetime.now(timezone.utc).timestamp()),))
            connection.execute(
                "INSERT INTO sessions(token_hash, user_id, expires_at) VALUES (?, ?, ?)",
                (token_hash, user_id, expiry),
            )

    def get_user_by_session(self, token: str) -> dict[str, str] | None:
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        now = int(datetime.now(timezone.utc).timestamp())
        with self._connection() as connection:
            row = connection.execute(
                "SELECT users.id, users.email FROM users "
                "JOIN sessions ON sessions.user_id = users.id "
                "WHERE sessions.token_hash = ? AND sessions.expires_at > ?",
                (token_hash, now),
            ).fetchone()
        return self._user(row)

    def delete_session(self, token: str) -> None:
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        with self._connection() as connection:
            connection.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))

    def get_user_by_email(self, email: str) -> tuple[dict[str, str], str] | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT id, email, password_hash FROM users WHERE email = ? COLLATE NOCASE",
                (email,),
            ).fetchone()
        if row is None:
            return None
        return self._user(row), row["password_hash"]

    def create_thread(
        self,
        user_id: str,
        title: str = "新对话",
        workspace_id: str | None = None,
    ) -> dict[str, str]:
        thread_id = str(uuid.uuid4())
        now = utc_now()
        with self._connection() as connection:
            if workspace_id is None:
                active = connection.execute(
                    "SELECT active_workspace_id FROM users WHERE id = ?", (user_id,)
                ).fetchone()
                workspace_id = active["active_workspace_id"] if active else None
            if not workspace_id:
                return {}
            workspace = connection.execute(
                "SELECT workspace_id, display_name FROM workspaces "
                "WHERE workspace_id = ? AND owner_user_id = ?",
                (workspace_id, user_id),
            ).fetchone()
            if workspace is None:
                return {}
            connection.execute(
                "INSERT INTO threads(id, owner_user_id, workspace_id, title, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (thread_id, user_id, workspace["workspace_id"], title, now, now),
            )
            connection.execute(
                "UPDATE workspaces SET last_used_at = ? WHERE workspace_id = ? AND owner_user_id = ?",
                (now, workspace["workspace_id"], user_id),
            )
            row = connection.execute(
                "SELECT threads.*, workspaces.display_name AS workspace_name FROM threads "
                "JOIN workspaces ON workspaces.workspace_id = threads.workspace_id WHERE threads.id = ?",
                (thread_id,),
            ).fetchone()
        return self._thread(row) or {}

    def list_threads(self, user_id: str) -> list[dict[str, str]]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT threads.id, threads.title, threads.created_at, threads.updated_at, "
                "threads.workspace_id, workspaces.display_name AS workspace_name FROM threads "
                "JOIN workspaces ON workspaces.workspace_id = threads.workspace_id "
                "AND workspaces.owner_user_id = threads.owner_user_id "
                "WHERE threads.owner_user_id = ? ORDER BY threads.updated_at DESC",
                (user_id,),
            ).fetchall()
        return [self._thread(row) or {} for row in rows]

    def get_thread(self, thread_id: str, user_id: str) -> dict[str, str] | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT threads.id, threads.title, threads.created_at, threads.updated_at, "
                "threads.workspace_id, workspaces.display_name AS workspace_name, "
                "workspaces.canonical_path FROM threads JOIN workspaces "
                "ON workspaces.workspace_id = threads.workspace_id "
                "AND workspaces.owner_user_id = threads.owner_user_id "
                "WHERE threads.id = ? AND threads.owner_user_id = ?",
                (thread_id, user_id),
            ).fetchone()
        return self._thread(row)

    def touch_thread(self, thread_id: str, user_id: str, first_message: str) -> None:
        with self._connection() as connection:
            connection.execute(
                "UPDATE threads SET title = CASE WHEN title = '新对话' THEN ? ELSE title END, "
                "updated_at = ? WHERE id = ? AND owner_user_id = ?",
                (first_message[:42], utc_now(), thread_id, user_id),
            )

    def delete_thread(self, thread_id: str, user_id: str) -> None:
        with self._connection() as connection:
            connection.execute(
                "DELETE FROM threads WHERE id = ? AND owner_user_id = ?",
                (thread_id, user_id),
            )

    def list_workspaces(self, user_id: str) -> dict[str, Any]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT workspaces.*, users.active_workspace_id, "
                "(SELECT COUNT(*) FROM threads WHERE threads.workspace_id = workspaces.workspace_id) AS thread_count "
                "FROM workspaces JOIN users ON users.id = workspaces.owner_user_id "
                "WHERE workspaces.owner_user_id = ? ORDER BY workspaces.last_used_at DESC",
                (user_id,),
            ).fetchall()
            active = connection.execute(
                "SELECT active_workspace_id FROM users WHERE id = ?", (user_id,)
            ).fetchone()
        return {
            "items": [self._workspace(row) or {} for row in rows],
            "active_workspace_id": active["active_workspace_id"] if active else None,
        }

    def add_workspace(self, user_id: str, canonical_path: Path) -> dict[str, Any]:
        path_text = os.path.normcase(str(canonical_path))
        now = utc_now()
        with self._connection() as connection:
            row = connection.execute(
                "SELECT workspace_id FROM workspaces WHERE owner_user_id = ? AND canonical_path = ?",
                (user_id, path_text),
            ).fetchone()
            workspace_id = row["workspace_id"] if row else str(uuid.uuid4())
            if row is None:
                connection.execute(
                    "INSERT INTO workspaces(workspace_id, owner_user_id, canonical_path, display_name, created_at, last_used_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (workspace_id, user_id, path_text, canonical_path.name or path_text, now, now),
                )
            else:
                connection.execute(
                    "UPDATE workspaces SET last_used_at = ? WHERE workspace_id = ?",
                    (now, workspace_id),
                )
            connection.execute(
                "UPDATE users SET active_workspace_id = ? WHERE id = ?",
                (workspace_id, user_id),
            )
            saved = connection.execute(
                "SELECT workspaces.*, (SELECT COUNT(*) FROM threads WHERE threads.workspace_id = workspaces.workspace_id) AS thread_count FROM workspaces "
                "WHERE workspace_id = ? AND owner_user_id = ?",
                (workspace_id, user_id),
            ).fetchone()
        return self._workspace(saved) or {}

    def get_workspace(self, workspace_id: str, user_id: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT workspaces.*, (SELECT COUNT(*) FROM threads WHERE threads.workspace_id = workspaces.workspace_id) AS thread_count "
                "FROM workspaces WHERE workspace_id = ? AND owner_user_id = ?",
                (workspace_id, user_id),
            ).fetchone()
        return self._workspace(row)

    def get_active_workspace(self, user_id: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT workspaces.*, (SELECT COUNT(*) FROM threads WHERE threads.workspace_id = workspaces.workspace_id) AS thread_count "
                "FROM users JOIN workspaces ON workspaces.workspace_id = users.active_workspace_id "
                "WHERE users.id = ? AND workspaces.owner_user_id = ?",
                (user_id, user_id),
            ).fetchone()
        return self._workspace(row)

    def activate_workspace(self, workspace_id: str, user_id: str) -> dict[str, Any] | None:
        now = utc_now()
        with self._connection() as connection:
            owned = connection.execute(
                "SELECT workspace_id FROM workspaces WHERE workspace_id = ? AND owner_user_id = ?",
                (workspace_id, user_id),
            ).fetchone()
            if owned is None:
                return None
            connection.execute(
                "UPDATE users SET active_workspace_id = ? WHERE id = ?",
                (workspace_id, user_id),
            )
            connection.execute(
                "UPDATE workspaces SET last_used_at = ? WHERE workspace_id = ?",
                (now, workspace_id),
            )
        return self.get_workspace(workspace_id, user_id)

    def delete_workspace(self, workspace_id: str, user_id: str) -> str:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT workspace_id FROM workspaces WHERE workspace_id = ? AND owner_user_id = ?",
                (workspace_id, user_id),
            ).fetchone()
            if row is None:
                return "missing"
            count = connection.execute(
                "SELECT COUNT(*) FROM threads WHERE workspace_id = ?", (workspace_id,)
            ).fetchone()[0]
            if count:
                return "in_use"
            active = connection.execute(
                "SELECT active_workspace_id FROM users WHERE id = ?", (user_id,)
            ).fetchone()
            replacement = None
            if active and active["active_workspace_id"] == workspace_id:
                replacement_row = connection.execute(
                    "SELECT workspace_id FROM workspaces WHERE owner_user_id = ? AND workspace_id != ? "
                    "ORDER BY last_used_at DESC LIMIT 1",
                    (user_id, workspace_id),
                ).fetchone()
                replacement = replacement_row["workspace_id"] if replacement_row else None
            connection.execute(
                "UPDATE users SET active_workspace_id = ? WHERE id = ? AND active_workspace_id = ?",
                (replacement, user_id, workspace_id),
            )
            connection.execute(
                "DELETE FROM workspaces WHERE workspace_id = ? AND owner_user_id = ?",
                (workspace_id, user_id),
            )
        return "deleted"

    def touch_workspace(self, workspace_id: str, user_id: str) -> None:
        with self._connection() as connection:
            connection.execute(
                "UPDATE workspaces SET last_used_at = ? WHERE workspace_id = ? AND owner_user_id = ?",
                (utc_now(), workspace_id, user_id),
            )

class Credentials(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=10, max_length=256)


class ThreadInput(BaseModel):
    title: str = Field(default="新对话", min_length=1, max_length=100)
    workspace_id: str | None = Field(default=None, min_length=1, max_length=64)


class RunInput(BaseModel):
    message: str = Field(min_length=1, max_length=6000)
    repeat_message_index: int | None = Field(default=None, ge=0)


def _auth_user(request: Request) -> dict[str, str]:
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        raise HTTPException(status_code=401, detail="请先登录。")
    user = request.app.state.registry.get_user_by_session(token)
    if user is None:
        raise HTTPException(status_code=401, detail="登录状态已失效，请重新登录。")
    return user


def _set_session_cookie(
    response: Response,
    token: str,
    secure: bool,
) -> None:
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        secure=secure,
        samesite="lax",
        path="/",
    )


@asynccontextmanager
async def _default_runtime(data_dir: Path) -> AsyncIterator[dict[str, Any]]:
    load_dotenv(Path(__file__).with_name(".env"), override=False)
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


def _ensure_local_picker_request(request: Request) -> None:
    host = (request.url.hostname or "").casefold()
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise HTTPException(status_code=403, detail="本地目录选择器仅允许通过本机地址使用。")
    client_host = request.client.host if request.client else ""
    try:
        if not ipaddress.ip_address(client_host).is_loopback:
            raise HTTPException(status_code=403, detail="本地目录选择器仅允许本机请求。")
    except ValueError:
        if client_host.casefold() != "localhost":
            raise HTTPException(status_code=403, detail="本地目录选择器仅允许本机请求。") from None
    origin = request.headers.get("origin")
    if origin:
        parsed = urlsplit(origin)
        allowed_origins = {
            value.strip().rstrip("/").casefold()
            for value in os.getenv("WEB_ALLOWED_ORIGINS", "").split(",")
            if value.strip()
        }
        same_host = parsed.netloc.casefold() == request.headers.get("host", "").casefold()
        configured_local_origin = origin.rstrip("/").casefold() in allowed_origins
        if not same_host and not configured_local_origin:
            raise HTTPException(status_code=403, detail="目录选择请求来源不匹配。")
        if (parsed.hostname or "").casefold() not in {"127.0.0.1", "localhost", "::1"}:
            raise HTTPException(status_code=403, detail="本地目录选择器仅允许本机来源。")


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
    default_project_dir: Path | None = None,
) -> FastAPI:
    """Build the API; runtime_factory keeps route behavior testable without a model."""

    base_dir = Path(__file__).resolve().parent
    chosen_data_dir = data_dir or Path(os.getenv("WEB_DATA_DIR", "memory"))
    if not chosen_data_dir.is_absolute():
        chosen_data_dir = base_dir / chosen_data_dir
    registry_path = chosen_data_dir / "web_app.sqlite"
    chosen_default_project = default_project_dir or base_dir
    cookie_secure = os.getenv("WEB_COOKIE_SECURE", "false").strip().lower() in {"1", "true", "yes"}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.registry = Registry(registry_path, chosen_default_project)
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
    app.state.cookie_secure = cookie_secure

    @app.middleware("http")
    async def restrict_remote_api(request: Request, call_next):
        if directory_picker is None and request.url.path.startswith("/api/"):
            try:
                _ensure_local_picker_request(request)
            except HTTPException as exc:
                return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
        return await call_next(request)

    origins = [
        origin.strip()
        for origin in os.getenv("WEB_ALLOWED_ORIGINS", "").split(",")
        if origin.strip()
    ]
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=True,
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

    @app.post("/api/auth/register", status_code=201)
    async def register(data: Credentials, request: Request, response: Response):
        email = data.email.strip().lower()
        if not EMAIL_PATTERN.fullmatch(email):
            raise HTTPException(status_code=422, detail="请输入有效的邮箱地址。")
        try:
            user = request.app.state.registry.create_user(email, data.password)
        except sqlite3.IntegrityError:
            raise HTTPException(status_code=409, detail="该邮箱已注册。") from None
        token = secrets.token_urlsafe(32)
        request.app.state.registry.create_session(user["id"], token)
        _set_session_cookie(response, token, request.app.state.cookie_secure)
        return user

    @app.post("/api/auth/login")
    async def login(data: Credentials, request: Request, response: Response):
        account = request.app.state.registry.get_user_by_email(data.email.strip().lower())
        if account is None or not PASSWORD_HASHER.verify(data.password, account[1]):
            raise HTTPException(status_code=401, detail="邮箱或密码不正确。")
        user = account[0]
        token = secrets.token_urlsafe(32)
        request.app.state.registry.create_session(user["id"], token)
        _set_session_cookie(response, token, request.app.state.cookie_secure)
        return user

    @app.post("/api/auth/logout", status_code=204)
    async def logout(request: Request, response: Response):
        token = request.cookies.get(SESSION_COOKIE)
        if token:
            request.app.state.registry.delete_session(token)
        response.delete_cookie(SESSION_COOKIE, path="/", httponly=True, samesite="lax")
        return response

    @app.get("/api/auth/me")
    async def who_am_i(user: dict[str, str] = Depends(_auth_user)):
        return user

    @app.get("/api/workspaces")
    async def list_workspaces(request: Request, user: dict[str, str] = Depends(_auth_user)):
        return request.app.state.registry.list_workspaces(user["id"])

    @app.post("/api/workspaces/select", status_code=201)
    async def select_workspace(request: Request, user: dict[str, str] = Depends(_auth_user)):
        if directory_picker is None:
            _ensure_local_picker_request(request)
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
        workspace = request.app.state.registry.add_workspace(user["id"], canonical)
        return workspace

    @app.put("/api/workspaces/{workspace_id}/active")
    async def activate_workspace(
        workspace_id: str,
        request: Request,
        user: dict[str, str] = Depends(_auth_user),
    ):
        workspace = request.app.state.registry.get_workspace(workspace_id, user["id"])
        if workspace is None:
            raise HTTPException(status_code=404, detail="项目不存在。")
        _revalidate_workspace(workspace)
        workspace = request.app.state.registry.activate_workspace(workspace_id, user["id"])
        return workspace

    @app.delete("/api/workspaces/{workspace_id}", status_code=204)
    async def delete_workspace(
        workspace_id: str,
        request: Request,
        user: dict[str, str] = Depends(_auth_user),
    ):
        result = request.app.state.registry.delete_workspace(workspace_id, user["id"])
        if result == "missing":
            raise HTTPException(status_code=404, detail="项目不存在。")
        if result == "in_use":
            raise HTTPException(status_code=409, detail="该项目仍关联聊天会话，请先删除相关会话。")
        discard = getattr(request.app.state, "discard_workspace_graph", None)
        if discard:
            await discard(workspace_id)
        return Response(status_code=204)

    @app.get("/api/threads")
    async def list_threads(request: Request, user: dict[str, str] = Depends(_auth_user)):
        return request.app.state.registry.list_threads(user["id"])

    @app.post("/api/threads", status_code=201)
    async def create_thread(
        data: ThreadInput,
        request: Request,
        user: dict[str, str] = Depends(_auth_user),
    ):
        workspace = (
            request.app.state.registry.get_workspace(data.workspace_id, user["id"])
            if data.workspace_id
            else request.app.state.registry.get_active_workspace(user["id"])
        )
        if workspace is None:
            status = 404 if data.workspace_id else 409
            raise HTTPException(status_code=status, detail="请先选择一个可用的分析项目。")
        _revalidate_workspace(workspace)
        thread = request.app.state.registry.create_thread(
            user["id"], data.title.strip(), workspace["workspace_id"]
        )
        if not thread:
            raise HTTPException(status_code=409, detail="請先選擇一個可用的分析项目。")
        return thread

    async def verified_workspace(request: Request, thread: dict[str, Any], user_id: str):
        workspace = request.app.state.registry.get_workspace(thread["workspace_id"], user_id)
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
        user: dict[str, str] = Depends(_auth_user),
    ):
        thread = request.app.state.registry.get_thread(thread_id, user["id"])
        if thread is None:
            raise HTTPException(status_code=404, detail="会话不存在。")
        workspace = await verified_workspace(request, thread, user["id"])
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
        user: dict[str, str] = Depends(_auth_user),
    ):
        thread = request.app.state.registry.get_thread(thread_id, user["id"])
        if thread is None:
            raise HTTPException(status_code=404, detail="会话不存在。")
        checkpointer = request.app.state.checkpointer or getattr(request.app.state.graph, "checkpointer", None)
        if checkpointer is not None:
            await checkpointer.adelete_thread(thread_id)
        request.app.state.registry.delete_thread(thread_id, user["id"])
        return Response(status_code=204)

    @app.post("/api/threads/{thread_id}/runs")
    async def run_thread(
        thread_id: str,
        data: RunInput,
        request: Request,
        user: dict[str, str] = Depends(_auth_user),
    ):
        thread = request.app.state.registry.get_thread(thread_id, user["id"])
        if thread is None:
            raise HTTPException(status_code=404, detail="会话不存在。")
        workspace = await verified_workspace(request, thread, user["id"])
        root = _revalidate_workspace(workspace)
        message = data.message.strip()
        if data.repeat_message_index is None and not message:
            raise HTTPException(status_code=422, detail="消息不能为空。")
        lock = request.app.state.thread_locks.setdefault(thread_id, asyncio.Lock())
        graph = await graph_for_workspace(request, workspace)
        context = {
            "user_id": user["id"],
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
                    request.app.state.registry.touch_thread(thread_id, user["id"], run_message)
                    request.app.state.registry.touch_workspace(workspace["workspace_id"], user["id"])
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


app = create_app()
