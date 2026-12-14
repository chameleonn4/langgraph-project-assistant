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
from typing import Any, AsyncIterator, Callable, Literal
from urllib.parse import urlsplit

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain.mcp import MCPAdapter
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel, Field

from interview_engine import (
    DEFAULT_INTERVIEW_QUESTION_COUNT,
    MAX_INTERVIEW_PROBES,
    build_interview_question_bundle,
    build_interview_turn_graph,
    compile_interview_debrief,
    select_orthogonal_interview_targets,
)
from learning_engine import (
    MAX_PRACTICE_PROBES,
    build_practice_turn_graph,
    generate_step_challenge,
)
from llm_demo import (
    DEFAULT_RETRY_INTERVAL_SECONDS,
    DEFAULT_WEB_MAX_RETRIES,
    _build_fallback_evidence_answer,
    _visible_messages,
    build_graph,
    create_llm,
    project_path,
)
from memory import LongTermMemoryStore
from project_docs import (
    WEB_EVIDENCE_TOKENS_PER_TOOL_CALL,
    WEB_SEARCH_MAX_RESULTS,
    read_workspace_snippet,
    tuned_project_docs_server,
)
from repo_map import (
    SmartAnchor,
    build_architecture_overview,
    build_compact_symbol_map_hint,
    build_repo_graph,
    generate_learning_plan,
    resolve_anchor_drift,
)
from repo_search import DEFAULT_RERANK_CANDIDATES
from retrieval_models import create_retrieval_models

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
                    active_workspace_id TEXT REFERENCES workspaces(workspace_id),
                    auto_extract_memory INTEGER NOT NULL DEFAULT 1
                );
                INSERT OR IGNORE INTO workbench(singleton) VALUES (1);
                CREATE TABLE IF NOT EXISTS turn_runs (
                    thread_id TEXT NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
                    turn_index INTEGER NOT NULL,
                    user_message_index INTEGER NOT NULL,
                    user_message TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    evidence_assessment TEXT,
                    supported_evidence_ids_json TEXT NOT NULL DEFAULT '[]',
                    missing_information_json TEXT NOT NULL DEFAULT '[]',
                    tool_results_json TEXT NOT NULL DEFAULT '[]',
                    citation_audit_json TEXT NOT NULL DEFAULT '{}',
                    steps_json TEXT NOT NULL DEFAULT '[]',
                    retrieval_plan_json TEXT NOT NULL DEFAULT '[]',
                    retrieved_memories_json TEXT NOT NULL DEFAULT '[]',
                    memory_candidates_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (thread_id, turn_index)
                );
                CREATE INDEX IF NOT EXISTS idx_threads_workspace ON threads(workspace_id);
                CREATE INDEX IF NOT EXISTS idx_turn_runs_thread ON turn_runs(thread_id, turn_index);
                CREATE TABLE IF NOT EXISTS repo_maps (
                    workspace_id TEXT PRIMARY KEY REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
                    merkle_hash TEXT NOT NULL,
                    overview_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS learning_plans (
                    plan_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
                    goal_type TEXT NOT NULL,
                    focus_topic TEXT NOT NULL DEFAULT '',
                    background_level TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    mermaid_diagram TEXT NOT NULL,
                    merkle_hash TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS learning_steps (
                    step_id TEXT PRIMARY KEY,
                    plan_id TEXT NOT NULL REFERENCES learning_plans(plan_id) ON DELETE CASCADE,
                    step_order INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    concept_key TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    why_it_matters TEXT NOT NULL,
                    read_guide TEXT NOT NULL,
                    path TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_learning_plans_ws ON learning_plans(workspace_id, active);
                CREATE INDEX IF NOT EXISTS idx_learning_steps_plan ON learning_steps(plan_id, step_order);
                CREATE TABLE IF NOT EXISTS practice_challenges (
                    challenge_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
                    step_id TEXT NOT NULL,
                    concept_key TEXT NOT NULL,
                    title TEXT NOT NULL,
                    question_type TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    path TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    hidden_rubric_json TEXT NOT NULL,
                    hint_level_used INTEGER NOT NULL DEFAULT 0,
                    delivered_hints_json TEXT NOT NULL DEFAULT '[]',
                    probe_count INTEGER NOT NULL DEFAULT 0,
                    max_probes INTEGER NOT NULL DEFAULT 2,
                    status TEXT NOT NULL DEFAULT 'active',
                    conversation_json TEXT NOT NULL DEFAULT '[]',
                    diagnosis_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS practice_attempts (
                    attempt_id TEXT PRIMARY KEY,
                    challenge_id TEXT NOT NULL REFERENCES practice_challenges(challenge_id) ON DELETE CASCADE,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
                    concept_key TEXT NOT NULL,
                    action TEXT NOT NULL,
                    user_answer TEXT NOT NULL DEFAULT '',
                    outcome_kind TEXT NOT NULL,
                    response_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS mastery_records (
                    record_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
                    concept_key TEXT NOT NULL,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL,
                    score INTEGER NOT NULL,
                    rationale TEXT NOT NULL,
                    strengths_json TEXT NOT NULL DEFAULT '[]',
                    confusions_json TEXT NOT NULL DEFAULT '[]',
                    path TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    manual_override INTEGER NOT NULL DEFAULT 0,
                    override_note TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL,
                    UNIQUE(workspace_id, concept_key)
                );
                CREATE INDEX IF NOT EXISTS idx_mastery_ws ON mastery_records(workspace_id, updated_at);
                CREATE TABLE IF NOT EXISTS interview_sessions (
                    session_id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
                    target_role TEXT NOT NULL,
                    seniority_level TEXT NOT NULL,
                    jd_text TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'active',
                    current_index INTEGER NOT NULL DEFAULT 0,
                    total_questions INTEGER NOT NULL DEFAULT 3,
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    report_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS interview_questions (
                    question_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES interview_sessions(session_id) ON DELETE CASCADE,
                    question_order INTEGER NOT NULL,
                    aspect_key TEXT NOT NULL,
                    aspect_label TEXT NOT NULL,
                    concept_key TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    path TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    hidden_rubric_json TEXT NOT NULL,
                    probe_count INTEGER NOT NULL DEFAULT 0,
                    max_probes INTEGER NOT NULL DEFAULT 2,
                    status TEXT NOT NULL DEFAULT 'pending',
                    conversation_json TEXT NOT NULL DEFAULT '[]',
                    evaluation_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_interview_ws ON interview_sessions(workspace_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_interview_q_session ON interview_questions(session_id, question_order);
                """
            )
            wb_cols = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(workbench)").fetchall()
            }
            if "auto_extract_memory" not in wb_cols:
                connection.execute(
                    "ALTER TABLE workbench ADD COLUMN auto_extract_memory INTEGER NOT NULL DEFAULT 1"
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

    def get_settings(self) -> dict[str, Any]:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT auto_extract_memory FROM workbench WHERE singleton = 1"
            ).fetchone()
        return {"auto_extract_memory": bool(row["auto_extract_memory"]) if row else True}

    def update_settings(self, *, auto_extract_memory: bool) -> dict[str, Any]:
        with self._connection() as connection:
            connection.execute(
                "UPDATE workbench SET auto_extract_memory = ? WHERE singleton = 1",
                (1 if auto_extract_memory else 0,),
            )
        return {"auto_extract_memory": bool(auto_extract_memory)}

    def save_turn_run(
        self,
        *,
        thread_id: str,
        turn_index: int,
        user_message_index: int,
        user_message: str,
        answer: str,
        evidence_assessment: str | None,
        supported_evidence_ids: list[str],
        missing_information: list[str],
        tool_results: list[dict[str, Any]],
        citation_audit: dict[str, Any],
        steps: list[str],
        retrieval_plan: list[str],
        retrieved_memories: list[dict[str, Any]],
        memory_candidates: list[str],
    ) -> dict[str, Any]:
        now = utc_now()
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO turn_runs(
                    thread_id, turn_index, user_message_index, user_message, answer,
                    evidence_assessment, supported_evidence_ids_json, missing_information_json,
                    tool_results_json, citation_audit_json, steps_json, retrieval_plan_json,
                    retrieved_memories_json, memory_candidates_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(thread_id, turn_index) DO UPDATE SET
                    user_message_index = excluded.user_message_index,
                    user_message = excluded.user_message,
                    answer = excluded.answer,
                    evidence_assessment = excluded.evidence_assessment,
                    supported_evidence_ids_json = excluded.supported_evidence_ids_json,
                    missing_information_json = excluded.missing_information_json,
                    tool_results_json = excluded.tool_results_json,
                    citation_audit_json = excluded.citation_audit_json,
                    steps_json = excluded.steps_json,
                    retrieval_plan_json = excluded.retrieval_plan_json,
                    retrieved_memories_json = excluded.retrieved_memories_json,
                    memory_candidates_json = excluded.memory_candidates_json,
                    created_at = excluded.created_at
                """,
                (
                    thread_id,
                    turn_index,
                    user_message_index,
                    user_message,
                    answer,
                    evidence_assessment,
                    json.dumps(supported_evidence_ids, ensure_ascii=False),
                    json.dumps(missing_information, ensure_ascii=False),
                    json.dumps(tool_results, ensure_ascii=False),
                    json.dumps(citation_audit, ensure_ascii=False),
                    json.dumps(steps, ensure_ascii=False),
                    json.dumps(retrieval_plan, ensure_ascii=False),
                    json.dumps(retrieved_memories, ensure_ascii=False),
                    json.dumps(memory_candidates, ensure_ascii=False),
                    now,
                ),
            )
        return {
            "turn_index": turn_index,
            "user_message_index": user_message_index,
            "user_message": user_message,
            "answer": answer,
            "evidence_assessment": evidence_assessment,
            "supported_evidence_ids": supported_evidence_ids,
            "missing_information": missing_information,
            "tool_results": tool_results,
            "citation_audit": citation_audit,
            "steps": steps,
            "retrieval_plan": retrieval_plan,
            "retrieved_memories": retrieved_memories,
            "memory_candidates": memory_candidates,
            "created_at": now,
        }

    def list_turn_runs(self, thread_id: str) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM turn_runs WHERE thread_id = ? ORDER BY turn_index ASC",
                (thread_id,),
            ).fetchall()
        items: list[dict[str, Any]] = []
        for row in rows:
            items.append(
                {
                    "turn_index": row["turn_index"],
                    "user_message_index": row["user_message_index"],
                    "user_message": row["user_message"],
                    "answer": row["answer"],
                    "evidence_assessment": row["evidence_assessment"],
                    "supported_evidence_ids": json.loads(row["supported_evidence_ids_json"] or "[]"),
                    "missing_information": json.loads(row["missing_information_json"] or "[]"),
                    "tool_results": json.loads(row["tool_results_json"] or "[]"),
                    "citation_audit": json.loads(row["citation_audit_json"] or "{}"),
                    "steps": json.loads(row["steps_json"] or "[]"),
                    "retrieval_plan": json.loads(row["retrieval_plan_json"] or "[]"),
                    "retrieved_memories": json.loads(row["retrieved_memories_json"] or "[]"),
                    "memory_candidates": json.loads(row["memory_candidates_json"] or "[]"),
                    "created_at": row["created_at"],
                }
            )
        return items

    def delete_turn_runs_from(self, thread_id: str, min_turn_index: int) -> int:
        with self._connection() as connection:
            deleted = connection.execute(
                "DELETE FROM turn_runs WHERE thread_id = ? AND turn_index >= ?",
                (thread_id, min_turn_index),
            )
            return int(deleted.rowcount)

    def get_cached_repo_map(self, workspace_id: str, merkle_hash: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT overview_json, updated_at FROM repo_maps WHERE workspace_id = ? AND merkle_hash = ?",
                (workspace_id, merkle_hash),
            ).fetchone()
        if row is None:
            return None
        data = json.loads(row["overview_json"])
        data["updated_at"] = row["updated_at"]
        return data

    def save_repo_map(self, workspace_id: str, merkle_hash: str, overview: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO repo_maps(workspace_id, merkle_hash, overview_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(workspace_id) DO UPDATE SET
                    merkle_hash = excluded.merkle_hash,
                    overview_json = excluded.overview_json,
                    updated_at = excluded.updated_at
                """,
                (workspace_id, merkle_hash, json.dumps(overview, ensure_ascii=False), now),
            )
        return {**overview, "updated_at": now}

    def save_learning_plan(self, workspace_id: str, plan_data: dict[str, Any]) -> dict[str, Any]:
        plan_id = str(uuid.uuid4())
        now = utc_now()
        steps_out: list[dict[str, Any]] = []
        with self._connection() as connection:
            connection.execute(
                "UPDATE learning_plans SET active = 0, updated_at = ? WHERE workspace_id = ? AND active = 1",
                (now, workspace_id),
            )
            connection.execute(
                """
                INSERT INTO learning_plans(
                    plan_id, workspace_id, goal_type, focus_topic, background_level,
                    summary, mermaid_diagram, merkle_hash, active, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    plan_id,
                    workspace_id,
                    plan_data["goal_type"],
                    plan_data.get("focus_topic", ""),
                    plan_data["background_level"],
                    plan_data["summary"],
                    plan_data["mermaid_diagram"],
                    plan_data["merkle_hash"],
                    now,
                    now,
                ),
            )
            for idx, step in enumerate(plan_data.get("steps", [])):
                step_id = str(uuid.uuid4())
                anchor = step["anchor"]
                initial_status = "in_progress" if idx == 0 else "pending"
                connection.execute(
                    """
                    INSERT INTO learning_steps(
                        step_id, plan_id, step_order, title, concept_key, summary,
                        why_it_matters, read_guide, path, symbol, start_line, end_line,
                        content_hash, status, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        step_id,
                        plan_id,
                        int(step["step_order"]),
                        step["title"],
                        step["concept_key"],
                        step["summary"],
                        step["why_it_matters"],
                        step["read_guide"],
                        anchor["path"],
                        anchor["symbol"],
                        int(anchor["start_line"]),
                        int(anchor["end_line"]),
                        anchor["content_hash"],
                        initial_status,
                        now,
                    ),
                )
                steps_out.append(
                    {
                        "step_id": step_id,
                        "step_order": int(step["step_order"]),
                        "title": step["title"],
                        "concept_key": step["concept_key"],
                        "summary": step["summary"],
                        "why_it_matters": step["why_it_matters"],
                        "read_guide": step["read_guide"],
                        "status": initial_status,
                        "path": anchor["path"],
                        "symbol": anchor["symbol"],
                        "start_line": int(anchor["start_line"]),
                        "end_line": int(anchor["end_line"]),
                        "content_hash": anchor["content_hash"],
                        "anchor_status": "exact",
                        "drifted": False,
                        "relocated": False,
                        "drift_reason": "",
                        "updated_at": now,
                    }
                )
        return {
            "plan_id": plan_id,
            "workspace_id": workspace_id,
            "goal_type": plan_data["goal_type"],
            "focus_topic": plan_data.get("focus_topic", ""),
            "background_level": plan_data["background_level"],
            "summary": plan_data["summary"],
            "mermaid_diagram": plan_data["mermaid_diagram"],
            "merkle_hash": plan_data["merkle_hash"],
            "created_at": now,
            "updated_at": now,
            "steps": steps_out,
        }

    def get_active_learning_plan(self, workspace_id: str, root: Path) -> dict[str, Any] | None:
        with self._connection() as connection:
            plan_row = connection.execute(
                "SELECT * FROM learning_plans WHERE workspace_id = ? AND active = 1 ORDER BY created_at DESC LIMIT 1",
                (workspace_id,),
            ).fetchone()
            if plan_row is None:
                return None
            step_rows = connection.execute(
                "SELECT * FROM learning_steps WHERE plan_id = ? ORDER BY step_order ASC",
                (plan_row["plan_id"],),
            ).fetchall()

            steps: list[dict[str, Any]] = []
            for srow in step_rows:
                stored_anchor = SmartAnchor(
                    path=srow["path"],
                    symbol=srow["symbol"],
                    start_line=int(srow["start_line"]),
                    end_line=int(srow["end_line"]),
                    content_hash=srow["content_hash"],
                )
                resolution = resolve_anchor_drift(root, stored_anchor)
                healed = resolution.anchor
                if resolution.relocated and (
                    healed.start_line != stored_anchor.start_line
                    or healed.end_line != stored_anchor.end_line
                    or healed.symbol != stored_anchor.symbol
                ):
                    connection.execute(
                        "UPDATE learning_steps SET symbol = ?, start_line = ?, end_line = ?, updated_at = ? WHERE step_id = ?",
                        (healed.symbol, healed.start_line, healed.end_line, utc_now(), srow["step_id"]),
                    )
                steps.append(
                    {
                        "step_id": srow["step_id"],
                        "step_order": int(srow["step_order"]),
                        "title": srow["title"],
                        "concept_key": srow["concept_key"],
                        "summary": srow["summary"],
                        "why_it_matters": srow["why_it_matters"],
                        "read_guide": srow["read_guide"],
                        "status": srow["status"],
                        **resolution.to_dict(),
                        "updated_at": srow["updated_at"],
                    }
                )
        return {
            "plan_id": plan_row["plan_id"],
            "workspace_id": plan_row["workspace_id"],
            "goal_type": plan_row["goal_type"],
            "focus_topic": plan_row["focus_topic"],
            "background_level": plan_row["background_level"],
            "summary": plan_row["summary"],
            "mermaid_diagram": plan_row["mermaid_diagram"],
            "merkle_hash": plan_row["merkle_hash"],
            "created_at": plan_row["created_at"],
            "updated_at": plan_row["updated_at"],
            "steps": steps,
        }

    def update_learning_step_status(
        self,
        workspace_id: str,
        step_id: str,
        status: str,
    ) -> dict[str, Any] | None:
        now = utc_now()
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT learning_steps.*
                FROM learning_steps
                JOIN learning_plans USING (plan_id)
                WHERE learning_steps.step_id = ? AND learning_plans.workspace_id = ?
                """,
                (step_id, workspace_id),
            ).fetchone()
            if row is None:
                return None
            connection.execute(
                "UPDATE learning_steps SET status = ?, updated_at = ? WHERE step_id = ?",
                (status, now, step_id),
            )
            updated = connection.execute(
                "SELECT * FROM learning_steps WHERE step_id = ?",
                (step_id,),
            ).fetchone()
        return dict(updated) if updated else None

    def get_learning_step(self, workspace_id: str, step_id: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT learning_steps.*, learning_plans.workspace_id
                FROM learning_steps
                JOIN learning_plans USING (plan_id)
                WHERE learning_steps.step_id = ? AND learning_plans.workspace_id = ?
                """,
                (step_id, workspace_id),
            ).fetchone()
        return dict(row) if row else None

    @staticmethod
    def _public_challenge(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
        rubric = json.loads(row["hidden_rubric_json"] or "{}")
        max_hints = len(rubric.get("progressive_hints") or []) or 2
        return {
            "challenge_id": row["challenge_id"],
            "workspace_id": row["workspace_id"],
            "step_id": row["step_id"],
            "concept_key": row["concept_key"],
            "title": row["title"],
            "question_type": row["question_type"],
            "prompt": row["prompt"],
            "path": row["path"],
            "symbol": row["symbol"],
            "start_line": int(row["start_line"]),
            "end_line": int(row["end_line"]),
            "hint_level_used": int(row["hint_level_used"]),
            "max_hints": max_hints,
            "delivered_hints": json.loads(row["delivered_hints_json"] or "[]"),
            "probe_count": int(row["probe_count"]),
            "max_probes": int(row["max_probes"]),
            "status": row["status"],
            "conversation": json.loads(row["conversation_json"] or "[]"),
            "diagnosis": json.loads(row["diagnosis_json"]) if row["diagnosis_json"] else None,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def create_practice_challenge(
        self,
        workspace_id: str,
        step: dict[str, Any],
        generated: dict[str, Any],
    ) -> dict[str, Any]:
        challenge_id = str(uuid.uuid4())
        now = utc_now()
        anchor = generated["anchor"]
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO practice_challenges(
                    challenge_id, workspace_id, step_id, concept_key, title, question_type,
                    prompt, path, symbol, start_line, end_line, content_hash, hidden_rubric_json,
                    hint_level_used, delivered_hints_json, probe_count, max_probes, status,
                    conversation_json, diagnosis_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, '[]', 0, ?, 'active', '[]', NULL, ?, ?)
                """,
                (
                    challenge_id,
                    workspace_id,
                    step["step_id"],
                    step["concept_key"],
                    step["title"],
                    generated["question_type"],
                    generated["prompt"],
                    anchor["path"],
                    anchor["symbol"],
                    int(anchor["start_line"]),
                    int(anchor["end_line"]),
                    anchor["content_hash"],
                    json.dumps(generated["hidden_rubric"], ensure_ascii=False),
                    MAX_PRACTICE_PROBES,
                    now,
                    now,
                ),
            )
            row = connection.execute(
                "SELECT * FROM practice_challenges WHERE challenge_id = ?",
                (challenge_id,),
            ).fetchone()
        return self._public_challenge(row)

    def get_challenge_internal(self, workspace_id: str, challenge_id: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM practice_challenges WHERE challenge_id = ? AND workspace_id = ?",
                (challenge_id, workspace_id),
            ).fetchone()
        return dict(row) if row else None

    def record_challenge_hint(
        self,
        challenge_id: str,
        workspace_id: str,
        concept_key: str,
        hint_level: int,
        hint_text: str,
    ) -> dict[str, Any]:
        now = utc_now()
        with self._connection() as connection:
            row = connection.execute(
                "SELECT delivered_hints_json FROM practice_challenges WHERE challenge_id = ?",
                (challenge_id,),
            ).fetchone()
            delivered = json.loads(row["delivered_hints_json"] or "[]") if row else []
            if len(delivered) < hint_level:
                delivered.append(hint_text)
            connection.execute(
                """
                UPDATE practice_challenges
                SET hint_level_used = ?, delivered_hints_json = ?, updated_at = ?
                WHERE challenge_id = ?
                """,
                (hint_level, json.dumps(delivered, ensure_ascii=False), now, challenge_id),
            )
            connection.execute(
                """
                INSERT INTO practice_attempts(
                    attempt_id, challenge_id, workspace_id, concept_key, action,
                    user_answer, outcome_kind, response_json, created_at
                ) VALUES (?, ?, ?, ?, 'hint', '', 'hint', ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    challenge_id,
                    workspace_id,
                    concept_key,
                    json.dumps({"hint_level": hint_level, "hint": hint_text}, ensure_ascii=False),
                    now,
                ),
            )
            updated = connection.execute(
                "SELECT * FROM practice_challenges WHERE challenge_id = ?",
                (challenge_id,),
            ).fetchone()
        return self._public_challenge(updated)

    def record_challenge_probe(
        self,
        challenge_id: str,
        workspace_id: str,
        concept_key: str,
        user_answer: str,
        probe_count: int,
        conversation: list[dict[str, str]],
        probe_question: str,
    ) -> dict[str, Any]:
        now = utc_now()
        with self._connection() as connection:
            connection.execute(
                """
                UPDATE practice_challenges
                SET probe_count = ?, conversation_json = ?, updated_at = ?
                WHERE challenge_id = ?
                """,
                (probe_count, json.dumps(conversation, ensure_ascii=False), now, challenge_id),
            )
            connection.execute(
                """
                INSERT INTO practice_attempts(
                    attempt_id, challenge_id, workspace_id, concept_key, action,
                    user_answer, outcome_kind, response_json, created_at
                ) VALUES (?, ?, ?, ?, 'answer', ?, 'probe', ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    challenge_id,
                    workspace_id,
                    concept_key,
                    user_answer,
                    json.dumps({"probe_question": probe_question, "probe_count": probe_count}, ensure_ascii=False),
                    now,
                ),
            )
            updated = connection.execute(
                "SELECT * FROM practice_challenges WHERE challenge_id = ?",
                (challenge_id,),
            ).fetchone()
        return self._public_challenge(updated)

    def finalize_challenge_and_upsert_mastery(
        self,
        challenge_row: dict[str, Any],
        user_answer: str,
        conversation: list[dict[str, str]],
        diagnosis: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        now = utc_now()
        challenge_id = challenge_row["challenge_id"]
        workspace_id = challenge_row["workspace_id"]
        concept_key = challenge_row["concept_key"]
        anchor = diagnosis.get("review_anchor") or {
            "path": challenge_row["path"],
            "symbol": challenge_row["symbol"],
            "start_line": challenge_row["start_line"],
            "end_line": challenge_row["end_line"],
            "content_hash": challenge_row["content_hash"],
        }
        status = str(diagnosis["mastery_status"])
        score = int(diagnosis["score"])
        strengths = list(diagnosis.get("strengths") or [])
        confusions = list(diagnosis.get("confused_concepts") or [])
        rationale_parts = []
        if strengths:
            rationale_parts.append(f"讲对要点：{'；'.join(strengths)}")
        if confusions:
            rationale_parts.append(
                f"待厘清概念：{'；'.join(c.get('pair', '') for c in confusions if c.get('pair'))}"
            )
        rationale = "｜".join(rationale_parts) or str(diagnosis.get("next_action") or "已完成费曼检验评估")

        with self._connection() as connection:
            connection.execute(
                """
                UPDATE practice_challenges
                SET status = 'evaluated', conversation_json = ?, diagnosis_json = ?, updated_at = ?
                WHERE challenge_id = ?
                """,
                (
                    json.dumps(conversation, ensure_ascii=False),
                    json.dumps(diagnosis, ensure_ascii=False),
                    now,
                    challenge_id,
                ),
            )
            connection.execute(
                """
                INSERT INTO practice_attempts(
                    attempt_id, challenge_id, workspace_id, concept_key, action,
                    user_answer, outcome_kind, response_json, created_at
                ) VALUES (?, ?, ?, ?, 'answer', ?, 'evaluated', ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    challenge_id,
                    workspace_id,
                    concept_key,
                    user_answer,
                    json.dumps(diagnosis, ensure_ascii=False),
                    now,
                ),
            )
            record_id = str(uuid.uuid4())
            connection.execute(
                """
                INSERT INTO mastery_records(
                    record_id, workspace_id, concept_key, title, status, score, rationale,
                    strengths_json, confusions_json, path, symbol, start_line, end_line,
                    content_hash, manual_override, override_note, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, '', ?)
                ON CONFLICT(workspace_id, concept_key) DO UPDATE SET
                    title = excluded.title,
                    status = excluded.status,
                    score = excluded.score,
                    rationale = excluded.rationale,
                    strengths_json = excluded.strengths_json,
                    confusions_json = excluded.confusions_json,
                    path = excluded.path,
                    symbol = excluded.symbol,
                    start_line = excluded.start_line,
                    end_line = excluded.end_line,
                    content_hash = excluded.content_hash,
                    manual_override = 0,
                    override_note = '',
                    updated_at = excluded.updated_at
                """,
                (
                    record_id,
                    workspace_id,
                    concept_key,
                    challenge_row["title"],
                    status,
                    score,
                    rationale,
                    json.dumps(strengths, ensure_ascii=False),
                    json.dumps(confusions, ensure_ascii=False),
                    anchor["path"],
                    anchor["symbol"],
                    int(anchor["start_line"]),
                    int(anchor["end_line"]),
                    anchor["content_hash"],
                    now,
                ),
            )
            if status == "mastered" and challenge_row.get("step_id"):
                connection.execute(
                    "UPDATE learning_steps SET status = 'completed', updated_at = ? WHERE step_id = ?",
                    (now, challenge_row["step_id"]),
                )
            updated_challenge = connection.execute(
                "SELECT * FROM practice_challenges WHERE challenge_id = ?",
                (challenge_id,),
            ).fetchone()
            saved_mastery = connection.execute(
                "SELECT * FROM mastery_records WHERE workspace_id = ? AND concept_key = ?",
                (workspace_id, concept_key),
            ).fetchone()

        return self._public_challenge(updated_challenge), self._format_mastery_row(saved_mastery, None)

    @staticmethod
    def _format_mastery_row(row: sqlite3.Row | dict[str, Any], root: Path | None) -> dict[str, Any]:
        stored_anchor = SmartAnchor(
            path=row["path"],
            symbol=row["symbol"],
            start_line=int(row["start_line"]),
            end_line=int(row["end_line"]),
            content_hash=row["content_hash"],
        )
        if root is not None:
            resolution = resolve_anchor_drift(root, stored_anchor)
            anchor_info = resolution.to_dict()
        else:
            anchor_info = {
                **stored_anchor.to_dict(),
                "anchor_status": "exact",
                "drifted": False,
                "relocated": False,
                "drift_reason": "",
            }
        effective_status = (
            "drifted_review"
            if anchor_info["drifted"] and row["status"] == "mastered"
            else row["status"]
        )
        return {
            "record_id": row["record_id"],
            "workspace_id": row["workspace_id"],
            "concept_key": row["concept_key"],
            "title": row["title"],
            "status": row["status"],
            "effective_status": effective_status,
            "score": int(row["score"]),
            "rationale": row["rationale"],
            "strengths": json.loads(row["strengths_json"] or "[]"),
            "confusions": json.loads(row["confusions_json"] or "[]"),
            "manual_override": bool(row["manual_override"]),
            "override_note": row["override_note"] or "",
            **anchor_info,
            "updated_at": row["updated_at"],
        }

    def upsert_mastery_direct(
        self,
        *,
        workspace_id: str,
        concept_key: str,
        title: str,
        status: str,
        score: int,
        rationale: str,
        strengths: list[str],
        confusions: list[dict[str, str]],
        anchor: SmartAnchor,
    ) -> dict[str, Any]:
        now = utc_now()
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO mastery_records(
                    record_id, workspace_id, concept_key, title, status, score, rationale,
                    strengths_json, confusions_json, path, symbol, start_line, end_line,
                    content_hash, manual_override, override_note, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, '', ?)
                ON CONFLICT(workspace_id, concept_key) DO UPDATE SET
                    title = excluded.title,
                    status = excluded.status,
                    score = excluded.score,
                    rationale = excluded.rationale,
                    strengths_json = excluded.strengths_json,
                    confusions_json = excluded.confusions_json,
                    path = excluded.path,
                    symbol = excluded.symbol,
                    start_line = excluded.start_line,
                    end_line = excluded.end_line,
                    content_hash = excluded.content_hash,
                    manual_override = 0,
                    override_note = '',
                    updated_at = excluded.updated_at
                """,
                (
                    str(uuid.uuid4()),
                    workspace_id,
                    concept_key,
                    title,
                    status,
                    score,
                    rationale,
                    json.dumps(strengths, ensure_ascii=False),
                    json.dumps(confusions, ensure_ascii=False),
                    anchor.path,
                    anchor.symbol,
                    anchor.start_line,
                    anchor.end_line,
                    anchor.content_hash,
                    now,
                ),
            )
            saved = connection.execute(
                "SELECT * FROM mastery_records WHERE workspace_id = ? AND concept_key = ?",
                (workspace_id, concept_key),
            ).fetchone()
        return self._format_mastery_row(saved, None)

    def list_mastery_records(self, workspace_id: str, root: Path) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM mastery_records WHERE workspace_id = ? ORDER BY updated_at DESC",
                (workspace_id,),
            ).fetchall()
            formatted: list[dict[str, Any]] = []
            for row in rows:
                item = self._format_mastery_row(row, root)
                if item["relocated"] and not item["drifted"]:
                    connection.execute(
                        "UPDATE mastery_records SET symbol = ?, start_line = ?, end_line = ? WHERE record_id = ?",
                        (item["symbol"], item["start_line"], item["end_line"], row["record_id"]),
                    )
                formatted.append(item)
        return formatted

    def override_mastery_record(
        self,
        workspace_id: str,
        record_id: str,
        *,
        status: str,
        override_note: str,
        root: Path,
    ) -> dict[str, Any] | None:
        now = utc_now()
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM mastery_records WHERE record_id = ? AND workspace_id = ?",
                (record_id, workspace_id),
            ).fetchone()
            if row is None:
                return None
            new_hash = row["content_hash"]
            new_start = int(row["start_line"])
            new_end = int(row["end_line"])
            if status == "mastered":
                graph = build_repo_graph(root)
                reanchored = graph.validate_anchor(row["path"], row["symbol"])
                if reanchored is not None:
                    new_hash = reanchored.content_hash
                    new_start = reanchored.start_line
                    new_end = reanchored.end_line
            new_score = max(4, int(row["score"])) if status == "mastered" else min(2, int(row["score"]))
            connection.execute(
                """
                UPDATE mastery_records
                SET status = ?, score = ?, content_hash = ?, start_line = ?, end_line = ?,
                    manual_override = 1, override_note = ?, updated_at = ?
                WHERE record_id = ? AND workspace_id = ?
                """,
                (
                    status,
                    new_score,
                    new_hash,
                    new_start,
                    new_end,
                    override_note.strip()[:300],
                    now,
                    record_id,
                    workspace_id,
                ),
            )
            updated = connection.execute(
                "SELECT * FROM mastery_records WHERE record_id = ?",
                (record_id,),
            ).fetchone()
        return self._format_mastery_row(updated, root)

    @staticmethod
    def _public_interview_question(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
        return {
            "question_id": row["question_id"],
            "question_order": int(row["question_order"]),
            "aspect_key": row["aspect_key"],
            "aspect_label": row["aspect_label"],
            "concept_key": row["concept_key"],
            "prompt": row["prompt"],
            "path": row["path"],
            "symbol": row["symbol"],
            "start_line": int(row["start_line"]),
            "end_line": int(row["end_line"]),
            "probe_count": int(row["probe_count"]),
            "max_probes": int(row["max_probes"]),
            "status": row["status"],
            "conversation": json.loads(row["conversation_json"] or "[]"),
            "evaluation": json.loads(row["evaluation_json"]) if row["evaluation_json"] else None,
        }

    def _public_interview_session(
        self,
        session_row: sqlite3.Row | dict[str, Any],
        q_rows: list[sqlite3.Row | dict[str, Any]],
    ) -> dict[str, Any]:
        current_idx = int(session_row["current_index"])
        is_completed = session_row["status"] == "completed"
        # 一次只问一道，未到达的后续题目在完成前不提前剧透给前端
        visible_q_rows = (
            q_rows if is_completed else [q for q in q_rows if int(q["question_order"]) <= current_idx + 1]
        )
        questions = [self._public_interview_question(q) for q in visible_q_rows]
        active_q = next(
            (q for q in questions if q["question_order"] == current_idx + 1),
            questions[-1] if questions else None,
        )
        return {
            "session_id": session_row["session_id"],
            "workspace_id": session_row["workspace_id"],
            "target_role": session_row["target_role"],
            "seniority_level": session_row["seniority_level"],
            "jd_text": session_row["jd_text"],
            "status": session_row["status"],
            "current_index": current_idx,
            "total_questions": int(session_row["total_questions"]),
            "meta": json.loads(session_row["meta_json"] or "{}"),
            "active_question": None if is_completed else active_q,
            "questions": questions,
            "report": json.loads(session_row["report_json"]) if session_row["report_json"] else None,
            "created_at": session_row["created_at"],
            "updated_at": session_row["updated_at"],
        }

    def create_interview_session(
        self,
        *,
        workspace_id: str,
        target_role: str,
        seniority_level: str,
        jd_text: str,
        meta: dict[str, Any],
        question_bundles: list[dict[str, Any]],
    ) -> dict[str, Any]:
        session_id = str(uuid.uuid4())
        now = utc_now()
        total = len(question_bundles)
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO interview_sessions(
                    session_id, workspace_id, target_role, seniority_level, jd_text,
                    status, current_index, total_questions, meta_json, report_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'active', 0, ?, ?, NULL, ?, ?)
                """,
                (
                    session_id,
                    workspace_id,
                    target_role,
                    seniority_level,
                    jd_text,
                    total,
                    json.dumps(meta, ensure_ascii=False),
                    now,
                    now,
                ),
            )
            for idx, bundle in enumerate(question_bundles):
                anchor = bundle["anchor"]
                q_status = "active" if idx == 0 else "pending"
                connection.execute(
                    """
                    INSERT INTO interview_questions(
                        question_id, session_id, question_order, aspect_key, aspect_label,
                        concept_key, prompt, path, symbol, start_line, end_line, content_hash,
                        hidden_rubric_json, probe_count, max_probes, status, conversation_json,
                        evaluation_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, '[]', NULL, ?, ?)
                    """,
                    (
                        str(uuid.uuid4()),
                        session_id,
                        idx + 1,
                        bundle["aspect_key"],
                        bundle["aspect_label"],
                        bundle["concept_key"],
                        bundle["prompt"],
                        anchor["path"],
                        anchor["symbol"],
                        int(anchor["start_line"]),
                        int(anchor["end_line"]),
                        anchor["content_hash"],
                        json.dumps(bundle["hidden_rubric"], ensure_ascii=False),
                        MAX_INTERVIEW_PROBES,
                        q_status,
                        now,
                        now,
                    ),
                )
            s_row = connection.execute(
                "SELECT * FROM interview_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            q_rows = connection.execute(
                "SELECT * FROM interview_questions WHERE session_id = ? ORDER BY question_order ASC",
                (session_id,),
            ).fetchall()
        return self._public_interview_session(s_row, q_rows)

    def get_latest_interview_session(self, workspace_id: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            s_row = connection.execute(
                "SELECT * FROM interview_sessions WHERE workspace_id = ? ORDER BY created_at DESC LIMIT 1",
                (workspace_id,),
            ).fetchone()
            if s_row is None:
                return None
            q_rows = connection.execute(
                "SELECT * FROM interview_questions WHERE session_id = ? ORDER BY question_order ASC",
                (s_row["session_id"],),
            ).fetchall()
        return self._public_interview_session(s_row, q_rows)

    def get_interview_internal(
        self,
        workspace_id: str,
        session_id: str,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
        with self._connection() as connection:
            s_row = connection.execute(
                "SELECT * FROM interview_sessions WHERE session_id = ? AND workspace_id = ?",
                (session_id, workspace_id),
            ).fetchone()
            if s_row is None:
                return None
            q_rows = connection.execute(
                "SELECT * FROM interview_questions WHERE session_id = ? ORDER BY question_order ASC",
                (session_id,),
            ).fetchall()
        return dict(s_row), [dict(q) for q in q_rows]

    def record_interview_probe(
        self,
        session_id: str,
        question_id: str,
        probe_count: int,
        conversation: list[dict[str, str]],
    ) -> dict[str, Any]:
        now = utc_now()
        with self._connection() as connection:
            connection.execute(
                "UPDATE interview_questions SET probe_count = ?, conversation_json = ?, updated_at = ? WHERE question_id = ?",
                (probe_count, json.dumps(conversation, ensure_ascii=False), now, question_id),
            )
            connection.execute(
                "UPDATE interview_sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
            s_row = connection.execute(
                "SELECT * FROM interview_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            q_rows = connection.execute(
                "SELECT * FROM interview_questions WHERE session_id = ? ORDER BY question_order ASC",
                (session_id,),
            ).fetchall()
        return self._public_interview_session(s_row, q_rows)

    def advance_or_complete_interview(
        self,
        *,
        session_row: dict[str, Any],
        question_row: dict[str, Any],
        conversation: list[dict[str, str]],
        evaluation: dict[str, Any],
        root: Path,
    ) -> dict[str, Any]:
        now = utc_now()
        session_id = session_row["session_id"]
        workspace_id = session_row["workspace_id"]
        current_idx = int(session_row["current_index"])
        total = int(session_row["total_questions"])

        # Sync weak/strong result into L4 mastery ledger
        overall_score = float(evaluation["overall_score"])
        rounded_score = max(1, min(5, round(overall_score)))
        m_status = "mastered" if overall_score >= 4.0 and int(evaluation["factual_accuracy"]) >= 4 else "needs_review"
        anchor_dict = evaluation.get("anchor") or {
            "path": question_row["path"],
            "symbol": question_row["symbol"],
            "start_line": question_row["start_line"],
            "end_line": question_row["end_line"],
            "content_hash": question_row["content_hash"],
        }
        confusions = [
            {"pair": f"{question_row['aspect_label']} 深挖缺口", "clarification": gap}
            for gap in (evaluation.get("gaps") or [])[:2]
        ]
        self.upsert_mastery_direct(
            workspace_id=workspace_id,
            concept_key=question_row["concept_key"],
            title=f"{question_row['path']} · {question_row['aspect_label']}",
            status=m_status,
            score=rounded_score,
            rationale=(
                f"面试深挖评分：事实 {evaluation['factual_accuracy']}/5 · "
                f"推理 {evaluation['engineering_reasoning']}/5 · "
                f"表达 {evaluation['expression_clarity']}/5"
            ),
            strengths=list(evaluation.get("strengths") or []),
            confusions=confusions,
            anchor=SmartAnchor(
                path=anchor_dict["path"],
                symbol=anchor_dict["symbol"],
                start_line=int(anchor_dict["start_line"]),
                end_line=int(anchor_dict["end_line"]),
                content_hash=anchor_dict["content_hash"],
            ),
        )

        active_plan = self.get_active_learning_plan(workspace_id, root)
        plan_steps = active_plan["steps"] if active_plan else []

        with self._connection() as connection:
            connection.execute(
                """
                UPDATE interview_questions
                SET status = 'completed', conversation_json = ?, evaluation_json = ?, updated_at = ?
                WHERE question_id = ?
                """,
                (
                    json.dumps(conversation, ensure_ascii=False),
                    json.dumps(evaluation, ensure_ascii=False),
                    now,
                    question_row["question_id"],
                ),
            )
            if current_idx + 1 < total:
                next_idx = current_idx + 1
                connection.execute(
                    """
                    UPDATE interview_questions
                    SET status = 'active', updated_at = ?
                    WHERE session_id = ? AND question_order = ?
                    """,
                    (now, session_id, next_idx + 1),
                )
                connection.execute(
                    "UPDATE interview_sessions SET current_index = ?, updated_at = ? WHERE session_id = ?",
                    (next_idx, now, session_id),
                )
            else:
                q_rows_all = connection.execute(
                    "SELECT * FROM interview_questions WHERE session_id = ? ORDER BY question_order ASC",
                    (session_id,),
                ).fetchall()
                formatted_qs = [
                    {
                        **dict(q),
                        "evaluation": json.loads(q["evaluation_json"]) if q["evaluation_json"] else None,
                    }
                    for q in q_rows_all
                ]
                report = compile_interview_debrief(
                    formatted_qs,
                    plan_steps,
                    target_role=session_row["target_role"],
                    seniority_level=session_row["seniority_level"],
                )
                connection.execute(
                    """
                    UPDATE interview_sessions
                    SET status = 'completed', report_json = ?, updated_at = ?
                    WHERE session_id = ?
                    """,
                    (json.dumps(report, ensure_ascii=False), now, session_id),
                )

            s_row = connection.execute(
                "SELECT * FROM interview_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            q_rows = connection.execute(
                "SELECT * FROM interview_questions WHERE session_id = ? ORDER BY question_order ASC",
                (session_id,),
            ).fetchall()
        return self._public_interview_session(s_row, q_rows)


class ThreadInput(BaseModel):
    title: str = Field(default="新对话", min_length=1, max_length=100)
    workspace_id: str | None = Field(default=None, min_length=1, max_length=64)


class RunInput(BaseModel):
    message: str = Field(min_length=1, max_length=6000)
    repeat_message_index: int | None = Field(default=None, ge=0)


class SettingsInput(BaseModel):
    auto_extract_memory: bool


class MemoryInput(BaseModel):
    content: str = Field(min_length=1, max_length=500)


class LearningPlanInput(BaseModel):
    goal_type: Literal["overview", "feature", "concept"] = "overview"
    focus_topic: str = Field(default="", max_length=200)
    background_level: Literal["beginner", "intermediate", "experienced"] = "beginner"


class LearningStepStatusInput(BaseModel):
    status: Literal["pending", "in_progress", "completed", "skipped"]


class ChallengeCreateInput(BaseModel):
    question_type: Literal["explain_causality", "predict_next", "locate_responsibility"] = "explain_causality"


class ChallengeSubmitInput(BaseModel):
    answer: str = Field(min_length=1, max_length=4000)


class MasteryOverrideInput(BaseModel):
    status: Literal["mastered", "needs_review"]
    override_note: str = Field(default="", max_length=300)


class InterviewStartInput(BaseModel):
    target_role: str = Field(default="Python / AI 应用工程师", min_length=1, max_length=80)
    seniority_level: Literal["junior", "senior"] = "junior"
    jd_text: str = Field(default="", max_length=3000)
    question_count: int = Field(default=DEFAULT_INTERVIEW_QUESTION_COUNT, ge=1, le=6)


class InterviewAnswerInput(BaseModel):
    answer: str = Field(min_length=1, max_length=4000)


@asynccontextmanager
async def _default_runtime(data_dir: Path) -> AsyncIterator[dict[str, Any]]:
    llm = create_llm(
        timeout=float(os.getenv("OPENAI_TIMEOUT", "120")),
        max_retries=int(os.getenv("OPENAI_MAX_RETRIES", str(DEFAULT_WEB_MAX_RETRIES))),
        retry_interval_seconds=float(
            os.getenv("OPENAI_RETRY_INTERVAL", str(DEFAULT_RETRY_INTERVAL_SECONDS))
        ),
    )
    checkpoint_path = project_path(os.getenv("LANGGRAPH_CHECKPOINT_DB", "memory/checkpoints.sqlite"))
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    memory_path = project_path(os.getenv("LANGGRAPH_MEMORY_DB", "memory/long_term_memory.sqlite"))
    try:
        retrieval = create_retrieval_models()
    except Exception:
        llm.root_client.close()
        raise
    embedder = retrieval.embedder
    rerank_candidates = int(os.getenv("RERANK_CANDIDATES", str(DEFAULT_RERANK_CANDIDATES)))
    vector_cache_path = data_dir / "code_vectors.sqlite"
    search_limit = int(os.getenv("WEB_SEARCH_MAX_RESULTS", str(WEB_SEARCH_MAX_RESULTS)))
    evidence_budget_tokens = int(
        os.getenv("WEB_EVIDENCE_TOKENS_PER_TOOL_CALL", str(WEB_EVIDENCE_TOKENS_PER_TOOL_CALL))
    )
    memory_store = LongTermMemoryStore(
        memory_path,
        embedder,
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
                    tool_events: list[dict[str, Any]] = []

                    def drain_tool_events() -> list[dict[str, Any]]:
                        drained = list(tool_events)
                        tool_events.clear()
                        return drained

                    try:
                        server = stack.enter_context(tuned_project_docs_server(
                            workspace["canonical_path"], dynamic=True,
                            token_counter=llm.get_num_tokens,
                            tool_observer=tool_events.append,
                            embedder=embedder,
                            vector_cache_path=vector_cache_path,
                            reranker=retrieval.reranker,
                            rerank_candidates=rerank_candidates,
                            search_limit=search_limit,
                            evidence_budget_tokens=evidence_budget_tokens,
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
                            require_citations=True,
                            deduplicate_tool_calls=True,
                            structured_assessment=True,
                            enable_citation_audit=True,
                            code_learning_mode=True,
                            guarantee_output=True,
                            tool_event_drain=drain_tool_events,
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
                    "llm": llm,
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
        retrieval.close()
        llm.root_client.close()


def _event(name: str, payload: dict[str, Any]) -> str:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"event: {name}\ndata: {data}\n\n"


def _safe_tool_results(raw_results: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_results, list):
        return []
    formatted: list[dict[str, Any]] = []
    for result in raw_results[-12:]:
        if not isinstance(result, dict):
            continue
        chunks = []
        for chunk in (result.get("chunks") or [])[:24]:
            if isinstance(chunk, dict):
                chunks.append(
                    {
                        "evidence_id": str(chunk.get("evidence_id") or ""),
                        "path": str(chunk.get("path") or ""),
                        "start_line": int(chunk.get("start_line") or 1),
                        "end_line": int(chunk.get("end_line") or 1),
                        "symbol": str(chunk.get("symbol") or ""),
                        "snippet": str(chunk.get("snippet") or "")[:1200],
                        "truncated": bool(chunk.get("truncated", False)),
                    }
                )
        formatted.append(
            {
                "name": str(result.get("name", "tool")),
                "content": str(result.get("content", ""))[:6000],
                "file_paths": [str(item) for item in (result.get("file_paths") or [])[:32]],
                "evidence_ids": [str(item) for item in (result.get("evidence_ids") or [])[:32]],
                "chunks": chunks,
                "truncated": bool(result.get("truncated", False)),
                "omitted_ids": [str(item) for item in (result.get("omitted_ids") or [])[:32]],
                "deduplicated": bool(result.get("deduplicated", False)),
            }
        )
    return formatted


def _safe_node_payload(node: str, update: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {"node": node}
    for key in (
        "answer",
        "retrieval_plan",
        "retrieval_round",
        "evidence_assessment",
        "supported_evidence_ids",
        "missing_information",
        "citation_audit",
        "steps",
    ):
        if key in update:
            payload[key] = update[key]
    if "retrieved_memories" in update:
        payload["retrieved_memories"] = [
            {key: memory.get(key) for key in ("content", "score")}
            for memory in update["retrieved_memories"][:5]
        ]
    if "tool_results" in update:
        payload["tool_results"] = _safe_tool_results(update["tool_results"])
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
            app.state.llm = resources.get("llm")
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

    @app.get("/api/settings")
    async def get_settings(request: Request):
        registry: Registry = request.app.state.registry
        return registry.get_settings()

    @app.put("/api/settings")
    async def put_settings(data: SettingsInput, request: Request):
        registry: Registry = request.app.state.registry
        return registry.update_settings(auto_extract_memory=data.auto_extract_memory)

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

    @app.get("/api/workspaces/{workspace_id}/snippet")
    async def get_workspace_snippet(
        workspace_id: str,
        path: str,
        request: Request,
        start: int = 1,
        end: int = 80,
    ):
        registry: Registry = request.app.state.registry
        workspace = registry.get_workspace(workspace_id)
        if workspace is None:
            raise HTTPException(status_code=404, detail="项目不存在。")
        root = _revalidate_workspace(workspace)
        try:
            return await asyncio.to_thread(
                read_workspace_snippet,
                root,
                path,
                start_line=start,
                end_line=end,
            )
        except ValueError as exc:
            detail = str(exc)
            if "行号范围无效" in detail:
                raise HTTPException(status_code=422, detail=detail) from None
            if "不存在或不可读取" in detail:
                raise HTTPException(status_code=404, detail=detail) from None
            raise HTTPException(status_code=403, detail=detail) from None
        except UnicodeError:
            raise HTTPException(status_code=422, detail="该文件不是有效的 UTF-8 文本。") from None

    @app.get("/api/workspaces/{workspace_id}/memories")
    async def list_workspace_memories(workspace_id: str, request: Request):
        registry: Registry = request.app.state.registry
        workspace = registry.get_workspace(workspace_id)
        if workspace is None:
            raise HTTPException(status_code=404, detail="项目不存在。")
        store: LongTermMemoryStore | None = request.app.state.memory_store
        settings = registry.get_settings()
        if store is None:
            return {"items": [], "available": False, **settings}
        items = await asyncio.to_thread(
            store.list_memories,
            LOCAL_USER_ID,
            workspace_id=workspace_id,
        )
        return {"items": items, "available": True, **settings}

    @app.post("/api/workspaces/{workspace_id}/memories", status_code=201)
    async def create_workspace_memory(
        workspace_id: str,
        data: MemoryInput,
        request: Request,
    ):
        registry: Registry = request.app.state.registry
        workspace = registry.get_workspace(workspace_id)
        if workspace is None:
            raise HTTPException(status_code=404, detail="项目不存在。")
        store: LongTermMemoryStore | None = request.app.state.memory_store
        if store is None:
            raise HTTPException(status_code=503, detail="当前环境未启用本地长期记忆存储。")
        try:
            return await asyncio.to_thread(
                store.add_memory,
                LOCAL_USER_ID,
                data.content,
                workspace_id=workspace_id,
                source_thread_id="manual",
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=f"Embedding 服务暂不可用：{exc}") from None

    @app.put("/api/workspaces/{workspace_id}/memories/{memory_id}")
    async def edit_workspace_memory(
        workspace_id: str,
        memory_id: int,
        data: MemoryInput,
        request: Request,
    ):
        registry: Registry = request.app.state.registry
        workspace = registry.get_workspace(workspace_id)
        if workspace is None:
            raise HTTPException(status_code=404, detail="项目不存在。")
        store: LongTermMemoryStore | None = request.app.state.memory_store
        if store is None:
            raise HTTPException(status_code=503, detail="当前环境未启用本地长期记忆存储。")
        try:
            updated = await asyncio.to_thread(
                store.update_memory,
                LOCAL_USER_ID,
                memory_id,
                data.content,
                workspace_id=workspace_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=f"Embedding 服务暂不可用：{exc}") from None
        if updated is None:
            raise HTTPException(status_code=404, detail="指定的长期记忆不存在。")
        return updated

    @app.delete("/api/workspaces/{workspace_id}/memories/{memory_id}", status_code=204)
    async def remove_workspace_memory(
        workspace_id: str,
        memory_id: int,
        request: Request,
    ):
        registry: Registry = request.app.state.registry
        workspace = registry.get_workspace(workspace_id)
        if workspace is None:
            raise HTTPException(status_code=404, detail="项目不存在。")
        store: LongTermMemoryStore | None = request.app.state.memory_store
        if store is None:
            raise HTTPException(status_code=503, detail="当前环境未启用本地长期记忆存储。")
        removed = await asyncio.to_thread(
            store.delete_memory,
            LOCAL_USER_ID,
            memory_id,
            workspace_id=workspace_id,
        )
        if not removed:
            raise HTTPException(status_code=404, detail="指定的长期记忆不存在。")
        return Response(status_code=204)

    @app.get("/api/workspaces/{workspace_id}/architecture")
    async def get_workspace_architecture(
        workspace_id: str,
        request: Request,
        refresh: bool = False,
    ):
        registry: Registry = request.app.state.registry
        workspace = registry.get_workspace(workspace_id)
        if workspace is None:
            raise HTTPException(status_code=404, detail="项目不存在。")
        root = _revalidate_workspace(workspace)
        graph = await asyncio.to_thread(build_repo_graph, root)
        if not refresh:
            cached = registry.get_cached_repo_map(workspace_id, graph.merkle_hash)
            if cached is not None:
                return cached
        overview = await asyncio.to_thread(build_architecture_overview, root)
        return registry.save_repo_map(workspace_id, overview["merkle_hash"], overview)

    @app.get("/api/workspaces/{workspace_id}/learning-plan")
    async def get_workspace_learning_plan(workspace_id: str, request: Request):
        registry: Registry = request.app.state.registry
        workspace = registry.get_workspace(workspace_id)
        if workspace is None:
            raise HTTPException(status_code=404, detail="项目不存在。")
        root = _revalidate_workspace(workspace)
        plan = await asyncio.to_thread(registry.get_active_learning_plan, workspace_id, root)
        return {"plan": plan}

    @app.post("/api/workspaces/{workspace_id}/learning-plan", status_code=201)
    async def create_workspace_learning_plan(
        workspace_id: str,
        data: LearningPlanInput,
        request: Request,
    ):
        registry: Registry = request.app.state.registry
        workspace = registry.get_workspace(workspace_id)
        if workspace is None:
            raise HTTPException(status_code=404, detail="项目不存在。")
        root = _revalidate_workspace(workspace)
        plan_data = await generate_learning_plan(
            root,
            goal_type=data.goal_type,
            focus_topic=data.focus_topic,
            background_level=data.background_level,
            llm=getattr(request.app.state, "llm", None),
        )
        saved = registry.save_learning_plan(workspace_id, plan_data)
        return {"plan": saved}

    @app.put("/api/workspaces/{workspace_id}/learning-steps/{step_id}")
    async def update_workspace_learning_step(
        workspace_id: str,
        step_id: str,
        data: LearningStepStatusInput,
        request: Request,
    ):
        registry: Registry = request.app.state.registry
        workspace = registry.get_workspace(workspace_id)
        if workspace is None:
            raise HTTPException(status_code=404, detail="项目不存在。")
        root = _revalidate_workspace(workspace)
        updated = registry.update_learning_step_status(workspace_id, step_id, data.status)
        if updated is None:
            raise HTTPException(status_code=404, detail="指定的学习导览步骤不存在。")
        plan = await asyncio.to_thread(registry.get_active_learning_plan, workspace_id, root)
        return {"step": updated, "plan": plan}

    @app.post("/api/workspaces/{workspace_id}/learning-steps/{step_id}/challenge", status_code=201)
    async def create_step_challenge(
        workspace_id: str,
        step_id: str,
        data: ChallengeCreateInput,
        request: Request,
    ):
        registry: Registry = request.app.state.registry
        workspace = registry.get_workspace(workspace_id)
        if workspace is None:
            raise HTTPException(status_code=404, detail="项目不存在。")
        root = _revalidate_workspace(workspace)
        step = registry.get_learning_step(workspace_id, step_id)
        if step is None:
            raise HTTPException(status_code=404, detail="指定的学习导览步骤不存在。")
        generated = await generate_step_challenge(
            str(root),
            step,
            question_type=data.question_type,
            llm=getattr(request.app.state, "llm", None),
        )
        challenge = registry.create_practice_challenge(workspace_id, step, generated)
        return {"challenge": challenge}

    @app.post("/api/workspaces/{workspace_id}/challenges/{challenge_id}/hint")
    async def request_challenge_hint(
        workspace_id: str,
        challenge_id: str,
        request: Request,
    ):
        registry: Registry = request.app.state.registry
        workspace = registry.get_workspace(workspace_id)
        if workspace is None:
            raise HTTPException(status_code=404, detail="项目不存在。")
        _revalidate_workspace(workspace)
        row = registry.get_challenge_internal(workspace_id, challenge_id)
        if row is None:
            raise HTTPException(status_code=404, detail="练习挑战不存在。")
        if row["status"] != "active":
            raise HTTPException(status_code=409, detail="该练习已结束评估。")
        practice_graph = build_practice_turn_graph(getattr(request.app.state, "llm", None))
        result = await practice_graph.ainvoke(
            {
                "action": "hint",
                "question_prompt": row["prompt"],
                "hidden_rubric": json.loads(row["hidden_rubric_json"]),
                "hint_level_used": int(row["hint_level_used"]),
                "probe_count": int(row["probe_count"]),
                "max_probes": int(row["max_probes"]),
            }
        )
        updated = registry.record_challenge_hint(
            challenge_id=challenge_id,
            workspace_id=workspace_id,
            concept_key=row["concept_key"],
            hint_level=int(result["hint_level_used"]),
            hint_text=str(result["hint_text"]),
        )
        return {"challenge": updated, "hint": result["hint_text"]}

    @app.post("/api/workspaces/{workspace_id}/challenges/{challenge_id}/submit")
    async def submit_challenge_answer(
        workspace_id: str,
        challenge_id: str,
        data: ChallengeSubmitInput,
        request: Request,
    ):
        registry: Registry = request.app.state.registry
        workspace = registry.get_workspace(workspace_id)
        if workspace is None:
            raise HTTPException(status_code=404, detail="项目不存在。")
        _revalidate_workspace(workspace)
        row = registry.get_challenge_internal(workspace_id, challenge_id)
        if row is None:
            raise HTTPException(status_code=404, detail="练习挑战不存在。")
        if row["status"] != "active":
            raise HTTPException(status_code=409, detail="该练习已完成评估，请重新发起新题目。")
        clean_answer = data.answer.strip()
        if not clean_answer:
            raise HTTPException(status_code=422, detail="回答内容不能为空。")
        practice_graph = build_practice_turn_graph(getattr(request.app.state, "llm", None))
        result = await practice_graph.ainvoke(
            {
                "action": "answer",
                "question_prompt": row["prompt"],
                "hidden_rubric": json.loads(row["hidden_rubric_json"]),
                "conversation": json.loads(row["conversation_json"] or "[]"),
                "user_answer": clean_answer,
                "hint_level_used": int(row["hint_level_used"]),
                "probe_count": int(row["probe_count"]),
                "max_probes": int(row["max_probes"]),
            }
        )
        if result["outcome_kind"] == "probe":
            updated = registry.record_challenge_probe(
                challenge_id=challenge_id,
                workspace_id=workspace_id,
                concept_key=row["concept_key"],
                user_answer=clean_answer,
                probe_count=int(result["probe_count"]),
                conversation=list(result["conversation"]),
                probe_question=str(result["probe_question"]),
            )
            return {"outcome": "probe", "challenge": updated, "mastery": None}

        updated_challenge, mastery = registry.finalize_challenge_and_upsert_mastery(
            row,
            clean_answer,
            list(result["conversation"]),
            dict(result["diagnosis"]),
        )
        return {"outcome": "evaluated", "challenge": updated_challenge, "mastery": mastery}

    @app.get("/api/workspaces/{workspace_id}/mastery")
    async def get_workspace_mastery(workspace_id: str, request: Request):
        registry: Registry = request.app.state.registry
        workspace = registry.get_workspace(workspace_id)
        if workspace is None:
            raise HTTPException(status_code=404, detail="项目不存在。")
        root = _revalidate_workspace(workspace)
        items = await asyncio.to_thread(registry.list_mastery_records, workspace_id, root)
        weak_items = [
            item for item in items if item["effective_status"] in {"needs_review", "drifted_review"}
        ]
        return {
            "items": items,
            "weak_count": len(weak_items),
            "mastered_count": sum(1 for item in items if item["effective_status"] == "mastered"),
        }

    @app.put("/api/workspaces/{workspace_id}/mastery/{record_id}")
    async def override_workspace_mastery(
        workspace_id: str,
        record_id: str,
        data: MasteryOverrideInput,
        request: Request,
    ):
        registry: Registry = request.app.state.registry
        workspace = registry.get_workspace(workspace_id)
        if workspace is None:
            raise HTTPException(status_code=404, detail="项目不存在。")
        root = _revalidate_workspace(workspace)
        updated = await asyncio.to_thread(
            registry.override_mastery_record,
            workspace_id,
            record_id,
            status=data.status,
            override_note=data.override_note,
            root=root,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="指定的掌握记录不存在。")
        return updated

    @app.get("/api/workspaces/{workspace_id}/interviews/latest")
    async def get_latest_workspace_interview(workspace_id: str, request: Request):
        registry: Registry = request.app.state.registry
        workspace = registry.get_workspace(workspace_id)
        if workspace is None:
            raise HTTPException(status_code=404, detail="项目不存在。")
        _revalidate_workspace(workspace)
        session = registry.get_latest_interview_session(workspace_id)
        return {"session": session}

    @app.post("/api/workspaces/{workspace_id}/interviews", status_code=201)
    async def start_workspace_interview(
        workspace_id: str,
        data: InterviewStartInput,
        request: Request,
    ):
        registry: Registry = request.app.state.registry
        workspace = registry.get_workspace(workspace_id)
        if workspace is None:
            raise HTTPException(status_code=404, detail="项目不存在。")
        root = _revalidate_workspace(workspace)
        selection = await asyncio.to_thread(
            select_orthogonal_interview_targets,
            root,
            target_role=data.target_role.strip(),
            seniority_level=data.seniority_level,
            jd_text=data.jd_text.strip(),
            question_count=data.question_count,
        )
        if not selection["targets"]:
            raise HTTPException(status_code=409, detail="当前项目可索引代码不足，无法构建深挖面试题。")
        bundles: list[dict[str, Any]] = []
        llm = getattr(request.app.state, "llm", None)
        for target in selection["targets"]:
            bundle = await build_interview_question_bundle(
                root,
                aspect_key=target["aspect_key"],
                anchor=target["anchor"],
                target_role=data.target_role.strip(),
                seniority_level=data.seniority_level,
                llm=llm,
            )
            bundles.append(bundle)
        session = registry.create_interview_session(
            workspace_id=workspace_id,
            target_role=data.target_role.strip(),
            seniority_level=data.seniority_level,
            jd_text=data.jd_text.strip(),
            meta={
                "merkle_hash": selection["merkle_hash"],
                "jd_aspect_bias": selection["jd_aspect_bias"],
                "source_role_policy": selection["source_role_policy"],
            },
            question_bundles=bundles,
        )
        return {"session": session}

    @app.post("/api/workspaces/{workspace_id}/interviews/{session_id}/answer")
    async def answer_workspace_interview(
        workspace_id: str,
        session_id: str,
        data: InterviewAnswerInput,
        request: Request,
    ):
        registry: Registry = request.app.state.registry
        workspace = registry.get_workspace(workspace_id)
        if workspace is None:
            raise HTTPException(status_code=404, detail="项目不存在。")
        root = _revalidate_workspace(workspace)
        internal = registry.get_interview_internal(workspace_id, session_id)
        if internal is None:
            raise HTTPException(status_code=404, detail="面试演练会话不存在。")
        session_row, q_rows = internal
        if session_row["status"] != "active":
            raise HTTPException(status_code=409, detail="该场面试演练已结题。")
        current_idx = int(session_row["current_index"])
        active_q = next((q for q in q_rows if int(q["question_order"]) == current_idx + 1), None)
        if active_q is None:
            raise HTTPException(status_code=409, detail="找不到当前进行中的面试题。")
        clean_answer = data.answer.strip()
        if not clean_answer:
            raise HTTPException(status_code=422, detail="回答内容不能为空。")

        turn_graph = build_interview_turn_graph(getattr(request.app.state, "llm", None))
        result = await turn_graph.ainvoke(
            {
                "seniority_level": session_row["seniority_level"],
                "aspect_key": active_q["aspect_key"],
                "aspect_label": active_q["aspect_label"],
                "question_prompt": active_q["prompt"],
                "hidden_rubric": json.loads(active_q["hidden_rubric_json"]),
                "conversation": json.loads(active_q["conversation_json"] or "[]"),
                "user_answer": clean_answer,
                "probe_count": int(active_q["probe_count"]),
                "max_probes": int(active_q["max_probes"]),
            }
        )
        if result["outcome_kind"] == "probe":
            updated_session = registry.record_interview_probe(
                session_id=session_id,
                question_id=active_q["question_id"],
                probe_count=int(result["probe_count"]),
                conversation=list(result["conversation"]),
            )
            return {"outcome": "probe", "session": updated_session}

        updated_session = await asyncio.to_thread(
            registry.advance_or_complete_interview,
            session_row=session_row,
            question_row=active_q,
            conversation=list(result["conversation"]),
            evaluation=dict(result["evaluation"]),
            root=root,
        )
        outcome = "completed" if updated_session["status"] == "completed" else "next_question"
        return {"outcome": outcome, "session": updated_session}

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
        visible = _visible_messages(state.get("messages", []))
        turn_runs = registry.list_turn_runs(thread_id)
        if visible and visible[-1]["role"] == "user":
            last_turn_idx = sum(1 for item in visible if item["role"] == "user") - 1
            archived = next(
                (
                    run
                    for run in reversed(turn_runs)
                    if run["turn_index"] == last_turn_idx and str(run.get("answer") or "").strip()
                ),
                None,
            )
            recovered = (
                str(archived["answer"])
                if archived is not None
                else _build_fallback_evidence_answer(
                    visible[-1]["content"],
                    state.get("tool_results", []),
                    reason="上一轮在生成最终结论前中断，已根据本轮检索到的源码片段自动恢复摘要（可点击上方提问旁的「从此提问重新运行」重新生成完整解读）",
                )
            )
            visible = [*visible, {"role": "assistant", "content": recovered}]
        return {
            **thread,
            "workspace_path": workspace["canonical_path"],
            "messages": visible,
            "conversation_summary": state.get("conversation_summary", ""),
            "steps": state.get("steps", []),
            "retrieval_plan": state.get("retrieval_plan", []),
            "retrieval_round": state.get("retrieval_round", 0),
            "evidence_assessment": state.get("evidence_assessment"),
            "supported_evidence_ids": state.get("supported_evidence_ids", []),
            "missing_information": state.get("missing_information", []),
            "citation_audit": state.get("citation_audit", {}),
            "retrieved_memories": [
                {key: item.get(key) for key in ("content", "score")}
                for item in state.get("retrieved_memories", [])[:5]
            ],
            "tool_results": _safe_tool_results(state.get("tool_results", [])),
            "memory_candidates": state.get("memory_candidates", [])[:8],
            "turn_runs": turn_runs,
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
        settings = registry.get_settings()
        repo_map_hint, has_source_code = await asyncio.to_thread(
            build_compact_symbol_map_hint, root
        )
        context = {
            "user_id": LOCAL_USER_ID,
            "workspace_id": workspace["workspace_id"],
            "workspace_name": workspace["display_name"],
            "project_root": str(root),
            "auto_extract_memory": settings["auto_extract_memory"],
            "repo_map_hint": repo_map_hint,
            "has_source_code": has_source_code,
        }
        config = {"configurable": {"thread_id": thread_id}}

        async def stream():
            async with lock:
                try:
                    run_message = message
                    run_config = config
                    prior_snapshot = await graph.aget_state(config)
                    prior_visible = _visible_messages((prior_snapshot.values or {}).get("messages", []))
                    if data.repeat_message_index is not None:
                        run_message, run_config = await _repeat_message_checkpoint(
                            graph, config, data.repeat_message_index
                        )
                        if message != run_message:
                            raise HTTPException(
                                status_code=409,
                                detail="会话内容已变化，请刷新会话后再重复运行。",
                            )
                        prefix = prior_visible[: data.repeat_message_index]
                        turn_index = sum(1 for item in prefix if item["role"] == "user")
                        user_message_index = data.repeat_message_index
                        registry.delete_turn_runs_from(thread_id, turn_index)
                    else:
                        turn_index = sum(1 for item in prior_visible if item["role"] == "user")
                        user_message_index = len(prior_visible)
                    registry.touch_thread(thread_id, run_message)
                    yield _event("run_started", {"thread_id": thread_id, "turn_index": turn_index})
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
                    final_answer = str(state.get("answer") or "").strip()
                    if not final_answer:
                        final_answer = _build_fallback_evidence_answer(
                            run_message,
                            state.get("tool_results", []),
                            reason="模型未返回有效文本结论，已自动汇总本轮检索到的源码依据",
                        )
                    safe_tools = _safe_tool_results(state.get("tool_results", []))
                    safe_memories = [
                        {key: item.get(key) for key in ("content", "score")}
                        for item in state.get("retrieved_memories", [])[:5]
                    ]
                    safe_candidates = [str(item)[:500] for item in state.get("memory_candidates", [])[:8]]
                    turn_run = registry.save_turn_run(
                        thread_id=thread_id,
                        turn_index=turn_index,
                        user_message_index=user_message_index,
                        user_message=run_message,
                        answer=final_answer,
                        evidence_assessment=state.get("evidence_assessment"),
                        supported_evidence_ids=list(state.get("supported_evidence_ids", [])),
                        missing_information=list(state.get("missing_information", [])),
                        tool_results=safe_tools,
                        citation_audit=dict(state.get("citation_audit", {})),
                        steps=list(state.get("steps", [])),
                        retrieval_plan=list(state.get("retrieval_plan", [])),
                        retrieved_memories=safe_memories,
                        memory_candidates=safe_candidates,
                    )
                    yield _event(
                        "done",
                        {
                            "turn_index": turn_index,
                            "answer": final_answer,
                            "steps": state.get("steps", []),
                            "retrieval_plan": state.get("retrieval_plan", []),
                            "retrieval_round": state.get("retrieval_round", 0),
                            "evidence_assessment": state.get("evidence_assessment"),
                            "supported_evidence_ids": state.get("supported_evidence_ids", []),
                            "missing_information": state.get("missing_information", []),
                            "citation_audit": state.get("citation_audit", {}),
                            "conversation_summary": state.get("conversation_summary", ""),
                            "retrieved_memories": safe_memories,
                            "tool_results": safe_tools,
                            "memory_candidates": safe_candidates,
                            "turn_run": turn_run,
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
