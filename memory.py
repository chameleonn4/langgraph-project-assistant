# 文件用途：基于 SQLite 的长期记忆存取；向量按模型标记，换 Embedding 模型后自动重算。
"""长期记忆存储。Embedding 由调用方注入（应用中为硅基流动 bge-m3，见 retrieval_models.py）。"""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class LongTermMemoryStore:
    """按 user_id 保存长期记忆，并用余弦相似度做本地检索。"""

    def __init__(
        self,
        database_path: str | Path,
        embedder: Any,
        dedup_threshold: float = 0.88,
        top_k: int = 5,
        min_similarity: float = 0.25,
    ):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.dedup_threshold = dedup_threshold
        self.top_k = top_k
        self.min_similarity = min_similarity
        self._db_lock = threading.RLock()
        self.connection = sqlite3.connect(str(self.database_path), check_same_thread=False)
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS long_term_memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding BLOB NOT NULL,
                dimension INTEGER NOT NULL,
                source_thread_id TEXT NOT NULL,
                workspace_id TEXT NOT NULL DEFAULT 'legacy',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                embedding_model TEXT NOT NULL DEFAULT ''
            )
            """
        )
        columns = {
            row[1] for row in self.connection.execute("PRAGMA table_info(long_term_memories)")
        }
        if "workspace_id" not in columns:
            self.connection.execute(
                "ALTER TABLE long_term_memories ADD COLUMN workspace_id TEXT NOT NULL DEFAULT 'legacy'"
            )
        if "embedding_model" not in columns:
            # Older rows carry no model tag; they are re-embedded with the current model on first use.
            self.connection.execute(
                "ALTER TABLE long_term_memories ADD COLUMN embedding_model TEXT NOT NULL DEFAULT ''"
            )
        self.connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_long_term_memories_scope "
            "ON long_term_memories(user_id, workspace_id, active)"
        )
        self.connection.commit()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _to_blob(vector: Any) -> bytes:
        return vector.astype("float32", copy=False).tobytes()

    @staticmethod
    def _from_blob(blob: bytes, dimension: int) -> Any:
        import numpy as np

        return np.frombuffer(blob, dtype="float32", count=dimension)

    def _model_tag(self) -> str:
        return str(getattr(self.embedder, "model_name", "custom-embedder"))

    def _existing(self, user_id: str, workspace_id: str = "legacy") -> list[tuple[int, str, Any]]:
        """Active memories of one scope; rows embedded by another model are re-embedded first.

        Vectors from different models can share a dimension (Qwen3-0.6B and bge-m3 are both
        1024-d), so comparing them would silently produce meaningless similarities.
        """

        tag = self._model_tag()
        refreshed: dict[int, Any] = {}
        with self._db_lock:
            rows = self.connection.execute(
                "SELECT id, content, embedding, dimension, embedding_model FROM long_term_memories "
                "WHERE user_id = ? AND workspace_id = ? AND active = 1",
                (user_id, workspace_id),
            ).fetchall()
            stale = [row for row in rows if row[4] != tag]
            if stale:
                vectors = self.embedder.encode([row[1] for row in stale], is_query=False)
                try:
                    for row, vector in zip(stale, vectors):
                        self.connection.execute(
                            "UPDATE long_term_memories SET embedding = ?, dimension = ?, embedding_model = ? "
                            "WHERE id = ?",
                            (self._to_blob(vector), len(vector), tag, row[0]),
                        )
                        refreshed[row[0]] = vector
                    self.connection.commit()
                except Exception:
                    self.connection.rollback()
                    raise
        return [
            (row[0], row[1], refreshed[row[0]] if row[0] in refreshed else self._from_blob(row[2], row[3]))
            for row in rows
        ]

    def save_candidates(
        self,
        user_id: str,
        thread_id: str,
        candidates: list[str],
        *,
        workspace_id: str = "legacy",
    ) -> int:
        """保存候选记忆；与已有记忆相似时更新，而不是重复插入。"""

        clean = []
        seen = set()
        for candidate in candidates:
            text = " ".join(str(candidate).split()).strip()
            if text and text not in seen and len(text) <= 500:
                clean.append(text)
                seen.add(text)
        if not clean:
            return 0
        vectors = self.embedder.encode(clean, is_query=False)
        with self._db_lock:
            existing = self._existing(user_id, workspace_id)
            saved = 0
            now = self._now()
            try:
                for text, vector in zip(clean, vectors):
                    duplicate_id = None
                    for memory_id, _, old_vector in existing:
                        if len(old_vector) != len(vector):
                            continue
                        similarity = float(vector @ old_vector)
                        if similarity >= self.dedup_threshold:
                            duplicate_id = memory_id
                            break
                    if duplicate_id is None:
                        cursor = self.connection.execute(
                            "INSERT INTO long_term_memories "
                            "(user_id, content, embedding, dimension, source_thread_id, workspace_id, created_at, updated_at, embedding_model) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (user_id, text, self._to_blob(vector), len(vector), thread_id, workspace_id, now, now, self._model_tag()),
                        )
                        existing.append((cursor.lastrowid, text, vector))
                    else:
                        self.connection.execute(
                            "UPDATE long_term_memories SET content = ?, embedding = ?, dimension = ?, embedding_model = ?, "
                            "source_thread_id = ?, workspace_id = ?, updated_at = ? WHERE id = ?",
                            (text, self._to_blob(vector), len(vector), self._model_tag(), thread_id, workspace_id, now, duplicate_id),
                        )
                        existing = [
                            (memory_id, text, vector) if memory_id == duplicate_id else (memory_id, content, old_vector)
                            for memory_id, content, old_vector in existing
                        ]
                    saved += 1
                self.connection.commit()
            except Exception:
                self.connection.rollback()
                raise
            return saved

    def search(
        self,
        user_id: str,
        query: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
        *,
        workspace_id: str = "legacy",
    ) -> list[dict[str, Any]]:
        """在同一 user_id 下检索相关记忆。向量已归一化，因此内积就是余弦相似度。"""

        rows = self._existing(user_id, workspace_id)
        if not rows or not query.strip():
            return []
        query_vector = self.embedder.encode([query], is_query=True)[0]
        threshold = self.min_similarity if min_similarity is None else min_similarity
        scored = []
        for memory_id, content, vector in rows:
            if len(vector) != len(query_vector):
                continue
            score = float(query_vector @ vector)
            if score >= threshold:
                scored.append({"id": memory_id, "content": content, "score": round(score, 4)})
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[: max(1, top_k or self.top_k)]

    @staticmethod
    def _clean_memory_text(content: str) -> str:
        text = " ".join(str(content).split()).strip()
        if not text:
            raise ValueError("记忆内容不能为空。")
        if len(text) > 500:
            raise ValueError("单条长期记忆最长为 500 个字符。")
        return text

    def list_memories(
        self,
        user_id: str,
        *,
        workspace_id: str = "legacy",
    ) -> list[dict[str, Any]]:
        """列出当前用户和工作区下的有效长期记忆。"""

        with self._db_lock:
            rows = self.connection.execute(
                "SELECT id, content, source_thread_id, workspace_id, created_at, updated_at "
                "FROM long_term_memories "
                "WHERE user_id = ? AND workspace_id = ? AND active = 1 "
                "ORDER BY updated_at DESC, id DESC",
                (user_id, workspace_id),
            ).fetchall()
        return [
            {
                "id": row[0],
                "content": row[1],
                "source_thread_id": row[2],
                "workspace_id": row[3],
                "created_at": row[4],
                "updated_at": row[5],
            }
            for row in rows
        ]

    def add_memory(
        self,
        user_id: str,
        content: str,
        *,
        workspace_id: str = "legacy",
        source_thread_id: str = "manual",
    ) -> dict[str, Any]:
        """手动新增一条长期记忆；若与已有记忆高度相似则合并更新。"""

        text = self._clean_memory_text(content)
        vector = self.embedder.encode([text], is_query=False)[0]
        with self._db_lock:
            existing = self._existing(user_id, workspace_id)
            now = self._now()
            target_id: int | None = None
            for memory_id, _, old_vector in existing:
                if len(old_vector) != len(vector):
                    continue
                if float(vector @ old_vector) >= self.dedup_threshold:
                    target_id = memory_id
                    break
            try:
                if target_id is None:
                    cursor = self.connection.execute(
                        "INSERT INTO long_term_memories "
                        "(user_id, content, embedding, dimension, source_thread_id, workspace_id, created_at, updated_at, embedding_model) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (user_id, text, self._to_blob(vector), len(vector), source_thread_id, workspace_id, now, now, self._model_tag()),
                    )
                    target_id = int(cursor.lastrowid)
                else:
                    self.connection.execute(
                        "UPDATE long_term_memories SET content = ?, embedding = ?, dimension = ?, embedding_model = ?, "
                        "source_thread_id = ?, updated_at = ? WHERE id = ?",
                        (text, self._to_blob(vector), len(vector), self._model_tag(), source_thread_id, now, target_id),
                    )
                self.connection.commit()
                row = self.connection.execute(
                    "SELECT id, content, source_thread_id, workspace_id, created_at, updated_at "
                    "FROM long_term_memories WHERE id = ?",
                    (target_id,),
                ).fetchone()
            except Exception:
                self.connection.rollback()
                raise
        return {
            "id": row[0],
            "content": row[1],
            "source_thread_id": row[2],
            "workspace_id": row[3],
            "created_at": row[4],
            "updated_at": row[5],
        }

    def update_memory(
        self,
        user_id: str,
        memory_id: int,
        content: str,
        *,
        workspace_id: str = "legacy",
    ) -> dict[str, Any] | None:
        """纠错编辑指定长期记忆并同步重算向量。"""

        text = self._clean_memory_text(content)
        with self._db_lock:
            current = self.connection.execute(
                "SELECT id FROM long_term_memories "
                "WHERE id = ? AND user_id = ? AND workspace_id = ? AND active = 1",
                (memory_id, user_id, workspace_id),
            ).fetchone()
            if current is None:
                return None
        vector = self.embedder.encode([text], is_query=False)[0]
        now = self._now()
        with self._db_lock:
            try:
                updated = self.connection.execute(
                    "UPDATE long_term_memories SET content = ?, embedding = ?, dimension = ?, embedding_model = ?, "
                    "updated_at = ? WHERE id = ? AND user_id = ? AND workspace_id = ? AND active = 1",
                    (text, self._to_blob(vector), len(vector), self._model_tag(), now, memory_id, user_id, workspace_id),
                )
                if not updated.rowcount:
                    self.connection.rollback()
                    return None
                self.connection.commit()
                row = self.connection.execute(
                    "SELECT id, content, source_thread_id, workspace_id, created_at, updated_at "
                    "FROM long_term_memories WHERE id = ?",
                    (memory_id,),
                ).fetchone()
            except Exception:
                self.connection.rollback()
                raise
        return {
            "id": row[0],
            "content": row[1],
            "source_thread_id": row[2],
            "workspace_id": row[3],
            "created_at": row[4],
            "updated_at": row[5],
        }

    def delete_memory(
        self,
        user_id: str,
        memory_id: int,
        *,
        workspace_id: str = "legacy",
    ) -> bool:
        """软删除指定长期记忆（active = 0）。"""

        now = self._now()
        with self._db_lock:
            try:
                updated = self.connection.execute(
                    "UPDATE long_term_memories SET active = 0, updated_at = ? "
                    "WHERE id = ? AND user_id = ? AND workspace_id = ? AND active = 1",
                    (now, memory_id, user_id, workspace_id),
                )
                self.connection.commit()
                return bool(updated.rowcount)
            except Exception:
                self.connection.rollback()
                raise

    def close(self) -> None:
        with self._db_lock:
            self.connection.close()

    def __enter__(self) -> "LongTermMemoryStore":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
