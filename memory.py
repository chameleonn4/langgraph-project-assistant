# 文件用途：提供本地 Embedding 模型和基于 SQLite 的长期记忆存取。
"""本地 Embedding 和长期记忆存储。

Embedding 模型在进程内首次 encode 时加载：hf download 检查/下载到缓存，
再由 SentenceTransformers 加载本地快照。同一进程后续编码复用模型实例。
"""

from __future__ import annotations

import os
import sqlite3
import threading
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class LocalEmbeddingModel:
    """使用本地 SentenceTransformers 模型生成向量。"""

    def __init__(
        self,
        model_name: str,
        cache_dir: str | Path | None = None,
        device: str | None = None,
    ):
        self.model_name = model_name
        self.cache_dir = Path(cache_dir) if cache_dir else None
        configured_device = os.getenv("EMBEDDING_DEVICE", "auto") if device is None else device
        self.device = configured_device.strip().lower() or "auto"
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "缺少本地 Embedding 依赖，请先执行：python -m pip install -r requirements.txt"
            ) from exc
        requested_device = self.device
        if requested_device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif requested_device == "cpu":
            device = "cpu"
        elif requested_device == "cuda" or (
            requested_device.startswith("cuda:")
            and requested_device.removeprefix("cuda:").isdigit()
        ):
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "EMBEDDING_DEVICE 指定了 CUDA，但当前 PyTorch 无法使用 CUDA。"
                )
            device = requested_device
        else:
            raise ValueError("EMBEDDING_DEVICE 只能是 auto、cpu、cuda 或 cuda:N。")
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            from huggingface_hub import snapshot_download

            cli_name = "hf.exe" if os.name == "nt" else "hf"
            cli_path = Path(sys.executable).with_name(cli_name)
            if not cli_path.is_file():
                raise FileNotFoundError(
                    "找不到当前 Python 环境中的 hf CLI，请使用项目虚拟环境安装 requirements.txt。"
                )
            workers = int(os.getenv("HF_DOWNLOAD_WORKERS", "8"))
            if workers < 1:
                raise ValueError("HF_DOWNLOAD_WORKERS 必须是正整数。")
            cache_dir = str(self.cache_dir) if self.cache_dir else None
            command = [
                str(cli_path),
                "download",
                self.model_name,
                "--max-workers",
                str(workers),
            ]
            if cache_dir:
                command.extend(["--cache-dir", cache_dir])
            print("Embedding：通过 hf download 检查/下载缓存……", flush=True)
            subprocess.run(command, check=True, env=os.environ.copy())
            snapshot_path = snapshot_download(
                repo_id=self.model_name,
                cache_dir=cache_dir,
                local_files_only=True,
            )
            print(f"Embedding：从本地快照加载权重（{device}）……", flush=True)
            self._model = SentenceTransformer(
                snapshot_path,
                device=device,
                cache_folder=str(self.cache_dir) if self.cache_dir else None,
                trust_remote_code=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"无法加载 Embedding 模型 {self.model_name}。首次运行会从 Hugging Face 下载，"
                f"请检查网络、磁盘空间和模型名称。原因：{exc}"
            ) from exc
        return self._model

    def encode(self, texts: list[str], *, is_query: bool = False, batch_size: int = 32) -> Any:
        if not texts:
            return []
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size 必须是正整数。")
        try:
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("缺少 numpy，请先执行：python -m pip install -r requirements.txt") from exc
        model = self._load()
        kwargs = {
            "normalize_embeddings": True,
            "convert_to_numpy": True,
            "show_progress_bar": False,
            "batch_size": batch_size,
        }
        # 仅使用模型已定义的 query prompt；不吞掉其他编码错误。
        if is_query and "query" in model.prompts:
            kwargs["prompt_name"] = "query"
        vectors = model.encode(texts, **kwargs)
        array = np.asarray(vectors, dtype="float32")
        if array.ndim == 1:
            array = array.reshape(1, -1)
        return array

    def warm_up(self) -> int:
        """加载/下载模型并返回向量维度。"""

        return int(self.encode(["模型下载测试"], is_query=True).shape[1])


class LongTermMemoryStore:
    """按 user_id 保存长期记忆，并用余弦相似度做本地检索。"""

    def __init__(
        self,
        database_path: str | Path,
        embedder: LocalEmbeddingModel,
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
                active INTEGER NOT NULL DEFAULT 1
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

    def _existing(self, user_id: str, workspace_id: str = "legacy") -> list[tuple[int, str, Any]]:
        with self._db_lock:
            rows = self.connection.execute(
                "SELECT id, content, embedding, dimension FROM long_term_memories "
                "WHERE user_id = ? AND workspace_id = ? AND active = 1",
                (user_id, workspace_id),
            ).fetchall()
        return [(row[0], row[1], self._from_blob(row[2], row[3])) for row in rows]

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
                            "(user_id, content, embedding, dimension, source_thread_id, workspace_id, created_at, updated_at) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            (user_id, text, self._to_blob(vector), len(vector), thread_id, workspace_id, now, now),
                        )
                        existing.append((cursor.lastrowid, text, vector))
                    else:
                        self.connection.execute(
                            "UPDATE long_term_memories SET content = ?, embedding = ?, dimension = ?, "
                            "source_thread_id = ?, workspace_id = ?, updated_at = ? WHERE id = ?",
                            (text, self._to_blob(vector), len(vector), thread_id, workspace_id, now, duplicate_id),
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
                        "(user_id, content, embedding, dimension, source_thread_id, workspace_id, created_at, updated_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (user_id, text, self._to_blob(vector), len(vector), source_thread_id, workspace_id, now, now),
                    )
                    target_id = int(cursor.lastrowid)
                else:
                    self.connection.execute(
                        "UPDATE long_term_memories SET content = ?, embedding = ?, dimension = ?, "
                        "source_thread_id = ?, updated_at = ? WHERE id = ?",
                        (text, self._to_blob(vector), len(vector), source_thread_id, now, target_id),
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
                    "UPDATE long_term_memories SET content = ?, embedding = ?, dimension = ?, updated_at = ? "
                    "WHERE id = ? AND user_id = ? AND workspace_id = ? AND active = 1",
                    (text, self._to_blob(vector), len(vector), now, memory_id, user_id, workspace_id),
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
