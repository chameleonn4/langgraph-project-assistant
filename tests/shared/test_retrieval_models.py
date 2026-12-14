# 文件用途：离线验证硅基流动 Embedding / Rerank 客户端与混合检索的 Rerank、降级和向量缓存行为。
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np

from memory import LongTermMemoryStore
from repo_search import HybridCodeRepositorySearch
from retrieval_models import (
    RemoteModelError,
    SiliconFlowClient,
    SiliconFlowEmbedder,
    SiliconFlowReranker,
    create_retrieval_models,
)

TEST_KEY = "sk-test-offline"


def client_for(handler, *, max_retries: int = 2, sleeps: list[float] | None = None) -> SiliconFlowClient:
    record = sleeps if sleeps is not None else []
    return SiliconFlowClient(
        TEST_KEY,
        transport=httpx.MockTransport(handler),
        max_retries=max_retries,
        sleep=record.append,
    )


def embedding_response(inputs: list[str]) -> httpx.Response:
    # Return rows out of order and unnormalized to exercise index sorting and normalization.
    data = [
        {"object": "embedding", "index": i, "embedding": [float(len(text)), 3.0, 4.0]}
        for i, text in enumerate(inputs)
    ]
    return httpx.Response(200, json={"data": list(reversed(data)), "model": "BAAI/bge-m3"})


class SiliconFlowClientTests(unittest.TestCase):
    def test_embedder_batches_orders_and_normalizes_vectors(self):
        requests: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.url.path, "/v1/embeddings")
            self.assertEqual(request.headers["authorization"], f"Bearer {TEST_KEY}")
            body = json.loads(request.content)
            requests.append(body)
            return embedding_response(body["input"])

        embedder = SiliconFlowEmbedder(client_for(handler), batch_size=2)
        vectors = embedder.encode(["a", "bbbb", "", "cc", "d"])

        self.assertEqual([len(body["input"]) for body in requests], [2, 2, 1])
        self.assertEqual({body["model"] for body in requests}, {"BAAI/bge-m3"})
        self.assertEqual(requests[1]["input"][0], "(empty)")  # the API rejects empty strings
        self.assertEqual(vectors.shape, (5, 3))
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-6)
        expected_first = np.array([1.0, 3.0, 4.0]) / np.linalg.norm([1.0, 3.0, 4.0])
        np.testing.assert_allclose(vectors[0], expected_first, rtol=1e-6)
        self.assertEqual(embedder.model_name, "siliconflow:BAAI/bge-m3")

    def test_rate_limits_are_retried_with_backoff_then_succeed(self):
        calls = {"count": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["count"] += 1
            if calls["count"] == 1:
                return httpx.Response(429, json={"message": "TPM limit reached"})
            if calls["count"] == 2:
                return httpx.Response(503, headers={"retry-after": "7"}, json={"message": "busy"})
            return embedding_response(json.loads(request.content)["input"])

        sleeps: list[float] = []
        vectors = SiliconFlowEmbedder(client_for(handler, sleeps=sleeps)).encode(["x"])
        self.assertEqual(calls["count"], 3)
        self.assertEqual(sleeps, [1.0, 7.0])  # exponential backoff, then the server's Retry-After
        self.assertEqual(vectors.shape, (1, 3))

    def test_auth_errors_fail_fast_without_leaking_the_key(self):
        calls = {"count": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["count"] += 1
            return httpx.Response(401, json={"code": 30014, "message": "Token is invalid."})

        with self.assertRaises(RemoteModelError) as raised:
            SiliconFlowEmbedder(client_for(handler)).encode(["x"])
        self.assertEqual(calls["count"], 1)
        self.assertIn("401", str(raised.exception))
        self.assertIn("API Key", str(raised.exception))
        self.assertNotIn(TEST_KEY, str(raised.exception))

    def test_network_errors_exhaust_bounded_retries(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("offline", request=request)

        sleeps: list[float] = []
        with self.assertRaises(RemoteModelError):
            SiliconFlowEmbedder(client_for(handler, max_retries=2, sleeps=sleeps)).encode(["x"])
        self.assertEqual(sleeps, [1.0, 2.0])

    def test_mismatched_embedding_count_is_rejected(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]})

        with self.assertRaises(RemoteModelError):
            SiliconFlowEmbedder(client_for(handler)).encode(["a", "b"])

    def test_reranker_maps_scores_back_to_input_positions_and_skips_blank_documents(self):
        seen: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.url.path, "/v1/rerank")
            body = json.loads(request.content)
            seen.append(body)
            # Scores refer to positions in the documents that were actually sent.
            return httpx.Response(200, json={"results": [
                {"index": 1, "relevance_score": 0.9},
                {"index": 0, "relevance_score": 0.1},
            ]})

        reranker = SiliconFlowReranker(client_for(handler))
        scores = reranker.score("会话恢复", ["alpha", "   ", "restore_session"])
        self.assertEqual(seen[0]["documents"], ["alpha", "restore_session"])
        self.assertEqual(seen[0]["model"], "BAAI/bge-reranker-v2-m3")
        self.assertEqual(seen[0]["top_n"], 2)
        self.assertEqual(scores, [0.1, 0.0, 0.9])

    def test_factory_requires_a_key_and_uses_configured_models(self):
        with patch.dict(os.environ, {"SILICONFLOW_API_KEY": ""}, clear=False):
            with self.assertRaises(ValueError) as raised:
                create_retrieval_models()
            self.assertIn("SILICONFLOW_API_KEY", str(raised.exception))

        transport = httpx.MockTransport(lambda request: httpx.Response(500))
        env = {
            "SILICONFLOW_API_KEY": TEST_KEY,
            "SILICONFLOW_EMBEDDING_MODEL": "",
            "SILICONFLOW_RERANK_MODEL": "",
        }
        with patch.dict(os.environ, env, clear=False):
            models = create_retrieval_models(transport=transport)
        try:
            self.assertEqual(models.embedder.model_name, "siliconflow:BAAI/bge-m3")
            self.assertEqual(models.reranker.model_name, "siliconflow:BAAI/bge-reranker-v2-m3")
            self.assertIs(models.embedder.client, models.reranker.client)
            self.assertIn("bge-reranker-v2-m3", models.describe())
        finally:
            models.close()


class KeywordEmbedder:
    """Two-dimensional fake: ``restore`` text points one way, everything else the other."""

    def __init__(self, model_name: str = "fake:v1", fail_batches: set[int] | None = None):
        self.model_name = model_name
        self.fail_batches = fail_batches or set()
        self.batches = 0
        self.encoded: list[str] = []

    def encode(self, texts, *, is_query=False):
        self.batches += 1
        if self.batches in self.fail_batches:
            raise RemoteModelError("simulated outage")
        self.encoded.extend(texts)
        rows = [[1.0, 0.0] if "restore" in text.casefold() else [0.0, 1.0] for text in texts]
        return np.asarray(rows, dtype="float32")


class ScriptedReranker:
    def __init__(self, favourite: str, fail: bool = False):
        self.favourite = favourite
        self.fail = fail
        self.calls = 0

    def score(self, query, documents):
        self.calls += 1
        if self.fail:
            raise RemoteModelError("rerank outage")
        return [1.0 if self.favourite in document else 0.01 for document in documents]


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def write_repo(root: Path, files: int = 1) -> None:
    (root / "app.py").write_text(
        "def handle_request(payload):\n    return dispatch(payload)\n\n\n"
        "def dispatch(payload):\n    return payload\n",
        encoding="utf-8",
    )
    (root / "session.py").write_text(
        "def restore_session(thread_id):\n    return load(thread_id)\n",
        encoding="utf-8",
    )
    for index in range(files):
        (root / f"module_{index}.py").write_text(
            f"def helper_{index}(value):\n    return value + {index}\n", encoding="utf-8"
        )


class HybridRerankTests(unittest.TestCase):
    def test_reranker_reorders_rrf_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_repo(root)
            reranker = ScriptedReranker("restore_session")
            search = HybridCodeRepositorySearch(root, reranker=reranker, default_limit=3)
            try:
                hits = search.search("handle_request dispatch payload restore_session")
            finally:
                search.close()
        self.assertEqual(reranker.calls, 1)
        self.assertEqual(hits[0].symbol, "restore_session")
        self.assertTrue(search.last_search_stats["reranked"])

    def test_rerank_failure_keeps_rrf_order_and_cools_down(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_repo(root)
            clock = FakeClock()
            failing = ScriptedReranker("restore_session", fail=True)
            search = HybridCodeRepositorySearch(root, reranker=failing, default_limit=3, clock=clock)
            baseline = HybridCodeRepositorySearch(root, default_limit=3)
            try:
                query = "handle_request dispatch payload"
                with self.assertLogs("repo_search", level="WARNING"):
                    hits = search.search(query)
                expected = baseline.search(query)
                self.assertEqual([h.evidence_id for h in hits], [h.evidence_id for h in expected])
                self.assertFalse(search.last_search_stats["reranked"])

                search.search(query)
                self.assertEqual(failing.calls, 1)  # still cooling down: no new request
                clock.now += 61
                failing.fail = False
                search.search(query)
                self.assertEqual(failing.calls, 2)
                self.assertTrue(search.last_search_stats["reranked"])
            finally:
                search.close()
                baseline.close()

    def test_dense_failure_falls_back_to_bm25_then_retries_after_cooldown(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_repo(root)
            clock = FakeClock()
            embedder = KeywordEmbedder(fail_batches={1})
            search = HybridCodeRepositorySearch(root, embedder=embedder, default_limit=3, clock=clock)
            try:
                with self.assertLogs("repo_search", level="WARNING"):
                    hits = search.search("handle_request")
                self.assertTrue(hits)  # BM25 still answers
                self.assertEqual(search.last_search_stats["dense_hits"], 0)
                self.assertEqual(embedder.batches, 1)

                search.search("handle_request")
                self.assertEqual(embedder.batches, 1)  # no retry storm during the cooldown
                clock.now += 61
                search.search("会话恢复 restore")
                self.assertGreater(search.last_search_stats["dense_hits"], 0)
            finally:
                search.close()

    def test_vector_cache_keeps_completed_batches_and_separates_models(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_repo(root, files=70)  # more chunks than one embedding batch of 64
            cache = root / "cache" / "vectors.sqlite"
            clock = FakeClock()

            partial = KeywordEmbedder(fail_batches={2})
            first = HybridCodeRepositorySearch(root, embedder=partial, vector_cache_path=cache, clock=clock)
            try:
                with self.assertLogs("repo_search", level="WARNING"):
                    first.search("restore_session")
            finally:
                first.close()
            total_chunks = len(first._chunks)
            self.assertGreater(total_chunks, 64)

            resumed = KeywordEmbedder()
            second = HybridCodeRepositorySearch(root, embedder=resumed, vector_cache_path=cache)
            try:
                second.search("restore_session")
            finally:
                second.close()
            # Only the chunks of the failed batch are embedded again (plus the query).
            self.assertEqual(len(resumed.encoded), total_chunks - 64 + 1)

            other_model = KeywordEmbedder(model_name="fake:v2")
            third = HybridCodeRepositorySearch(root, embedder=other_model, vector_cache_path=cache)
            try:
                third.search("restore_session")
            finally:
                third.close()
            self.assertEqual(len(other_model.encoded), total_chunks + 1)


class MemoryModelSwitchTests(unittest.TestCase):
    def test_memories_written_by_another_model_are_re_embedded_once(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "memory.sqlite"
            old = KeywordEmbedder(model_name="local:qwen")
            with LongTermMemoryStore(path, old) as store:
                store.add_memory("u", "用户喜欢 restore 相关的讲解")
                store.add_memory("u", "用户有 Java 背景")

            new = KeywordEmbedder(model_name="siliconflow:BAAI/bge-m3")
            with LongTermMemoryStore(path, new) as store:
                store.search("u", "restore")
                self.assertEqual(sorted(new.encoded[:2]), sorted(["用户喜欢 restore 相关的讲解", "用户有 Java 背景"]))
                encoded_after_first = len(new.encoded)
                store.search("u", "restore")
                self.assertEqual(len(new.encoded), encoded_after_first + 1)  # only the query this time
                tags = {
                    row[0]
                    for row in store.connection.execute("SELECT embedding_model FROM long_term_memories")
                }
            self.assertEqual(tags, {"siliconflow:BAAI/bge-m3"})

    def test_legacy_memory_table_is_migrated(self):
        import sqlite3

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "memory.sqlite"
            connection = sqlite3.connect(path)
            try:
                connection.execute(
                    "CREATE TABLE long_term_memories (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, "
                    "content TEXT NOT NULL, embedding BLOB NOT NULL, dimension INTEGER NOT NULL, "
                    "source_thread_id TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, "
                    "active INTEGER NOT NULL DEFAULT 1)"
                )
                vector = np.asarray([0.0, 1.0], dtype="float32")
                connection.execute(
                    "INSERT INTO long_term_memories (user_id, content, embedding, dimension, source_thread_id, "
                    "created_at, updated_at) VALUES ('u', '旧记忆 restore', ?, 2, 't', 'x', 'x')",
                    (vector.tobytes(),),
                )
                connection.commit()
            finally:
                connection.close()
            embedder = KeywordEmbedder(model_name="siliconflow:BAAI/bge-m3")
            with LongTermMemoryStore(path, embedder) as store:
                hits = store.search("u", "restore", min_similarity=0.5)
            self.assertEqual([hit["content"] for hit in hits], ["旧记忆 restore"])


if __name__ == "__main__":
    unittest.main()
