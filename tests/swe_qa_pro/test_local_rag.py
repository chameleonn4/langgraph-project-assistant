# 文件用途：验证本地 RAG 分块、索引准备、缓存和检索排序。
from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from repo_search import EvidenceChunk
from experiments.swe_qa_pro.local_rag import (
    LocalVlmRagRepositorySearch,
    SourceUnit,
    _cache_dir,
    _cap_semantic_chunks,
    _chunks_from_response,
    _context_batches,
    _process_batch,
    _reranker_passage_text,
    _unitize_file,
    _write_jsonl_atomic,
    prepare_repository,
    reciprocal_rank_fusion,
    retrieval_config,
)


class TestVlmChunkMapping(unittest.TestCase):
    def test_model_ranges_keep_exact_source_and_line_references(self):
        unit = SourceUnit(
            unit_id="00001-0000",
            path="src/math.py",
            line_start=10,
            line_end=14,
            source_lines=("def add(a, b):", "    return a + b", "", "def sub(a, b):", "    return a - b"),
        )
        output = json.dumps({"chunks": [
            {"unit_id": unit.unit_id, "start_line": 10, "end_line": 11, "symbol": "add"},
            {"unit_id": unit.unit_id, "start_line": 13, "end_line": 14, "symbol": "sub"},
        ]})

        chunks = _chunks_from_response(output, [unit])

        self.assertEqual([(item.start_line, item.end_line) for item in chunks], [(10, 11), (13, 14)])
        self.assertEqual(chunks[0].content, "def add(a, b):\n    return a + b")
        self.assertEqual(chunks[1].content, "def sub(a, b):\n    return a - b")
        self.assertEqual(len({item.evidence_id for item in chunks}), 2)

    def test_model_may_return_only_selected_semantic_ranges(self):
        unit = SourceUnit(
            unit_id="u1", path="src/a.py", line_start=1, line_end=3,
            source_lines=("one", "two", "three"),
        )
        output = json.dumps({"chunks": [
            {"unit_id": "u1", "start_line": 1, "end_line": 2, "symbol": "part"},
        ]})

        chunks = _chunks_from_response(output, [unit])

        self.assertEqual([(item.start_line, item.end_line) for item in chunks], [(1, 2)])

    def test_vlm_semantic_chunk_over_120_lines_is_preserved(self):
        source_lines = tuple(f"line {number}" for number in range(1, 251))
        unit = SourceUnit(
            unit_id="u-long", path="src/large.py", line_start=1, line_end=250,
            source_lines=source_lines,
        )
        output = json.dumps({"chunks": [
            {"unit_id": "u-long", "start_line": 40, "end_line": 220, "symbol": "large_block"},
        ]})

        chunks = _chunks_from_response(output, [unit])

        self.assertEqual([(item.start_line, item.end_line) for item in chunks], [(40, 220)])
        self.assertEqual(chunks[0].content, "\n".join(source_lines[39:220]))

    def test_oversized_semantic_chunk_is_split_at_boundaries_under_token_cap(self):
        content_lines = [
            "def first():",
            *[f"    value_{number} = compute alpha beta gamma" for number in range(10)],
            "",
            "def second():",
            *[f"    result_{number} = compute delta epsilon zeta" for number in range(10)],
        ]
        chunk = EvidenceChunk(
            "a" * 16, "src/module.py", 1, len(content_lines), "module",
            "\n".join(content_lines),
        )
        counter = lambda text: len(text.split())

        chunks = _cap_semantic_chunks([chunk], token_counter=counter, max_tokens=35)

        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(counter(
            f"[EVIDENCE id={item.evidence_id} path={item.path} "
            f"lines={item.start_line}-{item.end_line} symbol={item.symbol}]\n{item.content}"
        ) <= 35 for item in chunks))
        self.assertEqual(
            [line for item in chunks for line in item.content.splitlines() if line.strip()],
            [line for line in chunk.content.splitlines() if line.strip()],
        )
        self.assertEqual(chunks[0].start_line, 1)
        self.assertEqual(chunks[-1].end_line, len(content_lines))
        self.assertTrue(any(item.start_line == 13 for item in chunks))

    def test_oversized_single_line_is_token_capped_and_keeps_line_reference(self):
        line = "token " * 200
        chunk = EvidenceChunk("b" * 16, "src/large.txt", 7, 7, "large line", line)
        counter = lambda text: len(text.split())

        chunks = _cap_semantic_chunks([chunk], token_counter=counter, max_tokens=30)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(counter(
            f"[EVIDENCE id={item.evidence_id} path={item.path} "
            f"lines={item.start_line}-{item.end_line} symbol={item.symbol}]\n{item.content}"
        ) <= 30 for item in chunks))
        self.assertEqual("".join(item.content for item in chunks), line)
        self.assertTrue(all((item.start_line, item.end_line) == (7, 7) for item in chunks))

    def test_reranker_token_cap_splits_chunks_even_when_answer_budget_fits(self):
        content_lines = [
            "def first():",
            "    compute the first result from source metadata",
            "def second():",
            "    compute the second result from source metadata",
        ]
        chunk = EvidenceChunk(
            "c" * 16, "src/module.py", 1, len(content_lines), "module",
            "\n".join(content_lines),
        )
        answer_counter = lambda text: len(text) // 100
        reranker_counter = lambda text: len(text.split())

        chunks = _cap_semantic_chunks(
            [chunk],
            token_counter=answer_counter,
            max_tokens=100,
            reranker_token_counter=reranker_counter,
            reranker_max_tokens=14,
        )

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(
            reranker_counter(_reranker_passage_text(item)) <= 14
            for item in chunks
        ))
        self.assertEqual(
            [line for item in chunks for line in item.content.splitlines()],
            content_lines,
        )

    def test_vlm_unit_id_suffix_is_preserved_as_symbol_metadata(self):
        unit = SourceUnit(
            unit_id="00129-0000", path="src/a.py", line_start=1, line_end=2,
            source_lines=("def helper():", "    return 1"),
        )
        output = json.dumps({"chunks": [
            {
                "unit_id": "00129-0000:helper",
                "start_line": 1,
                "end_line": 2,
                "symbol": "function",
            },
        ]})

        chunks = _chunks_from_response(output, [unit])

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].symbol, "function [helper]")

    def test_vlm_range_is_clipped_only_to_available_source_lines(self):
        unit = SourceUnit(
            unit_id="u1", path="src/a.py", line_start=10, line_end=12,
            source_lines=("ten", "eleven", "twelve"),
        )
        output = json.dumps({"chunks": [
            {"unit_id": "u1", "start_line": 9, "end_line": 13, "symbol": "module"},
        ]})

        chunks = _chunks_from_response(output, [unit])

        self.assertEqual([(item.start_line, item.end_line) for item in chunks], [(10, 12)])
        self.assertEqual(chunks[0].content, "ten\neleven\ntwelve")

    def test_file_input_unit_has_no_legacy_line_or_character_split(self):
        source = "\n".join(["x" * 100] * 450)

        units = _unitize_file("src/large.py", source, 1)

        self.assertEqual(len(units), 1)
        self.assertEqual((units[0].line_start, units[0].line_end), (1, 450))
        self.assertEqual(len(units[0].source_lines), 450)

    def test_context_split_preserves_original_line_ranges(self):
        class TinyContext:
            def get_num_tokens(self, text):
                return len(text.splitlines()[-1])

        unit = SourceUnit(
            unit_id="u1", path="src/a.py", line_start=10, line_end=13,
            source_lines=tuple(f"line {number}: " + ("x" * 60) for number in range(10, 14)),
        )

        with patch("experiments.swe_qa_pro.local_rag.MAX_BATCH_INPUT_TOKENS", 250):
            batches = _context_batches([unit], TinyContext())

        pieces = [item for batch in batches for item in batch]
        self.assertGreater(len(pieces), 1)
        self.assertEqual(pieces[0].line_start, 10)
        self.assertEqual(pieces[-1].line_end, 13)
        self.assertEqual(
            "".join(line for item in pieces for line in item.source_lines),
            "".join(unit.source_lines),
        )

    def test_rank_fusion_deduplicates_and_rewards_cross_retriever_matches(self):
        items = {
            key: EvidenceChunk(key, f"{key}.py", 1, 1, key, key)
            for key in "abc"
        }

        fused = reciprocal_rank_fusion([items["a"], items["b"]], [items["b"], items["c"]])

        self.assertEqual([item.evidence_id for item in fused], ["b", "a", "c"])

    def test_chunk_retry_config_matches_answer_policy(self):
        self.assertEqual(retrieval_config()["chunk_retry_policy"], {
            "max_retries": 5,
            "delay_seconds": 10,
        })


class TestLocalVlmRagSearch(unittest.TestCase):
    def test_dense_and_hybrid_search_rerank_local_candidates(self):
        class FakeEmbedder:
            def warm_up(self):
                return 2

            def encode(self, texts, *, is_query=False, **kwargs):
                return np.asarray([[1.0, 0.0]] * len(texts), dtype=np.float32)

        class FakeReranker:
            def predict(self, pairs, **kwargs):
                return np.asarray([
                    10.0 if "preferred implementation" in document else -1.0
                    for _, document in pairs
                ])

        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            root = base / "owner__repo" / "source"
            root.mkdir(parents=True)
            (root.parent / "snapshot.json").write_text(json.dumps({
                "repo": "owner/repo", "commit_id": "abc123456789",
            }), encoding="utf-8")
            cache_root = base / "cache"
            chunks = [
                EvidenceChunk("a" * 16, "src/a.py", 1, 1, "helper", "generic helper"),
                EvidenceChunk("b" * 16, "src/b.py", 4, 6, "dispatch", "preferred implementation unique dispatch token"),
            ]
            with patch("experiments.swe_qa_pro.local_rag.LOCAL_INDEX_ROOT", cache_root):
                cache_dir = _cache_dir(root)
                cache_dir.mkdir(parents=True)
                _write_jsonl_atomic(cache_dir / "chunks.jsonl", [item.__dict__ for item in chunks])
                np.save(cache_dir / "embeddings.npy", np.asarray([[1.0, 0.0], [0.8, 0.2]], dtype=np.float32))
                (cache_dir / "index_manifest.json").write_text(json.dumps({
                    "status": "complete", "repo": "owner/repo", "commit_id": "abc123456789",
                    "chunker_model": "bcilab-lite",
                    "chunk_max_tokens": retrieval_config()["chunk_max_tokens"],
                    "chunk_max_tokenizer": "bcilab-lite",
                    "chunk_oversize_split_policy": "semantic_boundaries_then_line_fallback",
                    "chunk_reranker_tokenizer": retrieval_config()["chunk_reranker_tokenizer"],
                    "chunk_reranker_max_tokens": retrieval_config()["chunk_reranker_max_tokens"],
                    "chunk_reranker_max_length": retrieval_config()["chunk_reranker_max_length"],
                    "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
                    "embedding_device": "cuda",
                    "embedding_window_tokens": retrieval_config()["embedding_window_tokens"],
                    "embedding_window_overlap_tokens": retrieval_config()["embedding_window_overlap_tokens"],
                    "embedding_window_pooling": retrieval_config()["embedding_window_pooling"],
                }), encoding="utf-8")
                with patch("experiments.swe_qa_pro.local_rag._load_embedding_model", return_value=FakeEmbedder()), patch(
                    "experiments.swe_qa_pro.local_rag._load_reranker", return_value=FakeReranker()
                ), patch("experiments.swe_qa_pro.local_rag.retrieval_config", return_value={
                    "chunker_model": "bcilab-lite",
                    "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
                    **{
                        key: retrieval_config()[key]
                        for key in (
                            "chunk_max_tokens", "chunk_max_tokenizer", "chunk_oversize_split_policy",
                            "chunk_reranker_tokenizer", "chunk_reranker_max_tokens",
                            "chunk_reranker_max_length",
                            "embedding_window_tokens", "embedding_window_overlap_tokens",
                            "embedding_window_pooling",
                        )
                    },
                }):
                    dense = LocalVlmRagRepositorySearch(root, strategy="local_dense_rerank")
                    hybrid = LocalVlmRagRepositorySearch(root, strategy="local_hybrid_rerank")
                    dense_results = dense.search("unique dispatch token")
                    hybrid_results = hybrid.search("unique dispatch token")
                    dense.close()
                    hybrid.close()

        self.assertEqual(dense_results[0].evidence_id, "b" * 16)
        self.assertEqual(hybrid_results[0].evidence_id, "b" * 16)


class TestLocalIndexPreparation(unittest.IsolatedAsyncioTestCase):
    async def test_vlm_output_length_limit_splits_only_source_input_ranges(self):
        class LengthFinishReasonError(Exception):
            pass

        class FakeResponse:
            response_metadata = {"finish_reason": "stop"}
            usage_metadata = {"input_tokens": 10, "output_tokens": 5}

            def __init__(self, content):
                self.content = content

        class FakeLlm:
            calls = 0

            def get_num_tokens(self, text):
                return len(text) // 4

            def bind(self, **kwargs):
                return self

            async def ainvoke(self, messages):
                self.calls += 1
                units = json.loads(messages[1].content)
                if len(units) == 1 and units[0]["line_start"] == 1 and units[0]["line_end"] == 2:
                    raise LengthFinishReasonError("length limit was reached")
                return FakeResponse(json.dumps({"chunks": [
                    {
                        "unit_id": item["unit_id"],
                        "start_line": item["line_start"],
                        "end_line": item["line_end"],
                        "symbol": "module",
                    }
                    for item in units
                ]}))

        llm = FakeLlm()
        unit = SourceUnit(
            unit_id="output-unit", path="src/output.py", line_start=1,
            line_end=2, source_lines=("first = 1", "second = 2"),
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            chunks = await _process_batch(
                [unit], llm=llm, cache_dir=Path(temp_dir), semaphore=asyncio.Semaphore(1),
            )
            records = [
                json.loads(path.read_text(encoding="utf-8"))
                for path in (Path(temp_dir) / "batches").glob("*.json")
            ]

        self.assertEqual(llm.calls, 3)
        self.assertEqual([(item.start_line, item.end_line) for item in chunks], [(1, 1), (2, 2)])
        parent = next(record for record in records if record.get("reason") == "output_token_limit")
        self.assertEqual(parent["status"], "split")
        self.assertEqual(len(parent["child_batch_ids"]), 2)

    async def test_invalid_vlm_json_retries_same_context_batch_once(self):
        class FakeResponse:
            response_metadata = {"finish_reason": "stop"}
            usage_metadata = {"input_tokens": 10, "output_tokens": 5}

            def __init__(self, content):
                self.content = content

        class FakeLlm:
            calls = 0

            def get_num_tokens(self, text):
                return len(text) // 4

            def bind(self, **kwargs):
                return self

            async def ainvoke(self, messages):
                self.calls += 1
                if self.calls == 1:
                    return FakeResponse('{"chunks":[}')
                return FakeResponse(json.dumps({"chunks": [
                    {
                        "unit_id": "retry-unit",
                        "start_line": 1,
                        "end_line": 1,
                        "symbol": "module",
                    },
                ]}))

        llm = FakeLlm()
        unit = SourceUnit(
            unit_id="retry-unit", path="src/retry.py", line_start=1,
            line_end=1, source_lines=("value = 1",),
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            chunks = await _process_batch(
                [unit], llm=llm, cache_dir=Path(temp_dir), semaphore=asyncio.Semaphore(1),
            )
            saved = json.loads(next((Path(temp_dir) / "batches").glob("*.json")).read_text(encoding="utf-8"))

        self.assertEqual(llm.calls, 2)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(saved["retry"]["request_count"], 2)
        self.assertEqual(saved["history"][0]["status"], "invalid_output_retry")

    async def test_vlm_chunk_and_embedding_cache_can_be_prepared_then_searched(self):
        class FakeResponse:
            response_metadata = {"finish_reason": "stop"}
            usage_metadata = {"input_tokens": 20, "output_tokens": 10}

            def __init__(self, content):
                self.content = content

        class FakeLlm:
            def get_num_tokens(self, text):
                return len(text) // 4

            def bind(self, **kwargs):
                return self

            async def ainvoke(self, messages):
                units = json.loads(messages[1].content)
                return FakeResponse(json.dumps({"chunks": [
                    {
                        "unit_id": item["unit_id"],
                        "start_line": item["line_start"],
                        "end_line": item["line_end"],
                        "symbol": "module",
                    }
                    for item in units
                ]}))

        class FakeEmbedder:
            class FakeTokenizer:
                def num_special_tokens_to_add(self, pair=False):
                    return 0

                def encode(self, text, **kwargs):
                    return text.split()

                def decode(self, token_ids):
                    return " ".join(token_ids)

            def _load(self):
                return type("FakeModel", (), {
                    "tokenizer": self.FakeTokenizer(),
                    "max_seq_length": 4096,
                })()

            def warm_up(self):
                return 2

            def encode(self, texts, *, is_query=False, batch_size=32):
                return np.asarray([[1.0, 0.0]] * len(texts), dtype=np.float32)

        class FakeReranker:
            def predict(self, pairs, **kwargs):
                return np.asarray([1.0] * len(pairs), dtype=np.float32)

        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            root = base / "owner__repo" / "source"
            root.mkdir(parents=True)
            (root / "module.py").write_text("def main():\n    return 1\n", encoding="utf-8")
            (root.parent / "snapshot.json").write_text(json.dumps({
                "repo": "owner/repo", "commit_id": "deadbeef1234",
            }), encoding="utf-8")
            cache_root = base / "cache"
            with patch("experiments.swe_qa_pro.local_rag.LOCAL_INDEX_ROOT", cache_root):
                class FakeRerankerTokenizer:
                    def encode(self, text, *, add_special_tokens=False):
                        return text.split()

                with patch(
                    "experiments.swe_qa_pro.local_rag._load_reranker_tokenizer",
                    return_value=FakeRerankerTokenizer(),
                ):
                    prepared = await prepare_repository(
                        root,
                        "owner/repo",
                        "deadbeef1234",
                        llm=FakeLlm(),
                        embedding_model=FakeEmbedder(),
                        embedding_model_name="fake-embedding",
                        embedding_revision="fake-revision",
                        batch_concurrency=1,
                    )
                with patch("experiments.swe_qa_pro.local_rag._load_embedding_model", return_value=FakeEmbedder()), patch(
                    "experiments.swe_qa_pro.local_rag._load_reranker", return_value=FakeReranker()
                ), patch("experiments.swe_qa_pro.local_rag.retrieval_config", return_value={
                    "chunker_model": "bcilab-lite",
                    "embedding_model": "fake-embedding",
                    **{
                        key: retrieval_config()[key]
                        for key in (
                            "chunk_max_tokens", "chunk_max_tokenizer", "chunk_oversize_split_policy",
                            "chunk_reranker_tokenizer", "chunk_reranker_max_tokens",
                            "chunk_reranker_max_length",
                            "embedding_window_tokens", "embedding_window_overlap_tokens",
                            "embedding_window_pooling",
                        )
                    },
                }):
                    searcher = LocalVlmRagRepositorySearch(root, strategy="local_dense_rerank")
                    results = searcher.search("main function")
                    searcher.close()

        self.assertEqual(prepared["chunks"], 1)
        self.assertEqual(len(results), 1)
        self.assertIn("return 1", results[0].content)


if __name__ == "__main__":
    unittest.main()
