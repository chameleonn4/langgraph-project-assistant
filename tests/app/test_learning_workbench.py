# 文件用途：离线验证 M1-M4 全栈核心机制（引用审计、工具幂等、记忆 CRUD、PPR 图谱、锚点自愈、隐藏 Rubric 与双源面试）。
"""Comprehensive offline unit tests for the full-stack learning workbench (M1 -> M4)."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient
from langchain.mcp import MCPAdapter
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from interview_probes import compute_jd_aspect_bias
from llm_demo import (
    DEFAULT_RETRY_INTERVAL_SECONDS,
    DEFAULT_WEB_MAX_RETRIES,
    FixedIntervalRetryLLM,
    audit_citations,
    build_graph,
)
from memory import LongTermMemoryStore
from project_docs import build_project_docs_server, tuned_project_docs_server
from repo_map import (
    SmartAnchor,
    build_architecture_overview,
    build_compact_symbol_map_hint,
    build_repo_graph,
    compute_seed_weights,
    resolve_anchor_drift,
)
from repo_search import HybridCodeRepositorySearch, chunk_text
from web_app import create_app


class FakeEmbedder:
    """Deterministic local test embedder requiring zero model downloads or network."""

    def encode(self, texts: list[str], *, is_query: bool = False, batch_size: int = 32):
        rows = []
        for text in texts:
            folded = text.casefold()
            v0 = 1.0 + sum(ord(ch) % 7 for ch in folded[:20]) * 0.01
            v1 = 0.5 + len(folded) * 0.02
            v2 = 0.8 if ("异步" in folded or "async" in folded) else 0.1
            vec = np.array([v0, v1, v2], dtype="float32")
            vec /= float(np.linalg.norm(vec)) or 1.0
            rows.append(vec)
        return np.vstack(rows).astype("float32")


class CountingSearchIndex:
    def __init__(self, root: Path, chunks: list[Any]):
        self.root = root
        self.chunks = chunks
        self.calls: list[str] = []

    def search(self, query: str):
        self.calls.append(query)
        return self.chunks


class FakeChatModel:
    def __init__(self, responses: list[AIMessage | str]):
        self.responses = list(responses)
        self.calls: list[list[Any]] = []

    def bind_tools(self, tools):
        return self

    def bind(self, **kwargs):
        return self

    def get_num_tokens(self, text: str) -> int:
        return max(1, len(text) // 3)

    async def ainvoke(self, messages):
        self.calls.append(list(messages))
        if not self.responses:
            return AIMessage(content="默认测试回答")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return AIMessage(content=item) if isinstance(item, str) else item


def make_tool_call(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )


class Pillar1And2RepoMapTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        (self.root / "cli.py").write_text(
            "# 文件用途：命令行主入口。\n"
            "from service import run_workflow\n\n"
            "def main():\n"
            "    return run_workflow('demo')\n\n"
            "if __name__ == '__main__':\n"
            "    main()\n",
            encoding="utf-8",
        )
        (self.root / "service.py").write_text(
            "# 文件用途：核心编排服务。\n"
            "import asyncio\n"
            "from store import StateStore\n\n"
            "def run_workflow(task_name: str) -> str:\n"
            "    lock = asyncio.Lock()\n"
            "    store = StateStore()\n"
            "    return store.save(task_name)\n",
            encoding="utf-8",
        )
        (self.root / "store.py").write_text(
            "# 文件用途：SQLite 状态存储层。\n"
            "import sqlite3\n\n"
            "class StateStore:\n"
            "    def save(self, name: str) -> str:\n"
            "        # PRAGMA journal_mode=WAL\n"
            "        return f'saved:{name}'\n",
            encoding="utf-8",
        )
        (self.root / "billing.py").write_text(
            "# 文件用途：独立计费计算器。\n"
            "def compute_invoice_total(cents: int) -> float:\n"
            "    return round(cents / 100.0, 2)\n",
            encoding="utf-8",
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_ppr_ranking_is_deterministic_and_focus_seed_shifts_top_module(self):
        graph = build_repo_graph(self.root)
        first_global = graph.pagerank()
        second_global = graph.pagerank()
        self.assertEqual(first_global, second_global)
        # store.py is imported by service.py which is imported by cli.py -> highest hub centrality
        self.assertGreater(first_global["store.py"], first_global["cli.py"])

        focus_seed = compute_seed_weights(graph, "compute_invoice_total billing")
        focused = graph.pagerank(focus_seed)
        self.assertGreater(focused["billing.py"], first_global["billing.py"])
        top_focused = max(focused.items(), key=lambda item: item[1])[0]
        self.assertEqual(top_focused, "billing.py")

    def test_symbol_table_gate_rejects_hallucinated_paths_and_strict_symbols(self):
        graph = build_repo_graph(self.root)
        self.assertIsNone(graph.validate_anchor("non_existent_hallucinated.py"))
        self.assertIsNone(graph.validate_anchor("../outside.py"))
        self.assertIsNone(graph.validate_anchor("store.py", "non_existent_symbol", strict_symbol=True))

        valid = graph.validate_anchor("store.py", "StateStore.save", strict_symbol=True)
        self.assertIsNotNone(valid)
        assert valid is not None
        self.assertEqual(valid.path, "store.py")
        self.assertEqual(valid.symbol, "StateStore.save")
        self.assertGreaterEqual(valid.start_line, 4)

        overview = build_architecture_overview(self.root)
        self.assertIn("cli.py", overview["entrypoints"])
        for mod in overview["modules"]:
            self.assertTrue(graph.has_path(mod["path"]))

    def test_benchmark_data_and_gitignored_folders_never_pollute_project_architecture(self):
        (self.root / ".gitignore").write_text("/custom_dataset/\n/memory/\n", encoding="utf-8")
        (self.root / "benchmark_data" / "swe_qa_pro").mkdir(parents=True)
        (self.root / "benchmark_data" / "swe_qa_pro" / "foreign_repo.py").write_text(
            "def foreign_entrypoint():\n    return 1\n\nif __name__ == '__main__':\n    foreign_entrypoint()\n",
            encoding="utf-8",
        )
        (self.root / "custom_dataset").mkdir()
        (self.root / "custom_dataset" / "dump.py").write_text("DUMP = True\n", encoding="utf-8")
        (self.root / "experiments").mkdir()
        (self.root / "experiments" / "eval_runner.py").write_text(
            "from service import run_workflow\nif __name__ == '__main__':\n    run_workflow('eval')\n",
            encoding="utf-8",
        )

        graph = build_repo_graph(self.root)
        self.assertNotIn("benchmark_data/swe_qa_pro/foreign_repo.py", graph.files)
        self.assertNotIn("custom_dataset/dump.py", graph.files)

        overview = build_architecture_overview(self.root)
        module_paths = [m["path"] for m in overview["modules"]]
        self.assertIn("cli.py", module_paths)
        self.assertIn("service.py", module_paths)
        self.assertIn("store.py", module_paths)
        self.assertNotIn("experiments/eval_runner.py", module_paths)

    def test_smart_anchor_heals_line_shifts_and_flags_code_hash_drift(self):
        graph = build_repo_graph(self.root)
        anchor = graph.validate_anchor("store.py", "StateStore.save", strict_symbol=True)
        assert anchor is not None
        original_start = anchor.start_line

        # 1) Exact match when untouched
        exact = resolve_anchor_drift(self.root, anchor)
        self.assertEqual(exact.status, "exact")
        self.assertFalse(exact.drifted)

        # 2) Prepend 5 comment lines above class -> line shift auto-healed, NOT marked drifted
        original_source = (self.root / "store.py").read_text(encoding="utf-8")
        shifted_source = "\n".join(["# header line"] * 5) + "\n" + original_source
        (self.root / "store.py").write_text(shifted_source, encoding="utf-8")

        relocated = resolve_anchor_drift(self.root, anchor)
        self.assertEqual(relocated.status, "relocated")
        self.assertTrue(relocated.relocated)
        self.assertFalse(relocated.drifted)
        self.assertEqual(relocated.anchor.start_line, original_start + 5)

        # 3) Modify implementation body of StateStore.save -> content_hash changes -> marked drifted
        modified_source = shifted_source.replace("saved:{name}", "persisted_v2:{name}")
        (self.root / "store.py").write_text(modified_source, encoding="utf-8")

        drifted = resolve_anchor_drift(self.root, anchor)
        self.assertEqual(drifted.status, "drifted")
        self.assertTrue(drifted.drifted)
        self.assertIn("变更", drifted.drift_reason)


class Pillar3And4GraphAuditTests(unittest.TestCase):
    def test_citation_auditor_classifies_located_truncated_and_strips_ungrounded_ids(self):
        tool_results = [
            {
                "name": "search_project_docs",
                "file_paths": ["llm_demo.py", "web_app.py"],
                "evidence_ids": ["aaaa1111bbbb2222", "cccc3333dddd4444"],
                "chunks": [
                    {
                        "evidence_id": "aaaa1111bbbb2222",
                        "path": "llm_demo.py",
                        "start_line": 45,
                        "end_line": 68,
                        "symbol": "ConversationState",
                        "snippet": "class ConversationState...",
                        "truncated": False,
                    },
                    {
                        "evidence_id": "cccc3333dddd4444",
                        "path": "web_app.py",
                        "start_line": 100,
                        "end_line": 150,
                        "symbol": "Registry",
                        "snippet": "class Registry...",
                        "truncated": True,
                    },
                ],
                "truncated": True,
            }
        ]
        raw_answer = (
            "状态结构定义在 [EVIDENCE:aaaa1111bbbb2222]，注册表位于 [EVIDENCE:cccc3333dddd4444]，"
            "此外还有一个编造引用 [EVIDENCE:deadbeef99990000]。"
        )
        audit = audit_citations(raw_answer, tool_results, strip_ungrounded=True)

        self.assertIn("[EVIDENCE:aaaa1111bbbb2222]", audit["cleaned_answer"])
        self.assertIn("[EVIDENCE:cccc3333dddd4444]", audit["cleaned_answer"])
        self.assertNotIn("deadbeef99990000", audit["cleaned_answer"])
        self.assertEqual(audit["located_count"], 1)
        self.assertEqual(audit["truncated_count"], 1)
        self.assertEqual(audit["ungrounded_ids"], ["deadbeef99990000"])

        by_id = {item["id"]: item for item in audit["citations"]}
        self.assertEqual(by_id["aaaa1111bbbb2222"]["status"], "LOCATED")
        self.assertEqual(by_id["aaaa1111bbbb2222"]["label"], "代码来源可定位")
        self.assertNotIn("结论已验证", by_id["aaaa1111bbbb2222"]["label"])
        self.assertEqual(by_id["cccc3333dddd4444"]["status"], "TRUNCATED_SOURCE")
        self.assertEqual(by_id["deadbeef99990000"]["status"], "UNGROUNDED_ID")

    def test_duplicate_tool_calls_are_intercepted_within_turn_and_structured_gaps_work(self):
        from repo_search import EvidenceChunk

        async def scenario():
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "app.py").write_text("def start():\n    return 1\n", encoding="utf-8")
                chunk = EvidenceChunk("0123456789abcdef", "app.py", 1, 2, "start", "def start():\n    return 1")
                index = CountingSearchIndex(root, [chunk])
                server = build_project_docs_server(root, dynamic=True, search_index=index)
                async with MCPAdapter(server) as adapter:
                    tools = await adapter.list_tools()
                    model = FakeChatModel(
                        [
                            # Round 1: two identical tool calls in the same AIMessage!
                            AIMessage(
                                content="",
                                tool_calls=[
                                    {"name": "search_project_docs", "args": {"query": "start"}, "id": "c1", "type": "tool_call"},
                                    {"name": "search_project_docs", "args": {"query": "start"}, "id": "c2", "type": "tool_call"},
                                ],
                            ),
                            json.dumps(
                                {
                                    "sufficient": False,
                                    "supported_evidence_ids": ["0123456789abcdef"],
                                    "missing_information": ["缺少配置文件调用关系"],
                                },
                                ensure_ascii=False,
                            ),
                            # Round 2: repeats same query again -> intercepted without hitting index!
                            make_tool_call("search_project_docs", {"query": "start"}, "c3"),
                            json.dumps(
                                {
                                    "sufficient": True,
                                    "supported_evidence_ids": ["0123456789abcdef"],
                                    "missing_information": [],
                                },
                                ensure_ascii=False,
                            ),
                            "入口在 `start` [EVIDENCE:0123456789abcdef] [EVIDENCE:ffffffffffffffff]。",
                        ]
                    )
                    graph = build_graph(
                        model,
                        tools=tools,
                        require_citations=True,
                        deduplicate_tool_calls=True,
                        structured_assessment=True,
                        enable_citation_audit=True,
                    )
                    state = await graph.ainvoke({"messages": [HumanMessage("入口在哪？")]})
                    return state, index.calls

        state, index_calls = asyncio.run(scenario())
        # Underlying index was only queried ONCE despite 3 identical tool calls across 2 rounds!
        self.assertEqual(index_calls, ["start"])
        self.assertEqual(len(state["tool_results"]), 3)
        self.assertFalse(state["tool_results"][0]["deduplicated"])
        self.assertTrue(state["tool_results"][1]["deduplicated"])
        self.assertTrue(state["tool_results"][2]["deduplicated"])
        self.assertEqual(state["supported_evidence_ids"], ["0123456789abcdef"])
        self.assertIn("[EVIDENCE:0123456789abcdef]", state["answer"])
        self.assertNotIn("ffffffffffffffff", state["answer"])
        self.assertEqual(state["citation_audit"]["located_count"], 1)

    def test_ts_symbol_chunking_and_code_first_hybrid_search_prevent_markdown_monopoly(self):
        ts_source = (
            "import { api } from './api';\n\n"
            "export async function fetchSessionState(threadId: string) {\n"
            "  return await api(`/threads/${threadId}`);\n"
            "}\n\n"
            "export const EvidencePanel = ({ items }: { items: string[] }) => {\n"
            "  return items.join(',');\n"
            "};\n"
        )
        chunks = chunk_text("frontend/src/session.tsx", ts_source)
        symbols = [c.symbol for c in chunks]
        self.assertIn("fetchSessionState", symbols)
        self.assertIn("EvidencePanel", symbols)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Multiple Markdown docs stuffed with repeated keywords trying to crowd out Top-5
            for idx in range(5):
                (root / f"doc_{idx}.md").write_text(
                    f"# 文档说明 {idx}\n会话恢复 会话恢复 checkpoint 状态管理 概览说明。\n",
                    encoding="utf-8",
                )
            (root / "checkpoint_store.py").write_text(
                "class CheckpointStore:\n"
                "    def restore_session(self, thread_id: str):\n"
                "        return {'thread_id': thread_id}\n",
                encoding="utf-8",
            )
            (root / "router.py").write_text(
                "def load_checkpoint(thread_id: str):\n"
                "    return CheckpointStore().restore_session(thread_id)\n",
                encoding="utf-8",
            )

            class SemanticCodeEmbedder:
                model_name = "fake-bilingual-qwen"

                def encode(self, texts: list[str], *, is_query: bool = False):
                    vecs = []
                    for t in texts:
                        lower = t.casefold()
                        is_restore = any(k in lower for k in ("会话恢复", "restore_session", "load_checkpoint"))
                        vec = np.array([1.0 if is_restore else 0.1, 0.4, 0.2], dtype="float32")
                        vec /= float(np.linalg.norm(vec))
                        vecs.append(vec)
                    return np.vstack(vecs).astype("float32")

            cache_db = root / "cache" / "vectors.sqlite"
            search = HybridCodeRepositorySearch(
                root,
                embedder=SemanticCodeEmbedder(),
                vector_cache_path=cache_db,
                code_first=True,
            )
            try:
                hits = search.search("会话恢复是怎么实现的", limit=5)
            finally:
                search.close()

            hit_paths = [h.path for h in hits]
            code_hits = [p for p in hit_paths if p.endswith(".py")]
            doc_hits = [p for p in hit_paths if p.endswith(".md")]
            # Source code files MUST be prioritized and never drowned out by 5 markdown files!
            self.assertIn("checkpoint_store.py", code_hits)
            self.assertIn("router.py", code_hits)
            self.assertLessEqual(len(doc_hits), 1)
            self.assertTrue(cache_db.is_file())

    def test_code_learning_mode_forces_followup_when_first_round_only_hits_markdown(self):
        from repo_search import EvidenceChunk

        async def scenario():
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "README.md").write_text("# Overview\nUses CheckpointStore.\n", encoding="utf-8")
                (root / "store.py").write_text(
                    "class CheckpointStore:\n    def save(self):\n        return True\n",
                    encoding="utf-8",
                )
                hint, has_code = build_compact_symbol_map_hint(root)
                self.assertTrue(has_code)
                self.assertIn("store.py", hint)

                doc_chunk = EvidenceChunk("1111222233334444", "README.md", 1, 2, "Overview", "Uses CheckpointStore.")
                code_chunk = EvidenceChunk("5555666677778888", "store.py", 1, 3, "CheckpointStore.save", "def save(self): return True")

                class StagedIndex:
                    def __init__(self):
                        self.root = root
                        self.round = 0

                    def search(self, query: str):
                        self.round += 1
                        return [doc_chunk] if self.round == 1 else [code_chunk]

                server = build_project_docs_server(root, dynamic=True, search_index=StagedIndex())
                async with MCPAdapter(server) as adapter:
                    tools = await adapter.list_tools()
                    model = FakeChatModel(
                        [
                            # Round 1: searches overview, hits ONLY README.md
                            make_tool_call("search_project_docs", {"query": "概览"}, "r1"),
                            # Even though LLM mistakenly claims sufficient=true on README.md,
                            # code_learning_mode gate MUST override to insufficient and trigger Round 2!
                            json.dumps({"sufficient": True, "supported_evidence_ids": ["1111222233334444"], "missing_information": []}),
                            make_tool_call("search_project_docs", {"query": "CheckpointStore save"}, "r2"),
                            json.dumps({"sufficient": True, "supported_evidence_ids": ["5555666677778888"], "missing_information": []}),
                            "由 `store.py` 中的 `CheckpointStore.save` 实现 [EVIDENCE:5555666677778888]。",
                        ]
                    )
                    graph = build_graph(
                        model,
                        tools=tools,
                        require_citations=True,
                        deduplicate_tool_calls=True,
                        structured_assessment=True,
                        enable_citation_audit=True,
                        code_learning_mode=True,
                    )
                    return await graph.ainvoke(
                        {"messages": [HumanMessage("持久化保存是怎么实现的？")]},
                        context={"repo_map_hint": hint, "has_source_code": has_code},
                    )

        result = asyncio.run(scenario())
        self.assertEqual(result["retrieval_round"], 2)
        self.assertEqual(result["evidence_assessment"], "sufficient")
        self.assertIn("store.py", result["answer"])
        self.assertIn("5555666677778888", result["answer"])

    def test_hybrid_search_diversifies_across_files_and_supports_expanded_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Create one file with 6 functions and two sibling files so first-pass diversity prevents monopolization
            funcs = "\n\n".join(
                f"def highlight_feature_{idx}(token: str) -> str:\n"
                f"    return f'architecture highlight {idx}: {{token}}'\n"
                for idx in range(6)
            )
            (root / "monolith.py").write_text(funcs, encoding="utf-8")
            (root / "router.py").write_text(
                "def route_highlight(req: str) -> str:\n"
                "    return f'architecture highlight router: {req}'\n",
                encoding="utf-8",
            )
            (root / "verifier.py").write_text(
                "def verify_highlight(ans: str) -> bool:\n"
                "    # architecture highlight verifier\n"
                "    return bool(ans)\n",
                encoding="utf-8",
            )
            searcher = HybridCodeRepositorySearch(
                root,
                embedder=FakeEmbedder(),
                default_limit=6,
                max_per_file_first_pass=3,
            )
            try:
                hits = searcher.search("architecture highlight")
                self.assertEqual(len(hits), 6)
                hit_paths = [chunk.path for chunk in hits]
                # Both sibling files must appear instead of monolith.py taking all 6 slots!
                self.assertIn("router.py", hit_paths)
                self.assertIn("verifier.py", hit_paths)
                # First 5 hits (3 from monolith + 1 router + 1 verifier) must cover all 3 files
                self.assertEqual(len(set(hit_paths[:5])), 3)
            finally:
                searcher.close()

    def test_guarantee_output_synthesizes_fallback_when_assessment_or_final_llm_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "core.py").write_text(
                "def run_pipeline(task_id: str) -> dict:\n"
                "    return {'task_id': task_id, 'status': 'ok'}\n",
                encoding="utf-8",
            )
            chunks = chunk_text("core.py", (root / "core.py").read_text(encoding="utf-8"))
            search_index = CountingSearchIndex(root, chunks)
            model = FakeChatModel(
                [
                    make_tool_call("search_project_docs", {"query": "run_pipeline"}, "call-g1"),
                    # Simulate gateway timeout/failure right at assess_evidence AND both final_answer retries!
                    RuntimeError("Gateway timeout during assess_evidence"),
                    RuntimeError("Gateway timeout during final_answer attempt 1"),
                    RuntimeError("Gateway timeout during final_answer attempt 2"),
                ]
            )

            async def scenario():
                server = build_project_docs_server(
                    root,
                    search_index=search_index,
                    token_counter=model.get_num_tokens,
                )
                async with MCPAdapter(server) as adapter:
                    tools = await adapter.list_tools()
                    graph = build_graph(
                        model,
                        tools=tools,
                        require_citations=True,
                        structured_assessment=True,
                        enable_citation_audit=True,
                        code_learning_mode=True,
                        guarantee_output=True,
                    )
                    return await graph.ainvoke(
                        {"messages": [HumanMessage("项目有哪些核心亮点？")]}
                    )

            result = asyncio.run(scenario())
            self.assertTrue(result["answer"].strip())
            self.assertIn("core.py", result["answer"])
            self.assertEqual(result["messages"][-1].type, "ai")
            self.assertIn("core.py", result["messages"][-1].content)

    def test_fixed_interval_retry_waits_10s_up_to_6_retries_and_skips_auth_errors(self):
        self.assertEqual(DEFAULT_WEB_MAX_RETRIES, 6)
        self.assertEqual(DEFAULT_RETRY_INTERVAL_SECONDS, 10.0)

        class FakeGatewayError(Exception):
            def __init__(self, status_code: int, msg: str = "gateway error"):
                super().__init__(msg)
                self.status_code = status_code

        waits: list[float] = []

        async def fake_sleep(seconds: float) -> None:
            waits.append(seconds)

        # Case 1: 6 transient failures (503 / TimeoutError) then success on 7th attempt (6th retry) via bind_tools
        base = FakeChatModel(
            [
                FakeGatewayError(503),
                TimeoutError("gateway read timeout"),
                FakeGatewayError(429),
                FakeGatewayError(502),
                FakeGatewayError(504),
                ConnectionError("upstream reset"),
                "第6次重试后成功返回",
            ]
        )
        wrapped = FixedIntervalRetryLLM(
            base,
            max_retries=DEFAULT_WEB_MAX_RETRIES,
            retry_interval_seconds=DEFAULT_RETRY_INTERVAL_SECONDS,
            sleep_fn=fake_sleep,
        ).bind_tools([])

        reply = asyncio.run(wrapped.ainvoke([HumanMessage("测试重试")]))
        self.assertEqual(reply.content, "第6次重试后成功返回")
        self.assertEqual(waits, [10.0] * 6)

        # Case 2: Exceeding 6 retries (7 transient failures) stops and raises after 6 waits
        waits.clear()
        exhausted = FixedIntervalRetryLLM(
            FakeChatModel([FakeGatewayError(503) for _ in range(7)]),
            max_retries=DEFAULT_WEB_MAX_RETRIES,
            retry_interval_seconds=DEFAULT_RETRY_INTERVAL_SECONDS,
            sleep_fn=fake_sleep,
        )
        with self.assertRaises(FakeGatewayError):
            asyncio.run(exhausted.ainvoke([HumanMessage("超出上限")]))
        self.assertEqual(waits, [10.0] * 6)

        # Case 3: Non-retryable 401 auth failure raises immediately without sleeping
        waits.clear()
        auth_fail = FixedIntervalRetryLLM(
            FakeChatModel([FakeGatewayError(401, "invalid api key")]),
            max_retries=DEFAULT_WEB_MAX_RETRIES,
            retry_interval_seconds=DEFAULT_RETRY_INTERVAL_SECONDS,
            sleep_fn=fake_sleep,
        )
        with self.assertRaises(FakeGatewayError):
            asyncio.run(auth_fail.ainvoke([HumanMessage("鉴权错误")]))
        self.assertEqual(waits, [])


class FullStackWorkbenchApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.temp_dir.name) / "data"
        self.repo_dir = Path(self.temp_dir.name) / "sample-repo"
        self.repo_dir.mkdir(parents=True)
        (self.repo_dir / "README.md").write_text(
            "# Sample Repo\nArchitecture overview for async workflow and SQLite WAL storage.\n",
            encoding="utf-8",
        )
        (self.repo_dir / "engine.py").write_text(
            "# 文件用途：负责异步加锁执行核心任务。\n"
            "import asyncio\n"
            "from storage import LedgerStore\n\n"
            "async def execute_job(job_id: str) -> dict:\n"
            "    lock = asyncio.Lock()\n"
            "    async with lock:\n"
            "        store = LedgerStore()\n"
            "        return {'job_id': job_id, 'saved': store.persist(job_id)}\n",
            encoding="utf-8",
        )
        (self.repo_dir / "storage.py").write_text(
            "# 文件用途：管理 SQLite WAL 持久化与边界校验。\n"
            "import sqlite3\n\n"
            "class LedgerStore:\n"
            "    def persist(self, key: str) -> bool:\n"
            "        # PRAGMA journal_mode=WAL\n"
            "        if not key:\n"
            "            raise ValueError('empty key')\n"
            "        return True\n",
            encoding="utf-8",
        )
        (self.repo_dir / ".env").write_text("OPENAI_API_KEY=top-secret-never-expose\n", encoding="utf-8")

        self.memory_store = LongTermMemoryStore(
            self.data_dir / "memory.sqlite",
            FakeEmbedder(),
            min_similarity=0.0,
        )
        self.model = FakeChatModel([])

        @asynccontextmanager
        async def runtime_factory():
            checkpoint_db = self.data_dir / "checkpoints.sqlite"
            checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
            async with AsyncSqliteSaver.from_conn_string(str(checkpoint_db)) as saver:
                server_cm = tuned_project_docs_server(
                    self.repo_dir,
                    dynamic=True,
                    token_counter=self.model.get_num_tokens,
                )
                with server_cm as server:
                    async with MCPAdapter(server) as adapter:
                        tools = await adapter.list_tools()
                        compiled = build_graph(
                            self.model,
                            tools=tools,
                            checkpointer=saver,
                            memory_store=self.memory_store,
                            require_citations=True,
                            deduplicate_tool_calls=True,
                            structured_assessment=True,
                            enable_citation_audit=True,
                        )

                        async def graph_for_workspace(_ws):
                            return compiled

                        yield {
                            "llm": None,  # exercises deterministic zero-key learning & interview engines
                            "graph": compiled,
                            "graph_for_workspace": graph_for_workspace,
                            "checkpointer": saver,
                            "memory_store": self.memory_store,
                        }

        self.picked = iter([self.repo_dir])
        self.app = create_app(
            data_dir=self.data_dir,
            runtime_factory=runtime_factory,
            directory_picker=lambda: next(self.picked, None),
        )
        self.client = TestClient(
            self.app,
            base_url="http://127.0.0.1:8000",
            client=("127.0.0.1", 51000),
        )
        self.client.__enter__()
        ws_resp = self.client.post("/api/workspaces/select")
        self.assertEqual(ws_resp.status_code, 201)
        self.workspace_id = ws_resp.json()["workspace_id"]

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.memory_store.close()
        self.temp_dir.cleanup()

    def test_snippet_endpoint_enforces_workspace_security_boundary(self):
        ok = self.client.get(
            f"/api/workspaces/{self.workspace_id}/snippet",
            params={"path": "engine.py", "start": 1, "end": 10},
        )
        self.assertEqual(ok.status_code, 200, ok.text)
        self.assertIn("execute_job", ok.json()["content"])

        secret = self.client.get(
            f"/api/workspaces/{self.workspace_id}/snippet",
            params={"path": ".env", "start": 1, "end": 5},
        )
        self.assertEqual(secret.status_code, 403)
        self.assertNotIn("top-secret-never-expose", secret.text)

        traversal = self.client.get(
            f"/api/workspaces/{self.workspace_id}/snippet",
            params={"path": "../secret.txt", "start": 1, "end": 5},
        )
        self.assertEqual(traversal.status_code, 403)

        bad_range = self.client.get(
            f"/api/workspaces/{self.workspace_id}/snippet",
            params={"path": "engine.py", "start": 10, "end": 3},
        )
        self.assertEqual(bad_range.status_code, 422)

    def test_memory_crud_and_auto_extract_toggle_skip_writes_without_blocking_reads(self):
        added = self.client.post(
            f"/api/workspaces/{self.workspace_id}/memories",
            json={"content": "用户熟悉 Python 异步编程"},
        )
        self.assertEqual(added.status_code, 201, added.text)
        mem_id = added.json()["id"]

        edited = self.client.put(
            f"/api/workspaces/{self.workspace_id}/memories/{mem_id}",
            json={"content": "用户熟悉 Python asyncio 与 SQLite WAL"},
        )
        self.assertEqual(edited.status_code, 200)
        self.assertIn("SQLite WAL", edited.json()["content"])

        # Turn off auto_extract_memory
        settings_resp = self.client.put("/api/settings", json={"auto_extract_memory": False})
        self.assertFalse(settings_resp.json()["auto_extract_memory"])

        # Run a conversation turn: should retrieve existing memory, but NOT call LLM to extract new memories
        thread = self.client.post("/api/threads", json={"title": "记忆开关验证"}).json()
        self.model.responses = ["收到，直接按你的异步背景回答。"]
        run_resp = self.client.post(
            f"/api/threads/{thread['id']}/runs",
            json={"message": "你好，记住我喜欢深色主题"},
        )
        self.assertEqual(run_resp.status_code, 200)
        self.assertIn("extract_memory(disabled)", run_resp.text)

        listed = self.client.get(f"/api/workspaces/{self.workspace_id}/memories").json()
        self.assertEqual(len(listed["items"]), 1)

        deleted = self.client.delete(f"/api/workspaces/{self.workspace_id}/memories/{mem_id}")
        self.assertEqual(deleted.status_code, 204)
        self.assertEqual(
            self.client.get(f"/api/workspaces/{self.workspace_id}/memories").json()["items"],
            [],
        )

    def test_turn_runs_archive_and_branch_rerun_cleans_later_turn_snapshots(self):
        thread = self.client.post("/api/threads", json={"title": "分支对齐测试"}).json()
        tid = thread["id"]

        self.model.responses = ["第一轮回答", "NONE", "第二轮回答", "NONE"]
        self.client.post(f"/api/threads/{tid}/runs", json={"message": "第一问"})
        self.client.post(f"/api/threads/{tid}/runs", json={"message": "第二问"})

        detail_before = self.client.get(f"/api/threads/{tid}").json()
        self.assertEqual([r["turn_index"] for r in detail_before["turn_runs"]], [0, 1])

        # Re-run from user message index 0 ("第一问") -> turn_index 1 must be purged!
        self.model.responses = ["第一轮重跑后的新回答", "NONE"]
        rerun = self.client.post(
            f"/api/threads/{tid}/runs",
            json={"message": "第一问", "repeat_message_index": 0},
        )
        self.assertEqual(rerun.status_code, 200)

        detail_after = self.client.get(f"/api/threads/{tid}").json()
        self.assertEqual([r["turn_index"] for r in detail_after["turn_runs"]], [0])
        self.assertEqual(detail_after["turn_runs"][0]["answer"], "第一轮重跑后的新回答")

    def test_m2_and_m3_codetour_hidden_rubric_bounded_probes_and_mastery_drift(self):
        arch = self.client.get(f"/api/workspaces/{self.workspace_id}/architecture")
        self.assertEqual(arch.status_code, 200, arch.text)
        self.assertGreaterEqual(len(arch.json()["modules"]), 2)

        plan_resp = self.client.post(
            f"/api/workspaces/{self.workspace_id}/learning-plan",
            json={"goal_type": "feature", "focus_topic": "execute_job lock", "background_level": "beginner"},
        )
        self.assertEqual(plan_resp.status_code, 201, plan_resp.text)
        plan = plan_resp.json()["plan"]
        self.assertGreaterEqual(len(plan["steps"]), 2)
        first_step = next(
            (s for s in plan["steps"] if s["path"] == "engine.py"),
            plan["steps"][0],
        )

        # Create Feynman challenge -> hidden_rubric MUST NOT leak to client response
        ch_resp = self.client.post(
            f"/api/workspaces/{self.workspace_id}/learning-steps/{first_step['step_id']}/challenge",
            json={"question_type": "explain_causality"},
        )
        self.assertEqual(ch_resp.status_code, 201, ch_resp.text)
        challenge = ch_resp.json()["challenge"]
        self.assertNotIn("hidden_rubric", challenge)
        self.assertNotIn("hidden_rubric_json", challenge)
        cid = challenge["challenge_id"]

        # Request progressive hints 1 & 2
        h1 = self.client.post(f"/api/workspaces/{self.workspace_id}/challenges/{cid}/hint")
        self.assertEqual(h1.status_code, 200)
        self.assertEqual(h1.json()["challenge"]["hint_level_used"], 1)
        h2 = self.client.post(f"/api/workspaces/{self.workspace_id}/challenges/{cid}/hint")
        self.assertEqual(h2.json()["challenge"]["hint_level_used"], 2)

        # Ambiguous/short answers trigger at most 2 probes, then converge on 3rd submission!
        sub1 = self.client.post(
            f"/api/workspaces/{self.workspace_id}/challenges/{cid}/submit",
            json={"answer": "不太确定"},
        ).json()
        self.assertEqual(sub1["outcome"], "probe")
        self.assertEqual(sub1["challenge"]["probe_count"], 1)

        sub2 = self.client.post(
            f"/api/workspaces/{self.workspace_id}/challenges/{cid}/submit",
            json={"answer": "好像有锁"},
        ).json()
        self.assertEqual(sub2["outcome"], "probe")
        self.assertEqual(sub2["challenge"]["probe_count"], 2)

        sub3 = self.client.post(
            f"/api/workspaces/{self.workspace_id}/challenges/{cid}/submit",
            json={"answer": "还是不太清楚具体返回值"},
        ).json()
        self.assertEqual(sub3["outcome"], "evaluated")
        self.assertIsNotNone(sub3["challenge"]["diagnosis"])
        self.assertIsNotNone(sub3["mastery"])
        rec_id = sub3["mastery"]["record_id"]

        # Manual override to mastered
        overridden = self.client.put(
            f"/api/workspaces/{self.workspace_id}/mastery/{rec_id}",
            json={"status": "mastered", "override_note": "已对照源码掌握"},
        )
        self.assertEqual(overridden.status_code, 200)
        self.assertEqual(overridden.json()["effective_status"], "mastered")
        self.assertTrue(overridden.json()["manual_override"])

        # Modify target file logic -> mastery record & learning step must surface drift!
        target_path = self.repo_dir / overridden.json()["path"]
        target_path.write_text(
            target_path.read_text(encoding="utf-8") + "\n# refactored branch\nEXTRA_FLAG = True\n",
            encoding="utf-8",
        )
        # Modify inside the symbol itself to trigger content_hash drift
        if overridden.json()["path"] == "engine.py":
            target_path.write_text(
                target_path.read_text(encoding="utf-8").replace("'saved':", "'persisted_v2':"),
                encoding="utf-8",
            )
            mastery_after = self.client.get(f"/api/workspaces/{self.workspace_id}/mastery").json()
            rec_after = next(r for r in mastery_after["items"] if r["record_id"] == rec_id)
            self.assertTrue(rec_after["drifted"])
            self.assertEqual(rec_after["effective_status"], "drifted_review")

    def test_m4_dual_source_interview_single_question_flow_and_3d_debrief(self):
        # Create a learning plan first so interview weaknesses can link back to learning_steps
        self.client.post(
            f"/api/workspaces/{self.workspace_id}/learning-plan",
            json={"goal_type": "overview", "focus_topic": "", "background_level": "beginner"},
        )

        jd = "负责高并发 asyncio 协程锁控制与 SQLite WAL 事务一致性设计"
        bias = compute_jd_aspect_bias(jd)
        self.assertGreater(bias["concurrency"], 1.0)
        self.assertGreater(bias["persistence"], 1.0)

        start_resp = self.client.post(
            f"/api/workspaces/{self.workspace_id}/interviews",
            json={
                "target_role": "Python 后端工程师",
                "seniority_level": "senior",
                "jd_text": jd,
                "question_count": 2,
            },
        )
        self.assertEqual(start_resp.status_code, 201, start_resp.text)
        session = start_resp.json()["session"]
        sid = session["session_id"]

        # Verify source role separation & single-question progressive disclosure (Q2 hidden initially!)
        self.assertEqual(
            session["meta"]["source_role_policy"]["ground_truth"],
            "local_repository_source_only",
        )
        self.assertEqual(
            session["meta"]["source_role_policy"]["jd_role"],
            "topic_selection_weight_bias_only",
        )
        self.assertEqual(len(session["questions"]), 1)
        self.assertNotIn("hidden_rubric", session["active_question"])

        # Complete Question 1 (initial + 2 bounded probes -> advances to Question 2)
        for idx in range(3):
            ans = self.client.post(
                f"/api/workspaces/{self.workspace_id}/interviews/{sid}/answer",
                json={"answer": f"第1题第{idx + 1}次回答：简要提及锁"},
            ).json()
        self.assertEqual(ans["outcome"], "next_question")
        self.assertEqual(ans["session"]["current_index"], 1)
        self.assertEqual(len(ans["session"]["questions"]), 2)

        # Complete Question 2 -> session completes with 3D report & weakness linkback
        for idx in range(3):
            ans2 = self.client.post(
                f"/api/workspaces/{self.workspace_id}/interviews/{sid}/answer",
                json={
                    "answer": (
                        "首先，在 storage.py 的 LedgerStore.persist 中通过 SQLite WAL 保证读写并发；"
                        "其次，如果 key 为空会直接抛出 ValueError 拦截脏写入；"
                        "工程权衡上用轻量单机事务换取零外部服务依赖。"
                    )
                },
            ).json()
        self.assertEqual(ans2["outcome"], "completed")
        report = ans2["session"]["report"]
        self.assertIsNotNone(report)
        self.assertIn("factual_accuracy", report["dimensions"])
        self.assertIn("engineering_reasoning", report["dimensions"])
        self.assertIn("expression_clarity", report["dimensions"])
        self.assertEqual(len(report["question_summaries"]), 2)

    def test_interrupted_thread_checkpoint_auto_recovers_assistant_summary_on_get_thread(self):
        thread = self.client.post("/api/threads", json={"title": "中断恢复验证"}).json()
        tid = thread["id"]

        # Simulate a prior run that executed tools and crashed during assess_evidence (leaving HumanMessage last)
        self.model.responses = [
            make_tool_call("search_project_docs", {"query": "execute_job"}, "call-crash-1"),
            RuntimeError("Simulated gateway disconnect during assess_evidence"),
        ]
        run_resp = self.client.post(
            f"/api/threads/{tid}/runs",
            json={"message": "项目现在有哪些工程亮点值得说"},
        )
        self.assertEqual(run_resp.status_code, 200)
        self.assertIn("event: error", run_resp.text)

        # Reopening the thread via GET /api/threads/{tid} must synthesize a visible assistant recovery message!
        detail = self.client.get(f"/api/threads/{tid}").json()
        self.assertEqual(len(detail["messages"]), 2)
        self.assertEqual(detail["messages"][0]["role"], "user")
        self.assertEqual(detail["messages"][1]["role"], "assistant")
        self.assertIn("engine.py", detail["messages"][1]["content"])


if __name__ == "__main__":
    unittest.main()
