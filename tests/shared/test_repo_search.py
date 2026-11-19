# 文件用途：验证代码分块、FTS5/BM25 检索及资料证据边界。
from __future__ import annotations

import ast
import asyncio
import tempfile
import unittest
from types import SimpleNamespace
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

from project_docs import DEFAULT_EVIDENCE_TOKENS_PER_TOOL_CALL, build_project_docs_server, tuned_project_docs_server
from repo_search import (
    BaselineRepositorySearch,
    EvidenceChunk,
    Fts5RepositorySearch,
    _PythonChunkBuilder,
    _ast_start,
    _eligible_corpus,
    chunk_text,
)


class RepositorySearchTests(unittest.TestCase):
    def test_production_tools_use_fts_evidence_and_bound_each_reply(self):
        async def scenario(root, dynamic):
            with tuned_project_docs_server(root, dynamic=dynamic, token_counter=len) as server:
                search = await server.call_tool("search_project_docs", {"query": "needle"})
                read = await server.call_tool("read_project_doc", {"doc_id": "README.md"})
                extra = await server.call_tool("search_project_docs", {"query": "outsideallowlist"})
                return tuple("\n".join(item.text for item in result.content if hasattr(item, "text"))
                             for result in (search, read, extra))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "README.md").write_text("needle " * 2_000, encoding="utf-8")
            (root / "extra.py").write_text("outsideallowlist = True", encoding="utf-8")
            (root / ".env").write_text("outsideallowlist secretvalue", encoding="utf-8")
            for dynamic in (False, True):
                with self.subTest(dynamic=dynamic):
                    search, read, extra = asyncio.run(scenario(root, dynamic))
                    self.assertIn("[EVIDENCE id=", search)
                    self.assertIn("[TRUNCATED]", search)
                    self.assertIn("[TRUNCATED]", read)
                    self.assertLessEqual(len(search), DEFAULT_EVIDENCE_TOKENS_PER_TOOL_CALL)
                    self.assertLessEqual(len(read), DEFAULT_EVIDENCE_TOKENS_PER_TOOL_CALL)
                    self.assertEqual("extra.py" in extra, dynamic)
                    self.assertNotIn("secretvalue", extra)

    def test_unbounded_evidence_keeps_large_file_and_long_search_line_intact(self):
        async def scenario(root: Path, index):
            events = []
            server = build_project_docs_server(
                root, dynamic=True, search_index=index, tool_observer=events.append,
            )
            search_result = await server.call_tool("search_project_docs", {"query": "needle"})
            read_result = await server.call_tool("read_project_doc", {"doc_id": "large.txt"})
            search_text = "\n".join(item.text for item in search_result.content if hasattr(item, "text"))
            read_text = "\n".join(item.text for item in read_result.content if hasattr(item, "text"))
            return search_text, read_text, events

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            content = "needle " + "x" * 300_000
            (root / "large.txt").write_text(content, encoding="utf-8")
            for searcher_type in (BaselineRepositorySearch, Fts5RepositorySearch):
                index = searcher_type(root)
                try:
                    search_text, read_text, events = asyncio.run(scenario(root, index))
                finally:
                    index.close()

                with self.subTest(strategy=searcher_type.__name__):
                    self.assertGreater(len(search_text), 300_000)
                    self.assertIn(content, search_text)
                    self.assertEqual(read_text, content)
                    self.assertFalse(any(e.get("character_truncated") or e.get("token_truncated")
                                         or e.get("partial_block") for e in events))
                    self.assertTrue(all(e.get("token_limit") is None for e in events))

    def test_budget_observer_records_omitted_blocks_without_changing_tool_text(self):
        async def scenario(root, index, events):
            server = build_project_docs_server(root, dynamic=True, search_index=index,
                                               evidence_budget_chars=130, tool_observer=events.append)
            return await server.call_tool("search_project_docs", {"query": "needle"})

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            chunks = [EvidenceChunk("1" * 16, "a.py", 1, 1, "x", "short"),
                      EvidenceChunk("2" * 16, "b.py", 1, 100, "y", "long " * 100)]
            index = SimpleNamespace(root=root, search=lambda query: chunks)
            events = []
            result = asyncio.run(scenario(root, index, events))
            self.assertIn("short", str(result))
            self.assertNotIn("[TRUNCATED]", str(result))
            self.assertEqual(events[0]["omitted_ids"], ["2" * 16])
            self.assertEqual(events[0]["returned_ids"], ["1" * 16])

    def test_python_chunks_keep_symbol_names_and_source_lines(self):
        source = """import asyncio

class Client:
    def connect(self, endpoint):
        return endpoint

    async def close(self):
        await asyncio.sleep(0)

def create_client(endpoint):
    return Client().connect(endpoint)
"""

        chunks = chunk_text("client.py", source)

        self.assertTrue(any(chunk.symbol == "Client" and "class Client" in chunk.content for chunk in chunks))
        self.assertTrue(any(chunk.symbol == "Client.connect" and chunk.start_line == 4 for chunk in chunks))
        self.assertTrue(any(chunk.symbol == "Client.close" and chunk.start_line == 7 for chunk in chunks))
        self.assertTrue(any(chunk.symbol == "create_client" and "return Client()" in chunk.content for chunk in chunks))

    def test_python_chunking_preserves_class_prefixes_and_module_level_code(self):
        source = """class Outer:
    class Inner:
        def run(self):
            return 1

if __name__ == "__main__":
    Outer.Inner().run()
"""

        chunks = chunk_text("nested.py", source)

        self.assertIn("Outer.Inner.run", {chunk.symbol for chunk in chunks})
        self.assertTrue(any(chunk.symbol == "module" and '__name__' in chunk.content for chunk in chunks))

    def test_python_chunks_include_decorators_and_class_member_gaps(self):
        source = """class Store:
    marker = "before"

    @property
    def value(self):
        return self.marker
    label = "after"

    class Nested:
        value = 1
"""
        decorated = "@cache\ndef load():\n    return 1\n"

        chunks = chunk_text("store.py", source)
        decorated_chunks = chunk_text("decorated.py", decorated)
        store_chunks = [chunk for chunk in chunks if chunk.symbol == "Store"]

        self.assertEqual([(chunk.start_line, chunk.end_line) for chunk in store_chunks], [(1, 3), (7, 8)])
        self.assertTrue(any(chunk.symbol == "Store.value" and chunk.start_line == 4 for chunk in chunks))
        self.assertTrue(any(chunk.symbol == "Store.Nested" and "value = 1" in chunk.content for chunk in chunks))
        self.assertEqual(decorated_chunks[0].start_line, 1)
        self.assertIn("@cache", decorated_chunks[0].content)

    def test_ast_and_chunk_builder_default_to_one_based_source_lines(self):
        builder = _PythonChunkBuilder("source.py", ["value = 1"])
        builder.add_range(0, 1, "module")

        self.assertEqual(_ast_start(ast.AST()), 1)
        self.assertEqual(builder.chunks[0].start_line, 1)

    def test_python_chunking_keeps_module_code_before_and_after_classes(self):
        source = """# module preamble
VALUE = 1

class Store:
    def read(self):
        return VALUE
# module footer
DONE = 2
"""

        chunks = chunk_text("module.py", source)
        module_chunks = [chunk for chunk in chunks if chunk.symbol == "module"]

        self.assertEqual([(chunk.start_line, chunk.end_line) for chunk in module_chunks], [(1, 3), (7, 8)])
        self.assertIn("# module preamble", module_chunks[0].content)
        self.assertIn("DONE = 2", module_chunks[1].content)

    def test_python_chunking_handles_empty_and_invalid_source(self):
        self.assertEqual(chunk_text("empty.py", ""), [])
        invalid = chunk_text("invalid.py", "def broken(:\n")
        self.assertEqual(len(invalid), 1)
        self.assertEqual(invalid[0].symbol, "file")

    def test_python_chunking_splits_oversized_functions_with_overlap(self):
        source = "def large():\n" + "\n".join(f"    value_{index} = {index}" for index in range(180))

        chunks = chunk_text("large.py", source)

        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0].symbol, "large")
        self.assertEqual(chunks[1].symbol, "large")
        self.assertEqual(
            [(chunk.start_line, chunk.end_line) for chunk in chunks],
            [(1, 120), (109, 181)],
        )
        self.assertGreater(chunks[0].end_line, chunks[1].start_line)

    def test_plain_text_fallback_keeps_exact_chunk_boundaries(self):
        source = "\n".join(f"line_{index}" for index in range(1, 170))

        chunks = chunk_text("notes.txt", source)

        self.assertEqual(
            [(chunk.start_line, chunk.end_line) for chunk in chunks],
            [(1, 80), (69, 148), (137, 169)],
        )

    def test_markdown_and_yaml_are_split_by_their_native_structure(self):
        markdown = "# Intro\nStart here.\n\n## Install\nUse pip.\n\n## Run\nRun app.\n"
        yaml = "database:\n  pool_size: 8\n  timeout: 5\nlogging:\n  level: INFO\n"

        md_chunks = chunk_text("README.md", markdown)
        yaml_chunks = chunk_text("config.yml", yaml)

        self.assertEqual([chunk.symbol for chunk in md_chunks], ["Intro", "Install", "Run"])
        self.assertEqual([chunk.symbol for chunk in yaml_chunks], ["database", "logging"])
        self.assertIn("pool_size: 8", yaml_chunks[0].content)

    def test_markdown_chunks_preserve_preamble_and_nested_heading_ranges(self):
        source = (
            "Overview\n# Guide\nGuide body\n## Setup\nInstall\n"
            "### Windows\nUse PowerShell\n## Run\nRun command\n# FAQ\nQuestion\n"
        )

        chunks = chunk_text("guide.md", source)

        self.assertEqual(
            [(chunk.symbol, chunk.start_line, chunk.end_line) for chunk in chunks],
            [
                ("preamble", 1, 1),
                ("Guide", 2, 9),
                ("Setup", 4, 7),
                ("Windows", 6, 7),
                ("Run", 8, 9),
                ("FAQ", 10, 11),
            ],
        )

    def test_yaml_chunks_keep_preamble_and_only_split_at_top_level_keys(self):
        source = (
            "# defaults\ndatabase:\n  pool_size: 8\n  retry:\n    count: 3\n"
            "logging:\n  level: INFO\ncache:\n  enabled: true\n"
        )

        chunks = chunk_text("settings.yml", source)

        self.assertEqual(
            [(chunk.symbol, chunk.start_line, chunk.end_line) for chunk in chunks],
            [
                ("preamble", 1, 1),
                ("database", 2, 5),
                ("logging", 6, 7),
                ("cache", 8, 9),
            ],
        )

    def test_single_section_files_need_no_preamble_or_following_section(self):
        for path, text, symbol in (
            ("README.md", "# Guide\nRead here\n", "Guide"),
            ("config.yml", "database:\n  pool_size: 8\n", "database"),
        ):
            with self.subTest(path=path):
                chunks = chunk_text(path, text)
                self.assertEqual(len(chunks), 1)
                self.assertEqual((chunks[0].symbol, chunks[0].start_line, chunks[0].end_line), (symbol, 1, 2))

    def test_repository_scan_includes_exact_byte_budget_then_stops_before_overflow(self):
        files = [("a.py", None), ("b.py", None)]
        with patch("repo_search._workspace_files", return_value=files), patch(
            "repo_search._read_workspace_text", side_effect=lambda _root, path, _limit: path[0]
        ), patch("repo_search.MAX_PROJECT_SCAN_BYTES", 1):
            corpus = list(_eligible_corpus(Path(".")))

        self.assertEqual(corpus, [("a.py", "a")])

    def test_baseline_returns_bounded_line_evidence_with_stable_ids(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "app.py").write_text("def create_client():\n    return 'client'\n", encoding="utf-8")
            search = BaselineRepositorySearch(root)

            first = search.search("create_client")
            second = search.search("create_client")

            self.assertEqual(len(first), 1)
            self.assertEqual(first[0].evidence_id, second[0].evidence_id)
            self.assertEqual(first[0].path, "app.py")
            self.assertIn("create_client", first[0].content)

    def test_baseline_search_orders_by_term_frequency_and_keeps_line_numbers(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "ranking.py").write_text(
                "needle\nneedle needle needle\nneedle needle\n", encoding="utf-8"
            )
            search = BaselineRepositorySearch(root)

            matches = search.search("needle", limit=2)
            zero_limit = search.search("needle", limit=0)

            self.assertEqual([match.start_line for match in matches], [2, 3])
            self.assertEqual([match.start_line for match in zero_limit], [2])

    def test_baseline_breaks_score_ties_by_relative_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for name in ("a.py", "a.py-backup.py"):
                (root / name).write_text("needle\n", encoding="utf-8")

            hits = BaselineRepositorySearch(root).search("needle")

            self.assertEqual([hit.path for hit in hits], ["a.py", "a.py-backup.py"])

    def test_fts5_search_returns_one_match_for_nonpositive_limit(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "search.py").write_text("def lookup():\n    return 'needle'\n", encoding="utf-8")
            search = Fts5RepositorySearch(root)
            try:
                matches = search.search("needle", limit=0)
            finally:
                search.close()

            self.assertEqual(len(matches), 1)

    def test_fts5_bm25_ranks_exactly_relevant_symbol_first(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "client.py").write_text(
                "class Client:\n"
                "    def connect(self, endpoint):\n"
                "        return open_connection(endpoint)\n\n"
                "def format_client_name(value):\n"
                "    return value.title()\n",
                encoding="utf-8",
            )
            search = Fts5RepositorySearch(root)
            try:
                hits = search.search("Client connect endpoint open_connection")

                self.assertGreaterEqual(len(hits), 1)
                self.assertEqual(hits[0].symbol, "Client.connect")
                self.assertTrue(hits[0].evidence_id)
                self.assertGreaterEqual(hits[0].start_line, 1)
                self.assertGreaterEqual(hits[0].end_line, hits[0].start_line)
            finally:
                search.close()

    def test_fts5_searches_chinese_queries_using_the_baseline_bigrams(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "config.py").write_text(
                "def load_config():\n    # 数据库 连接 超时\n    return 1\n", encoding="utf-8"
            )
            search = Fts5RepositorySearch(root)
            try:
                hits = search.search("数据库连接超时")

                self.assertEqual(len(hits), 1)
                self.assertEqual(hits[0].symbol, "load_config")
            finally:
                search.close()

    def test_fts5_rejects_unsafe_or_unmatched_paths_without_exposing_them(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / ".env").write_text("password=secret\n", encoding="utf-8")
            (root / "safe.py").write_text("def visible():\n    return True\n", encoding="utf-8")
            search = Fts5RepositorySearch(root)
            try:
                hits = search.search("password secret")

                self.assertEqual(hits, [])
            finally:
                search.close()

    def test_relative_repository_roots_return_evidence_through_mcp(self):
        async def scenario(root: Path, index):
            server = build_project_docs_server(root, dynamic=True, search_index=index)
            result = await server.call_tool("search_project_docs", {"query": "checkout commit"})
            return str(result)

        with tempfile.TemporaryDirectory() as temp_dir, chdir(temp_dir):
            root = Path("source")
            root.mkdir()
            (root / "git.py").write_text(
                "def checkout_commit(revision):\n    return revision\n", encoding="utf-8"
            )
            for searcher_type in (BaselineRepositorySearch, Fts5RepositorySearch):
                with self.subTest(strategy=searcher_type.__name__):
                    index = searcher_type(root)
                    try:
                        text = __import__("asyncio").run(scenario(root, index))
                    finally:
                        index.close()

                    self.assertIn("EVIDENCE id=", text)
                    self.assertIn("git.py", text)
                    self.assertIn("checkout_commit", text)

    def test_evidence_budget_is_applied_independently_to_each_tool_call(self):
        async def scenario(root: Path, index: Fts5RepositorySearch):
            server = build_project_docs_server(
                root,
                dynamic=True,
                search_index=index,
                evidence_budget_chars=160,
            )
            first = await server.call_tool("search_project_docs", {"query": "checkout"})
            second = await server.call_tool("search_project_docs", {"query": "checkout"})
            first_text = "\n".join(item.text for item in first.content if hasattr(item, "text"))
            second_text = "\n".join(item.text for item in second.content if hasattr(item, "text"))
            return first_text, second_text

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "git.py").write_text(
                "def checkout_commit(revision):\n    return revision\n", encoding="utf-8"
            )
            index = Fts5RepositorySearch(root)
            try:
                first, second = __import__("asyncio").run(scenario(root, index))
            finally:
                index.close()

            self.assertLessEqual(len(first), 160)
            self.assertLessEqual(len(second), 160)
            self.assertIn("EVIDENCE id=", first)
            self.assertIn("EVIDENCE id=", second)

    def test_mcp_rejects_an_index_built_for_a_different_workspace(self):
        with tempfile.TemporaryDirectory() as first_dir, tempfile.TemporaryDirectory() as second_dir:
            first_root = Path(first_dir)
            second_root = Path(second_dir)
            index = Fts5RepositorySearch(second_root)
            try:
                with self.assertRaises(ValueError):
                    build_project_docs_server(first_root, dynamic=True, search_index=index)
            finally:
                index.close()

    def test_mcp_enforces_model_token_budget_and_keeps_evidence_id(self):
        async def scenario(root: Path, index: Fts5RepositorySearch):
            server = build_project_docs_server(
                root,
                dynamic=True,
                search_index=index,
                evidence_budget_tokens=15,
                token_counter=lambda text: len(text.split()),
            )
            result = await server.call_tool("search_project_docs", {"query": "checkout"})
            return "\n".join(item.text for item in result.content if hasattr(item, "text"))

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            words = " ".join(f"word{index}" for index in range(60))
            (root / "git.py").write_text(
                f'def checkout():\n    return "{words}"\n', encoding="utf-8"
            )
            index = Fts5RepositorySearch(root)
            try:
                text = __import__("asyncio").run(scenario(root, index))
            finally:
                index.close()

            self.assertLessEqual(len(text.split()), 15)
            self.assertIn("EVIDENCE id=", text)
            self.assertIn("[TRUNCATED]", text)


if __name__ == "__main__":
    unittest.main()
