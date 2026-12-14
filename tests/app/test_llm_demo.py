# 文件用途：验证助手状态图、项目资料工具、本地记忆和会话恢复。
"""离线测试 LangGraph 流程、MCP 只读边界和 SQLite 会话恢复。"""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langchain.mcp import MCPAdapter

from llm_demo import _bounded_message_history, build_graph, create_llm, project_path
from memory import LongTermMemoryStore
from main import build_graph as build_minimal_graph
from project_docs import ALLOWED_DOCS, build_project_docs_server

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class FakeChatModel:
    def __init__(self, responses: list[AIMessage | str]):
        self.responses = list(responses)
        self.calls: list[list[Any]] = []
        self.bound_tool_names: list[str] = []
        self.bound_options: list[dict] = []

    def bind_tools(self, tools):
        self.bound_tool_names = [tool.name for tool in tools]
        return self

    def bind(self, **kwargs):
        self.bound_options.append(kwargs)
        return self

    async def ainvoke(self, messages):
        self.calls.append(list(messages))
        if not self.responses:
            raise AssertionError("测试模型没有剩余响应")
        response = self.responses.pop(0)
        return AIMessage(content=response) if isinstance(response, str) else response


def tool_call(name: str, arguments: dict[str, Any], call_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": arguments, "id": call_id, "type": "tool_call"}],
    )


class ProjectDocsTests(unittest.TestCase):
    def test_cli_allowlist_paths_exist_in_the_restructured_project(self):
        self.assertTrue(ALLOWED_DOCS)
        for doc_id in ALLOWED_DOCS:
            with self.subTest(doc_id=doc_id):
                self.assertTrue((PROJECT_ROOT / doc_id).is_file())

    def test_tools_are_read_only_whitelisted_and_bounded(self):
        async def scenario():
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "README.md").write_text("LangGraph checkpoint saves messages and 会话历史。", encoding="utf-8")
                (root / ".env").write_text("SECRET=do-not-read", encoding="utf-8")
                server = build_project_docs_server(root)
                names = {tool.name for tool in await server.list_tools()}
                self.assertEqual(names, {"search_project_docs", "read_project_doc"})
                search = await server.call_tool("search_project_docs", {"query": "checkpoint"})
                self.assertIn("README.md", str(search))
                cjk_search = await server.call_tool("search_project_docs", {"query": "会话历史"})
                self.assertIn("README.md", str(cjk_search))
                denied = await server.call_tool("read_project_doc", {"doc_id": "../.env"})
                self.assertNotIn("do-not-read", str(denied))
                self.assertIn("读取被拒绝", str(denied))
                too_long = await server.call_tool("search_project_docs", {"query": "x" * 201})
                self.assertIn("最长为 200", str(too_long))
                self.assertTrue(ALLOWED_DOCS)
                self.assertFalse(any(path.startswith(".") for path in ALLOWED_DOCS))

        asyncio.run(scenario())

    def test_workspace_tools_search_only_safe_files_under_the_selected_root(self):
        async def scenario():
            with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as outside:
                root = Path(directory)
                (root / "src").mkdir()
                (root / "src" / "app.py").write_text("workspace_probe_visible = True\n", encoding="utf-8")
                (root / "README.md").write_text("workspace_probe_documentation", encoding="utf-8")
                (root / ".env").write_text("workspace_probe_secret=never-show", encoding="utf-8")
                (root / ".git").mkdir()
                (root / ".git" / "config").write_text("workspace_probe_git_secret", encoding="utf-8")
                (root / "node_modules").mkdir()
                (root / "node_modules" / "hidden.js").write_text("workspace_probe_dependency", encoding="utf-8")
                (root / ".venv313" / "Lib").mkdir(parents=True)
                (root / ".venv313" / "Lib" / "hidden.py").write_text(
                    "workspace_probe_virtualenv", encoding="utf-8"
                )
                (root / ".pip-cache").mkdir()
                (root / ".pip-cache" / "hidden.txt").write_text(
                    "workspace_probe_cache", encoding="utf-8"
                )
                outside_file = Path(outside) / "private.txt"
                outside_file.write_text("workspace_probe_outside_secret", encoding="utf-8")
                (Path(outside) / "README.md").write_text(
                    "foreign_workspace_probe_visible", encoding="utf-8"
                )
                (Path(outside) / "foreign.py").write_text(
                    "foreign_workspace_probe_visible", encoding="utf-8"
                )
                link_created = False
                try:
                    (root / "src" / "escape.txt").symlink_to(outside_file)
                    link_created = True
                except (OSError, NotImplementedError):
                    pass

                server = build_project_docs_server(root, dynamic=True)
                search = await server.call_tool("search_project_docs", {"query": "workspace_probe"})
                text = str(search)
                self.assertIn("src/app.py", text)
                self.assertIn("README.md", text)
                self.assertNotIn("never-show", text)
                self.assertNotIn("git_secret", text)
                self.assertNotIn("dependency", text)
                self.assertNotIn("virtualenv", text)
                self.assertNotIn("workspace_probe_cache", text)
                self.assertNotIn("outside_secret", text)
                self.assertNotIn("foreign_workspace_probe_visible", text)

                other_server = build_project_docs_server(outside, dynamic=True)
                other_search = await other_server.call_tool(
                    "search_project_docs", {"query": "foreign_workspace_probe_visible"}
                )
                self.assertIn("foreign.py", str(other_search))
                self.assertNotIn("src/app.py", str(other_search))

                read_ok = await server.call_tool("read_project_doc", {"doc_id": "src/app.py"})
                self.assertIn("workspace_probe_visible", str(read_ok))
                traversal = await server.call_tool(
                    "read_project_doc", {"doc_id": "../private.txt"}
                )
                self.assertIn("读取被拒绝", str(traversal))
                denied_secret = await server.call_tool(
                    "read_project_doc", {"doc_id": ".env"}
                )
                self.assertIn("读取被拒绝", str(denied_secret))
                if link_created:
                    linked = await server.call_tool(
                        "read_project_doc", {"doc_id": "src/escape.txt"}
                    )
                    self.assertIn("读取被拒绝", str(linked))

        asyncio.run(scenario())

    def test_workspace_root_replacement_with_a_symlink_does_not_expand_access(self):
        async def scenario():
            with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as outside:
                root = Path(directory) / "project"
                moved = Path(directory) / "project-original"
                root.mkdir()
                (root / "README.md").write_text("root_marker", encoding="utf-8")
                (Path(outside) / "README.md").write_text(
                    "outside_root_marker", encoding="utf-8"
                )
                server = build_project_docs_server(root, dynamic=True)
                root.rename(moved)
                try:
                    root.symlink_to(Path(outside), target_is_directory=True)
                except (OSError, NotImplementedError):
                    moved.rename(root)
                    self.skipTest("directory symlinks are not available")
                try:
                    result = await server.call_tool(
                        "search_project_docs", {"query": "outside_root_marker"}
                    )
                    self.assertNotIn("outside_root_marker", str(result))
                    self.assertIn("搜索输入无效", str(result))
                finally:
                    root.unlink()
                    moved.rename(root)

        asyncio.run(scenario())

    def test_mcp_adapter_exposes_only_the_two_project_tools(self):
        async def scenario():
            async with MCPAdapter(build_project_docs_server(PROJECT_ROOT)) as adapter:
                tools = await adapter.list_tools()
            self.assertEqual(
                {tool.name for tool in tools},
                {"search_project_docs", "read_project_doc"},
            )

        asyncio.run(scenario())


class LLMGraphTests(unittest.TestCase):
    def test_history_window_never_splits_assistant_tool_result_pairs(self):
        messages = [
            HumanMessage("question"),
            AIMessage(content="", tool_calls=[
                {"name": "search_project_docs", "args": {"query": "first"}, "id": "old-1", "type": "tool_call"},
                {"name": "read_project_doc", "args": {"doc_id": "README.md"}, "id": "old-2", "type": "tool_call"},
            ]),
            ToolMessage(content="first result", tool_call_id="old-1", name="search_project_docs"),
            ToolMessage(content="second result", tool_call_id="old-2", name="read_project_doc"),
            AIMessage(content="INSUFFICIENT"),
            AIMessage(content="", tool_calls=[
                {"name": "search_project_docs", "args": {"query": "latest"}, "id": "new-1", "type": "tool_call"},
            ]),
            ToolMessage(content="latest result", tool_call_id="new-1", name="search_project_docs"),
            AIMessage(content="INSUFFICIENT"),
        ]

        history = _bounded_message_history(messages, 6)
        seen_calls = set()
        for message in history:
            if isinstance(message, AIMessage):
                seen_calls.update(call["id"] for call in message.tool_calls)
            elif isinstance(message, ToolMessage):
                self.assertIn(message.tool_call_id, seen_calls)
        for index, message in enumerate(history):
            if isinstance(message, AIMessage) and message.tool_calls:
                following = []
                for candidate in history[index + 1:]:
                    if not isinstance(candidate, ToolMessage):
                        break
                    following.append(candidate.tool_call_id)
                self.assertTrue({call["id"] for call in message.tool_calls} <= set(following))
        self.assertTrue(any(isinstance(message, AIMessage) and message.tool_calls
                            and message.tool_calls[0]["id"] == "new-1"
                            for message in history))

    def test_missing_api_key_fails_before_building_chat_client(self):
        with patch("llm_demo.load_dotenv"), patch.dict("os.environ", {"OPENAI_API_KEY": ""}, clear=False):
            with self.assertRaisesRegex(ValueError, "缺少 API Key"):
                create_llm()

    def test_minimal_graph_is_a_single_state_update(self):
        result = build_minimal_graph().invoke({"user_input": "观察状态更新", "steps": []})
        self.assertEqual(result["answer"], "Graph received: 观察状态更新")
        self.assertEqual(result["steps"], ["respond"])

    def with_mcp_tools(self, callback):
        async def scenario():
            async with MCPAdapter(build_project_docs_server(PROJECT_ROOT)) as adapter:
                tools = await adapter.list_tools()
                return await callback(tools)

        return asyncio.run(scenario())

    def test_ordinary_conversation_answers_without_mcp_calls(self):
        async def run(tools):
            model = FakeChatModel(["你好！有什么想聊的？"])
            graph = build_graph(model, tools=tools)
            result = await graph.ainvoke({"messages": [HumanMessage("你好")], "steps": []})
            self.assertEqual(result["answer"], "你好！有什么想聊的？")
            self.assertEqual(result["tool_results"], [])
            self.assertEqual(model.bound_tool_names, ["search_project_docs", "read_project_doc"])
            self.assertEqual(len(model.calls), 1)
            self.assertIn("answer", result["steps"])

        self.with_mcp_tools(run)

    def test_model_can_search_then_read_with_only_one_followup_round(self):
        async def run(tools):
            model = FakeChatModel([
                tool_call("search_project_docs", {"query": "checkpoint"}, "search-1"),
                "INSUFFICIENT",
                tool_call("read_project_doc", {"doc_id": "README.md"}, "read-1"),
                "SUFFICIENT",
                "Checkpoints store graph state by thread_id.",
            ])
            graph = build_graph(model, tools=tools)
            result = await graph.ainvoke({
                "messages": [HumanMessage("checkpoint 保存什么？")],
                "steps": [],
            })
            self.assertEqual(result["answer"], "Checkpoints store graph state by thread_id.")
            self.assertEqual(result["retrieval_round"], 2)
            self.assertEqual(len(result["tool_results"]), 2)
            self.assertIn("README.md", result["tool_results"][0]["content"])
            self.assertIn("thread_id", result["tool_results"][1]["content"])
            self.assertEqual(result["tool_results"][1]["file_paths"], ["README.md"])
            self.assertIn("assess_evidence", result["steps"])
            self.assertTrue(any("read_project_doc" in item for item in result["retrieval_plan"]))

        self.with_mcp_tools(run)

    def test_model_can_stop_when_no_useful_followup_tool_exists(self):
        async def run(tools):
            model = FakeChatModel([
                tool_call("search_project_docs", {"query": "unrelated detail"}, "search-1"),
                "INSUFFICIENT",
                "资料中没有这项信息，暂时无法确认。",
            ])
            graph = build_graph(model, tools=tools)
            result = await graph.ainvoke({
                "messages": [HumanMessage("这个项目没记录的细节是什么？")],
                "steps": [],
            })
            self.assertEqual(result["answer"], "资料中没有这项信息，暂时无法确认。")
            self.assertEqual(result["retrieval_round"], 1)
            self.assertEqual(result["messages"][-1].content, result["answer"])

        self.with_mcp_tools(run)

    def test_denied_file_read_is_not_reported_as_project_evidence(self):
        async def run(tools):
            model = FakeChatModel([
                tool_call("read_project_doc", {"doc_id": "../.env"}, "denied-read"),
                "INSUFFICIENT",
                "当前项目资料不足，无法读取该文件。",
            ])
            graph = build_graph(model, tools=tools)
            result = await graph.ainvoke({
                "messages": [HumanMessage("请读取配置")],
                "steps": [],
            })
            self.assertIn("读取被拒绝", result["tool_results"][0]["content"])
            self.assertEqual(result["tool_results"][0]["file_paths"], [])

        self.with_mcp_tools(run)

    def test_insufficient_evidence_stops_after_four_tool_rounds(self):
        async def run(tools):
            model = FakeChatModel([
                tool_call("search_project_docs", {"query": "checkpoint"}, "search-1"),
                "INSUFFICIENT",
                tool_call("search_project_docs", {"query": "SQLite"}, "search-2"),
                "INSUFFICIENT",
                tool_call("search_project_docs", {"query": "thread_id"}, "search-3"),
                "INSUFFICIENT",
                tool_call("read_project_doc", {"doc_id": "README.md"}, "read-4"),
                "INSUFFICIENT",
                "现有项目资料不足以回答更具体的实现细节。",
            ])
            graph = build_graph(model, tools=tools)
            result = await graph.ainvoke({
                "messages": [HumanMessage("未在资料中说明的细节是什么？")],
                "steps": [],
            })
            self.assertEqual(result["retrieval_round"], 4)
            self.assertEqual(len(result["tool_results"]), 4)
            self.assertEqual(result["answer"], "现有项目资料不足以回答更具体的实现细节。")
            self.assertEqual(result["final_answer_attempts"], 1)
            self.assertEqual([message.type for message in model.calls[-1]], ["system", "human"])
            self.assertEqual(model.responses, [])

        self.with_mcp_tools(run)

    def test_sufficient_evidence_at_third_round_stops_before_limit(self):
        async def run(tools):
            model = FakeChatModel([
                tool_call("search_project_docs", {"query": "checkpoint"}, "search-1"), "INSUFFICIENT",
                tool_call("search_project_docs", {"query": "SQLite"}, "search-2"), "INSUFFICIENT",
                tool_call("read_project_doc", {"doc_id": "README.md"}, "read-3"), "SUFFICIENT",
                "Checkpoints store graph state by thread_id.",
                "must remain unused",
            ])
            result = await build_graph(model, tools=tools).ainvoke({
                "messages": [HumanMessage("checkpoint 保存什么？")],
            })
            self.assertEqual(result["retrieval_round"], 3)
            self.assertEqual(len(result["tool_results"]), 3)
            self.assertEqual(result["evidence_assessment"], "sufficient")
            self.assertEqual(result["final_answer_attempts"], 1)
            self.assertEqual(result["answer"], "Checkpoints store graph state by thread_id.")
            self.assertEqual(model.responses, ["must remain unused"])

        self.with_mcp_tools(run)

    def test_ten_rounds_complete_with_twenty_message_history_and_paired_tools(self):
        async def run(tools):
            responses = []
            for number in range(10):
                responses.extend([
                    AIMessage(content="", tool_calls=[
                        {"name": "search_project_docs", "args": {"query": "checkpoint"}, "id": f"search-{number}"},
                        {"name": "read_project_doc", "args": {"doc_id": "README.md"}, "id": f"read-{number}"},
                    ]),
                    "INSUFFICIENT",
                ])
            model = FakeChatModel([*responses, "现有证据不足，无法确定。", "must remain unused"])
            planning_windows = []

            async def invoke(runnable, messages, *, node):
                if node in {"analyze", "plan_followup"}:
                    history = messages[1:-1] if node == "plan_followup" else messages[1:]
                    self.assertLessEqual(len(history), 20)
                    pending = set()
                    for message in history:
                        if isinstance(message, AIMessage):
                            self.assertEqual(pending, set())
                            pending = {call["id"] for call in message.tool_calls}
                        elif isinstance(message, ToolMessage):
                            self.assertIn(message.tool_call_id, pending)
                            pending.remove(message.tool_call_id)
                        else:
                            self.assertEqual(pending, set())
                    self.assertEqual(pending, set())
                    planning_windows.append(len(history))
                return await runnable.ainvoke(messages)

            result = await build_graph(model, tools=tools, max_retrieval_rounds=10,
                                       model_invoker=invoke).ainvoke({"messages": [HumanMessage("未记录的细节？")]})
            self.assertEqual(result["retrieval_round"], 10)
            self.assertEqual(len(result["tool_results"]), 20)
            self.assertEqual(result["answer"], "现有证据不足，无法确定。")
            self.assertEqual(result["final_answer_attempts"], 1)
            self.assertEqual(len(planning_windows), 10)
            self.assertGreater(max(planning_windows), 12)
            self.assertEqual(model.responses, ["must remain unused"])

        self.with_mcp_tools(run)

    def test_configured_two_round_limit_is_independent_of_four_round_default(self):
        async def run(tools):
            for limit in (2, 4):
                with self.subTest(limit=limit):
                    responses = []
                    for number in range(limit):
                        responses.extend([
                            tool_call("search_project_docs", {"query": "checkpoint"}, f"search-{number}"),
                            "INSUFFICIENT",
                        ])
                    model = FakeChatModel([*responses, "现有证据不足，无法确定。", "must remain unused"])
                    result = await build_graph(model, tools=tools, max_retrieval_rounds=limit).ainvoke({
                        "messages": [HumanMessage("未记录的细节？")],
                    })
                    self.assertEqual(result["retrieval_round"], limit)
                    self.assertEqual(result["final_answer_attempts"], 1)
                    self.assertEqual(result["answer"], "现有证据不足，无法确定。")
                    self.assertEqual(model.responses, ["must remain unused"])
            for invalid in (0, -1, True, 2.5):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    build_graph(FakeChatModel([]), tools=tools, max_retrieval_rounds=invalid)

        self.with_mcp_tools(run)

    def test_sufficient_evidence_final_answer_uses_clean_input_and_disables_tools(self):
        async def run(tools):
            model = FakeChatModel([
                tool_call("search_project_docs", {"query": "checkpoint"}, "search-1"),
                "SUFFICIENT", "Checkpoints store state.",
            ])
            result = await build_graph(model, tools=tools).ainvoke({
                "messages": [HumanMessage("checkpoint 保存什么？")],
            })
            final_messages = model.calls[-1]
            self.assertEqual([message.type for message in final_messages], ["system", "human"])
            self.assertEqual(model.bound_options, [{"tool_choice": "none"}])
            self.assertEqual(final_messages[-1].content.count('"tool_results"'), 1)
            self.assertIn("禁止调用工具", final_messages[0].content)
            self.assertEqual(result["final_answer_attempts"], 1)
            self.assertEqual(result["final_answer_issues"], [])
            self.assertEqual(result["retrieval_round"], 1)

        self.with_mcp_tools(run)

    def test_invalid_final_outputs_are_corrected_once_without_executing_tools(self):
        bad_outputs = (
            (AIMessage(content=""), "empty_text"),
            (tool_call("search_project_docs", {"query": "DO_NOT_EXECUTE"}, "bad-final"), "tool_calls"),
            (AIMessage(content="Unusable", tool_calls=[{
                "name": "read_project_doc", "args": {"doc_id": "README.md"}, "id": "unexpected",
            }]), "tool_calls"),
            (AIMessage(content="]<]minimax[>[<tool_call>DO_NOT_EXECUTE</tool_call>"), "tool_protocol"),
            (AIMessage(content="<invoke name=\"search_project_docs\">bad</invoke>"), "tool_protocol"),
            (AIMessage(content="", invalid_tool_calls=[{
                "name": "search_project_docs", "args": "{", "id": "broken", "error": "invalid JSON",
            }]), "tool_calls"),
        )

        async def run(tools):
            for bad_response, expected_issue in bad_outputs:
                with self.subTest(issue=expected_issue, content=bad_response.content):
                    nodes = []

                    async def invoke(model, messages, *, node):
                        nodes.append(node)
                        return await model.ainvoke(messages)

                    model = FakeChatModel([
                        tool_call("search_project_docs", {"query": "checkpoint"}, "search-1"),
                        "SUFFICIENT", bad_response, "Checkpoints store state.",
                    ])
                    result = await build_graph(model, tools=tools, model_invoker=invoke).ainvoke({
                        "messages": [HumanMessage("checkpoint 保存什么？")],
                    })
                    self.assertEqual(result["answer"], "Checkpoints store state.")
                    self.assertEqual(result["final_answer_attempts"], 2)
                    self.assertEqual(result["final_answer_issues"], [expected_issue])
                    self.assertEqual(len(result["tool_results"]), 1)
                    self.assertEqual(nodes[-2:], ["final_answer", "final_answer_correction"])
                    self.assertEqual(len(model.calls), 4)
                    self.assertEqual([item.type for item in model.calls[-1]], ["system", "human"])
                    self.assertNotIn("DO_NOT_EXECUTE", str([item.content for item in model.calls[-1]]))

        self.with_mcp_tools(run)

    def test_retrieval_limit_still_ends_with_answer_after_one_correction(self):
        async def run(tools):
            model = FakeChatModel([
                tool_call("search_project_docs", {"query": "checkpoint"}, "search-1"), "INSUFFICIENT",
                tool_call("search_project_docs", {"query": "SQLite"}, "search-2"), "INSUFFICIENT",
                tool_call("search_project_docs", {"query": "thread_id"}, "search-3"), "INSUFFICIENT",
                tool_call("read_project_doc", {"doc_id": "README.md"}, "read-4"), "INSUFFICIENT",
                tool_call("search_project_docs", {"query": "DO_NOT_EXECUTE"}, "bad-final"),
                "现有证据不足，无法确定该细节。",
            ])
            result = await build_graph(model, tools=tools).ainvoke({
                "messages": [HumanMessage("未记录的实现细节是什么？")],
            })
            self.assertEqual(result["retrieval_round"], 4)
            self.assertEqual(len(result["tool_results"]), 4)
            self.assertEqual(result["final_answer_attempts"], 2)
            self.assertIn("不足", result["answer"])
            self.assertIn("不足", model.calls[-1][0].content)
            self.assertEqual(model.responses, [])

        self.with_mcp_tools(run)

    def test_final_answer_correction_is_bounded_and_retains_failure_reasons(self):
        async def run(tools):
            model = FakeChatModel([
                tool_call("search_project_docs", {"query": "checkpoint"}, "search-1"), "SUFFICIENT",
                AIMessage(content=""), AIMessage(content="<tool_call>bad</tool_call>"), "must remain unused",
            ])
            with self.assertRaisesRegex(ValueError, "最终回答") as raised:
                await build_graph(model, tools=tools).ainvoke({"messages": [HumanMessage("checkpoint？")]})
            self.assertEqual(raised.exception.issues, ["empty_text", "tool_protocol"])
            self.assertEqual(raised.exception.attempts, 2)
            self.assertEqual(len(model.calls), 4)
            self.assertEqual(model.responses, ["must remain unused"])

        self.with_mcp_tools(run)

    def test_sqlite_checkpoint_continues_same_thread_history(self):
        async def run(tools):
            with tempfile.TemporaryDirectory() as directory:
                database = str(Path(directory) / "checkpoints.sqlite")
                model = FakeChatModel(["first", "second"])
                async with AsyncSqliteSaver.from_conn_string(database) as saver:
                    graph = build_graph(model, tools=tools, checkpointer=saver)
                    config = {"configurable": {"thread_id": "alice"}}
                    await graph.ainvoke({"messages": [HumanMessage("first question")], "steps": []}, config)
                    state = await graph.ainvoke({"messages": [HumanMessage("follow-up")], "steps": []}, config)
                self.assertEqual(state["answer"], "second")
                prompt_messages = model.calls[1]
                self.assertTrue(any(getattr(item, "content", "") == "first question" for item in prompt_messages))
                self.assertTrue(any(getattr(item, "content", "") == "first" for item in prompt_messages))

        self.with_mcp_tools(run)

    def test_memory_store_still_supports_fake_embedder(self):
        class FakeEmbedder:
            def encode(self, texts, *, is_query=False):
                return np.ones((len(texts), 2), dtype="float32")

        with tempfile.TemporaryDirectory() as directory:
            with LongTermMemoryStore(Path(directory) / "memory.sqlite", FakeEmbedder()) as store:
                self.assertEqual(store.save_candidates("alice", "thread", ["喜欢实践"]), 1)
                self.assertEqual(store.search("alice", "实践")[0]["content"], "喜欢实践")

    def test_embedding_outage_skips_memory_retrieval_instead_of_failing_the_turn(self):
        class FlakyEmbedder:
            model_name = "fake:flaky"
            down = False

            def encode(self, texts, *, is_query=False):
                if self.down:
                    raise RuntimeError("硅基流动请求失败（ConnectError），请检查网络。")
                return np.ones((len(texts), 2), dtype="float32")

        async def run(tools):
            with tempfile.TemporaryDirectory() as directory:
                embedder = FlakyEmbedder()
                with LongTermMemoryStore(Path(directory) / "memory.sqlite", embedder) as store:
                    store.add_memory("alice", "用户喜欢动手实践")
                    embedder.down = True
                    model = FakeChatModel(["照常回答。", "NONE"])
                    graph = build_graph(model, tools=tools, memory_store=store, user_id="alice",
                                        guarantee_output=True)
                    result = await graph.ainvoke({"messages": [HumanMessage("你好")], "steps": []})
                    self.assertEqual(result["answer"], "照常回答。")
                    self.assertIn("retrieve_memory(skip)", result["steps"])
                    self.assertEqual(result["retrieved_memories"], [])

                    strict = build_graph(FakeChatModel(["x"]), tools=tools, memory_store=store, user_id="alice")
                    with self.assertRaises(RuntimeError):
                        await strict.ainvoke({"messages": [HumanMessage("你好")], "steps": []})

        self.with_mcp_tools(run)

    def test_long_term_memory_is_isolated_between_projects_of_the_same_user(self):
        class FakeEmbedder:
            def encode(self, texts, *, is_query=False):
                return np.ones((len(texts), 2), dtype="float32")

        with tempfile.TemporaryDirectory() as directory:
            with LongTermMemoryStore(Path(directory) / "memory.sqlite", FakeEmbedder()) as store:
                store.save_candidates(
                    "alice", "thread-a", ["项目甲使用 FastAPI"], workspace_id="workspace-a"
                )
                self.assertEqual(
                    store.search("alice", "项目甲", workspace_id="workspace-a")[0]["content"],
                    "项目甲使用 FastAPI",
                )
                self.assertEqual(
                    store.search("alice", "项目甲", workspace_id="workspace-b"), []
                )

    def test_local_memory_context_and_incremental_summary_are_preserved(self):
        class FakeEmbedder:
            def encode(self, texts, *, is_query=False):
                return np.tile([1.0, 0.0], (len(texts), 1)).astype("float32")

        async def scenario(tools, store):
            model = FakeChatModel([
                "第一轮回答", "NONE",
                "第二轮回答", "累计摘要", "NONE",
            ])
            with tempfile.TemporaryDirectory() as checkpoint_dir:
                async with AsyncSqliteSaver.from_conn_string(
                    str(Path(checkpoint_dir) / "checkpoints.sqlite")
                ) as saver:
                    graph = build_graph(
                        model,
                        tools=tools,
                        checkpointer=saver,
                        memory_store=store,
                        user_id="alice",
                        summary_trigger_messages=2,
                        summary_recent_messages=2,
                    )
                    config = {"configurable": {"thread_id": "summary"}}
                    for question in ("第一问", "第二问"):
                        state = await graph.ainvoke(
                            {"messages": [HumanMessage(question)], "steps": []},
                            config,
                        )
            self.assertEqual(state["conversation_summary"], "累计摘要")
            self.assertEqual(state["summary_message_count"], 2)
            self.assertEqual(state["retrieved_memories"][0]["content"], "用户喜欢动手实践")
            first_system_prompt = model.calls[0][0].content
            self.assertIn("用户喜欢动手实践", first_system_prompt)
            summary_prompts = [call[0].content for call in model.calls if "新增待归纳消息" in call[0].content]
            self.assertEqual(len(summary_prompts), 1)
            self.assertIn("第一问", summary_prompts[0])
            self.assertIn("第一轮回答", summary_prompts[0])
            self.assertNotIn("第二问", summary_prompts[0])

        async def with_store(tools):
            with tempfile.TemporaryDirectory() as directory:
                with LongTermMemoryStore(Path(directory) / "memory.sqlite", FakeEmbedder()) as store:
                    store.save_candidates("alice", "older-thread", ["用户喜欢动手实践"])
                    await scenario(tools, store)

        self.with_mcp_tools(with_store)

    def test_extracted_user_memory_is_saved_to_the_local_store(self):
        class FakeEmbedder:
            def encode(self, texts, *, is_query=False):
                return np.tile([1.0, 0.0], (len(texts), 1)).astype("float32")

        async def run(tools):
            with tempfile.TemporaryDirectory() as directory:
                with LongTermMemoryStore(Path(directory) / "memory.sqlite", FakeEmbedder()) as store:
                    model = FakeChatModel(["我会用动手实践学习。", '["用户喜欢动手实践"]'])
                    graph = build_graph(model, tools=tools, memory_store=store, user_id="alice")
                    result = await graph.ainvoke({
                        "messages": [HumanMessage("我喜欢动手实践学习。")],
                        "steps": [],
                        "thread_id": "alice-chat",
                    })
                    self.assertEqual(result["memory_candidates"], ["用户喜欢动手实践"])
                    self.assertEqual(
                        store.search("alice", "动手实践")[0]["content"],
                        "用户喜欢动手实践",
                    )

        self.with_mcp_tools(run)

    def test_one_compiled_graph_uses_authenticated_user_context_per_run(self):
        class RecordingMemoryStore:
            def __init__(self):
                self.search_users = []
                self.saved_users = []

            def search(self, user_id, query):
                self.search_users.append(user_id)
                return []

            def save_candidates(self, user_id, thread_id, candidates):
                self.saved_users.append((user_id, thread_id, list(candidates)))
                return len(candidates)

        async def run(tools):
            model = FakeChatModel([
                "Alice answer", "MEMORY: Alice preference",
                "Bob answer", "MEMORY: Bob preference",
            ])
            store = RecordingMemoryStore()
            graph = build_graph(model, tools=tools, memory_store=store, user_id="fallback")
            for user_id, thread_id, question in (
                ("alice-id", "alice-thread", "Alice question"),
                ("bob-id", "bob-thread", "Bob question"),
            ):
                await graph.ainvoke(
                    {
                        "messages": [HumanMessage(question)],
                        "steps": [],
                        "thread_id": thread_id,
                    },
                    context={"user_id": user_id},
                )
            self.assertEqual(store.search_users, ["alice-id", "bob-id"])
            self.assertEqual(
                [user for user, _, _ in store.saved_users],
                ["alice-id", "bob-id"],
            )

        self.with_mcp_tools(run)

    def test_graph_scopes_memory_reads_and_writes_to_the_verified_workspace(self):
        class RecordingMemoryStore:
            def __init__(self):
                self.search_scopes = []
                self.saved_scopes = []

            def search(self, user_id, query, *, workspace_id="legacy"):
                self.search_scopes.append((user_id, workspace_id))
                return []

            def save_candidates(self, user_id, thread_id, candidates, *, workspace_id="legacy"):
                self.saved_scopes.append((user_id, thread_id, workspace_id))
                return len(candidates)

        async def run(tools):
            model = FakeChatModel([
                "Answer A", "MEMORY: project A fact",
                "Answer B", "MEMORY: project B fact",
            ])
            store = RecordingMemoryStore()
            graph = build_graph(model, tools=tools, memory_store=store)
            for workspace_id, thread_id in (("workspace-a", "thread-a"), ("workspace-b", "thread-b")):
                await graph.ainvoke(
                    {"messages": [HumanMessage("记住这个项目事实")], "thread_id": thread_id},
                    context={"user_id": "alice", "workspace_id": workspace_id},
                )
            self.assertEqual(
                store.search_scopes,
                [("alice", "workspace-a"), ("alice", "workspace-b")],
            )
            self.assertEqual(
                store.saved_scopes,
                [
                    ("alice", "thread-a", "workspace-a"),
                    ("alice", "thread-b", "workspace-b"),
                ],
            )

        self.with_mcp_tools(run)

    def test_relative_paths_are_based_on_project(self):
        self.assertEqual(project_path("models/embeddings"), PROJECT_ROOT / "models/embeddings")

    def test_memory_candidate_parser_accepts_supported_formats(self):
        from llm_demo import _parse_memory_candidates

        self.assertEqual(
            _parse_memory_candidates("以下是分析：\nMEMORY: 喜欢实践\n记忆：正在学 Python\n无新增记忆"),
            ["喜欢实践", "正在学 Python"],
        )
        self.assertEqual(_parse_memory_candidates("NONE"), [])
        self.assertEqual(_parse_memory_candidates('["喜欢实践"]'), ["喜欢实践"])


if __name__ == "__main__":
    unittest.main()
