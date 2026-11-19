# 文件用途：验证实验模型请求诊断记录及请求上下文隔离。
from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

import httpx
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain.mcp import MCPAdapter

from llm_demo import build_graph
from experiments.swe_qa_pro.retry import RequestRetrier
from project_docs import build_project_docs_server
from experiments.swe_qa_pro.trace import EvaluationTrace, log_http_request, log_http_response


class EvaluationTraceTests(unittest.TestCase):
    def test_final_requests_disable_tools_and_correction_preserves_raw_diagnostics(self):
        async def scenario(root):
            (root / "README.md").write_text("unique_final_evidence_marker", encoding="utf-8")
            payloads = []
            responses = [
                ({"content": None, "tool_calls": [{"id": "call-1", "type": "function", "function": {
                    "name": "search_project_docs", "arguments": '{"query":"unique_final_evidence_marker"}',
                }}]}, "tool_calls"),
                ({"content": "SUFFICIENT"}, "stop"),
                ({"content": None, "tool_calls": [{"id": "call-bad", "type": "function", "function": {
                    "name": "read_project_doc", "arguments": '{"doc_id":"README.md"}',
                }}]}, "tool_calls"),
                ({"content": "The evidence is in README.md."}, "stop"),
            ]

            def handle(request):
                payloads.append(json.loads(request.content))
                message, finish = responses.pop(0)
                return httpx.Response(200, json={
                    "id": f"response-{len(payloads)}", "model": "test-model", "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
                })

            async with httpx.AsyncClient(transport=httpx.MockTransport(handle), event_hooks={
                "request": [log_http_request], "response": [log_http_response],
            }) as client, MCPAdapter(build_project_docs_server(root, dynamic=True)) as adapter:
                model = ChatOpenAI(api_key="test-key", base_url="http://example.invalid/v1",
                                   model="test-model", max_retries=0, http_async_client=client)
                trace = EvaluationTrace()
                trace.start_case(root / "trace.jsonl", RequestRetrier(), case_id="bounded-correction")
                graph = build_graph(model, tools=await adapter.list_tools(), model_invoker=trace.invoke)
                result = await graph.ainvoke({"messages": [HumanMessage("Where is the evidence?")]})
                return result, payloads, trace

        with tempfile.TemporaryDirectory() as directory:
            result, payloads, trace = asyncio.run(scenario(Path(directory)))
            self.assertEqual(result["final_answer_issues"], ["tool_calls"])
            self.assertEqual(result["final_answer_attempts"], 2)
            self.assertEqual(len(result["tool_results"]), 1)
            self.assertEqual(len(payloads), 4)
            for payload in payloads[-2:]:
                self.assertEqual(payload["tool_choice"], "none")
                self.assertNotIn("tools", payload)
                self.assertEqual([item["role"] for item in payload["messages"]], ["system", "user"])
                self.assertEqual(payload["messages"][-1]["content"].count("unique_final_evidence_marker"), 1)
            self.assertEqual(trace.diagnostics[-2]["observed_cause"], "empty_text_with_structured_tool_calls")
            self.assertEqual(trace.diagnostics[-1]["node"], "final_answer_correction")
            self.assertEqual(trace.diagnostics[-1]["observed_cause"], "none")

    def test_raw_response_and_normalized_message_explain_final_output_anomalies(self):
        cases = (
            ({"content": None, "tool_calls": [{"id": "call-1", "type": "function", "function": {
                "name": "search_project_docs", "arguments": '{"query":"needle"}',
            }}]}, "tool_calls", "empty_text_with_structured_tool_calls"),
            ({"content": None, "reasoning_content": "hidden reasoning"}, "stop", "empty_text_with_reasoning_only"),
            ({"content": None}, "length", "empty_text_with_length_finish"),
            ({"content": None}, "stop", "empty_text_without_explanation"),
            ({"content": "]<]minimax[>[<tool_call>bad</tool_call>"}, "stop", "raw_tool_protocol_in_content"),
        )

        async def scenario(path, message, finish):
            def handle(request):
                return httpx.Response(200, headers={"x-request-id": "test-request-id"}, json={
                    "id": "test-response", "model": "test-model", "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
                })

            async with httpx.AsyncClient(transport=httpx.MockTransport(handle), event_hooks={
                "request": [log_http_request], "response": [log_http_response],
            }) as client:
                model = ChatOpenAI(api_key="test-secret-never-log", base_url="http://example.invalid/v1",
                                   model="test-model", max_retries=0, http_async_client=client)
                trace = EvaluationTrace()
                trace.start_case(path, RequestRetrier(), case_id="case-1")
                response = await trace.invoke(model, [HumanMessage("question")], node="final_answer")
                return trace, response

        with tempfile.TemporaryDirectory() as directory:
            for index, (message, finish, expected) in enumerate(cases):
                with self.subTest(expected=expected):
                    path = Path(directory) / f"{index}.jsonl"
                    trace, response = asyncio.run(scenario(path, message, finish))
                    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                    diagnosis = trace.diagnostics[0]
                    self.assertEqual(diagnosis["observed_cause"], expected)
                    self.assertEqual(diagnosis["finish_reason"], finish)
                    raw = next(row for row in rows if row["event"] == "http_response")
                    self.assertEqual(raw["payload"]["choices"][0]["message"]["content"], message["content"])
                    self.assertEqual(raw["request_id"], "test-request-id")
                    self.assertEqual(raw["http_status"], 200)
                    self.assertNotIn("test-secret-never-log", path.read_text(encoding="utf-8"))
                    self.assertEqual(response.content, message["content"] or "")


if __name__ == "__main__":
    unittest.main()
