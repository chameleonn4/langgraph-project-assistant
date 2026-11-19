# 文件用途：验证模型请求预算及工具消息历史的完整保留。
from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from request_budget import RequestBudget, TRUNCATION_NOTICE


class RequestBudgetTests(unittest.TestCase):
    def budget(self, events):
        return RequestBudget(5000, len, output_tokens=500, safety_margin_tokens=100,
                             estimate_multiplier=1, observer=events.append)

    def test_accumulated_evidence_fits_without_changing_question_or_state(self):
        records = [{"name": "search_project_docs", "content": (
            f"[EVIDENCE id={i:016x} path=a.py lines=1-2]\n" + "large evidence " * 1200),
            "evidence_ids": [f"{i:016x}"]} for i in range(3)]
        data = {"question": "Keep the question exactly", "tool_results": records}
        messages = [SystemMessage("Keep instructions"), HumanMessage(json.dumps(data))]
        original = messages[-1].content
        events = []
        fitted = self.budget(events).fit(SimpleNamespace(kwargs={}), messages, node="final_answer")
        result = json.loads(fitted[-1].content)
        self.assertEqual(result["question"], data["question"])
        self.assertEqual(fitted[0].content, "Keep instructions")
        self.assertEqual(messages[-1].content, original)
        self.assertEqual(len(result["tool_results"]), 3)
        self.assertEqual(result["tool_results"][0]["content"], TRUNCATION_NOTICE)
        self.assertEqual(result["tool_results"][0]["evidence_ids"], [])
        self.assertTrue(events[-1]["fits"])
        self.assertLessEqual(events[-1]["estimated_input_tokens"] + 500, 5000)
        self.assertTrue(events[-1]["truncated"])

    def test_tool_schema_is_counted_and_history_pairs_survive(self):
        call = AIMessage(content="", tool_calls=[{"id": "pair", "name": "read_project_doc", "args": {}}])
        messages = [SystemMessage("Instructions"), call,
                    ToolMessage(content="evidence "*3000, tool_call_id="pair"),
                    HumanMessage("Original question")]
        options = {"tools": [{"type": "function", "function": {"name": "read_project_doc",
                   "description": "schema description "*70}}]}
        events = []
        fitted = self.budget(events).fit(SimpleNamespace(kwargs=options), messages, node="plan_followup")
        self.assertEqual(len(fitted), len(messages))
        self.assertEqual(fitted[1].tool_calls[0]["id"], fitted[2].tool_call_id)
        self.assertEqual(fitted[-1].content, messages[-1].content)
        without_schema = []
        self.budget(without_schema).fit(SimpleNamespace(kwargs={}), messages, node="plan_followup")
        self.assertLess(len(fitted[2].content), without_schema[0]["changes"][0]["retained_characters"])
        self.assertLessEqual(events[0]["estimated_input_tokens"]+500, 5000)

    def test_small_request_unchanged_and_oversized_question_fails_before_call(self):
        messages = [SystemMessage("small"), HumanMessage("question")]
        events = []
        self.assertEqual(self.budget(events).fit(SimpleNamespace(kwargs={}), messages, node="analyze"), messages)
        self.assertFalse(events[0]["truncated"])
        with self.assertRaisesRegex(ValueError, "context window exceeded"):
            self.budget([]).fit(SimpleNamespace(kwargs={}), [HumanMessage("Q"*6000)], node="analyze")

    def test_real_mcp_text_block_history_is_trimmed_with_pairing_intact(self):
        call = AIMessage(content="", tool_calls=[{"id": "mcp", "name": "search_project_docs", "args": {}}])
        original = [{"type": "text", "text": "old evidence "*3000},
                    {"type": "text", "text": "new evidence "*2000}]
        tool = ToolMessage(content=original, tool_call_id="mcp")
        events = []
        messages = [SystemMessage("instructions"), call, tool, HumanMessage("question")]
        fitted = self.budget(events).fit(SimpleNamespace(kwargs={}), messages, node="plan_followup")
        self.assertTrue(events[-1]["fits"])
        self.assertTrue(events[-1]["truncated"])
        self.assertEqual(fitted[2].tool_call_id, fitted[1].tool_calls[0]["id"])
        self.assertEqual(fitted[2].content[0]["text"], TRUNCATION_NOTICE)
        self.assertEqual(tool.content, original)
        self.assertLessEqual(events[-1]["estimated_input_tokens"]+500, 5000)

    def test_invalid_budget_reserve_rejected(self):
        with self.assertRaises(ValueError):
            RequestBudget(1000, len, output_tokens=900, safety_margin_tokens=200)


if __name__ == "__main__":
    unittest.main()
