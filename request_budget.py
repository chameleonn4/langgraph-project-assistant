# 文件用途：裁剪模型请求上下文，同时保留成对工具历史和有效证据。
"""Fit complete model requests while keeping tool history and evidence JSON valid."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Callable

from langchain_core.messages import HumanMessage, ToolMessage, convert_to_openai_messages


TRUNCATION_NOTICE = "\n[TRUNCATED: request token budget]"
DEFAULT_OUTPUT_TOKENS = 8192


@dataclass(frozen=True)
class RequestBudget:
    context_tokens: int
    token_counter: Callable[[str], int]
    output_tokens: int = DEFAULT_OUTPUT_TOKENS
    safety_margin_tokens: int = 2048
    estimate_multiplier: float = 1.1
    observer: Callable[[dict], None] | None = None

    def __post_init__(self) -> None:
        for name in ("context_tokens", "output_tokens", "safety_margin_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if self.context_tokens <= self.output_tokens + self.safety_margin_tokens:
            raise ValueError("Request budget must exceed output reserve plus safety margin.")
        if self.estimate_multiplier < 1 or not math.isfinite(self.estimate_multiplier):
            raise ValueError("estimate_multiplier must be finite and at least one.")

    def as_dict(self) -> dict:
        return {
            "context_tokens": self.context_tokens,
            "reserved_output_tokens": self.output_tokens,
            "safety_margin_tokens": self.safety_margin_tokens,
            "estimate_multiplier": self.estimate_multiplier,
            "scope": "complete request, including instructions, question, history, tool schemas and evidence",
            "packing_policy": "trim oldest evidence first; preserve question, instructions, tool call/result pairs and JSON",
            "character_limit": None,
        }

    def fit(self, runnable: Any, messages: list, *, node: str) -> list:
        fitted = [message.model_copy(deep=True) for message in messages]
        structured = []
        candidates = []
        for index, message in enumerate(fitted):
            if isinstance(message, ToolMessage) and isinstance(message.content, str):
                candidates.append((index, None, message, "content", message.content))
            elif isinstance(message, ToolMessage) and isinstance(message.content, list):
                for block in message.content:
                    if isinstance(block, dict) and isinstance(block.get("text"), str):
                        candidates.append((index, None, block, "text", block["text"]))
            elif isinstance(message, HumanMessage) and node in {
                "assess_evidence", "final_answer", "final_answer_correction",
            }:
                try:
                    payload = json.loads(message.content)
                except (TypeError, ValueError):
                    continue
                if not isinstance(payload, dict) or not isinstance(payload.get("tool_results"), list):
                    continue
                structured.append((message, payload))
                for record_index, record in enumerate(payload["tool_results"]):
                    if isinstance(record, dict) and isinstance(record.get("content"), str):
                        candidates.append((index, record_index, record, "content", record["content"]))

        options = dict(getattr(runnable, "kwargs", {}))
        options["max_tokens"] = self.output_tokens

        def estimate() -> int:
            for message, payload in structured:
                message.content = json.dumps(payload, ensure_ascii=False)
            payload = {"messages": convert_to_openai_messages(fitted), **options}
            local_tokens = self.token_counter(json.dumps(payload, ensure_ascii=False))
            return math.ceil(local_tokens * self.estimate_multiplier) + self.safety_margin_tokens

        def replace(target, field, text):
            if isinstance(target, dict):
                target[field] = text
            else:
                setattr(target, field, text)

        before = estimate()
        input_limit = self.context_tokens - self.output_tokens
        changes = []
        current = before
        for message_index, record_index, target, field, original in candidates:
            if current <= input_limit:
                break
            replace(target, field, TRUNCATION_NOTICE)
            current = estimate()
            if current <= input_limit:
                low, high = 0, len(original)
                while low < high:
                    middle = (low + high + 1) // 2
                    replace(target, field, original[:middle] + TRUNCATION_NOTICE)
                    if estimate() <= input_limit:
                        low = middle
                    else:
                        high = middle - 1
                retained = original[:low] + TRUNCATION_NOTICE
                replace(target, field, retained)
            else:
                retained = TRUNCATION_NOTICE
            if isinstance(target, dict) and field == "content":
                # IDs for omitted search blocks must not survive in the metadata.
                target["evidence_ids"] = list(dict.fromkeys(re.findall(
                    r"^\[EVIDENCE id=([0-9a-f]{16})\b", retained, re.MULTILINE,
                )))
            changes.append({"message_index": message_index, "record_index": record_index,
                            "content_field": field,
                            "original_characters": len(original),
                            "retained_characters": len(retained),
                            "original_tokens": self.token_counter(original),
                            "retained_tokens": self.token_counter(retained)})
            current = estimate()
        event = {"node": node, **self.as_dict(), "estimated_input_tokens_before": before,
                 "estimated_input_tokens": current, "max_input_tokens": input_limit,
                 "truncated": bool(changes), "changes": changes,
                 "fits": current <= input_limit}
        if self.observer:
            self.observer(event)
        if current > input_limit:
            raise ValueError("Request context window exceeded: question, instructions and tool schema exceed the budget.")
        return fitted
