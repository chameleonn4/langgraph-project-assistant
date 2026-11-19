# 文件用途：记录 SWE-QA-Pro 每次模型请求和响应的诊断信息。
"""Per-case model diagnostics for evaluation, without changing model outputs."""

from __future__ import annotations

import json
import threading
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llm_demo import _has_tool_protocol, _message_text


ACTIVE_REQUEST: ContextVar[dict | None] = ContextVar("swe_qa_model_request", default=None)
def has_tool_protocol(text: str) -> bool:
    return _has_tool_protocol(text)


def response_diagnosis(response: Any, raw: dict | None, node: str) -> dict:
    """Name the observed boundary failure; never invent an upstream cause."""

    raw = raw or {}
    choice = (raw.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    text = _message_text(response)
    finish = choice.get("finish_reason") or getattr(response, "response_metadata", {}).get("finish_reason")
    calls = message.get("tool_calls") or getattr(response, "tool_calls", [])
    reason = "none"
    if node in {"final_answer", "final_answer_correction"}:
        if has_tool_protocol(text):
            reason = "raw_tool_protocol_in_content"
        elif text and (calls or getattr(response, "invalid_tool_calls", [])
                       or finish in {"tool_calls", "function_call"}):
            reason = "unexpected_tool_calls_with_text"
        elif not text:
            if calls or getattr(response, "invalid_tool_calls", []) or finish in {"tool_calls", "function_call"}:
                reason = "empty_text_with_structured_tool_calls"
            elif finish == "length":
                reason = "empty_text_with_length_finish"
            elif message.get("refusal"):
                reason = "empty_text_with_refusal"
            elif message.get("reasoning_content") or message.get("reasoning"):
                reason = "empty_text_with_reasoning_only"
            elif message.get("content"):
                reason = "raw_content_not_extracted_as_text"
            else:
                reason = "empty_text_without_explanation"
    return {
        "node": node,
        "observed_cause": reason,
        "finish_reason": finish,
        "raw_response_available": bool(raw),
        "raw_content": message.get("content"),
        "raw_tool_calls": message.get("tool_calls"),
        "normalized_tool_calls": getattr(response, "tool_calls", []),
        "invalid_tool_calls": getattr(response, "invalid_tool_calls", []),
        "normalized_text_characters": len(text),
        "api_content_has_protocol": has_tool_protocol(str(message.get("content") or "")),
        "upstream_internal_cause": "unknown; requires provider-side logs" if reason != "none" else None,
    }


async def log_http_request(request) -> None:
    context = ACTIVE_REQUEST.get()
    if context is None:
        return
    context["http_attempt"] += 1
    payload = json.loads(request.content)
    context["trace"].write("http_request", **context["identity"],
                           http_attempt=context["http_attempt"], payload=payload)


async def log_http_response(response) -> None:
    context = ACTIVE_REQUEST.get()
    if context is None:
        return
    # These evaluation requests are non-streaming. Read before LangChain parsing.
    await response.aread()
    try:
        payload = response.json()
    except ValueError:
        payload = {"non_json_body": response.text}
    context["raw_response"] = payload
    context["trace"].write(
        "http_response", **context["identity"], http_attempt=context["http_attempt"],
        http_status=response.status_code,
        request_id=response.headers.get("x-request-id") or response.headers.get("request-id"),
        payload=payload,
    )


class EvaluationTrace:
    def __init__(self):
        self._lock = threading.Lock()

    def start_case(self, path: Path, retryer, **identity) -> None:
        self.path = path
        self.retryer = retryer
        self.identity = identity
        self.diagnostics: list[dict] = []
        self.tool_events: list[dict] = []
        self.request_budget_events: list[dict] = []
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.write("case_start")

    def write(self, event: str, **data) -> None:
        record = {"event": event, "timestamp": datetime.now(timezone.utc).isoformat(),
                  **self.identity, **data}
        with self._lock, self.path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def observe_tool(self, event: dict) -> None:
        with self._lock:
            self.tool_events.append(event)
        self.write("tool_budget", **event)

    def observe_request_budget(self, event: dict) -> None:
        self.request_budget_events.append(event)
        self.write("request_budget", **event)

    async def invoke(self, runnable, messages, *, node: str):
        identity = {"node": node, "request_number": self.retryer.request_count + 1}
        context = {"trace": self, "identity": identity, "http_attempt": 0, "raw_response": None}
        token = ACTIVE_REQUEST.set(context)
        self.write("model_start", **identity,
                   messages=[item.model_dump(mode="json") for item in messages])
        first_attempt = len(self.retryer.attempt_events)
        try:
            response = await self.retryer.invoke(runnable, messages)
            diagnosis = response_diagnosis(response, context["raw_response"], node)
            diagnosis.update(identity)
            self.diagnostics.append(diagnosis)
            self.write("model_response", **identity,
                       response=response.model_dump(mode="json"), diagnosis=diagnosis)
            return response
        except Exception as exc:
            self.write("model_error", **identity, exception_type=type(exc).__name__,
                       message=str(exc), cause=repr(exc.__cause__))
            raise
        finally:
            self.write("request_attempts", **identity,
                       attempts=self.retryer.attempt_events[first_attempt:])
            ACTIVE_REQUEST.reset(token)
