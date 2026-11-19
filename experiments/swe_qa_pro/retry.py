# 文件用途：分类模型请求错误，并按固定策略重试暂时性失败。
"""Bounded retries for transient OpenAI-compatible model request failures."""

from __future__ import annotations

import asyncio
import time
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 5
    delay_seconds: float = 10

    def __post_init__(self) -> None:
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer.")
        if type(self.delay_seconds) not in (int, float) or self.delay_seconds <= 0:
            raise ValueError("delay_seconds must be positive.")

    def as_dict(self) -> dict[str, int | float]:
        return asdict(self)


DEFAULT_RETRY_POLICY = RetryPolicy()


@dataclass(frozen=True)
class FailureClassification:
    error_class: str
    retryable: bool
    http_status: int | None = None


class ModelRequestFailure(Exception):
    def __init__(
        self,
        classification: FailureClassification,
        *,
        request_number: int,
        attempts: int,
        max_retries: int,
    ):
        self.request_number = request_number
        self.error_class = classification.error_class
        self.retryable = classification.retryable
        self.http_status = classification.http_status
        self.attempts = attempts
        self.retry_count = max(0, attempts - 1)
        if self.error_class == "context_overflow":
            self.status = "context_overflow"
        elif self.retryable:
            self.status = "retry_exhausted"
        else:
            self.status = "permanent_failed"
        super().__init__(
            f"{self.error_class} after {attempts} attempt(s); "
            f"max retries={max_retries}; HTTP status={self.http_status}"
        )


def _error_text(exc: Exception) -> str:
    parts = [type(exc).__name__, str(exc)]
    for attribute in ("code", "body", "message"):
        value = getattr(exc, attribute, None)
        if value is not None:
            parts.append(str(value))
    return " ".join(parts).casefold()


def _http_status(exc: Exception) -> int | None:
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status if isinstance(status, int) and not isinstance(status, bool) else None


CONTEXT_OVERFLOW_MARKERS = (
    "context_length_exceeded",
    "maximum context length",
    "context window exceeded",
    "context window exceeds limit",
    "prompt is too long",
    "too many tokens for model",
)


def _is_context_overflow(text: str) -> bool:
    return any(marker in text for marker in CONTEXT_OVERFLOW_MARKERS)


def _classify_http_status(status: int) -> FailureClassification:
    if status in {401, 403}:
        return FailureClassification("authentication", False, status)
    if status == 429:
        return FailureClassification("rate_limited", True, status)
    if status == 408:
        return FailureClassification("request_timeout", True, status)
    if status == 409:
        return FailureClassification("request_conflict", True, status)
    if 500 <= status <= 599:
        return FailureClassification("server_error", True, status)
    if 400 <= status <= 499:
        return FailureClassification("invalid_request", False, status)
    return FailureClassification("unknown_error", False, status)


def _is_network_error(exc: Exception) -> bool:
    error_name = type(exc).__name__.casefold()
    return isinstance(exc, (TimeoutError, ConnectionError)) or any(
        marker in error_name for marker in ("timeout", "connection", "connecterror", "readerror")
    )


def classify_model_error(exc: Exception) -> FailureClassification:
    text = _error_text(exc)
    status = _http_status(exc)
    if _is_context_overflow(text):
        return FailureClassification("context_overflow", False, status)
    if status is not None:
        return _classify_http_status(status)
    if _is_network_error(exc):
        return FailureClassification("network_error", True)
    return FailureClassification("unknown_error", False, status)


def _exception_chain(exc: BaseException) -> list[dict[str, str]]:
    result = []
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        result.append({"type": type(exc).__name__, "message": str(exc)})
        exc = exc.__cause__ or exc.__context__
    return result


class RequestRetrier:
    """Retry individual model calls, keeping tool execution outside the retry."""

    def __init__(self, policy: RetryPolicy = DEFAULT_RETRY_POLICY, sleep=asyncio.sleep, clock=time.perf_counter):
        self.policy = policy
        self.sleep = sleep
        self.clock = clock
        self.reset()

    def reset(self) -> None:
        self.request_count = 0
        self.retry_count = 0
        self.retry_events: list[dict[str, Any]] = []
        self.attempt_events: list[dict[str, Any]] = []
        self.failed_attempt_seconds = 0.0
        self.backoff_seconds = 0.0

    async def invoke(self, runnable: Any, messages: Any, *, config: Any = None) -> Any:
        self.request_count += 1
        request_number = self.request_count
        for attempt in range(1, self.policy.max_retries + 2):
            started = self.clock()
            try:
                if config is None:
                    response = await runnable.ainvoke(messages)
                else:
                    response = await runnable.ainvoke(messages, config=config)
            except Exception as exc:
                duration = self.clock() - started
                self.failed_attempt_seconds += duration
                classification = classify_model_error(exc)
                self.attempt_events.append({
                    "request_number": request_number, "attempt": attempt,
                    "status": "failed", "duration_seconds": duration,
                    "exception_type": type(exc).__name__,
                    "exception_chain": _exception_chain(exc),
                    "error_class": classification.error_class,
                    "http_status": classification.http_status,
                })
                if not classification.retryable or attempt > self.policy.max_retries:
                    raise ModelRequestFailure(
                        classification,
                        request_number=request_number,
                        attempts=attempt,
                        max_retries=self.policy.max_retries,
                    ) from exc
                # Keep the delay fixed so every case in a run follows one policy.
                self.retry_count += 1
                self.retry_events.append({
                    "request_number": request_number,
                    "error_class": classification.error_class,
                    "http_status": classification.http_status,
                    "failed_attempt": attempt,
                    "wait_seconds": self.policy.delay_seconds,
                })
                wait_started = self.clock()
                await self.sleep(self.policy.delay_seconds)
                actual_wait = self.clock() - wait_started
                self.backoff_seconds += actual_wait
                self.retry_events[-1]["actual_wait_seconds"] = actual_wait
            else:
                self.attempt_events.append({
                    "request_number": request_number, "attempt": attempt,
                    "status": "succeeded", "duration_seconds": self.clock() - started,
                })
                return response

        raise AssertionError("Retry loop exited without returning or raising.")
