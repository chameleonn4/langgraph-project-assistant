# 文件用途：验证模型请求错误分类及暂时失败重试策略。
from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from experiments.swe_qa_pro.retry import (
    DEFAULT_RETRY_POLICY,
    FailureClassification,
    ModelRequestFailure,
    RequestRetrier,
    RetryPolicy,
    classify_model_error,
)


class FakeStatusError(Exception):
    def __init__(self, status_code: int, body=None):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code
        self.body = body
        self.response = SimpleNamespace(
            status_code=status_code,
            headers={"Retry-After": "60"},
        )


class FlakyRunnable:
    def __init__(self, failures: list[Exception]):
        self.failures = list(failures)
        self.call_count = 0

    async def ainvoke(self, messages, config=None):
        self.call_count += 1
        if self.failures:
            raise self.failures.pop(0)
        return {"messages": messages, "config": config}


class ResponseOnlyStatusError(Exception):
    def __init__(self, status_code: int):
        super().__init__(f"HTTP {status_code}")
        self.response = SimpleNamespace(status_code=status_code, headers={})


class TimeoutNamedError(RuntimeError):
    pass


class ModelRetryTests(unittest.TestCase):
    def test_timing_separates_failed_attempt_success_and_actual_backoff(self):
        elapsed = [0.0]

        async def sleep(seconds):
            elapsed[0] += seconds + 0.25

        class TimedModel:
            calls = 0

            async def ainvoke(self, messages):
                self.calls += 1
                elapsed[0] += 2 if self.calls == 1 else 3
                if self.calls == 1:
                    raise TimeoutError("timeout")
                return messages

        retrier = RequestRetrier(sleep=sleep, clock=lambda: elapsed[0])
        asyncio.run(retrier.invoke(TimedModel(), ["prompt"]))
        self.assertEqual(retrier.failed_attempt_seconds, 2)
        self.assertEqual(retrier.backoff_seconds, 10.25)
        self.assertEqual([item["duration_seconds"] for item in retrier.attempt_events], [2, 3])
        self.assertEqual(retrier.retry_events[0]["actual_wait_seconds"], 10.25)
        retrier.reset()
        self.assertEqual(retrier.failed_attempt_seconds + retrier.backoff_seconds, 0)
        self.assertEqual(retrier.attempt_events, [])

    def test_rate_limit_uses_fixed_ten_seconds_even_when_server_header_differs(self):
        waits = []

        async def sleep(seconds):
            waits.append(seconds)

        model = FlakyRunnable([FakeStatusError(429), FakeStatusError(429)])
        retrier = RequestRetrier(sleep=sleep)

        response = asyncio.run(retrier.invoke(model, ["prompt"]))

        self.assertEqual(response["messages"], ["prompt"])
        self.assertEqual(model.call_count, 3)
        self.assertEqual(waits, [10, 10])
        self.assertEqual(retrier.retry_count, 2)
        self.assertEqual(retrier.request_count, 1)
        self.assertEqual([event["error_class"] for event in retrier.retry_events], ["rate_limited"] * 2)
        self.assertEqual([event["request_number"] for event in retrier.retry_events], [1, 1])

    def test_context_overflow_is_terminal_and_is_not_retried(self):
        waits = AsyncMock()
        model = FlakyRunnable([FakeStatusError(
            400,
            {"error": {"code": "context_length_exceeded", "message": "too many tokens"}},
        )])
        retrier = RequestRetrier(sleep=waits)

        with self.assertRaises(ModelRequestFailure) as raised:
            asyncio.run(retrier.invoke(model, ["prompt"]))

        self.assertEqual(raised.exception.status, "context_overflow")
        self.assertEqual(raised.exception.error_class, "context_overflow")
        self.assertEqual(model.call_count, 1)
        waits.assert_not_awaited()

    def test_authentication_error_is_permanent(self):
        model = FlakyRunnable([FakeStatusError(401)])
        retrier = RequestRetrier(sleep=AsyncMock())

        with self.assertRaises(ModelRequestFailure) as raised:
            asyncio.run(retrier.invoke(model, ["prompt"]))

        self.assertEqual(raised.exception.status, "permanent_failed")
        self.assertEqual(raised.exception.error_class, "authentication")
        self.assertEqual(model.call_count, 1)
        self.assertEqual(retrier.retry_count, 0)

        failure = ModelRequestFailure(
            FailureClassification("authentication", False, 401),
            request_number=2,
            attempts=1,
            max_retries=5,
        )
        self.assertEqual(failure.status, "permanent_failed")
        self.assertEqual(failure.retry_count, 0)

    def test_provider_context_window_phrase_is_classified_as_overflow(self):
        error = FakeStatusError(400, {"error": {"message":
            "litellm.BadRequestError: invalid params, context window exceeds limit (2013)"}})
        classification = classify_model_error(error)
        self.assertEqual(classification.error_class, "context_overflow")
        self.assertFalse(classification.retryable)

    def test_http_status_categories_are_explicit(self):
        expectations = {
            408: ("request_timeout", True),
            409: ("request_conflict", True),
            400: ("invalid_request", False),
            422: ("invalid_request", False),
            499: ("invalid_request", False),
            500: ("server_error", True),
            503: ("server_error", True),
            599: ("server_error", True),
            302: ("unknown_error", False),
        }
        for status, expected in expectations.items():
            with self.subTest(status=status):
                classification = classify_model_error(FakeStatusError(status))
                self.assertEqual((classification.error_class, classification.retryable), expected)

    def test_network_timeouts_and_connections_are_retryable(self):
        for error in (
            TimeoutError("timed out"),
            ConnectionError("connection reset"),
            TimeoutNamedError("upstream unavailable"),
        ):
            with self.subTest(error=type(error).__name__):
                classification = classify_model_error(error)
                self.assertEqual(classification.error_class, "network_error")
                self.assertTrue(classification.retryable)

    def test_unrecognized_error_without_http_status_is_terminal(self):
        classification = classify_model_error(RuntimeError("unexpected response"))

        self.assertEqual(classification.error_class, "unknown_error")
        self.assertFalse(classification.retryable)

    def test_status_can_be_read_from_response_and_bool_is_not_an_http_code(self):
        self.assertEqual(classify_model_error(ResponseOnlyStatusError(429)).http_status, 429)
        boolean_status = FakeStatusError(401)
        boolean_status.status_code = True
        self.assertIsNone(classify_model_error(boolean_status).http_status)

    def test_retry_policy_rejects_invalid_bounds(self):
        self.assertEqual(RetryPolicy(max_retries=0).max_retries, 0)
        self.assertEqual(RetryPolicy(delay_seconds=1).delay_seconds, 1)
        for retries in (True, -1, 1.5):
            with self.subTest(retries=retries), self.assertRaises(ValueError):
                RetryPolicy(max_retries=retries)
        for delay in (True, 0, -0.1, "10"):
            with self.subTest(delay=delay), self.assertRaises(ValueError):
                RetryPolicy(delay_seconds=delay)

    def test_server_error_stops_after_five_retries(self):
        waits = []

        async def sleep(seconds):
            waits.append(seconds)

        model = FlakyRunnable([FakeStatusError(503) for _ in range(10)])
        retrier = RequestRetrier(sleep=sleep)

        with self.assertRaises(ModelRequestFailure) as raised:
            asyncio.run(retrier.invoke(model, ["prompt"]))

        self.assertEqual(raised.exception.status, "retry_exhausted")
        self.assertEqual(raised.exception.error_class, "server_error")
        self.assertEqual(model.call_count, 1 + DEFAULT_RETRY_POLICY.max_retries)
        self.assertEqual(waits, [10] * DEFAULT_RETRY_POLICY.max_retries)
        self.assertEqual(retrier.retry_count, DEFAULT_RETRY_POLICY.max_retries)
        self.assertEqual(raised.exception.request_number, 1)
        self.assertEqual(raised.exception.attempts, 1 + DEFAULT_RETRY_POLICY.max_retries)

    def test_request_retry_events_reset_between_cases(self):
        waits = AsyncMock()
        retrier = RequestRetrier(sleep=waits)
        transient = FlakyRunnable([FakeStatusError(429)])

        asyncio.run(retrier.invoke(transient, ["first case"]))
        self.assertEqual(retrier.retry_count, 1)
        retrier.reset()
        successful = FlakyRunnable([])
        asyncio.run(retrier.invoke(successful, ["second case"]))

        self.assertEqual(retrier.retry_count, 0)
        self.assertEqual(retrier.retry_events, [])


if __name__ == "__main__":
    unittest.main()
