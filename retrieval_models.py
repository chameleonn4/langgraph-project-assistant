# 文件用途：提供硅基流动 Embedding（bge-m3）与 Rerank（bge-reranker-v2-m3）客户端及其创建函数。
"""SiliconFlow embedding and rerank clients used by code search and long-term memory.

Code chunks, search queries and memory texts are sent to SiliconFlow; nothing is
embedded locally. A failed call degrades retrieval (BM25-only or RRF order) instead
of failing the turn.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import httpx

SILICONFLOW_BASE_URL = "https://api.siliconflow.cn/v1"
DEFAULT_SILICONFLOW_EMBEDDING_MODEL = "BAAI/bge-m3"
DEFAULT_SILICONFLOW_RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_EMBEDDING_BATCH_SIZE = 64
# bge-m3 accepts 8,192 tokens and rejects longer input with HTTP 400 instead of truncating.
MAX_EMBEDDING_INPUT_CHARS = 6_000
MAX_RERANK_DOCUMENT_CHARS = 6_000
MAX_RETRY_DELAY_SECONDS = 30.0
RETRYABLE_STATUS_CODES = frozenset({408, 409, 429, 500, 502, 503, 504})
_STATUS_HINTS = {
    400: "请求参数无效",
    401: "API Key 无效或未设置",
    402: "账户欠费",
    403: "无权调用该模型（免费模型通常需要先完成实名认证）",
    404: "接口或模型不存在，请核对 Base URL 与模型名",
    429: "触发限流，请稍后重试",
}


class RemoteModelError(RuntimeError):
    """A remote embedding or rerank request failed after bounded retries."""


class SiliconFlowClient:
    """Minimal JSON client with bounded exponential backoff for transient failures."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = SILICONFLOW_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_seconds: float = 1.0,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], Any] = time.sleep,
    ):
        if not api_key.strip():
            raise ValueError(
                "缺少硅基流动 API Key：请在 .env 中填写 SILICONFLOW_API_KEY 后重新启动。"
            )
        if not base_url.startswith(("https://", "http://")):
            raise ValueError("SILICONFLOW_BASE_URL 应为纯 URL，例如 https://api.siliconflow.cn/v1。")
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError("SILICONFLOW_MAX_RETRIES 必须是非负整数。")
        if timeout <= 0:
            raise ValueError("SILICONFLOW_TIMEOUT 必须是正数。")
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self._sleep = sleep
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key.strip()}"},
            timeout=timeout,
            transport=transport,
        )

    def _delay(self, attempt: int, retry_after: str | None) -> float:
        if retry_after:
            try:
                return min(MAX_RETRY_DELAY_SECONDS, max(0.0, float(retry_after)))
            except ValueError:
                pass
        return min(MAX_RETRY_DELAY_SECONDS, self.backoff_seconds * (2 ** attempt))

    @staticmethod
    def _describe(response: httpx.Response) -> str:
        detail = ""
        try:
            body = response.json()
            if isinstance(body, dict):
                detail = str(body.get("message") or "")
        except ValueError:
            detail = response.text
        hint = _STATUS_HINTS.get(response.status_code, "服务端返回错误")
        suffix = f"（{detail.strip()[:200]}）" if detail.strip() else ""
        return f"硅基流动 HTTP {response.status_code}：{hint}{suffix}"

    def post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.post(path, json=payload)
            except httpx.TransportError as exc:
                if attempt >= self.max_retries:
                    raise RemoteModelError(f"硅基流动请求失败（{type(exc).__name__}），请检查网络。") from exc
                self._sleep(self._delay(attempt, None))
                continue
            if response.status_code == 200:
                try:
                    data = response.json()
                except ValueError as exc:
                    raise RemoteModelError("硅基流动返回了无法解析的响应。") from exc
                if not isinstance(data, dict):
                    raise RemoteModelError("硅基流动返回了非对象响应。")
                return data
            if response.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                self._sleep(self._delay(attempt, response.headers.get("retry-after")))
                continue
            raise RemoteModelError(self._describe(response))
        raise AssertionError("SiliconFlowClient retry loop exited unexpectedly.")

    def close(self) -> None:
        self._client.close()


class SiliconFlowEmbedder:
    """OpenAI-compatible ``/embeddings`` client returning L2-normalized float32 rows."""

    def __init__(
        self,
        client: SiliconFlowClient,
        *,
        model: str = DEFAULT_SILICONFLOW_EMBEDDING_MODEL,
        batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
    ):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size 必须是正整数。")
        self.client = client
        self.model = model
        # Identity used by vector caches: vectors from different models never mix.
        self.model_name = f"siliconflow:{model}"
        self.batch_size = batch_size

    def encode(self, texts: Sequence[str], *, is_query: bool = False, batch_size: int | None = None) -> Any:
        import numpy as np

        if not texts:
            return np.zeros((0, 0), dtype="float32")
        size = self.batch_size if batch_size is None else batch_size
        if type(size) is not int or size < 1:
            raise ValueError("batch_size 必须是正整数。")
        # bge-m3 needs no query instruction, so is_query does not change the request.
        inputs = [str(text)[:MAX_EMBEDDING_INPUT_CHARS] if str(text).strip() else "(empty)" for text in texts]
        rows: list[Any] = []
        for start in range(0, len(inputs), size):
            batch = inputs[start:start + size]
            data = self.client.post("/embeddings", {"model": self.model, "input": batch})
            items = data.get("data")
            if not isinstance(items, list) or len(items) != len(batch):
                raise RemoteModelError("硅基流动 Embedding 返回的向量数量与输入不一致。")
            try:
                ordered = sorted(items, key=lambda item: int(item["index"]))
                rows.extend(np.asarray(item["embedding"], dtype="float32") for item in ordered)
            except (KeyError, TypeError, ValueError) as exc:
                raise RemoteModelError("硅基流动 Embedding 响应格式无效。") from exc
        matrix = np.vstack(rows).astype("float32")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms

    def close(self) -> None:
        self.client.close()


class SiliconFlowReranker:
    """``/rerank`` client returning one relevance score per input document, in input order."""

    def __init__(self, client: SiliconFlowClient, *, model: str = DEFAULT_SILICONFLOW_RERANK_MODEL):
        self.client = client
        self.model = model
        self.model_name = f"siliconflow:{model}"

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        scores = [0.0] * len(documents)
        sent = [
            (position, str(document)[:MAX_RERANK_DOCUMENT_CHARS])
            for position, document in enumerate(documents)
            if str(document).strip()
        ]
        if not sent or not query.strip():
            return scores
        data = self.client.post("/rerank", {
            "model": self.model,
            "query": query,
            "documents": [text for _, text in sent],
            "top_n": len(sent),
            "return_documents": False,
        })
        results = data.get("results")
        if not isinstance(results, list):
            raise RemoteModelError("硅基流动 Rerank 响应缺少 results。")
        for item in results:
            try:
                index = int(item["index"])
                value = float(item["relevance_score"])
            except (KeyError, TypeError, ValueError) as exc:
                raise RemoteModelError("硅基流动 Rerank 响应格式无效。") from exc
            if 0 <= index < len(sent):
                scores[sent[index][0]] = value
        return scores

    def close(self) -> None:
        self.client.close()


@dataclass
class RetrievalModels:
    """The embedder and reranker for one process, plus the HTTP client they share."""

    embedder: Any
    reranker: Any | None
    _clients: list[SiliconFlowClient] = field(default_factory=list, repr=False)

    def describe(self) -> str:
        embedder_name = str(getattr(self.embedder, "model_name", "custom"))
        reranker_name = str(getattr(self.reranker, "model_name", "未启用")) if self.reranker else "未启用"
        return f"Embedding：{embedder_name}；Rerank：{reranker_name}"

    def close(self) -> None:
        for client in self._clients:
            client.close()
        self._clients.clear()


def _setting(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def create_siliconflow_client(*, transport: httpx.BaseTransport | None = None) -> SiliconFlowClient:
    try:
        timeout = float(_setting("SILICONFLOW_TIMEOUT", str(DEFAULT_TIMEOUT_SECONDS)))
        max_retries = int(_setting("SILICONFLOW_MAX_RETRIES", str(DEFAULT_MAX_RETRIES)))
    except ValueError as exc:
        raise ValueError("SILICONFLOW_TIMEOUT 必须是数字，SILICONFLOW_MAX_RETRIES 必须是整数。") from exc
    return SiliconFlowClient(
        _setting("SILICONFLOW_API_KEY"),
        base_url=_setting("SILICONFLOW_BASE_URL", SILICONFLOW_BASE_URL) or SILICONFLOW_BASE_URL,
        timeout=timeout,
        max_retries=max_retries,
        transport=transport,
    )


def create_retrieval_models(*, transport: httpx.BaseTransport | None = None) -> RetrievalModels:
    """Build the SiliconFlow embedder and reranker; both share one HTTP connection pool."""

    client = create_siliconflow_client(transport=transport)
    return RetrievalModels(
        embedder=SiliconFlowEmbedder(
            client,
            model=_setting("SILICONFLOW_EMBEDDING_MODEL") or DEFAULT_SILICONFLOW_EMBEDDING_MODEL,
        ),
        reranker=SiliconFlowReranker(
            client,
            model=_setting("SILICONFLOW_RERANK_MODEL") or DEFAULT_SILICONFLOW_RERANK_MODEL,
        ),
        _clients=[client],
    )
