# 文件用途：运行、评分并配对比较 SWE-QA-Pro 检索实验。
"""Run and compare the two SWE-QA-Pro retrieval configurations."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import httpx
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.callbacks import BaseCallbackHandler
from langgraph.checkpoint.memory import MemorySaver
from langchain.mcp import MCPAdapter

from llm_demo import DEFAULT_MAX_HISTORY_MESSAGES, MAX_RETRIEVAL_ROUNDS, FinalAnswerError, _has_tool_protocol, _message_text, build_graph, create_llm
from .retry import DEFAULT_RETRY_POLICY, ModelRequestFailure, RequestRetrier, classify_model_error
from project_docs import DEFAULT_EVIDENCE_TOKENS_PER_TOOL_CALL, build_project_docs_server
from repo_search import BaselineRepositorySearch, Fts5RepositorySearch
from request_budget import DEFAULT_OUTPUT_TOKENS, RequestBudget
from .io import load_jsonl as _load_jsonl
from .trace import EvaluationTrace, log_http_request, log_http_response

SCORE_FIELDS = ("correctness", "completeness", "relevance", "clarity", "reasoning")
CITATION_PATTERN = re.compile(r"\[EVIDENCE:([0-9a-f]{16})\]", re.IGNORECASE)
MAX_EVIDENCE_TOKENS_PER_TOOL_CALL = DEFAULT_EVIDENCE_TOKENS_PER_TOOL_CALL
TRUNCATION_MARKERS = ("[TRUNCATED]", "[资料已截断]", "本轮证据预算不足以包含证据 ID。")
PROJECT_DIR = Path(__file__).resolve().parents[2]


class ModelUsageRecorder(BaseCallbackHandler):
    """Observe every chat-model response, including evidence assessment calls."""

    def __init__(self):
        self.messages: list[AIMessage] = []

    def on_llm_end(self, response, **kwargs) -> None:
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                if isinstance(message, AIMessage):
                    self.messages.append(message)

    def usage(self) -> dict[str, Any]:
        return {**_usage(self.messages), "model_call_count": len(self.messages)}


def _freeze_run_config(path: Path, config: dict[str, Any]) -> None:
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != config:
            raise ValueError(f"Run configuration changed; choose a fresh output directory: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _generation_config(llm: Any, questions_path: Path, manifest: dict[str, Any],
                       evidence_tokens: int | None = MAX_EVIDENCE_TOKENS_PER_TOOL_CALL,
                       max_retrieval_rounds: int = MAX_RETRIEVAL_ROUNDS,
                       max_history_messages: int = DEFAULT_MAX_HISTORY_MESSAGES,
                       request_context_tokens: int | None = None,
                       reserved_output_tokens: int = DEFAULT_OUTPUT_TOKENS) -> dict[str, Any]:
    modules = (
        "llm_demo.py", "project_docs.py", "repo_search.py", "request_budget.py",
        "experiments/__init__.py", "experiments/swe_qa_pro/__init__.py",
        "experiments/swe_qa_pro/prepare.py", "experiments/swe_qa_pro/runner.py",
        "experiments/swe_qa_pro/local_rag.py", "experiments/swe_qa_pro/io.py",
        "experiments/swe_qa_pro/trace.py", "experiments/swe_qa_pro/retry.py",
    )
    return {
        "model": str(getattr(llm, "model_name", "fake-model")),
        "base_url": str(getattr(llm, "openai_api_base", "fake-endpoint")),
        "temperature": getattr(llm, "temperature", None),
        "questions_sha256": _sha256_file(questions_path),
        "dataset_revision": manifest.get("dataset_revision"),
        "repositories": manifest["repositories"],
        "evidence_tokens_per_call": evidence_tokens,
        "evidence_characters_per_call": None,
        "document_character_limit": None,
        "search_snippet_character_limit": None,
        "indexed_file_size_limit_bytes": None,
        "indexed_corpus_scan_limit_bytes": None,
        "max_retrieval_rounds": max_retrieval_rounds,
        "max_history_messages": max_history_messages,
        "request_budget": RequestBudget(request_context_tokens, lambda _: 0,
                                         output_tokens=reserved_output_tokens).as_dict()
                          if request_context_tokens is not None else None,
        "primary_latency_metric": "net_latency_seconds",
        "trace_schema": 1,
        "model_retry_policy": DEFAULT_RETRY_POLICY.as_dict(),
        "code_sha256": {name: _sha256_file(PROJECT_DIR / name) for name in modules},
    }


def citation_report(answer: str, returned_evidence_ids: Iterable[str]) -> dict[str, Any]:
    cited_ids = list(dict.fromkeys(CITATION_PATTERN.findall(answer)))
    evidence_ids = set(returned_evidence_ids)
    valid_ids = [value for value in cited_ids if value in evidence_ids]
    invalid_ids = [value for value in cited_ids if value not in evidence_ids]
    return {
        "cited_ids": cited_ids,
        "valid_ids": valid_ids,
        "invalid_ids": invalid_ids,
        "all_valid": bool(cited_ids) and not invalid_ids,
    }


def score_judgment(scores: dict[str, Any]) -> dict[str, Any]:
    if set(scores) != set(SCORE_FIELDS):
        raise ValueError("Judge result must contain exactly five score fields.")
    normalized = {}
    for field in SCORE_FIELDS:
        value = scores[field]
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 10:
            raise ValueError("Each judge score must be an integer between 1 and 10.")
        normalized[field] = value
    total = sum(normalized.values())
    return {**normalized, "total": total, "mean": round(total / len(SCORE_FIELDS), 4)}


def paired_comparison(
    baseline_rows: Iterable[dict[str, Any]],
    treatment_rows: Iterable[dict[str, Any]],
    *,
    bootstrap_samples: int = 10_000,
    seed: int = 2026,
) -> dict[str, Any]:
    baseline = _scored_by_case(baseline_rows)
    treatment = _scored_by_case(treatment_rows)
    matched = sorted(baseline.keys() & treatment.keys())
    if not matched:
        raise ValueError("No matched scored cases are available for comparison.")
    _validate_paired_cases(matched, baseline, treatment)
    deltas = {
        case_id: treatment[case_id]["total_score"] - baseline[case_id]["total_score"]
        for case_id in matched
    }
    wins = sum(value > 0 for value in deltas.values())
    ties = sum(value == 0 for value in deltas.values())
    losses = sum(value < 0 for value in deltas.values())
    repo_values: dict[str, list[float]] = defaultdict(list)
    for case_id in matched:
        repo_values[treatment[case_id]["repo"]].append(deltas[case_id])
    repo_deltas = [statistics.mean(values) for values in repo_values.values()]
    interval = _bootstrap_mean_interval(repo_deltas, bootstrap_samples, seed)
    return {
        "matched_cases": len(matched),
        "baseline_only_cases": len(baseline.keys() - treatment.keys()),
        "treatment_only_cases": len(treatment.keys() - baseline.keys()),
        "mean_delta": round(statistics.mean(deltas.values()), 4),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "repo_cluster_bootstrap_95_ci": [round(interval[0], 4), round(interval[1], 4)],
        "per_case_delta": deltas,
    }


def _validate_paired_cases(
    case_ids: list[str],
    baseline: dict[str, dict[str, Any]],
    treatment: dict[str, dict[str, Any]],
) -> None:
    if _generation_config_count(case_ids, baseline, treatment) > 1:
        raise ValueError("Paired runs use different generation or judge configurations.")
    if _judge_config_count(case_ids, baseline, treatment) > 1:
        raise ValueError("Paired runs use different generation or judge configurations.")
    _validate_paired_case_identity(case_ids, baseline, treatment)


def _generation_config_count(
    case_ids: list[str], baseline: dict[str, dict[str, Any]], treatment: dict[str, dict[str, Any]]
) -> int:
    hashes = {
        row["generation_config_sha256"]
        for case_id in case_ids
        for row in (baseline[case_id], treatment[case_id])
        if row.get("generation_config_sha256")
    }
    return len(hashes)


def _judge_config_count(
    case_ids: list[str], baseline: dict[str, dict[str, Any]], treatment: dict[str, dict[str, Any]]
) -> int:
    configs = {
        (
            row.get("judge_model"), row.get("judge_prompt_sha256"),
            row.get("judge_base_url"), row.get("judge_temperature"),
            json.dumps(row.get("model_retry_policy"), sort_keys=True),
        )
        for case_id in case_ids
        for row in (baseline[case_id], treatment[case_id])
        if row.get("judge_model") or row.get("judge_prompt_sha256")
    }
    return len(configs)


def _validate_paired_case_identity(
    case_ids: list[str], baseline: dict[str, dict[str, Any]], treatment: dict[str, dict[str, Any]]
) -> None:
    for case_id in case_ids:
        left, right = baseline[case_id], treatment[case_id]
        for field in ("repo", "commit_id", "question"):
            if left.get(field) and right.get(field) and left[field] != right[field]:
                raise ValueError(f"Paired case {case_id} differs in {field}.")


def _scored_by_case(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result = {}
    for row in rows:
        case_id = row.get("case_id")
        total_score = row.get("total_score")
        if not case_id:
            continue
        if not isinstance(total_score, (int, float)):
            score_data = row.get("scores")
            total_score = score_data.get("total") if isinstance(score_data, dict) else None
        if not isinstance(total_score, (int, float)):
            continue
        if case_id in result:
            raise ValueError(f"Duplicate scored case ID: {case_id}.")
        result[case_id] = {**row, "total_score": float(total_score), "repo": str(row.get("repo", ""))}
    return result


def _case_groups(cases: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        groups[case["repo"]].append(case)
    return groups


def _completed_case_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {
        row["case_id"]
        for row in _latest_case_rows(_load_jsonl(path))
        if row.get("case_id") and _generation_case_is_terminal(row)
    }


def _generation_case_is_terminal(row: dict[str, Any]) -> bool:
    status = row.get("status")
    if status:
        return status in {"succeeded", "permanent_failed", "context_overflow"}
    return bool(row.get("answer") and not row.get("error"))


def _case_attempt_counts(rows: Iterable[dict[str, Any]]) -> dict[str, int]:
    return {row["case_id"]: int(row.get("case_attempt", 1)) for row in rows if row.get("case_id")}


def _truncation_metrics(tool_results: Iterable[dict[str, Any]]) -> dict[str, Any]:
    truncated_calls = sum(
        any(marker in str(result.get("content", "")) for marker in TRUNCATION_MARKERS)
        for result in tool_results
    )
    return {"evidence_truncated": truncated_calls > 0, "truncated_tool_call_count": truncated_calls}


def _bootstrap_mean_interval(
    repo_deltas: list[float],
    sample_count: int,
    seed: int,
) -> tuple[float, float]:
    if sample_count < 1:
        raise ValueError("bootstrap_samples must be positive.")
    if len(repo_deltas) == 1:
        return repo_deltas[0], repo_deltas[0]
    import random

    generator = random.Random(seed)
    means = sorted(
        statistics.mean(generator.choices(repo_deltas, k=len(repo_deltas)))
        for _ in range(sample_count)
    )
    low = means[int(0.025 * (sample_count - 1))]
    high = means[int(0.975 * (sample_count - 1))]
    return low, high


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as output:
        output.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        output.flush()


def _usage(messages: list[Any]) -> dict[str, Any]:
    totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    found = False
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        usage = getattr(message, "usage_metadata", None) or {}
        if not usage:
            continue
        found = True
        for field in totals:
            totals[field] += int(usage.get(field, 0) or 0)
    return {**totals, "available": found}


def _case_result(case: dict[str, Any], strategy: str, state: dict[str, Any], elapsed: float) -> dict[str, Any]:
    answer = str(state.get("answer", ""))
    tool_results = state.get("tool_results", [])
    evidence_ids = list(dict.fromkeys(
        evidence_id
        for result in tool_results
        for evidence_id in result.get("evidence_ids", [])
    ))
    citation = citation_report(answer, evidence_ids)
    messages = state.get("messages", [])
    return {
        "case_id": case["case_id"],
        "repo": case["repo"],
        "commit_id": case["commit_id"],
        "question": case["question"],
        "reference_answer": case["answer"],
        "strategy": strategy,
        "answer": answer,
        "tool_results": tool_results,
        "steps": state.get("steps", []),
        "final_answer_attempts": state.get("final_answer_attempts", 0),
        "final_answer_issues": state.get("final_answer_issues", []),
        "retrieval_rounds": state.get("retrieval_round", 0),
        "tool_call_count": sum(len(message.tool_calls) for message in messages if isinstance(message, AIMessage)),
        "evidence_ids": evidence_ids,
        "citations": citation,
        "usage": _usage(messages),
        "latency_seconds": round(elapsed, 4),
        **_truncation_metrics(tool_results),
        "error": None,
    }


def _repository_root(data_dir: Path, manifest: dict[str, Any], repo: str) -> Path:
    entry = next((item for item in manifest["repositories"] if item["repo"] == repo), None)
    if entry is None:
        raise ValueError(f"Repository {repo} is not in the prepared manifest.")
    root = data_dir / entry["snapshot_path"]
    metadata_path = root.parent / "snapshot.json"
    if not root.is_dir() or not metadata_path.is_file():
        raise FileNotFoundError(f"Missing repository snapshot for {repo}: {root}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("repo") != repo or metadata.get("commit_id") != entry["commit_id"]:
        raise ValueError(f"Repository snapshot pin does not match manifest for {repo}.")
    return root


async def _saved_case_state(graph: Any, config: dict[str, Any]) -> dict[str, Any]:
    try:
        snapshot = await graph.aget_state(config)
        return snapshot.values
    except Exception:
        return {}


def _generation_failure_result(
    case: dict[str, Any],
    strategy: str,
    exc: Exception,
    tool_results: list[dict[str, Any]],
    latency_seconds: float,
) -> dict[str, Any]:
    if isinstance(exc, FinalAnswerError):
        status = "permanent_failed"
        error_class = "invalid_final_answer"
        http_status = None
        failed_request_number = None
        failed_request_attempts = None
    elif isinstance(exc, ModelRequestFailure):
        status = exc.status
        error_class = exc.error_class
        http_status = exc.http_status
        failed_request_number = exc.request_number
        failed_request_attempts = exc.attempts
    else:
        classification = classify_model_error(exc)
        error_class = classification.error_class
        http_status = classification.http_status
        status = "context_overflow" if error_class == "context_overflow" else "permanent_failed"
        failed_request_number = None
        failed_request_attempts = None
    return {
        "case_id": case["case_id"],
        "repo": case["repo"],
        "commit_id": case["commit_id"],
        "question": case["question"],
        "reference_answer": case["answer"],
        "strategy": strategy,
        "answer": None,
        "tool_results": tool_results,
        **_truncation_metrics(tool_results),
        "latency_seconds": round(latency_seconds, 4),
        "error": str(exc),
        "status": status,
        "error_class": error_class,
        "http_status": http_status,
        "failed_request_number": failed_request_number,
        "failed_request_attempts": failed_request_attempts,
        "final_answer_attempts": exc.attempts if isinstance(exc, FinalAnswerError) else 0,
        "final_answer_issues": exc.issues if isinstance(exc, FinalAnswerError) else [],
    }


async def _run_case(
    graph: Any,
    case: dict[str, Any],
    strategy: str,
    retryer: RequestRetrier,
    recorder: ModelUsageRecorder,
    trace: EvaluationTrace | None = None,
) -> dict[str, Any]:
    thread_id = f"{strategy}-{case['case_id']}"
    config = {"configurable": {"thread_id": thread_id}, "callbacks": [recorder]}
    started = time.perf_counter()
    try:
        state = await graph.ainvoke(
            {"messages": [HumanMessage(content=case["question"])], "thread_id": thread_id},
            config=config,
        )
        result = _case_result(case, strategy, state, time.perf_counter() - started)
        result["status"] = "succeeded"
    except Exception as exc:
        state = await _saved_case_state(graph, config)
        result = _generation_failure_result(
            case, strategy, exc, state.get("tool_results", []), time.perf_counter() - started
        )
        result["steps"] = state.get("steps", [])
        result["retrieval_rounds"] = state.get("retrieval_round", 0)
    result["wall_latency_seconds"] = result["latency_seconds"]
    result["failed_attempt_seconds"] = round(retryer.failed_attempt_seconds, 6)
    result["backoff_seconds"] = round(retryer.backoff_seconds, 6)
    result["net_latency_seconds"] = round(max(
        0.0, result["wall_latency_seconds"] - retryer.failed_attempt_seconds - retryer.backoff_seconds
    ), 6)
    result["model_attempts"] = list(retryer.attempt_events)
    result["usage"] = recorder.usage()
    result["model_request_count"] = retryer.request_count
    result["model_retry_count"] = retryer.retry_count
    result["retry_events"] = list(retryer.retry_events)
    if trace is not None:
        result["model_diagnostics"] = list(trace.diagnostics)
        result["output_anomalies"] = [item for item in trace.diagnostics if item["observed_cause"] != "none"]
        result["trace_file"] = str(trace.path)
        result["tool_budget_events"] = list(trace.tool_events)
        result["request_budget_events"] = list(trace.request_budget_events)
        result["request_budget_truncated"] = any(e["truncated"] for e in trace.request_budget_events)
        result["search_budget_omitted_chunks"] = sum(len(item.get("omitted_ids", [])) for item in trace.tool_events)
        trace.write("case_end", status=result["status"], error=result.get("error"),
                    steps=result["steps"], retrieval_rounds=result["retrieval_rounds"],
                    messages=[message.model_dump(mode="json") for message in state.get("messages", [])],
                    tool_results=result["tool_results"], output_anomalies=result["output_anomalies"])
    return result


async def _run_group(
    cases: list[dict[str, Any]],
    *,
    strategy: str,
    repo_root: Path,
    output_path: Path,
    llm: Any,
    completed: set[str],
    case_attempts: dict[str, int],
    generation_config_sha256: str,
    evidence_tokens: int | None = MAX_EVIDENCE_TOKENS_PER_TOOL_CALL,
    max_retrieval_rounds: int = MAX_RETRIEVAL_ROUNDS,
    max_history_messages: int = DEFAULT_MAX_HISTORY_MESSAGES,
    request_context_tokens: int | None = None,
    reserved_output_tokens: int = DEFAULT_OUTPUT_TOKENS,
) -> None:
    remaining = [case for case in cases if case["case_id"] not in completed]
    if not remaining:
        return
    index_started = time.perf_counter()
    if strategy in {"local_dense_rerank", "local_hybrid_rerank"}:
        from .local_rag import LocalVlmRagRepositorySearch

        searcher = LocalVlmRagRepositorySearch(repo_root, strategy=strategy)
    else:
        searcher_type = BaselineRepositorySearch if strategy == "baseline" else Fts5RepositorySearch
        searcher = searcher_type(repo_root)
    index_build_seconds = round(time.perf_counter() - index_started, 4)
    trace = EvaluationTrace()
    server = build_project_docs_server(
        repo_root,
        dynamic=True,
        search_index=searcher,
        evidence_budget_tokens=evidence_tokens,
        token_counter=llm.get_num_tokens,
        tool_observer=trace.observe_tool,
    )
    try:
        async with MCPAdapter(server) as adapter:
            tools = await adapter.list_tools()
            retryer = RequestRetrier()
            checkpointer = MemorySaver()
            graph = build_graph(
                llm,
                tools=tools,
                checkpointer=checkpointer,
                memory_store=None,
                require_citations=True,
                model_invoker=trace.invoke,
                max_retrieval_rounds=max_retrieval_rounds,
                max_history_messages=max_history_messages,
                request_budget=RequestBudget(request_context_tokens, llm.get_num_tokens,
                    output_tokens=reserved_output_tokens, observer=trace.observe_request_budget)
                    if request_context_tokens is not None else None,
            )
            for case in remaining:
                retryer.reset()
                case_attempt = case_attempts.get(case["case_id"], 0) + 1
                recorder = ModelUsageRecorder()
                trace.start_case(
                    output_path.parent / "traces" / strategy / f"{case['case_id']}.attempt-{case_attempt}.jsonl",
                    retryer, strategy=strategy, case_id=case["case_id"], case_attempt=case_attempt,
                )
                result = await _run_case(graph, case, strategy, retryer, recorder, trace)
                result["case_attempt"] = case_attempt
                result["index_build_seconds"] = index_build_seconds
                result["generation_config_sha256"] = generation_config_sha256
                result["amortized_latency_seconds"] = round(
                    result["latency_seconds"] + index_build_seconds / len(cases), 4
                )
                result["amortized_net_latency_seconds"] = round(
                    result["net_latency_seconds"] + index_build_seconds / len(cases), 6
                )
                _append_jsonl(output_path, result)
                print(
                    f"{strategy}: {case['repo']} {case['case_id']} "
                    f"{result['status']}",
                    flush=True,
                )
                if result["status"] != "retry_exhausted":
                    completed.add(case["case_id"])
                case_attempts[case["case_id"]] = case_attempt
    finally:
        searcher.close()


async def run_experiment(
    *,
    strategy: str,
    questions_path: Path,
    manifest_path: Path,
    output_path: Path,
    model_name: str | None = None,
    evidence_tokens: int | None = MAX_EVIDENCE_TOKENS_PER_TOOL_CALL,
    max_retrieval_rounds: int = MAX_RETRIEVAL_ROUNDS,
    max_history_messages: int = DEFAULT_MAX_HISTORY_MESSAGES,
    request_context_tokens: int | None = None,
    reserved_output_tokens: int = DEFAULT_OUTPUT_TOKENS,
) -> None:
    if strategy not in {
        "baseline", "fts5_bm25", "both", "local_dense_rerank", "local_hybrid_rerank",
    }:
        raise ValueError(
            "strategy must be baseline, fts5_bm25, both, local_dense_rerank, or local_hybrid_rerank."
        )
    if evidence_tokens is not None and (type(evidence_tokens) is not int or evidence_tokens < 1):
        raise ValueError("evidence_tokens must be None or a positive integer.")
    if type(max_retrieval_rounds) is not int or max_retrieval_rounds < 1:
        raise ValueError("max_retrieval_rounds must be a positive integer.")
    if type(max_history_messages) is not int or max_history_messages < 1:
        raise ValueError("max_history_messages must be a positive integer.")
    if request_context_tokens is not None:
        RequestBudget(request_context_tokens, lambda _: 0, output_tokens=reserved_output_tokens)
    cases = _load_jsonl(questions_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    data_dir = manifest_path.parent
    output_dir = output_path
    output_dir.mkdir(parents=True, exist_ok=True)
    if strategy in {"local_dense_rerank", "local_hybrid_rerank"}:
        from .local_rag import retrieval_config

        _freeze_run_config(output_dir / "retrieval.config.json", retrieval_config())
    async with httpx.AsyncClient(timeout=60, event_hooks={
        "request": [log_http_request], "response": [log_http_response],
    }) as http_client:
        llm = create_llm(model_override=model_name, temperature=0, http_async_client=http_client)
        generation_config = _generation_config(llm, questions_path, manifest, evidence_tokens,
                                              max_retrieval_rounds, max_history_messages,
                                              request_context_tokens, reserved_output_tokens)
        _freeze_run_config(output_dir / "generation.config.json", generation_config)
        generation_config_sha256 = hashlib.sha256(
            json.dumps(generation_config, sort_keys=True).encode("utf-8")
        ).hexdigest()
        strategies = ("baseline", "fts5_bm25") if strategy == "both" else (strategy,)
        for current in strategies:
            current_output = output_dir / f"{current}.jsonl"
            completed = _completed_case_ids(current_output)
            latest_rows = _latest_case_rows(_load_jsonl(current_output)) if current_output.exists() else []
            case_attempts = _case_attempt_counts(latest_rows)
            groups = _case_groups(cases)
            for repo in sorted(groups):
                repo_root = _repository_root(data_dir, manifest, repo)
                await _run_group(
                    groups[repo],
                    strategy=current,
                    repo_root=repo_root,
                    output_path=current_output,
                    llm=llm,
                    completed=completed,
                    case_attempts=case_attempts,
                    generation_config_sha256=generation_config_sha256,
                    evidence_tokens=evidence_tokens,
                    max_retrieval_rounds=max_retrieval_rounds,
                    max_history_messages=max_history_messages,
                    request_context_tokens=request_context_tokens,
                    reserved_output_tokens=reserved_output_tokens,
                )


def _judge_model(model_name: str | None = None):
    from dotenv import load_dotenv

    load_dotenv(PROJECT_DIR / ".env", override=False)
    judge_model = model_name or os.getenv("SWE_QA_JUDGE_MODEL", "").strip() or None
    return create_llm(model_override=judge_model, temperature=0)


async def judge_run(
    *,
    input_path: Path,
    prompt_path: Path,
    output_path: Path,
    model_name: str | None = None,
) -> None:
    prompt_template = prompt_path.read_text(encoding="utf-8")
    rows = _latest_case_rows(_load_jsonl(input_path))
    existing = _load_jsonl(output_path) if output_path.exists() else []
    done = _completed_judgments(existing)
    llm = _judge_model(model_name)
    judge_config = {
        "judge_model": str(getattr(llm, "model_name", model_name or os.getenv("OPENAI_MODEL", ""))),
        "judge_base_url": str(getattr(llm, "openai_api_base", "fake-endpoint")),
        "judge_prompt_sha256": hashlib.sha256(prompt_template.encode("utf-8")).hexdigest(),
        "judge_temperature": getattr(llm, "temperature", None),
        "model_retry_policy": DEFAULT_RETRY_POLICY.as_dict(),
    }
    _freeze_run_config(
        output_path.with_suffix(output_path.suffix + ".config.json"),
        {
            "input_sha256": _sha256_file(input_path),
            **judge_config,
        },
    )
    retrier = RequestRetrier()
    for row in rows:
        if row["case_id"] in done:
            continue
        retrier.reset()
        result = await _judge_case(llm, row, prompt_template, retrier)
        result.update(judge_config)
        result["judge_request_count"] = retrier.request_count
        result["judge_retry_count"] = retrier.retry_count
        result["judge_retry_events"] = list(retrier.retry_events)
        _append_jsonl(output_path, result)
        print(f"judged: {row['case_id']} {result['judge_status']}", flush=True)


def _latest_case_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return list({row["case_id"]: row for row in rows}.values())


def _completed_judgments(rows: Iterable[dict[str, Any]]) -> set[str]:
    return {
        row["case_id"] for row in _latest_case_rows(rows)
        if row.get("error")
        or (row.get("scores") and not row.get("judge_error"))
        or row.get("judge_status") in {
            "permanent_failed", "context_overflow", "invalid_response", "skipped_generation_failure",
        }
    }


async def _judge_case(
    llm: Any,
    row: dict[str, Any],
    prompt_template: str,
    retrier: RequestRetrier,
) -> dict[str, Any]:
    if row.get("error") or not row.get("answer"):
        return {
            **row, "scores": None, "judge_error": None,
            "error": row.get("error") or "EmptyAnswer: generation returned no answer.",
            "judge_status": "skipped_generation_failure",
        }
    prompt = prompt_template.format(
        question=row["question"],
        reference=row["reference_answer"],
        candidate=row["answer"],
    )
    return await _judge_answer(llm, row, prompt, retrier)


async def _judge_answer(
    llm: Any,
    row: dict[str, Any],
    prompt: str,
    retrier: RequestRetrier,
) -> dict[str, Any]:
    try:
        response = await retrier.invoke(llm, [HumanMessage(content=prompt)])
        scores = score_judgment(json.loads(_message_text(response)))
        return {
            **row,
            "scores": scores,
            "total_score": scores["total"],
            "mean_score": scores["mean"],
            "judge_error": None,
            "judge_status": "succeeded",
        }
    except ModelRequestFailure as exc:
        return {
            **row,
            "scores": None,
            "judge_error": str(exc),
            "judge_status": exc.status,
            "judge_error_class": exc.error_class,
            "judge_http_status": exc.http_status,
            "judge_failed_request_number": exc.request_number,
            "judge_failed_request_attempts": exc.attempts,
        }
    except Exception as exc:
        return {
            **row,
            "scores": None,
            "judge_error": f"{type(exc).__name__}: {exc}",
            "judge_status": "invalid_response",
            "judge_error_class": "invalid_judge_output",
        }


def summarize_judgments(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = _latest_case_rows(rows)
    valid = [row for row in rows if isinstance(row.get("scores"), dict)]
    if not valid:
        raise ValueError("No valid judge scores are available.")
    means = {
        field: round(statistics.mean(row["scores"][field] for row in valid), 4)
        for field in SCORE_FIELDS
    }
    net_times = [row["net_latency_seconds"] for row in rows if "net_latency_seconds" in row]
    amortized_net_times = [row["amortized_net_latency_seconds"] for row in rows if "amortized_net_latency_seconds" in row]
    return {
        "total_cases": len(rows),
        "scored_cases": len(valid),
        "generation_failed_cases": sum(bool(row.get("error")) for row in rows),
        "judge_failed_cases": sum(bool(row.get("judge_error")) for row in rows),
        "generation_retry_exhausted_cases": sum(row.get("status") == "retry_exhausted" for row in rows),
        "generation_permanent_failed_cases": sum(
            row.get("status") in {"permanent_failed", "context_overflow"} for row in rows
        ),
        "judge_retry_exhausted_cases": sum(row.get("judge_status") == "retry_exhausted" for row in rows),
        "judge_permanent_failed_cases": sum(
            row.get("judge_status") in {"permanent_failed", "context_overflow", "invalid_response"}
            for row in rows
        ),
        "evidence_truncated_cases": sum(bool(row.get("evidence_truncated")) for row in rows),
        "mean_model_retry_count": round(
            statistics.mean(row.get("model_retry_count", 0) for row in rows), 2
        ),
        "mean_judge_retry_count": round(
            statistics.mean(row.get("judge_retry_count", 0) for row in rows), 2
        ),
        "mean_total_score": round(statistics.mean(row["scores"]["total"] for row in valid), 4),
        "mean_score_1_to_10": round(statistics.mean(row["scores"]["mean"] for row in valid), 4),
        "dimension_means": means,
        "mean_input_tokens": _mean_if_available(valid, "input_tokens"),
        "mean_output_tokens": _mean_if_available(valid, "output_tokens"),
        "primary_latency_metric": "net_latency_seconds",
        "net_timed_cases": len(net_times),
        "mean_latency_seconds": round(statistics.mean(net_times), 4) if net_times else None,
        "mean_net_latency_seconds": round(statistics.mean(net_times), 4) if net_times else None,
        "mean_amortized_net_latency_seconds": round(statistics.mean(amortized_net_times), 4) if amortized_net_times else None,
        "mean_wall_latency_seconds": round(statistics.mean(row["latency_seconds"] for row in rows if "latency_seconds" in row), 4),
        "empty_final_text_cases": sum(bool(row.get("error")) and any(
            item["observed_cause"].startswith(("empty_text_", "raw_content_not_extracted"))
            for item in row.get("output_anomalies", [])
        ) for row in rows),
        "raw_tool_protocol_cases": sum(_has_tool_protocol(row.get("answer") or "") for row in rows),
        "final_response_anomaly_cases": sum(bool(row.get("output_anomalies")) for row in rows),
        "corrected_final_answer_cases": sum(
            bool(row.get("final_answer_issues")) and not row.get("error") for row in rows
        ),
        "valid_citation_id_rate": round(
            statistics.mean(bool(row.get("citations", {}).get("all_valid")) for row in valid), 4
        ),
    }


def _mean_if_available(rows: list[dict[str, Any]], field: str) -> float | None:
    available = [row["usage"][field] for row in rows if row.get("usage", {}).get("available")]
    return round(statistics.mean(available), 2) if available else None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="Run baseline, FTS5/BM25, or local Qwen retrieval")
    run.add_argument("--strategy", choices=(
        "baseline", "fts5_bm25", "both", "local_dense_rerank", "local_hybrid_rerank",
    ), required=True)
    run.add_argument("--questions", type=Path, default=Path("benchmark_data/swe_qa_pro/questions_52.jsonl"))
    run.add_argument("--manifest", type=Path, default=Path("benchmark_data/swe_qa_pro/selection_manifest.json"))
    run.add_argument("--output-dir", type=Path, default=Path("benchmark_data/swe_qa_pro/runs"))
    run.add_argument("--model", default=None, help="Override OPENAI_MODEL for generation")
    run.add_argument("--evidence-tokens", type=int, default=MAX_EVIDENCE_TOKENS_PER_TOOL_CALL)
    run.add_argument("--unbounded-evidence", action="store_true",
                     help="Disable local character/token limits on retrieved file evidence")
    run.add_argument("--max-retrieval-rounds", type=int, default=MAX_RETRIEVAL_ROUNDS)
    run.add_argument("--max-history-messages", type=int, default=DEFAULT_MAX_HISTORY_MESSAGES)
    run.add_argument("--request-context-tokens", type=int, default=None,
                     help="Budget for the complete request, including reserved output")
    run.add_argument("--reserved-output-tokens", type=int, default=DEFAULT_OUTPUT_TOKENS)

    judge = subparsers.add_parser("judge", help="Score one run with the pinned official rubric")
    judge.add_argument("--input", type=Path, required=True)
    judge.add_argument("--prompt", type=Path, default=Path("benchmark_data/swe_qa_pro/judge_prompt.txt"))
    judge.add_argument("--output", type=Path, required=True)
    judge.add_argument("--model", default=None, help="Defaults to SWE_QA_JUDGE_MODEL or OPENAI_MODEL")

    compare = subparsers.add_parser("compare", help="Summarize two judged runs as paired cases")
    compare.add_argument("--baseline", type=Path, required=True)
    compare.add_argument("--treatment", type=Path, required=True)
    compare.add_argument("--output", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    handlers = {"run": _run_command, "judge": _judge_command, "compare": _compare_command}
    return handlers[args.command](args)


def _run_command(args: argparse.Namespace) -> int:
    asyncio.run(run_experiment(
        strategy=args.strategy,
        questions_path=args.questions,
        manifest_path=args.manifest,
        output_path=args.output_dir,
        model_name=args.model,
        evidence_tokens=None if args.unbounded_evidence else args.evidence_tokens,
        max_retrieval_rounds=args.max_retrieval_rounds,
        max_history_messages=args.max_history_messages,
        request_context_tokens=args.request_context_tokens,
        reserved_output_tokens=args.reserved_output_tokens,
    ))
    return 0


def _judge_command(args: argparse.Namespace) -> int:
    asyncio.run(judge_run(
        input_path=args.input,
        prompt_path=args.prompt,
        output_path=args.output,
        model_name=args.model,
    ))
    return 0


def _compare_command(args: argparse.Namespace) -> int:
    baseline_rows = _load_jsonl(args.baseline)
    treatment_rows = _load_jsonl(args.treatment)
    report = {
        "baseline": summarize_judgments(baseline_rows),
        "treatment": summarize_judgments(treatment_rows),
        "paired_comparison": paired_comparison(baseline_rows, treatment_rows),
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
