# 文件用途：验证实验运行、评分、引用、重试及命令行参数。
from __future__ import annotations

import unittest
import asyncio
import json
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, patch
from langchain_core.outputs import ChatGeneration, LLMResult

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langchain.mcp import MCPAdapter
from experiments.swe_qa_pro.retry import RequestRetrier

from llm_demo import FinalAnswerError, build_graph
from project_docs import build_project_docs_server
from repo_search import BaselineRepositorySearch, Fts5RepositorySearch
from experiments.swe_qa_pro.io import load_jsonl
from experiments.swe_qa_pro.runner import (
    ModelUsageRecorder,
    _freeze_run_config,
    _generation_config,
    _generation_failure_result,
    _completed_case_ids,
    _completed_judgments,
    _repository_root,
    _truncation_metrics,
    _usage,
    citation_report,
    judge_run,
    paired_comparison,
    run_experiment,
    main,
    score_judgment,
    summarize_judgments,
)


class FakeChatModel:
    def __init__(self, evidence_id: str):
        self.evidence_id = evidence_id
        self.calls = []
        self.responses = [
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "search_project_docs",
                    "args": {"query": "checkout"},
                    "id": "search-1",
                    "type": "tool_call",
                }],
            ),
            "SUFFICIENT",
            f"The function checks the revision [EVIDENCE:{evidence_id}].",
        ]

    def bind_tools(self, _tools):
        return self

    def bind(self, **kwargs):
        return self

    def get_num_tokens(self, text):
        return len(text.split())

    async def ainvoke(self, messages):
        self.calls.append(list(messages))
        value = self.responses.pop(0)
        return AIMessage(content=value) if isinstance(value, str) else value


class FakeRateLimitedChatModel(FakeChatModel):
    def __init__(self, evidence_id: str):
        super().__init__(evidence_id)
        self.rate_limited_once = True

    async def ainvoke(self, messages):
        if self.rate_limited_once:
            self.rate_limited_once = False
            error = RuntimeError("429 rate limited")
            error.status_code = 429
            raise error
        return await super().ainvoke(messages)


class AlwaysUnavailableChatModel:
    def __init__(self):
        self.calls = 0

    def bind_tools(self, _tools):
        return self

    def get_num_tokens(self, text):
        return len(text.split())

    async def ainvoke(self, _messages):
        self.calls += 1
        error = RuntimeError("503 unavailable")
        error.status_code = 503
        raise error


class FakeJudgeModel:
    async def ainvoke(self, messages):
        self.prompt = messages[0].content
        return AIMessage(content=json.dumps({
            "correctness": 8,
            "completeness": 7,
            "relevance": 9,
            "clarity": 8,
            "reasoning": 6,
        }))


class InvalidFakeJudgeModel:
    def __init__(self):
        self.calls = 0

    async def ainvoke(self, _messages):
        self.calls += 1
        return AIMessage(content="not json")


class FakeRateLimitedJudgeModel:
    def __init__(self):
        self.calls = 0

    async def ainvoke(self, _messages):
        self.calls += 1
        if self.calls == 1:
            error = RuntimeError("429 rate limited")
            error.status_code = 429
            raise error
        return AIMessage(content=json.dumps({
            "correctness": 8,
            "completeness": 7,
            "relevance": 9,
            "clarity": 8,
            "reasoning": 6,
        }))


class EvaluationMetricTests(unittest.TestCase):
    def test_exhausted_final_answer_is_recorded_as_a_specific_output_failure(self):
        case = {"case_id": "invalid-final", "repo": "owner/repo", "commit_id": "a" * 40,
                "question": "question", "answer": "reference"}
        row = _generation_failure_result(case, "baseline", FinalAnswerError(["tool_calls", "empty_text"]), [], 2)
        self.assertEqual(row["status"], "permanent_failed")
        self.assertEqual(row["error_class"], "invalid_final_answer")
        self.assertEqual(row["final_answer_issues"], ["tool_calls", "empty_text"])
        self.assertEqual(row["final_answer_attempts"], 2)
        self.assertIsNone(row["http_status"])

    def test_corrected_output_is_counted_separately_from_final_failure(self):
        scores = score_judgment(dict.fromkeys(
            ("correctness", "completeness", "relevance", "clarity", "reasoning"), 8,
        ))
        report = summarize_judgments([{
            "case_id": "corrected", "scores": scores, "answer": "A valid final answer.",
            "final_answer_issues": ["empty_text"], "final_answer_attempts": 2,
            "latency_seconds": 5, "net_latency_seconds": 5,
            "output_anomalies": [{"observed_cause": "empty_text_with_structured_tool_calls"}],
        }])
        self.assertEqual(report["corrected_final_answer_cases"], 1)
        self.assertEqual(report["final_response_anomaly_cases"], 1)
        self.assertEqual(report["empty_final_text_cases"], 0)
        self.assertEqual(report["raw_tool_protocol_cases"], 0)

    def test_usage_callback_counts_calls_absent_from_checkpoint_messages(self):
        recorder = ModelUsageRecorder()
        for name, input_tokens in (("analyze", 10), ("assess", 20), ("final", 30)):
            recorder.on_llm_end(LLMResult(generations=[[ChatGeneration(message=AIMessage(
                content=name,
                usage_metadata={"input_tokens": input_tokens, "output_tokens": 2, "total_tokens": input_tokens + 2},
            ))]]))

        self.assertEqual(recorder.usage()["input_tokens"], 60)
        self.assertEqual(recorder.usage()["output_tokens"], 6)
        self.assertEqual(recorder.usage()["model_call_count"], 3)

    def test_resuming_rejects_a_changed_model_or_dataset_config(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "run.config.json"
            _freeze_run_config(path, {"model": "first", "questions_sha256": "aaa"})
            _freeze_run_config(path, {"model": "first", "questions_sha256": "aaa"})
            with self.assertRaisesRegex(ValueError, "configuration changed"):
                _freeze_run_config(path, {"model": "second", "questions_sha256": "aaa"})

    def test_generation_config_records_retrieval_limit_and_rejects_changed_limit(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            questions = Path(temp_dir) / "questions.jsonl"
            questions.write_text("{}\n", encoding="utf-8")
            manifest = {"repositories": []}
            config = _generation_config(object(), questions, manifest)
            self.assertEqual(config["max_retrieval_rounds"], 4)
            self.assertEqual(config["max_history_messages"], 20)
            self.assertEqual(config["evidence_tokens_per_call"], 4000)
            self.assertIsNone(config["evidence_characters_per_call"])
            self.assertIsNone(config["document_character_limit"])
            self.assertIsNone(config["search_snippet_character_limit"])
            path = Path(temp_dir) / "run.config.json"
            _freeze_run_config(path, config)
            changed = _generation_config(object(), questions, manifest, evidence_tokens=None,
                                         max_retrieval_rounds=10)
            with self.assertRaisesRegex(ValueError, "configuration changed"):
                _freeze_run_config(path, changed)

    def test_generation_config_freezes_unbounded_character_and_token_evidence(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            questions = Path(temp_dir) / "questions.jsonl"
            questions.write_text("{}\n", encoding="utf-8")
            config = _generation_config(object(), questions, {"repositories": []},
                                        evidence_tokens=None, max_retrieval_rounds=10)
            self.assertIsNone(config["evidence_tokens_per_call"])
            self.assertIsNone(config["evidence_characters_per_call"])
            self.assertIsNone(config["document_character_limit"])
            self.assertIsNone(config["search_snippet_character_limit"])
            self.assertIsNone(config["indexed_file_size_limit_bytes"])
            self.assertIsNone(config["indexed_corpus_scan_limit_bytes"])
            self.assertEqual(config["max_retrieval_rounds"], 10)
            self.assertEqual(config["max_history_messages"], 20)

    def test_generation_config_and_cli_freeze_complete_request_budget(self):
        from experiments.swe_qa_pro.runner import _parser
        args = _parser().parse_args(["run", "--strategy", "both", "--unbounded-evidence",
                                    "--request-context-tokens", "131072",
                                    "--max-retrieval-rounds", "10", "--max-history-messages", "20"])
        self.assertEqual(args.request_context_tokens, 131072)
        self.assertEqual(args.reserved_output_tokens, 8192)
        self.assertTrue(args.unbounded_evidence)
        with tempfile.TemporaryDirectory() as temp_dir:
            questions = Path(temp_dir) / "questions.jsonl"
            questions.write_text("{}\n", encoding="utf-8")
            config = _generation_config(object(), questions, {"repositories": []},
                evidence_tokens=None, request_context_tokens=args.request_context_tokens,
                reserved_output_tokens=args.reserved_output_tokens)
            self.assertEqual(config["request_budget"]["context_tokens"], 131072)
            self.assertEqual(config["request_budget"]["reserved_output_tokens"], 8192)
            self.assertIsNone(config["request_budget"]["character_limit"])
            self.assertIn("request_budget.py", config["code_sha256"])
            self.assertTrue({
                "experiments/__init__.py",
                "experiments/swe_qa_pro/__init__.py",
                "experiments/swe_qa_pro/prepare.py",
                "experiments/swe_qa_pro/runner.py",
                "experiments/swe_qa_pro/local_rag.py",
                "experiments/swe_qa_pro/io.py",
                "experiments/swe_qa_pro/trace.py",
                "experiments/swe_qa_pro/retry.py",
            }.issubset(config["code_sha256"]))
            frozen = Path(temp_dir) / "config.json"
            _freeze_run_config(frozen, config)
            changed = _generation_config(object(), questions, {"repositories": []},
                evidence_tokens=None, request_context_tokens=100000)
            with self.assertRaisesRegex(ValueError, "configuration changed"):
                _freeze_run_config(frozen, changed)

    def test_resume_skips_success_and_permanent_errors_but_retries_exhausted_cases(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "run.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in (
                {"case_id": "done", "status": "succeeded", "answer": "answer"},
                {"case_id": "auth", "status": "permanent_failed", "error": "auth"},
                {"case_id": "context", "status": "context_overflow", "error": "too long"},
                {"case_id": "retry", "status": "retry_exhausted", "error": "429"},
            )) + "\n", encoding="utf-8")

            completed = _completed_case_ids(path)

        self.assertEqual(completed, {"done", "auth", "context"})

    def test_judge_resume_skips_permanent_errors_but_retries_exhausted_requests(self):
        rows = [
            {"case_id": "done", "judge_status": "succeeded", "scores": {"total": 40}},
            {"case_id": "context", "judge_status": "context_overflow", "judge_error": "too long"},
            {"case_id": "invalid", "judge_status": "invalid_response", "judge_error": "bad JSON"},
            {"case_id": "retry", "judge_status": "retry_exhausted", "judge_error": "429"},
        ]

        completed = _completed_judgments(rows)

        self.assertEqual(completed, {"done", "context", "invalid"})

    def test_truncation_is_a_quality_flag_not_a_generation_failure(self):
        metrics = _truncation_metrics([
            {"content": "[TRUNCATED]"},
            {"content": "本轮证据预算不足以包含证据 ID。"},
            {"content": "complete evidence"},
        ])

        self.assertEqual(metrics, {"evidence_truncated": True, "truncated_tool_call_count": 2})

    def test_usage_totals_model_calls_and_handles_unavailable_metadata(self):
        messages = [
            AIMessage(content="first", usage_metadata={"input_tokens": 10, "output_tokens": 3, "total_tokens": 13}),
            AIMessage(content="second", usage_metadata={"input_tokens": 7, "output_tokens": 2, "total_tokens": 9}),
        ]

        usage = _usage(messages)

        self.assertEqual(usage, {"input_tokens": 17, "output_tokens": 5, "total_tokens": 22, "available": True})
        self.assertFalse(_usage([AIMessage(content="no usage")])["available"])

    def test_summary_counts_scored_failed_and_citation_id_cases(self):
        rows = [
            {
                "case_id": "scored",
                "scores": {"correctness": 8, "completeness": 7, "relevance": 9, "clarity": 8, "reasoning": 6, "total": 38, "mean": 7.6},
                "usage": {"available": True, "input_tokens": 100, "output_tokens": 40},
                "latency_seconds": 2.5,
                "citations": {"all_valid": True},
            },
            {"case_id": "generation-error", "error": "gateway error", "judge_error": None},
            {"case_id": "judge-error", "answer": "answer", "judge_error": "invalid JSON"},
        ]

        summary = summarize_judgments(rows)

        self.assertEqual(summary["total_cases"], 3)
        self.assertEqual(summary["scored_cases"], 1)
        self.assertEqual(summary["generation_failed_cases"], 1)
        self.assertEqual(summary["judge_failed_cases"], 1)
        self.assertEqual(summary["mean_input_tokens"], 100)
        self.assertEqual(summary["valid_citation_id_rate"], 1)

    def test_repository_root_checks_snapshot_metadata(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            source = data_dir / "repositories" / "owner__repo" / "source"
            source.mkdir(parents=True)
            (source.parent / "snapshot.json").write_text(
                json.dumps({"repo": "owner/repo", "commit_id": "a" * 40}), encoding="utf-8"
            )
            manifest = {"repositories": [{
                "repo": "owner/repo",
                "commit_id": "a" * 40,
                "snapshot_path": "repositories/owner__repo/source",
            }]}

            self.assertEqual(_repository_root(data_dir, manifest, "owner/repo"), source)
            with self.assertRaisesRegex(ValueError, "not in the prepared manifest"):
                _repository_root(data_dir, manifest, "owner/other")

    def test_run_experiment_rejects_unknown_strategy_before_reading_files(self):
        with self.assertRaisesRegex(ValueError, "strategy must be"):
            asyncio.run(run_experiment(
                strategy="unknown",
                questions_path=Path("missing.jsonl"),
                manifest_path=Path("missing.json"),
                output_path=Path("runs"),
            ))

    def test_run_experiment_records_a_fake_model_result_and_resumes_by_case_id(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_dir = root / "prepared"
            repo_root = data_dir / "repositories" / "owner__repo" / "source"
            repo_root.mkdir(parents=True)
            (repo_root / "git.py").write_text(
                "def checkout(revision):\n    return revision\n", encoding="utf-8"
            )
            commit_id = "a" * 40
            (repo_root.parent / "snapshot.json").write_text(
                json.dumps({"repo": "owner/repo", "commit_id": commit_id}), encoding="utf-8"
            )
            case = {
                "case_id": "case-1",
                "repo": "owner/repo",
                "commit_id": commit_id,
                "question": "How does checkout work?",
                "answer": "It returns the requested revision.",
            }
            questions = data_dir / "questions.jsonl"
            questions.write_text(json.dumps(case) + "\n", encoding="utf-8")
            manifest = data_dir / "selection_manifest.json"
            manifest.write_text(json.dumps({"repositories": [{
                "repo": "owner/repo",
                "commit_id": commit_id,
                "snapshot_path": "repositories/owner__repo/source",
            }]}), encoding="utf-8")
            output_dir = data_dir / "runs"
            evidence_id = BaselineRepositorySearch(repo_root).search("checkout")[0].evidence_id
            fake_model = FakeRateLimitedChatModel(evidence_id)

            async def no_wait(_seconds):
                return None

            def fast_retrier():
                return RequestRetrier(sleep=no_wait)

            with patch("experiments.swe_qa_pro.runner.create_llm", return_value=fake_model), patch(
                "experiments.swe_qa_pro.runner.RequestRetrier", side_effect=fast_retrier
            ):
                asyncio.run(run_experiment(
                    strategy="baseline",
                    questions_path=questions,
                    manifest_path=manifest,
                    output_path=output_dir,
                ))
            with patch("experiments.swe_qa_pro.runner.create_llm", return_value=FakeChatModel(evidence_id)):
                asyncio.run(run_experiment(
                    strategy="baseline",
                    questions_path=questions,
                    manifest_path=manifest,
                    output_path=output_dir,
                ))

            results = load_jsonl(output_dir / "baseline.jsonl")
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["answer"], f"The function checks the revision [EVIDENCE:{evidence_id}].")
            self.assertTrue(results[0]["citations"]["all_valid"])
            self.assertEqual(results[0]["error"], None)
            self.assertEqual(results[0]["status"], "succeeded")
            self.assertEqual(results[0]["model_retry_count"], 1)
            self.assertEqual(results[0]["retry_events"][0]["wait_seconds"], 10)
            self.assertEqual(results[0]["model_request_count"], 3)
            self.assertAlmostEqual(
                results[0]["net_latency_seconds"] + results[0]["failed_attempt_seconds"] + results[0]["backoff_seconds"],
                results[0]["wall_latency_seconds"], places=4,
            )
            self.assertEqual([item["node"] for item in results[0]["model_diagnostics"]],
                             ["analyze", "assess_evidence", "final_answer"])
            self.assertEqual(results[0]["tool_budget_events"][0]["query"], "checkout")
            self.assertEqual(results[0]["tool_budget_events"][0]["token_limit"], 4000)
            self.assertTrue(Path(results[0]["trace_file"]).is_file())

    def test_summary_uses_net_time_for_all_attempted_cases_and_preserves_wall_time(self):
        scores = score_judgment(dict.fromkeys(
            ("correctness", "completeness", "relevance", "clarity", "reasoning"), 8,
        ))
        report = summarize_judgments([
            {"case_id": "ok", "scores": scores, "latency_seconds": 72,
             "net_latency_seconds": 2, "amortized_net_latency_seconds": 3},
            {"case_id": "failed", "error": "empty answer", "latency_seconds": 4,
             "net_latency_seconds": 4, "amortized_net_latency_seconds": 5},
        ])
        self.assertEqual(report["mean_net_latency_seconds"], 3)
        self.assertEqual(report["mean_latency_seconds"], 3)
        self.assertEqual(report["mean_amortized_net_latency_seconds"], 4)
        self.assertEqual(report["mean_wall_latency_seconds"], 38)
        self.assertEqual(report["net_timed_cases"], 2)

    def test_retry_exhaustion_is_recorded_and_resumed_on_next_run(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_dir = root / "prepared"
            repo_root = data_dir / "repositories" / "owner__repo" / "source"
            repo_root.mkdir(parents=True)
            commit_id = "a" * 40
            (repo_root.parent / "snapshot.json").write_text(json.dumps({
                "repo": "owner/repo", "commit_id": commit_id,
            }), encoding="utf-8")
            case = {
                "case_id": "case-503", "repo": "owner/repo", "commit_id": commit_id,
                "question": "How does checkout work?", "answer": "It checks out a revision.",
            }
            questions = data_dir / "questions.jsonl"
            questions.write_text(json.dumps(case) + "\n", encoding="utf-8")
            manifest = data_dir / "selection_manifest.json"
            manifest.write_text(json.dumps({"repositories": [{
                "repo": "owner/repo", "commit_id": commit_id,
                "snapshot_path": "repositories/owner__repo/source",
            }]}), encoding="utf-8")
            output_dir = data_dir / "runs"

            async def no_wait(_seconds):
                return None

            def fast_retrier():
                return RequestRetrier(sleep=no_wait)

            models = [AlwaysUnavailableChatModel(), AlwaysUnavailableChatModel()]
            for model in models:
                with patch("experiments.swe_qa_pro.runner.create_llm", return_value=model), patch(
                    "experiments.swe_qa_pro.runner.RequestRetrier", side_effect=fast_retrier
                ):
                    asyncio.run(run_experiment(
                        strategy="baseline",
                        questions_path=questions,
                        manifest_path=manifest,
                        output_path=output_dir,
                    ))

            rows = load_jsonl(output_dir / "baseline.jsonl")
            self.assertEqual(len(rows), 2)
            self.assertEqual([row["case_attempt"] for row in rows], [1, 2])
            self.assertEqual([row["status"] for row in rows], ["retry_exhausted"] * 2)
            self.assertEqual([row["model_retry_count"] for row in rows], [5, 5])
            self.assertEqual([row["model_request_count"] for row in rows], [1, 1])
            self.assertEqual([row["failed_request_attempts"] for row in rows], [6, 6])
            self.assertEqual([model.calls for model in models], [6, 6])

    def test_judge_run_formats_reference_and_persists_official_dimensions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            candidate = root / "baseline.jsonl"
            candidate.write_text(json.dumps({
                "case_id": "case-1",
                "repo": "owner/repo",
                "question": "Where is checkout implemented?",
                "reference_answer": "In git.py.",
                "answer": "The checkout function is in git.py.",
                "strategy": "baseline",
                "latency_seconds": 1.2,
                "usage": {"available": False},
            }) + "\n", encoding="utf-8")
            prompt = root / "judge.txt"
            prompt.write_text(
                "Question:{question}\nReference:{reference}\nCandidate:{candidate}",
                encoding="utf-8",
            )
            output = root / "judged.jsonl"
            fake_judge = FakeJudgeModel()

            with patch("experiments.swe_qa_pro.runner._judge_model", return_value=fake_judge):
                asyncio.run(judge_run(
                    input_path=candidate,
                    prompt_path=prompt,
                    output_path=output,
                ))

            result = load_jsonl(output)[0]
            self.assertIn("In git.py.", fake_judge.prompt)
            self.assertIn("The checkout function is in git.py.", fake_judge.prompt)
            self.assertEqual(result["scores"]["total"], 38)
            self.assertEqual(result["total_score"], 38)
            self.assertTrue(output.with_suffix(output.suffix + ".config.json").is_file())

    def test_judge_retries_transient_api_failure_and_records_attempt(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_path = root / "run.jsonl"
            input_path.write_text(json.dumps({
                "case_id": "case-error",
                "repo": "owner/repo",
                "question": "question",
                "reference_answer": "reference",
                "answer": "candidate",
            }) + "\n", encoding="utf-8")
            prompt_path = root / "judge.txt"
            prompt_path.write_text("{question} {reference} {candidate}", encoding="utf-8")
            output_path = root / "judged.jsonl"
            async def no_wait(_seconds):
                return None

            def fast_retrier():
                return RequestRetrier(sleep=no_wait)

            model = FakeRateLimitedJudgeModel()
            with patch("experiments.swe_qa_pro.runner._judge_model", return_value=model), patch(
                "experiments.swe_qa_pro.runner.RequestRetrier", side_effect=fast_retrier
            ):
                asyncio.run(judge_run(input_path=input_path, prompt_path=prompt_path, output_path=output_path))
            row = load_jsonl(output_path)[0]
            self.assertEqual(row["judge_status"], "succeeded")
            self.assertEqual(row["judge_retry_count"], 1)
            self.assertEqual(row["judge_retry_events"][0]["wait_seconds"], 10)
            self.assertEqual(row["judge_request_count"], 1)
            self.assertEqual(row["scores"]["total"], 38)
            self.assertEqual(model.calls, 2)

    def test_permanent_judge_output_error_is_not_retried_after_resume(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_path = root / "run.jsonl"
            input_path.write_text(json.dumps({
                "case_id": "case-invalid", "question": "question",
                "reference_answer": "reference", "answer": "candidate",
            }) + "\n", encoding="utf-8")
            prompt_path = root / "judge.txt"
            prompt_path.write_text("{question} {reference} {candidate}", encoding="utf-8")
            output_path = root / "judged.jsonl"
            invalid = InvalidFakeJudgeModel()

            with patch("experiments.swe_qa_pro.runner._judge_model", return_value=invalid):
                for _ in range(2):
                    asyncio.run(judge_run(input_path=input_path, prompt_path=prompt_path, output_path=output_path))

            row = load_jsonl(output_path)[0]
            self.assertEqual(row["judge_status"], "invalid_response")
            self.assertEqual(invalid.calls, 1)

    def test_judge_preserves_generation_failures_without_calling_model(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_path = root / "run.jsonl"
            input_path.write_text(json.dumps({
                "case_id": "generation-failed", "answer": None, "error": "TimeoutError: failed",
            }) + "\n", encoding="utf-8")
            prompt_path = root / "judge.txt"
            prompt_path.write_text("{question} {reference} {candidate}", encoding="utf-8")
            output_path = root / "judged.jsonl"
            fake_judge = AsyncMock()
            fake_judge.model_name = "test-judge"
            fake_judge.openai_api_base = "http://judge.example/v1"
            fake_judge.temperature = 0

            with patch("experiments.swe_qa_pro.runner._judge_model", return_value=fake_judge):
                for _ in range(2):
                    asyncio.run(judge_run(input_path=input_path, prompt_path=prompt_path, output_path=output_path))

            rows = load_jsonl(output_path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["error"], "TimeoutError: failed")
            self.assertIsNone(rows[0]["scores"])
            fake_judge.ainvoke.assert_not_awaited()

    def test_judge_rejects_changed_endpoint_when_resuming(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_path = root / "run.jsonl"
            input_path.write_text("", encoding="utf-8")
            prompt_path = root / "judge.txt"
            prompt_path.write_text("{question} {reference} {candidate}", encoding="utf-8")
            output_path = root / "judged.jsonl"
            fake_judge = FakeJudgeModel()
            fake_judge.openai_api_base = "http://first.example/v1"
            with patch("experiments.swe_qa_pro.runner._judge_model", return_value=fake_judge):
                asyncio.run(judge_run(input_path=input_path, prompt_path=prompt_path, output_path=output_path))
                fake_judge.openai_api_base = "http://second.example/v1"
                with self.assertRaisesRegex(ValueError, "configuration changed"):
                    asyncio.run(judge_run(input_path=input_path, prompt_path=prompt_path, output_path=output_path))

    def test_summary_counts_latest_judge_attempt_once_per_case(self):
        score = score_judgment(dict.fromkeys(
            ("correctness", "completeness", "relevance", "clarity", "reasoning"), 8,
        ))
        rows = [
            {"case_id": "retried", "scores": None, "judge_error": "temporary failure"},
            {"case_id": "retried", "scores": score, "latency_seconds": 1, "judge_error": None},
            {"case_id": "failed", "scores": None, "error": "generation failure"},
        ]

        summary = summarize_judgments(rows)

        self.assertEqual(summary["total_cases"], 2)
        self.assertEqual(summary["scored_cases"], 1)
        self.assertEqual(summary["generation_failed_cases"], 1)
        self.assertEqual(summary["judge_failed_cases"], 0)
        self.assertEqual(summary["mean_model_retry_count"], 0)
        self.assertEqual(summary["mean_judge_retry_count"], 0)

    def test_cli_dispatches_run_and_judge_commands_without_running_network(self):
        def run_coroutine(coroutine):
            loop = asyncio.new_event_loop()
            try:
                return loop.run_until_complete(coroutine)
            finally:
                loop.close()

        with patch("experiments.swe_qa_pro.runner.run_experiment", new_callable=AsyncMock) as run, patch(
            "experiments.swe_qa_pro.runner.asyncio.run", side_effect=run_coroutine
        ):
            self.assertEqual(main(["run", "--strategy", "baseline", "--evidence-tokens", "4000",
                                   "--max-retrieval-rounds", "2"]), 0)
            run.assert_awaited_once()
            self.assertEqual(run.await_args.kwargs["evidence_tokens"], 4000)
            self.assertEqual(run.await_args.kwargs["max_retrieval_rounds"], 2)
            run.reset_mock()
            self.assertEqual(main(["run", "--strategy", "both", "--unbounded-evidence",
                                   "--max-retrieval-rounds", "10", "--max-history-messages", "20"]), 0)
            run.assert_awaited_once()
            self.assertIsNone(run.await_args.kwargs["evidence_tokens"])
            self.assertEqual(run.await_args.kwargs["max_retrieval_rounds"], 10)
            self.assertEqual(run.await_args.kwargs["max_history_messages"], 20)

        with patch("experiments.swe_qa_pro.runner.judge_run", new_callable=AsyncMock) as judge, patch(
            "experiments.swe_qa_pro.runner.asyncio.run", side_effect=run_coroutine
        ):
            self.assertEqual(main(["judge", "--input", "input.jsonl", "--output", "out.jsonl"]), 0)
            judge.assert_awaited_once()

    def test_shared_graph_requires_and_records_real_evidence_ids(self):
        async def scenario(root: Path, searcher: Fts5RepositorySearch, evidence_id: str):
            server = build_project_docs_server(
                root,
                dynamic=True,
                search_index=searcher,
                evidence_budget_tokens=4_000,
                token_counter=lambda text: len(text.split()),
            )
            async with MCPAdapter(server) as adapter:
                model = FakeChatModel(evidence_id)
                graph = build_graph(
                    model,
                    tools=await adapter.list_tools(),
                    checkpointer=MemorySaver(),
                    memory_store=None,
                    require_citations=True,
                )
                state = await graph.ainvoke(
                    {"messages": [HumanMessage("How does checkout work?")], "thread_id": "test-case"},
                    config={"configurable": {"thread_id": "test-case"}},
                )
                return model, state

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "git.py").write_text(
                "def checkout(revision):\n    return revision\n", encoding="utf-8"
            )
            searcher = Fts5RepositorySearch(root)
            try:
                evidence_id = searcher.search("checkout")[0].evidence_id
                model, state = asyncio.run(scenario(root, searcher, evidence_id))
            finally:
                searcher.close()

            self.assertIn("[EVIDENCE:<id>]", model.calls[0][0].content)
            self.assertEqual(state["answer"], f"The function checks the revision [EVIDENCE:{evidence_id}].")
            self.assertIn(evidence_id, state["tool_results"][0]["evidence_ids"])
            report = citation_report(state["answer"], state["tool_results"][0]["evidence_ids"])
            self.assertTrue(report["all_valid"])

    def test_judge_score_is_the_sum_of_the_official_five_dimensions(self):
        scores = {
            "correctness": 8,
            "completeness": 7,
            "relevance": 9,
            "clarity": 8,
            "reasoning": 6,
        }

        result = score_judgment(scores)

        self.assertEqual(result["total"], 38)
        self.assertEqual(result["mean"], 7.6)

    def test_rejects_missing_or_out_of_range_judge_scores(self):
        with self.assertRaisesRegex(ValueError, "five"):
            score_judgment({"correctness": 9})
        with self.assertRaisesRegex(ValueError, "1 and 10"):
            score_judgment({
                "correctness": 11,
                "completeness": 7,
                "relevance": 7,
                "clarity": 7,
                "reasoning": 7,
            })

    def test_citation_report_checks_ids_against_returned_evidence(self):
        report = citation_report(
            "The method validates the endpoint [EVIDENCE:0123456789abcdef]. "
            "See also [EVIDENCE:ffffffffffffffff].",
            {"0123456789abcdef"},
        )

        self.assertEqual(report["cited_ids"], ["0123456789abcdef", "ffffffffffffffff"])
        self.assertEqual(report["valid_ids"], ["0123456789abcdef"])
        self.assertEqual(report["invalid_ids"], ["ffffffffffffffff"])
        self.assertFalse(report["all_valid"])

    def test_paired_comparison_matches_cases_by_id_and_counts_wins(self):
        baseline = [
            {"case_id": "a", "repo": "owner/repo", "scores": {"total": 20}},
            {"case_id": "b", "repo": "owner/repo", "total_score": 30},
        ]
        treatment = [
            {"case_id": "b", "repo": "owner/repo", "total_score": 32},
            {"case_id": "a", "repo": "owner/repo", "total_score": 20},
        ]

        result = paired_comparison(baseline, treatment)

        self.assertEqual(result["matched_cases"], 2)
        self.assertEqual(result["mean_delta"], 1.0)
        self.assertEqual(result["wins"], 1)
        self.assertEqual(result["ties"], 1)
        self.assertEqual(result["losses"], 0)

    def test_paired_comparison_rejects_changed_generation_or_judge_setup(self):
        baseline = [{
            "case_id": "a",
            "repo": "owner/repo",
            "commit_id": "a" * 40,
            "question": "question",
            "total_score": 20,
            "generation_config_sha256": "generation-a",
            "judge_model": "judge-a",
            "judge_prompt_sha256": "prompt-a",
        }]
        treatment = [{**baseline[0], "total_score": 21, "generation_config_sha256": "generation-b"}]

        with self.assertRaisesRegex(ValueError, "different generation or judge"):
            paired_comparison(baseline, treatment)

        treatment = [{**baseline[0], "total_score": 21, "judge_base_url": "http://other.example/v1"}]
        with self.assertRaisesRegex(ValueError, "different generation or judge"):
            paired_comparison(baseline, treatment)

        treatment = [{**baseline[0], "total_score": 21, "question": "different question"}]
        with self.assertRaisesRegex(ValueError, "differs in question"):
            paired_comparison(baseline, treatment)


if __name__ == "__main__":
    unittest.main()
