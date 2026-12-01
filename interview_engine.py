# 文件用途：实现「本地源码事实 × 工程探针矩阵」双源正交项目深挖面试引擎与三维复盘报告。
"""Dual-source orthogonal project deep-dive interview state machine and debrief generator."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from interview_probes import ENGINEERING_PROBES, SeniorityLevel, compute_jd_aspect_bias
from learning_engine import _extract_code_signals, _parse_json_object
from project_docs import read_workspace_snippet
from repo_map import CODE_SUFFIXES, RepoGraph, SmartAnchor, build_repo_graph, compute_seed_weights
from repo_search import compute_content_hash

MAX_INTERVIEW_PROBES = 2
DEFAULT_INTERVIEW_QUESTION_COUNT = 3


class InterviewTurnState(TypedDict, total=False):
    seniority_level: SeniorityLevel
    aspect_key: str
    aspect_label: str
    question_prompt: str
    hidden_rubric: dict[str, Any]
    conversation: list[dict[str, str]]
    user_answer: str
    probe_count: int
    max_probes: int
    outcome_kind: Literal["probe", "question_completed"]
    probe_stage: str
    probe_question: str
    evaluation: dict[str, Any]


def select_orthogonal_interview_targets(
    root: str | Path,
    *,
    target_role: str = "后端/AI 工程师",
    seniority_level: SeniorityLevel = "junior",
    jd_text: str = "",
    question_count: int = DEFAULT_INTERVIEW_QUESTION_COUNT,
) -> dict[str, Any]:
    """Select real workspace modules (Ground Truth) weighted by JD topic bias (Topic Bias)."""

    graph = build_repo_graph(root)
    combined_bias_text = f"{target_role} {jd_text}".strip()
    seed_weights = compute_seed_weights(graph, combined_bias_text)
    ranks = graph.pagerank(seed_weights if seed_weights else None)
    aspect_bias = compute_jd_aspect_bias(combined_bias_text)

    scored_candidates: list[tuple[float, str, str, int]] = []
    used_aspects: set[str] = set()

    for aspect_key, hits in graph.traits.items():
        if not hits or aspect_key not in ENGINEERING_PROBES:
            continue
        primary_hits = [h for h in hits if not RepoGraph._is_auxiliary_path(h["path"])]
        candidate_hits = primary_hits if primary_hits else hits
        best_hit = max(
            candidate_hits,
            key=lambda h: (ranks.get(h["path"], 0.0), seed_weights.get(h["path"], 0.0)),
        )
        path = best_hit["path"]
        line = int(best_hit["line"])
        total_score = (ranks.get(path, 0.01) + 0.02) * aspect_bias.get(aspect_key, 1.0)
        scored_candidates.append((total_score, aspect_key, path, line))

    scored_candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

    selected: list[dict[str, Any]] = []
    used_paths: set[str] = set()

    for _, aspect_key, path, line in scored_candidates:
        if len(selected) >= question_count:
            break
        if aspect_key in used_aspects:
            continue
        anchor = _anchor_near_line(graph, path, line)
        if anchor is None:
            continue
        used_aspects.add(aspect_key)
        used_paths.add(path)
        selected.append({"aspect_key": aspect_key, "anchor": anchor})

    # Fallback for small repositories with fewer matched trait categories:
    # pair top-PageRank code modules with remaining high-bias engineering probes.
    if len(selected) < question_count:
        code_files = sorted(
            [
                p for p in graph.files
                if not RepoGraph._is_test_path(p) and Path(p).suffix.casefold() in CODE_SUFFIXES
            ] or list(graph.files.keys()),
            key=lambda p: (-ranks.get(p, 0.0), p),
        )
        remaining_aspects = sorted(
            [k for k in ENGINEERING_PROBES if k not in used_aspects],
            key=lambda k: (-aspect_bias.get(k, 1.0), k),
        )
        for path in code_files:
            if len(selected) >= question_count or not remaining_aspects:
                break
            if path in used_paths and len(code_files) > len(used_paths):
                continue
            anchor = graph.validate_anchor(path)
            if anchor is None:
                continue
            aspect_key = remaining_aspects.pop(0)
            used_aspects.add(aspect_key)
            used_paths.add(path)
            selected.append({"aspect_key": aspect_key, "anchor": anchor})

    return {
        "merkle_hash": graph.merkle_hash,
        "jd_aspect_bias": aspect_bias,
        "source_role_policy": {
            "ground_truth": "local_repository_source_only",
            "jd_role": "topic_selection_weight_bias_only",
        },
        "targets": selected[: max(1, question_count)],
        "seniority_level": seniority_level,
    }


def _anchor_near_line(graph: RepoGraph, path: str, line_no: int) -> SmartAnchor | None:
    fnode = graph.files.get(path)
    if fnode is None or not fnode.chunks:
        return None
    for chunk in fnode.chunks:
        if chunk.start_line <= line_no <= chunk.end_line and chunk.symbol not in {"module", "file"}:
            return SmartAnchor(
                path=path,
                symbol=chunk.symbol,
                start_line=chunk.start_line,
                end_line=chunk.end_line,
                content_hash=chunk.content_hash,
            )
    return graph.validate_anchor(path)


async def build_interview_question_bundle(
    root: str | Path,
    *,
    aspect_key: str,
    anchor: SmartAnchor,
    target_role: str,
    seniority_level: SeniorityLevel,
    llm: Any = None,
) -> dict[str, Any]:
    """Generate one grounded deep-dive question and its hidden rubric from real local source."""

    spec = ENGINEERING_PROBES[aspect_key]
    snippet_info = read_workspace_snippet(
        root,
        anchor.path,
        start_line=anchor.start_line,
        end_line=anchor.end_line,
    )
    snippet_text = str(snippet_info["content"])
    actual_start = int(snippet_info["start_line"])
    actual_end = int(snippet_info["end_line"])
    fresh_anchor = SmartAnchor(
        path=anchor.path,
        symbol=anchor.symbol,
        start_line=actual_start,
        end_line=actual_end,
        content_hash=compute_content_hash(snippet_text),
    )

    code_calls, control_traits = _extract_code_signals(snippet_text, fresh_anchor.symbol)
    level_focus = spec.senior_focus if seniority_level == "senior" else spec.junior_focus

    prompt_text = spec.motivation_template.format(
        path=fresh_anchor.path,
        symbol=fresh_anchor.symbol,
        start=fresh_anchor.start_line,
        end=fresh_anchor.end_line,
    )
    boundary_probe = spec.boundary_probe_template.format(
        path=fresh_anchor.path,
        symbol=fresh_anchor.symbol,
    )
    tradeoff_probe = spec.tradeoff_probe_template.format(
        path=fresh_anchor.path,
        symbol=fresh_anchor.symbol,
    )

    ground_truth_facts = [
        f"定位源码 `{fresh_anchor.path}` 中 `{fresh_anchor.symbol}`（L{actual_start}–L{actual_end}）的真实实现机制",
    ]
    if code_calls:
        ground_truth_facts.append(f"准确说明关键调用链或原语：{', '.join(code_calls[:4])}")
    if control_traits:
        ground_truth_facts.append(f"识别代码中的保护措施：{', '.join(control_traits)}")
    ground_truth_facts.append(f"职级考察侧重（{seniority_level}）：{level_focus}")

    key_terms = [
        t for t in dict.fromkeys([fresh_anchor.symbol.split(".")[-1], *code_calls[:5]])
        if t and len(t) >= 2
    ]

    if llm is not None:
        try:
            resp = await llm.ainvoke(
                [
                    SystemMessage(
                        "你是严谨的技术面试官。你必须且只能以提供的【本地仓库真实源码片段】作为唯一事实判据（严禁套用与源码不符的外部通用八股标准答案）。"
                        "围绕工程切面生成一道深挖首问及两步递进追问（边界故障 -> 工程权衡）与隐藏评分锚点。"
                        "只输出严格 JSON：{"
                        "\"prompt\": \"首问（聚焦设计动机与真实代码实现细节）\", "
                        "\"boundary_probe\": \"第1轮追问（聚焦异常边界与失败场景）\", "
                        "\"tradeoff_probe\": \"第2轮追问（聚焦工程取舍与扩展权衡）\", "
                        "\"ground_truth_facts\": [\"源码事实要点1\", \"源码事实要点2\", \"源码事实要点3\"], "
                        "\"key_terms\": [\"源码关键标识符1\", \"标识符2\"]"
                        "}。"
                    ),
                    HumanMessage(
                        json.dumps(
                            {
                                "target_role": target_role,
                                "seniority_level": seniority_level,
                                "aspect": spec.aspect_label,
                                "level_expectation": level_focus,
                                "path": fresh_anchor.path,
                                "symbol": fresh_anchor.symbol,
                                "lines": f"{actual_start}-{actual_end}",
                                "local_source_ground_truth": snippet_text[:2800],
                            },
                            ensure_ascii=False,
                        )
                    ),
                ]
            )
            parsed = _parse_json_object(str(getattr(resp, "content", "")))
            if parsed:
                if isinstance(parsed.get("prompt"), str) and parsed["prompt"].strip():
                    prompt_text = parsed["prompt"].strip()[:500]
                if isinstance(parsed.get("boundary_probe"), str) and parsed["boundary_probe"].strip():
                    boundary_probe = parsed["boundary_probe"].strip()[:400]
                if isinstance(parsed.get("tradeoff_probe"), str) and parsed["tradeoff_probe"].strip():
                    tradeoff_probe = parsed["tradeoff_probe"].strip()[:400]
                if isinstance(parsed.get("ground_truth_facts"), list):
                    facts = [str(x).strip() for x in parsed["ground_truth_facts"] if str(x).strip()]
                    if facts:
                        ground_truth_facts = facts[:5]
                if isinstance(parsed.get("key_terms"), list):
                    kts = [str(x).strip() for x in parsed["key_terms"] if str(x).strip()]
                    if kts:
                        key_terms = kts[:8]
        except Exception:
            pass

    hidden_rubric = {
        "aspect_key": aspect_key,
        "aspect_label": spec.aspect_label,
        "seniority_level": seniority_level,
        "level_focus": level_focus,
        "target_anchor": fresh_anchor.to_dict(),
        "ground_truth_facts": ground_truth_facts,
        "key_terms": key_terms,
        "boundary_probe": boundary_probe,
        "tradeoff_probe": tradeoff_probe,
    }

    return {
        "aspect_key": aspect_key,
        "aspect_label": spec.aspect_label,
        "concept_key": f"{fresh_anchor.path}::{fresh_anchor.symbol}",
        "prompt": prompt_text,
        "anchor": fresh_anchor.to_dict(),
        "hidden_rubric": hidden_rubric,
    }


def build_interview_turn_graph(llm: Any = None):
    """Compile single-question bounded probing StateGraph (Motivation -> Boundary -> Tradeoff -> 3D Eval)."""

    async def process_interview_answer(state: InterviewTurnState) -> dict[str, Any]:
        rubric = state["hidden_rubric"]
        user_answer = str(state.get("user_answer") or "").strip()
        conversation = list(state.get("conversation") or [])
        probe_count = int(state.get("probe_count", 0))
        max_probes = min(MAX_INTERVIEW_PROBES, int(state.get("max_probes", MAX_INTERVIEW_PROBES)))
        anchor = rubric["target_anchor"]
        key_terms = rubric.get("key_terms") or []
        facts = rubric.get("ground_truth_facts") or []

        all_user_turns = [
            *(t["content"] for t in conversation if t.get("role") == "user"),
            user_answer,
        ]
        combined_text = "\n".join(all_user_turns)

        # Follow-up probing schedule: up to 2 probes (Boundary/Failure -> Trade-off) unless max_probes reached
        if probe_count < max_probes:
            next_stage = "边界与故障场景" if probe_count == 0 else "工程权衡与演进"
            default_probe = (
                rubric.get("boundary_probe")
                if probe_count == 0
                else rubric.get("tradeoff_probe")
            ) or "请结合该模块的异常边界与设计取舍再具体展开说说。"

            probe_text = str(default_probe)
            should_probe = True

            if llm is not None:
                try:
                    resp = await llm.ainvoke(
                        [
                            SystemMessage(
                                "你是项目深挖技术面试官。仅对照本地源码事实评估候选人当前回答，禁止剧透标准答案。"
                                f"当前是第 {probe_count + 1}/{max_probes} 轮追问机会，本轮追问切面为「{next_stage}」。"
                                "若候选人尚未把设计动机、故障边界与工程权衡全部讲透，输出 need_probe=true 及一句针对性追问；"
                                "若已非常完整全面，可设 need_probe=false 直接收敛。"
                                "只输出严格 JSON：{\"need_probe\": true或false, \"probe_question\": \"追问内容\"}。"
                            ),
                            HumanMessage(
                                json.dumps(
                                    {
                                        "initial_question": state.get("question_prompt", ""),
                                        "ground_truth_facts": facts,
                                        "conversation": conversation,
                                        "latest_answer": user_answer,
                                        "next_stage": next_stage,
                                    },
                                    ensure_ascii=False,
                                )
                            ),
                        ]
                    )
                    parsed = _parse_json_object(str(getattr(resp, "content", "")))
                    if parsed is not None:
                        should_probe = bool(parsed.get("need_probe", True))
                        if isinstance(parsed.get("probe_question"), str) and parsed["probe_question"].strip():
                            probe_text = parsed["probe_question"].strip()[:420]
                except Exception:
                    should_probe = True

            if should_probe:
                updated_conv = [
                    *conversation,
                    {"role": "user", "content": user_answer},
                    {"role": "assistant", "content": probe_text},
                ]
                return {
                    "conversation": updated_conv,
                    "probe_count": probe_count + 1,
                    "outcome_kind": "probe",
                    "probe_stage": next_stage,
                    "probe_question": probe_text,
                }

        # Converge and score across 3 orthogonal dimensions:
        # 1) factual_accuracy (vs local source ground truth)
        # 2) engineering_reasoning (boundary + trade-off depth)
        # 3) expression_clarity (structure & causal coherence)
        eval_data: dict[str, Any] | None = None
        if llm is not None:
            try:
                resp = await llm.ainvoke(
                    [
                        SystemMessage(
                            "你是技术面试评估官。严格以提供的本地源码事实为唯一事实判据（不得用外部八股覆盖仓库实现），"
                            "对候选人在本题的多轮表现按三个维度（1-5分）评分。"
                            "只输出严格 JSON：{"
                            "\"factual_accuracy\": 1到5整数, "
                            "\"engineering_reasoning\": 1到5整数, "
                            "\"expression_clarity\": 1到5整数, "
                            "\"strengths\": [\"亮点1\", \"亮点2\"], "
                            "\"gaps\": [\"具体源码事实或权衡缺口1\"], "
                            "\"review_advice\": \"回看源码的具体建议\""
                            "}。"
                        ),
                        HumanMessage(
                            json.dumps(
                                {
                                    "aspect": rubric.get("aspect_label"),
                                    "seniority_level": state.get("seniority_level", "junior"),
                                    "question": state.get("question_prompt", ""),
                                    "ground_truth_facts": facts,
                                    "conversation": [*conversation, {"role": "user", "content": user_answer}],
                                },
                                ensure_ascii=False,
                            )
                        ),
                    ]
                )
                eval_data = _parse_json_object(str(getattr(resp, "content", "")))
            except Exception:
                eval_data = None

        if eval_data is not None:
            f_score = max(1, min(5, int(eval_data.get("factual_accuracy") or 3)))
            r_score = max(1, min(5, int(eval_data.get("engineering_reasoning") or 3)))
            e_score = max(1, min(5, int(eval_data.get("expression_clarity") or 3)))
            strengths = [str(x).strip() for x in (eval_data.get("strengths") or []) if str(x).strip()][:4]
            gaps = [str(x).strip() for x in (eval_data.get("gaps") or []) if str(x).strip()][:4]
            advice = str(eval_data.get("review_advice") or "").strip()
        else:
            folded = combined_text.casefold()
            matched_terms = [t for t in key_terms if t.casefold() in folded]
            total_chars = len(combined_text.strip())
            has_reasoning_markers = sum(
                1 for kw in ("因为", "所以", "如果", "边界", "异常", "权衡", "代价", "隔离", "并发", "一致")
                if kw in combined_text
            )
            has_structure_markers = sum(
                1 for kw in ("首先", "其次", "第一", "第二", "1.", "2.", "一方面", "另一方面", "\n")
                if kw in combined_text
            )

            term_ratio = len(matched_terms) / max(1, min(3, len(key_terms)))
            f_score = 5 if (term_ratio >= 0.66 and total_chars >= 80) else (4 if term_ratio >= 0.34 else (3 if total_chars >= 40 else 2))
            r_score = min(5, max(2, 2 + (1 if has_reasoning_markers >= 2 else 0) + (1 if total_chars >= 90 else 0) + (1 if has_reasoning_markers >= 4 else 0)))
            e_score = min(5, max(2, 2 + (1 if total_chars >= 50 else 0) + (1 if has_structure_markers >= 1 else 0) + (1 if total_chars >= 120 else 0)))

            if state.get("seniority_level") == "senior" and has_reasoning_markers < 2:
                r_score = max(1, r_score - 1)

            strengths = (
                [f"结合源码准确提到了 {', '.join(matched_terms[:3])}"]
                if matched_terms
                else ["围绕问题给出了完整的回答主线"]
            )
            gaps = [] if (f_score >= 4 and r_score >= 4) else facts[:2]
            advice = (
                f"建议回看 `{anchor['path']}` L{anchor['start_line']}–L{anchor['end_line']} `{anchor['symbol']}`，"
                f"进一步梳理其故障边界与设计取舍。"
            )

        overall = round((f_score + r_score + e_score) / 3.0, 2)
        evaluation = {
            "factual_accuracy": f_score,
            "engineering_reasoning": r_score,
            "expression_clarity": e_score,
            "overall_score": overall,
            "strengths": strengths,
            "gaps": gaps,
            "review_advice": advice or f"回看 `{anchor['path']}` L{anchor['start_line']}–L{anchor['end_line']}。",
            "anchor": anchor,
            "probes_used": probe_count,
        }
        updated_conv = [*conversation, {"role": "user", "content": user_answer}]
        return {
            "conversation": updated_conv,
            "outcome_kind": "question_completed",
            "evaluation": evaluation,
        }

    builder = StateGraph(InterviewTurnState)
    builder.add_node("process_interview_answer", process_interview_answer)
    builder.add_edge(START, "process_interview_answer")
    builder.add_edge("process_interview_answer", END)
    return builder.compile()


def compile_interview_debrief(
    questions: list[dict[str, Any]],
    learning_steps: list[dict[str, Any]],
    *,
    target_role: str,
    seniority_level: str,
) -> dict[str, Any]:
    """Aggregate 3D scores and link weak engineering aspects back to CodeTour steps & source anchors."""

    evaluated = [q for q in questions if q.get("evaluation")]
    count = max(1, len(evaluated))
    avg_fact = round(sum(int(q["evaluation"]["factual_accuracy"]) for q in evaluated) / count, 2)
    avg_reason = round(sum(int(q["evaluation"]["engineering_reasoning"]) for q in evaluated) / count, 2)
    avg_expr = round(sum(int(q["evaluation"]["expression_clarity"]) for q in evaluated) / count, 2)
    overall = round((avg_fact + avg_reason + avg_expr) / 3.0, 2)

    step_by_path = {s["path"]: s for s in learning_steps}
    step_by_concept = {s["concept_key"]: s for s in learning_steps}

    weaknesses: list[dict[str, Any]] = []
    question_summaries: list[dict[str, Any]] = []

    for q in evaluated:
        ev = q["evaluation"]
        anchor = ev.get("anchor") or {
            "path": q["path"],
            "symbol": q["symbol"],
            "start_line": q["start_line"],
            "end_line": q["end_line"],
            "content_hash": q["content_hash"],
        }
        linked_step = step_by_concept.get(q["concept_key"]) or step_by_path.get(anchor["path"])
        item_summary = {
            "question_order": q["question_order"],
            "aspect_key": q["aspect_key"],
            "aspect_label": q["aspect_label"],
            "concept_key": q["concept_key"],
            "prompt": q["prompt"],
            "factual_accuracy": ev["factual_accuracy"],
            "engineering_reasoning": ev["engineering_reasoning"],
            "expression_clarity": ev["expression_clarity"],
            "overall_score": ev["overall_score"],
            "strengths": ev.get("strengths", []),
            "gaps": ev.get("gaps", []),
            "review_advice": ev.get("review_advice", ""),
            "anchor": anchor,
            "linked_step_id": linked_step["step_id"] if linked_step else None,
            "linked_step_title": linked_step["title"] if linked_step else None,
        }
        question_summaries.append(item_summary)
        if ev["overall_score"] < 4.0 or ev["factual_accuracy"] < 4 or ev["engineering_reasoning"] < 4:
            weaknesses.append(item_summary)

    return {
        "target_role": target_role,
        "seniority_level": seniority_level,
        "dimensions": {
            "factual_accuracy": {
                "label": "事实准确性（对照本仓库真实源码）",
                "score": avg_fact,
                "max_score": 5,
            },
            "engineering_reasoning": {
                "label": "工程推理与边界权衡深度",
                "score": avg_reason,
                "max_score": 5,
            },
            "expression_clarity": {
                "label": "表达结构与因果清晰度",
                "score": avg_expr,
                "max_score": 5,
            },
        },
        "overall_score": overall,
        "question_summaries": question_summaries,
        "weaknesses": weaknesses,
        "summary_verdict": (
            "对当前仓库关键实现与工程权衡把握扎实，表达有据可查。"
            if overall >= 4.0 and not weaknesses
            else f"已完成 {len(evaluated)} 道基于仓库证据的项目深挖题，识别出 {len(weaknesses)} 项待回看巩固的模块边界。"
        ),
    }
