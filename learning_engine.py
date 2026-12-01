# 文件用途：实现前置隐藏 Rubric 的有界费曼验证 LangGraph 状态机与结构化缺口诊断。
"""Pre-grounded Hidden Rubric Feynman verification subgraph with bounded probing."""

from __future__ import annotations

import ast
import json
import re
from typing import Any, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from project_docs import read_workspace_snippet
from repo_map import SmartAnchor, build_repo_graph
from repo_search import compute_content_hash

MAX_PRACTICE_PROBES = 2
QUESTION_TYPES = ("explain_causality", "predict_next", "locate_responsibility")


class HiddenRubric(TypedDict):
    target_anchor: dict[str, Any]
    must_cover_points: list[str]
    key_terms: list[str]
    common_misconceptions: list[dict[str, str]]
    progressive_hints: list[str]


class PracticeTurnState(TypedDict, total=False):
    action: Literal["hint", "answer"]
    question_prompt: str
    hidden_rubric: HiddenRubric
    conversation: list[dict[str, str]]
    user_answer: str
    hint_level_used: int
    probe_count: int
    max_probes: int
    outcome_kind: Literal["hint", "probe", "evaluated"]
    hint_text: str
    probe_question: str
    diagnosis: dict[str, Any]


def _extract_code_signals(snippet: str, symbol: str) -> tuple[list[str], list[str]]:
    """Extract deterministic identifiers, calls, and control branches from source snippet."""

    calls: list[str] = []
    returns_or_raises: list[str] = []
    try:
        tree = ast.parse(snippet)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    calls.append(node.func.id)
                elif isinstance(node.func, ast.Attribute):
                    calls.append(node.func.attr)
            elif isinstance(node, ast.Raise):
                returns_or_raises.append("异常边界拦截")
            elif isinstance(node, ast.With) or isinstance(node, ast.AsyncWith):
                returns_or_raises.append("上下文/锁资源托管")
    except SyntaxError:
        for tok in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]{3,})\s*\(", snippet):
            if tok not in {"function", "if", "for", "while", "switch", "catch", "return"}:
                calls.append(tok)

    filtered_calls = [
        c for c in dict.fromkeys(calls)
        if c not in {"str", "int", "len", "list", "dict", "set", "bool", "print", "isinstance", symbol.split(".")[-1]}
    ]
    return filtered_calls[:5], list(dict.fromkeys(returns_or_raises))[:3]


def _parse_json_object(raw: str) -> dict[str, Any] | None:
    clean = raw.strip()
    fenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", clean, flags=re.IGNORECASE | re.DOTALL).strip()
    for candidate in (clean, fenced):
        if not candidate.startswith("{"):
            continue
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


async def generate_step_challenge(
    root: str,
    step: dict[str, Any],
    *,
    question_type: str = "explain_causality",
    llm: Any = None,
) -> dict[str, Any]:
    """Read real target source lines and lock a server-side HiddenRubric before showing the question."""

    qtype = question_type if question_type in QUESTION_TYPES else "explain_causality"
    path = str(step["path"])
    symbol = str(step.get("symbol") or "module")
    start_line = int(step.get("start_line") or 1)
    end_line = int(step.get("end_line") or max(start_line, 40))

    snippet_info = read_workspace_snippet(root, path, start_line=start_line, end_line=end_line)
    snippet_text = str(snippet_info["content"])
    actual_start = int(snippet_info["start_line"])
    actual_end = int(snippet_info["end_line"])
    current_hash = compute_content_hash(snippet_text)

    repo_graph = build_repo_graph(root)
    callees = list(repo_graph.out_edges.get(path, {}).keys())[:3]
    callers = list(repo_graph.in_edges.get(path, {}).keys())[:3]
    code_calls, control_traits = _extract_code_signals(snippet_text, symbol)

    anchor = SmartAnchor(
        path=path,
        symbol=symbol,
        start_line=actual_start,
        end_line=actual_end,
        content_hash=current_hash,
    )

    # Deterministic baseline prompt & HiddenRubric grounded in actual AST/source
    if qtype == "predict_next":
        prompt_text = (
            f"不翻看后续文件，请根据 `{path}` 中 `{symbol}`（L{actual_start}–L{actual_end}）的实现，"
            f"预测当它完成核心处理后，数据或状态会流向哪个下游函数/存储层？如果中途遇到异常输入会怎样处理？"
        )
    elif qtype == "locate_responsibility":
        prompt_text = (
            f"假设线上需要修改与 `{symbol}` 相关的状态或边界校验逻辑，哪些职责属于 `{path}` 本身，"
            f"哪些职责被委托给了它调用的外部模块（如 {', '.join(callees[:2]) or '下游依赖'}）？请用自己的话划清边界。"
        )
    else:
        prompt_text = (
            f"请合上代码提示，不用生僻术语，用自己的话讲清楚 `{path}` 中的 `{symbol}` "
            f"（L{actual_start}–L{actual_end}）接收什么输入、做了哪步关键转换或校验，以及为什么这样设计？"
        )

    must_cover = [
        f"说明 `{symbol}` 在 `{path}`（L{actual_start}–L{actual_end}）中的核心输入与职责定位",
    ]
    if code_calls:
        must_cover.append(f"提及关键内部调用或协作步骤（如 {', '.join(code_calls[:3])}）")
    if callees:
        must_cover.append(f"区分当前文件与下游模块（{', '.join(callees[:2])}）的职责边界")
    elif control_traits:
        must_cover.append(f"说明代码中的 {', '.join(control_traits)} 保护机制")

    preview_lines = [ln.strip() for ln in snippet_text.splitlines() if ln.strip()][:4]
    hint_1 = (
        f"线索 1（模块与符号定位）：关注 `{path}` 的 `{symbol}`，"
        f"{'它与 ' + ', '.join(callees[:2]) + ' 有直接协作' if callees else '留意其中的核心调用 ' + ', '.join(code_calls[:2])}。"
    )
    hint_2 = (
        f"线索 2（关键源码片段 L{actual_start}–L{min(actual_end, actual_start + 12)}）："
        f"回看这几行实现：`{' / '.join(preview_lines[:3])[:160]}`，思考它修改或返回了什么状态。"
    )

    misconceptions = [
        {
            "pair": f"{path} 当前职责 vs {' / '.join(callees[:2]) if callees else (' / '.join(callers[:2]) if callers else '外层调用方职责')}",
            "clarification": f"`{symbol}` 只负责本层处理与边界守卫，不应把上下游模块的状态职责混为一谈。",
        }
    ]

    key_terms = [
        t for t in dict.fromkeys([symbol.split(".")[-1], *code_calls[:4], *[Path_p.split("/")[-1].split(".")[0] for Path_p in callees[:2]]])
        if t and len(t) >= 2
    ]

    if llm is not None:
        try:
            resp = await llm.ainvoke(
                [
                    SystemMessage(
                        "你是苏格拉底式代码导师。请严格基于提供的真实源码块生成一道检验真实理解的问题与服务端隐藏评分标准。"
                        "只输出严格 JSON：{"
                        "\"prompt\": \"展示给学习者的题干（要求不看提示复述因果/预测下游/划清模块职责）\", "
                        "\"must_cover_points\": [\"得分要点1\", \"得分要点2\", \"得分要点3\"], "
                        "\"key_terms\": [\"关键词1\", \"关键词2\"], "
                        "\"common_misconceptions\": [{\"pair\": \"概念A vs 概念B\", \"clarification\": \"区分说明\"}], "
                        "\"progressive_hints\": [\"线索1：只提示责任模块或函数名，不剧透答案\", \"线索2：提示局部关键代码位置与变量，不直接给答案\"]"
                        "}。"
                    ),
                    HumanMessage(
                        json.dumps(
                            {
                                "question_type": qtype,
                                "path": path,
                                "symbol": symbol,
                                "lines": f"{actual_start}-{actual_end}",
                                "callees": callees,
                                "callers": callers,
                                "source_snippet": snippet_text[:2600],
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
                if isinstance(parsed.get("must_cover_points"), list):
                    pts = [str(x).strip() for x in parsed["must_cover_points"] if str(x).strip()]
                    if pts:
                        must_cover = pts[:4]
                if isinstance(parsed.get("key_terms"), list):
                    kts = [str(x).strip() for x in parsed["key_terms"] if str(x).strip()]
                    if kts:
                        key_terms = kts[:8]
                if isinstance(parsed.get("common_misconceptions"), list):
                    mcs = [
                        {
                            "pair": str(m.get("pair") or "").strip(),
                            "clarification": str(m.get("clarification") or "").strip(),
                        }
                        for m in parsed["common_misconceptions"]
                        if isinstance(m, dict) and str(m.get("pair") or "").strip()
                    ]
                    if mcs:
                        misconceptions = mcs[:3]
                if isinstance(parsed.get("progressive_hints"), list) and len(parsed["progressive_hints"]) >= 2:
                    h1 = str(parsed["progressive_hints"][0]).strip()
                    h2 = str(parsed["progressive_hints"][1]).strip()
                    if h1 and h2:
                        hint_1, hint_2 = h1[:260], h2[:300]
        except Exception:
            pass

    hidden_rubric: HiddenRubric = {
        "target_anchor": anchor.to_dict(),
        "must_cover_points": must_cover,
        "key_terms": key_terms,
        "common_misconceptions": misconceptions,
        "progressive_hints": [hint_1, hint_2],
    }

    return {
        "question_type": qtype,
        "prompt": prompt_text,
        "anchor": anchor.to_dict(),
        "hidden_rubric": hidden_rubric,
    }


def build_practice_turn_graph(llm: Any = None):
    """Compile the bounded Feynman verification StateGraph (hint -> probe <= 2 -> gap diagnosis)."""

    def route_entry(state: PracticeTurnState) -> Literal["deliver_hint", "evaluate_submission"]:
        return "deliver_hint" if state.get("action") == "hint" else "evaluate_submission"

    def deliver_hint_node(state: PracticeTurnState) -> dict[str, Any]:
        rubric = state["hidden_rubric"]
        hints = rubric.get("progressive_hints") or []
        current_level = int(state.get("hint_level_used", 0))
        next_level = min(len(hints), current_level + 1)
        chosen_hint = (
            hints[next_level - 1]
            if next_level >= 1 and hints
            else "请回看右侧高亮的目标函数入参与返回值边界。"
        )
        return {
            "hint_level_used": next_level,
            "outcome_kind": "hint",
            "hint_text": chosen_hint,
        }

    async def evaluate_submission_node(state: PracticeTurnState) -> dict[str, Any]:
        rubric = state["hidden_rubric"]
        user_answer = str(state.get("user_answer") or "").strip()
        conversation = list(state.get("conversation") or [])
        probe_count = int(state.get("probe_count", 0))
        max_probes = min(MAX_PRACTICE_PROBES, int(state.get("max_probes", MAX_PRACTICE_PROBES)))
        anchor = rubric["target_anchor"]
        must_cover = rubric.get("must_cover_points") or []
        key_terms = rubric.get("key_terms") or []
        misconceptions = rubric.get("common_misconceptions") or []

        combined_user_text = " ".join(
            [*(turn["content"] for turn in conversation if turn.get("role") == "user"), user_answer]
        )

        llm_result: dict[str, Any] | None = None
        if llm is not None:
            try:
                resp = await llm.ainvoke(
                    [
                        SystemMessage(
                            "你是严格且诚实的代码理解评估器。对照隐藏评分标准评估学习者回答，严禁在追问中直接泄露标准答案。"
                            "输出严格 JSON：{"
                            "\"ambiguous\": true或false（仅当回答有部分合理想法但关键因果含糊时为true）, "
                            "\"probe_question\": \"若需要追问，给出1句针对性追问（不剧透答案）\", "
                            "\"score\": 1到5的整数, "
                            "\"strengths\": [\"讲对的具体点\"], "
                            "\"missing_points\": [\"遗漏的关键点\"], "
                            "\"confused_concepts\": [{\"pair\": \"混淆概念A vs 概念B\", \"clarification\": \"结合源码的澄清\"}], "
                            "\"next_action\": \"具体回看建议\""
                            "}。"
                        ),
                        HumanMessage(
                            json.dumps(
                                {
                                    "question": state.get("question_prompt", ""),
                                    "hidden_rubric": rubric,
                                    "history": conversation,
                                    "latest_user_answer": user_answer,
                                    "probe_count": probe_count,
                                    "max_probes": max_probes,
                                },
                                ensure_ascii=False,
                            )
                        ),
                    ]
                )
                llm_result = _parse_json_object(str(getattr(resp, "content", "")))
            except Exception:
                llm_result = None

        if llm_result is not None:
            is_ambiguous = bool(llm_result.get("ambiguous"))
            probe_q = str(llm_result.get("probe_question") or "").strip()
            raw_score = llm_result.get("score")
            score = max(1, min(5, int(raw_score))) if isinstance(raw_score, int) else 3
            strengths = [str(x).strip() for x in (llm_result.get("strengths") or []) if str(x).strip()][:4]
            missing_pts = [str(x).strip() for x in (llm_result.get("missing_points") or []) if str(x).strip()][:4]
            confusions = [
                {
                    "pair": str(c.get("pair") or "").strip(),
                    "clarification": str(c.get("clarification") or "").strip(),
                }
                for c in (llm_result.get("confused_concepts") or [])
                if isinstance(c, dict) and str(c.get("pair") or "").strip()
            ][:3]
            next_action = str(llm_result.get("next_action") or "").strip()
        else:
            # Deterministic offline rubric evaluation
            folded = combined_user_text.casefold()
            matched_terms = [t for t in key_terms if t.casefold() in folded]
            char_len = len(combined_user_text.strip())
            vague_markers = any(tok in combined_user_text for tok in ("不确定", "好像", "大概", "猜", "不知道"))

            if char_len < 18 or (len(matched_terms) == 0 and char_len < 45):
                is_ambiguous = True
                score = 2
            elif vague_markers and len(matched_terms) < max(1, len(key_terms) // 2):
                is_ambiguous = True
                score = 3
            else:
                is_ambiguous = False
                coverage_ratio = len(matched_terms) / max(1, min(3, len(key_terms)))
                if coverage_ratio >= 0.66 and char_len >= 35:
                    score = 5 if char_len >= 65 else 4
                elif coverage_ratio >= 0.33 or char_len >= 35:
                    score = 3
                else:
                    score = 2

            strengths = (
                [f"准确提到了核心要素：{', '.join(matched_terms[:3])}"]
                if matched_terms
                else ["尝试用自己的语言梳理了模块执行脉络"]
            )
            missing_pts = must_cover[1:] if score >= 4 else must_cover
            confusions = misconceptions if score < 4 else []
            probe_q = (
                f"你的回答提到了部分方向，但还没讲清 `{anchor['symbol']}` 的具体触发条件或下游状态去向："
                f"当它处理完输入后，究竟更新了哪一层数据或返回了什么结构？"
            )
            next_action = (
                f"回看 `{anchor['path']}` 第 {anchor['start_line']}–{anchor['end_line']} 行 `{anchor['symbol']}`，"
                f"重点核对：{must_cover[0]}"
            )

        # Enforce strict bounded probing cap (never exceed MAX_PRACTICE_PROBES = 2)
        if is_ambiguous and probe_count < max_probes and probe_q:
            updated_conv = [
                *conversation,
                {"role": "user", "content": user_answer},
                {"role": "assistant", "content": probe_q},
            ]
            return {
                "conversation": updated_conv,
                "probe_count": probe_count + 1,
                "outcome_kind": "probe",
                "probe_question": probe_q,
            }

        mastery_status = "mastered" if score >= 4 else "needs_review"
        if not strengths:
            strengths = ["给出了可核查的因果描述"] if score >= 4 else ["完成了本步主动复述尝试"]
        if score < 4 and not confusions and misconceptions:
            confusions = misconceptions[:1]
        if not next_action:
            next_action = (
                f"已掌握 `{anchor['symbol']}` 核心职责，可继续下一站导览。"
                if score >= 4
                else f"建议回看 `{anchor['path']}` L{anchor['start_line']}–L{anchor['end_line']} 后再做一次复述。"
            )

        diagnosis = {
            "score": score,
            "max_score": 5,
            "mastery_status": mastery_status,
            "strengths": strengths,
            "missing_points": missing_pts,
            "confused_concepts": confusions,
            "next_action": next_action,
            "review_anchor": anchor,
            "probes_used": probe_count,
        }
        updated_conv = [*conversation, {"role": "user", "content": user_answer}]
        return {
            "conversation": updated_conv,
            "outcome_kind": "evaluated",
            "diagnosis": diagnosis,
        }

    builder = StateGraph(PracticeTurnState)
    builder.add_node("deliver_hint", deliver_hint_node)
    builder.add_node("evaluate_submission", evaluate_submission_node)
    builder.add_conditional_edges(
        START,
        route_entry,
        {"deliver_hint": "deliver_hint", "evaluate_submission": "evaluate_submission"},
    )
    builder.add_edge("deliver_hint", END)
    builder.add_edge("evaluate_submission", END)
    return builder.compile()
