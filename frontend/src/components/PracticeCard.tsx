import { type FormEvent, useEffect, useState } from "react";
import {
  AlertTriangle,
  Award,
  CheckCircle2,
  Code2,
  HelpCircle,
  Lightbulb,
  LoaderCircle,
  Send,
} from "lucide-react";
import {
  api,
  type LearningStep,
  type MasteryRecord,
  type PracticeChallenge,
  type PracticeQuestionType,
} from "../api";
import type { ExternalCodeFocus } from "./EvidenceInspector";

type PracticeCardProps = {
  workspaceId: string;
  step: LearningStep;
  onFocusCode: (focus: ExternalCodeFocus) => void;
  onMasteryUpdated: (record: MasteryRecord) => void;
  onNotify: (message: string) => void;
};

const QUESTION_TYPE_OPTIONS: Array<[PracticeQuestionType, string]> = [
  ["explain_causality", "无术语复述因果"],
  ["predict_next", "预测下游流向"],
  ["locate_responsibility", "划清模块职责边界"],
];

export default function PracticeCard({
  workspaceId,
  step,
  onFocusCode,
  onMasteryUpdated,
  onNotify,
}: PracticeCardProps) {
  const [questionType, setQuestionType] = useState<PracticeQuestionType>("explain_causality");
  const [challenge, setChallenge] = useState<PracticeChallenge | null>(null);
  const [loading, setLoading] = useState(false);
  const [answerText, setAnswerText] = useState("");

  useEffect(() => {
    setChallenge(null);
    setAnswerText("");
  }, [step.step_id]);

  async function startChallenge(selectedType: PracticeQuestionType = questionType) {
    if (loading) return;
    setLoading(true);
    try {
      const res = await api<{ challenge: PracticeChallenge }>(
        `/workspaces/${workspaceId}/learning-steps/${step.step_id}/challenge`,
        {
          method: "POST",
          body: JSON.stringify({ question_type: selectedType }),
        },
      );
      setChallenge(res.challenge);
      setAnswerText("");
    } catch (error) {
      onNotify(error instanceof Error ? error.message : "无法生成理解检验题。");
    } finally {
      setLoading(false);
    }
  }

  async function requestHint() {
    if (!challenge || loading || challenge.status !== "active") return;
    setLoading(true);
    try {
      const res = await api<{ challenge: PracticeChallenge; hint: string }>(
        `/workspaces/${workspaceId}/challenges/${challenge.challenge_id}/hint`,
        { method: "POST" },
      );
      setChallenge(res.challenge);
    } catch (error) {
      onNotify(error instanceof Error ? error.message : "获取代码线索失败。");
    } finally {
      setLoading(false);
    }
  }

  async function submitAnswer(event: FormEvent) {
    event.preventDefault();
    const clean = answerText.trim();
    if (!challenge || !clean || loading || challenge.status !== "active") return;
    setLoading(true);
    try {
      const res = await api<{
        outcome: "probe" | "evaluated";
        challenge: PracticeChallenge;
        mastery: MasteryRecord | null;
      }>(`/workspaces/${workspaceId}/challenges/${challenge.challenge_id}/submit`, {
        method: "POST",
        body: JSON.stringify({ answer: clean }),
      });
      setChallenge(res.challenge);
      setAnswerText("");
      if (res.outcome === "evaluated" && res.mastery) {
        onMasteryUpdated(res.mastery);
        onNotify(
          res.mastery.status === "mastered"
            ? "费曼验证通过！已记入项目掌握账本。"
            : "已生成具体理解缺口诊断，可回看对应源码片段巩固。",
        );
      }
    } catch (error) {
      onNotify(error instanceof Error ? error.message : "提交练习回答失败。");
    } finally {
      setLoading(false);
    }
  }

  const diagnosis = challenge?.diagnosis || null;

  return (
    <div className="practice-box" aria-label="关键处边读边验证">
      <div className="practice-box-head">
        <div className="practice-title-row">
          <HelpCircle size={16} />
          <b>边读边验证（前置锁定源码 Rubric · 最多 2 轮追问）</b>
        </div>
        <div className="practice-type-pills">
          {QUESTION_TYPE_OPTIONS.map(([val, label]) => (
            <button
              type="button"
              key={val}
              className={`mini-pill ${questionType === val ? "mini-pill-active" : ""}`}
              onClick={() => {
                setQuestionType(val);
                if (challenge) void startChallenge(val);
              }}
              disabled={loading}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {!challenge ? (
        <div className="practice-Launch-row">
          <p>
            合上提示，用一个简短问题核实你是否真正读懂了 `{step.symbol || step.path}` 的调用因果与职责边界。
          </p>
          <button
            type="button"
            className="primary-button"
            onClick={() => void startChallenge(questionType)}
            disabled={loading}
          >
            {loading ? <LoaderCircle className="spin" size={15} /> : <Award size={15} />}
            <span>出一道理解检验题</span>
          </button>
        </div>
      ) : (
        <div className="practice-active-body">
          <div className="practice-question-banner">
            <span className="practice-q-tag">检验问题</span>
            <p>{challenge.prompt}</p>
          </div>

          {challenge.delivered_hints.length > 0 && (
            <div className="practice-hints-list">
              {challenge.delivered_hints.map((hint, idx) => (
                <div className="practice-hint-item" key={`${idx}-${hint}`}>
                  <Lightbulb size={14} />
                  <span>{hint}</span>
                </div>
              ))}
            </div>
          )}

          {challenge.conversation.length > 0 && (
            <div className="practice-dialogue">
              {challenge.conversation.map((turn, idx) => (
                <div
                  key={`${idx}-${turn.role}`}
                  className={`practice-turn practice-turn-${turn.role}`}
                >
                  <b>{turn.role === "user" ? "你的复述：" : `导师追问 (${Math.ceil((idx + 1) / 2)}/${challenge.max_probes})：`}</b>
                  <span>{turn.content}</span>
                </div>
              ))}
            </div>
          )}

          {challenge.status === "active" ? (
            <form className="practice-form" onSubmit={(event) => void submitAnswer(event)}>
              <textarea
                rows={3}
                value={answerText}
                onChange={(event) => setAnswerText(event.target.value)}
                placeholder={
                  challenge.probe_count > 0
                    ? "请针对导师的追问补充关键因果或边界条件…"
                    : "用你自己的话讲清输入、关键处理和下游影响（不必背诵术语）…"
                }
                disabled={loading}
              />
              <div className="practice-form-actions">
                <button
                  type="button"
                  className="quiet-button"
                  onClick={() => void requestHint()}
                  disabled={loading || challenge.hint_level_used >= challenge.max_hints}
                >
                  <Lightbulb size={14} />
                  <span>
                    {challenge.hint_level_used >= challenge.max_hints
                      ? `已展示全部线索 (${challenge.max_hints}/${challenge.max_hints})`
                      : `卡住了？获取渐进线索 (${challenge.hint_level_used + 1}/${challenge.max_hints})`}
                  </span>
                </button>
                <button
                  type="submit"
                  className="primary-button"
                  disabled={loading || !answerText.trim()}
                >
                  {loading ? <LoaderCircle className="spin" size={15} /> : <Send size={15} />}
                  <span>{challenge.probe_count > 0 ? "提交补充回答" : "提交理解复述"}</span>
                </button>
              </div>
            </form>
          ) : diagnosis ? (
            <div
              className={`diagnosis-result-card status-${diagnosis.mastery_status}`}
              role="region"
              aria-label="理解缺口诊断结果"
            >
              <div className="diagnosis-result-head">
                <div className="diagnosis-score-badge">
                  {diagnosis.mastery_status === "mastered" ? (
                    <CheckCircle2 size={18} />
                  ) : (
                    <AlertTriangle size={18} />
                  )}
                  <b>
                    参考评估：{diagnosis.score} / {diagnosis.max_score} 分 ·{" "}
                    {diagnosis.mastery_status === "mastered" ? "已独立讲清" : "存在理解缺口"}
                  </b>
                </div>
                <button
                  type="button"
                  className="quiet-button"
                  onClick={() => void startChallenge(questionType)}
                  disabled={loading}
                >
                  换个角度再练一题
                </button>
              </div>

              {diagnosis.strengths.length > 0 && (
                <div className="diagnosis-block good">
                  <b>讲对的要点：</b>
                  <ul>
                    {diagnosis.strengths.map((pt, i) => (
                      <li key={`${i}-${pt}`}>{pt}</li>
                    ))}
                  </ul>
                </div>
              )}

              {diagnosis.confused_concepts.length > 0 && (
                <div className="diagnosis-block warn">
                  <b>容易混淆的概念对照：</b>
                  {diagnosis.confused_concepts.map((item, i) => (
                    <div key={`${i}-${item.pair}`} className="confusion-pair-row">
                      <span className="confusion-pair-tag">{item.pair}</span>
                      <p>{item.clarification}</p>
                    </div>
                  ))}
                </div>
              )}

              <div className="diagnosis-foot-actions">
                <span>下一步建议：{diagnosis.next_action}</span>
                <button
                  type="button"
                  className="quiet-button quiet-button-accent"
                  onClick={() =>
                    onFocusCode({
                      workspaceId,
                      path: diagnosis.review_anchor.path,
                      startLine: diagnosis.review_anchor.start_line,
                      endLine: diagnosis.review_anchor.end_line,
                      symbol: diagnosis.review_anchor.symbol,
                      title: "缺口回看源码区间",
                    })
                  }
                >
                  <Code2 size={14} />
                  <span>
                    回看源码 {diagnosis.review_anchor.path}:L{diagnosis.review_anchor.start_line}–L
                    {diagnosis.review_anchor.end_line}
                  </span>
                </button>
              </div>
            </div>
          ) : null}
        </div>
      )}
    </div>
  );
}
