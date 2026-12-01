import { type FormEvent, useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Award,
  BookOpenCheck,
  CheckCircle2,
  Code2,
  Compass,
  LoaderCircle,
  Play,
  RotateCcw,
  Send,
  ShieldCheck,
} from "lucide-react";
import { api, type InterviewQuestionSummary, type InterviewSession } from "../api";
import type { ExternalCodeFocus } from "./EvidenceInspector";

type InterviewPaneProps = {
  workspaceId: string | null;
  workspaceName: string;
  onFocusCode: (focus: ExternalCodeFocus) => void;
  onJumpToLearningStep: (stepOrConceptKey: string, focus: ExternalCodeFocus) => void;
  onMasteryChanged: () => void;
  onNotify: (message: string) => void;
};

export default function InterviewPane({
  workspaceId,
  workspaceName,
  onFocusCode,
  onJumpToLearningStep,
  onMasteryChanged,
  onNotify,
}: InterviewPaneProps) {
  const [loading, setLoading] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [session, setSession] = useState<InterviewSession | null>(null);
  const [showSetup, setShowSetup] = useState(false);

  const [targetRole, setTargetRole] = useState("Python / AI 应用工程师");
  const [seniorityLevel, setSeniorityLevel] = useState<"junior" | "senior">("junior");
  const [questionCount, setQuestionCount] = useState(3);
  const [jdText, setJdText] = useState("");
  const [answerInput, setAnswerInput] = useState("");

  const onNotifyRef = useRef(onNotify);
  onNotifyRef.current = onNotify;

  const loadLatest = useCallback(async () => {
    if (!workspaceId) return;
    setLoading(true);
    try {
      const res = await api<{ session: InterviewSession | null }>(
        `/workspaces/${workspaceId}/interviews/latest`,
      );
      setSession(res.session);
      setShowSetup(!res.session);
    } catch (error) {
      onNotifyRef.current(
        error instanceof Error ? error.message : "读取面试演练记录失败。",
      );
    } finally {
      setLoading(false);
    }
  }, [workspaceId]);

  useEffect(() => {
    setSession(null);
    setAnswerInput("");
    if (workspaceId) {
      void loadLatest();
    }
  }, [workspaceId, loadLatest]);

  async function handleStartSession(event: FormEvent) {
    event.preventDefault();
    if (!workspaceId || submitting || !targetRole.trim()) return;
    setSubmitting(true);
    try {
      const res = await api<{ session: InterviewSession }>(
        `/workspaces/${workspaceId}/interviews`,
        {
          method: "POST",
          body: JSON.stringify({
            target_role: targetRole.trim(),
            seniority_level: seniorityLevel,
            jd_text: jdText.trim(),
            question_count: questionCount,
          }),
        },
      );
      setSession(res.session);
      setShowSetup(false);
      setAnswerInput("");
      onNotify("已开启基于当前仓库真实证据的项目深挖面试。");
    } catch (error) {
      onNotify(error instanceof Error ? error.message : "启动面试演练失败。");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleSubmitAnswer(event: FormEvent) {
    event.preventDefault();
    const clean = answerInput.trim();
    if (!workspaceId || !session || !clean || submitting) return;
    setSubmitting(true);
    try {
      const res = await api<{
        outcome: "probe" | "next_question" | "completed";
        session: InterviewSession;
      }>(`/workspaces/${workspaceId}/interviews/${session.session_id}/answer`, {
        method: "POST",
        body: JSON.stringify({ answer: clean }),
      });
      setSession(res.session);
      setAnswerInput("");
      if (res.outcome === "next_question" || res.outcome === "completed") {
        onMasteryChanged();
      }
      if (res.outcome === "completed") {
        onNotify("本场项目深挖面试已结题，三维复盘报告已生成并同步至掌握账本。");
      }
    } catch (error) {
      onNotify(error instanceof Error ? error.message : "提交面试回答失败。");
    } finally {
      setSubmitting(false);
    }
  }

  function reviewWeakness(item: InterviewQuestionSummary, jumpToTour: boolean) {
    if (!workspaceId) return;
    const focus: ExternalCodeFocus = {
      workspaceId,
      path: item.anchor.path,
      startLine: item.anchor.start_line,
      endLine: item.anchor.end_line,
      symbol: item.anchor.symbol,
      title: `${item.aspect_label} 复盘核查`,
    };
    if (jumpToTour) {
      onJumpToLearningStep(item.linked_step_id || item.concept_key, focus);
    } else {
      onFocusCode(focus);
    }
  }

  if (!workspaceId) {
    return (
      <div className="conversation-column">
        <div className="empty-state">
          <h2>请先选择一个本地代码目录</h2>
          <p>绑定仓库后即可开启基于真实源码事实的项目深挖面试演练。</p>
        </div>
      </div>
    );
  }

  const activeQ = session?.active_question || null;
  const report = session?.report || null;

  return (
    <div className="conversation-column learning-column">
      <div className="learning-scroll">
        <section className="interview-card" aria-label="项目深挖面试演练">
          <div className="section-header-bar">
            <div>
              <div className="conversation-eyebrow">
                <span /> DUAL-SOURCE ORTHOGONAL INTERVIEW · {workspaceName}
              </div>
              <h2>基于仓库源码证据的项目深挖面试演练</h2>
            </div>
            {session && (
              <button
                type="button"
                className="quiet-button"
                onClick={() => setShowSetup((prev) => !prev)}
              >
                <RotateCcw size={14} />
                <span>{showSetup ? "返回当前场次" : "新开一场演练"}</span>
              </button>
            )}
          </div>

          {loading ? (
            <div className="drawer-loading">
              <LoaderCircle className="spin" size={18} /> 正在恢复面试演练进度…
            </div>
          ) : showSetup || !session ? (
            <form className="interview-setup-form" onSubmit={(event) => void handleStartSession(event)}>
              <div className="orthogonal-policy-banner">
                <ShieldCheck size={16} />
                <span>
                  <b>双源正交保证：</b>本地仓库真实源码是唯一事实判据；下方填写的岗位与 JD 仅用于调整模块抽题权重偏置，绝不用外部通用八股答案覆盖你的项目实现。
                </span>
              </div>

              <div className="interview-form-grid">
                <label className="diagnosis-group">
                  <span>目标岗位方向</span>
                  <input
                    value={targetRole}
                    onChange={(event) => setTargetRole(event.target.value)}
                    placeholder="如：Python 后端工程师 / AI Agent 工程师 / 全栈工程师"
                    maxLength={80}
                    required
                  />
                </label>

                <label className="diagnosis-group">
                  <span>考察职级梯度</span>
                  <div className="choice-pills">
                    <button
                      type="button"
                      className={`choice-pill ${seniorityLevel === "junior" ? "choice-pill-active" : ""}`}
                      onClick={() => setSeniorityLevel("junior")}
                    >
                      初级 / 校招（实现链路与直接边界）
                    </button>
                    <button
                      type="button"
                      className={`choice-pill ${seniorityLevel === "senior" ? "choice-pill-active" : ""}`}
                      onClick={() => setSeniorityLevel("senior")}
                    >
                      高级 / 资深（并发一致性与工程权衡）
                    </button>
                  </div>
                </label>

                <label className="diagnosis-group">
                  <span>演练题量（一次问一道）</span>
                  <div className="choice-pills">
                    {[2, 3, 4].map((cnt) => (
                      <button
                        type="button"
                        key={cnt}
                        className={`choice-pill ${questionCount === cnt ? "choice-pill-active" : ""}`}
                        onClick={() => setQuestionCount(cnt)}
                      >
                        {cnt} 道深挖题
                      </button>
                    ))}
                  </div>
                </label>
              </div>

              <label className="diagnosis-group">
                <span>可选粘贴岗位描述（JD，仅作选题偏置）</span>
                <textarea
                  rows={3}
                  value={jdText}
                  onChange={(event) => setJdText(event.target.value)}
                  placeholder="可选：粘贴岗位要求（例如关注高并发、SQLite 存储、RAG 评测或 React 流式状态），系统将优先抽取本仓库中交集最大的模块深挖…"
                  maxLength={3000}
                />
              </label>

              <div className="interview-setup-actions">
                <button type="submit" className="primary-button" disabled={submitting}>
                  {submitting ? <LoaderCircle className="spin" size={15} /> : <Play size={15} />}
                  <span>开始单题逐轮深挖演练</span>
                </button>
              </div>
            </form>
          ) : session.status === "active" && activeQ ? (
            <div className="interview-live-panel">
              <div className="interview-progress-strip">
                <span className="interview-step-pill">
                  第 {activeQ.question_order} / {session.total_questions} 题
                </span>
                <span className="interview-aspect-pill">考察切面：{activeQ.aspect_label}</span>
                <span className="interview-probe-pill">
                  递进追问：{activeQ.probe_count} / {activeQ.max_probes} 轮
                </span>
              </div>

              {/* 已完成的前序题目简要折叠 */}
              {session.questions
                .filter((q) => q.status === "completed")
                .map((doneQ) => (
                  <div className="completed-q-summary" key={doneQ.question_id}>
                    <CheckCircle2 size={15} />
                    <span>
                      已完成第 {doneQ.question_order} 题（{doneQ.aspect_label}）· 单题均分{" "}
                      {doneQ.evaluation?.overall_score ?? "-"} / 5
                    </span>
                  </div>
                ))}

              <div className="interview-question-stage">
                <div className="interview-interviewer-card">
                  <div className="interviewer-meta">
                    <BookOpenCheck size={16} />
                    <b>面试官首问（设计动机与实现细节）</b>
                  </div>
                  <p>{activeQ.prompt}</p>
                </div>

                {activeQ.conversation.map((turn, idx) => (
                  <div
                    key={`${idx}-${turn.role}`}
                    className={`interview-turn interview-turn-${turn.role}`}
                  >
                    <b>
                      {turn.role === "user"
                        ? "你的回答"
                        : `面试官追问 (${Math.ceil((idx + 1) / 2)}/${activeQ.max_probes})`}
                    </b>
                    <p>{turn.content}</p>
                  </div>
                ))}

                <form className="practice-form" onSubmit={(event) => void handleSubmitAnswer(event)}>
                  <textarea
                    rows={4}
                    value={answerInput}
                    onChange={(event) => setAnswerInput(event.target.value)}
                    placeholder={
                      activeQ.probe_count === 0
                        ? "请结合本仓库的真实代码设计动机、输入输出与核心机制回答…"
                        : "请针对面试官追问的异常边界、故障场景或工程取舍作答…"
                    }
                    disabled={submitting}
                  />
                  <div className="practice-form-actions">
                    <small className="interview-hint-note">
                      提示：面试进行中不自动剧透源码答案；本题最多递进追问 {activeQ.max_probes} 轮后进入下一题。
                    </small>
                    <button
                      type="submit"
                      className="primary-button"
                      disabled={submitting || !answerInput.trim()}
                    >
                      {submitting ? <LoaderCircle className="spin" size={15} /> : <Send size={15} />}
                      <span>提交本题回答</span>
                    </button>
                  </div>
                </form>
              </div>
            </div>
          ) : report ? (
            <div className="interview-report-panel" role="region" aria-label="面试三维结题复盘报告">
              <div className="report-banner">
                <Award size={22} />
                <div>
                  <h3>
                    结题复盘总评：{report.overall_score} / 5 分（{report.target_role} ·{" "}
                    {report.seniority_level === "senior" ? "高级职级标准" : "初级职级标准"}）
                  </h3>
                  <p>{report.summary_verdict}</p>
                </div>
              </div>

              <div className="dimension-score-grid">
                {Object.entries(report.dimensions).map(([key, dim]) => (
                  <div className="dimension-score-card" key={key}>
                    <span>{dim.label}</span>
                    <b>
                      {dim.score} <small>/ {dim.max_score}</small>
                    </b>
                  </div>
                ))}
              </div>

              {report.weaknesses.length > 0 && (
                <div className="weakness-linkback-box">
                  <div className="weakness-box-head">
                    <AlertTriangle size={16} />
                    <b>薄弱项回链学习路线（点击直接定位源码或回到导览步巩固）</b>
                  </div>
                  {report.weaknesses.map((weak) => (
                    <div className="weakness-item-row" key={weak.question_order}>
                      <div>
                        <b>
                          第 {weak.question_order} 题 · {weak.aspect_label}（{weak.anchor.path}）
                        </b>
                        <p>{weak.review_advice}</p>
                      </div>
                      <div className="weakness-item-btns">
                        <button
                          type="button"
                          className="quiet-button quiet-button-accent"
                          onClick={() => reviewWeakness(weak, false)}
                        >
                          <Code2 size={13} /> 右侧核对源码
                        </button>
                        <button
                          type="button"
                          className="primary-button btn-sm"
                          onClick={() => reviewWeakness(weak, true)}
                        >
                          <Compass size={13} /> 回到学习导览复习
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}

              <div className="report-question-breakdown">
                <h4>逐题明细对照</h4>
                {report.question_summaries.map((qs) => (
                  <div className="report-q-card" key={qs.question_order}>
                    <div className="report-q-head">
                      <b>
                        Q{qs.question_order} · {qs.aspect_label}
                      </b>
                      <span>
                        事实 {qs.factual_accuracy}/5 · 推理 {qs.engineering_reasoning}/5 · 表达{" "}
                        {qs.expression_clarity}/5
                      </span>
                    </div>
                    <p className="report-q-prompt">{qs.prompt}</p>
                    {qs.strengths.length > 0 && (
                      <div className="report-q-line good">
                        亮点：{qs.strengths.join("；")}
                      </div>
                    )}
                    {qs.gaps.length > 0 && (
                      <div className="report-q-line warn">
                        待补齐依据：{qs.gaps.join("；")}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </div>
          ) : null}
        </section>
      </div>
    </div>
  );
}
