import { type FormEvent, type ReactNode, useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  Code2,
  Compass,
  FastForward,
  Layers,
  LoaderCircle,
  MessageSquarePlus,
  RefreshCw,
  Route,
  Sparkles,
} from "lucide-react";
import {
  api,
  type ArchitectureModule,
  type ArchitectureOverview,
  type LearningPlan,
  type LearningStep,
  type LearningStepStatus,
} from "../api";
import { MermaidDiagram } from "../MarkdownContent";
import type { ExternalCodeFocus } from "./EvidenceInspector";

type LearningWorkbenchProps = {
  workspaceId: string | null;
  workspaceName: string;
  busy: boolean;
  focusStepId?: string | null;
  onFocusCode: (focus: ExternalCodeFocus) => void;
  onAskAboutStep: (prompt: string) => void;
  onNotify: (message: string) => void;
  renderPracticeSlot?: (step: LearningStep) => ReactNode;
};

export default function LearningWorkbench({
  workspaceId,
  workspaceName,
  busy,
  focusStepId,
  onFocusCode,
  onAskAboutStep,
  onNotify,
  renderPracticeSlot,
}: LearningWorkbenchProps) {
  const [archLoading, setArchLoading] = useState(false);
  const [architecture, setArchitecture] = useState<ArchitectureOverview | null>(null);
  const [planLoading, setPlanLoading] = useState(false);
  const [creatingPlan, setCreatingPlan] = useState(false);
  const [plan, setPlan] = useState<LearningPlan | null>(null);
  const [activeStepIdx, setActiveStepIdx] = useState(0);
  const [selectedModuleId, setSelectedModuleId] = useState<string | null>(null);
  const [showPlanCreator, setShowPlanCreator] = useState(false);

  const [goalType, setGoalType] = useState<"overview" | "feature" | "concept">("overview");
  const [backgroundLevel, setBackgroundLevel] = useState<
    "beginner" | "intermediate" | "experienced"
  >("beginner");
  const [focusTopic, setFocusTopic] = useState("");

  const onNotifyRef = useRef(onNotify);
  onNotifyRef.current = onNotify;
  const onFocusCodeRef = useRef(onFocusCode);
  onFocusCodeRef.current = onFocusCode;

  const loadArchitecture = useCallback(
    async (forceRefresh = false) => {
      if (!workspaceId) return;
      setArchLoading(true);
      try {
        const res = await api<ArchitectureOverview>(
          `/workspaces/${workspaceId}/architecture${forceRefresh ? "?refresh=true" : ""}`,
        );
        setArchitecture(res);
      } catch (error) {
        onNotifyRef.current(
          error instanceof Error ? error.message : "无法构建项目浅层架构图。",
        );
      } finally {
        setArchLoading(false);
      }
    },
    [workspaceId],
  );

  const loadPlan = useCallback(async () => {
    if (!workspaceId) return;
    setPlanLoading(true);
    try {
      const res = await api<{ plan: LearningPlan | null }>(
        `/workspaces/${workspaceId}/learning-plan`,
      );
      setPlan(res.plan);
      if (res.plan && res.plan.steps.length > 0) {
        const firstIncomplete = res.plan.steps.findIndex(
          (s) => s.status !== "completed" && s.status !== "skipped",
        );
        setActiveStepIdx(firstIncomplete >= 0 ? firstIncomplete : 0);
        setShowPlanCreator(false);
      } else {
        setShowPlanCreator(true);
      }
    } catch (error) {
      onNotifyRef.current(error instanceof Error ? error.message : "无法读取学习导览路线。");
    } finally {
      setPlanLoading(false);
    }
  }, [workspaceId]);

  useEffect(() => {
    setArchitecture(null);
    setPlan(null);
    setActiveStepIdx(0);
    setSelectedModuleId(null);
    if (workspaceId) {
      void loadArchitecture(false);
      void loadPlan();
    }
  }, [workspaceId, loadArchitecture, loadPlan]);

  useEffect(() => {
    if (!focusStepId || !plan) return;
    const idx = plan.steps.findIndex((s) => s.step_id === focusStepId || s.concept_key === focusStepId);
    if (idx >= 0) {
      setActiveStepIdx(idx);
    }
  }, [focusStepId, plan]);

  const currentStep: LearningStep | null =
    plan && plan.steps[activeStepIdx] ? plan.steps[activeStepIdx] : null;

  useEffect(() => {
    if (!workspaceId || !currentStep) return;
    setSelectedModuleId(currentStep.path);
    onFocusCodeRef.current({
      workspaceId,
      path: currentStep.path,
      startLine: currentStep.start_line,
      endLine: currentStep.end_line,
      symbol: currentStep.symbol,
      title: currentStep.title,
      drifted: currentStep.drifted,
    });
  }, [workspaceId, currentStep?.step_id, activeStepIdx]);

  async function handleGeneratePlan(event: FormEvent) {
    event.preventDefault();
    if (!workspaceId || creatingPlan) return;
    setCreatingPlan(true);
    try {
      const res = await api<{ plan: LearningPlan }>(`/workspaces/${workspaceId}/learning-plan`, {
        method: "POST",
        body: JSON.stringify({
          goal_type: goalType,
          focus_topic: focusTopic.trim(),
          background_level: backgroundLevel,
        }),
      });
      setPlan(res.plan);
      setActiveStepIdx(0);
      setShowPlanCreator(false);
      onNotify("已生成基于真实符号拓扑的分步代码导览。");
    } catch (error) {
      onNotify(error instanceof Error ? error.message : "生成学习路线失败。");
    } finally {
      setCreatingPlan(false);
    }
  }

  async function handleStepStatus(step: LearningStep, status: LearningStepStatus) {
    if (!workspaceId) return;
    try {
      const res = await api<{ plan: LearningPlan }>(
        `/workspaces/${workspaceId}/learning-steps/${step.step_id}`,
        {
          method: "PUT",
          body: JSON.stringify({ status }),
        },
      );
      if (res.plan) {
        setPlan(res.plan);
        if (
          (status === "completed" || status === "skipped") &&
          activeStepIdx + 1 < res.plan.steps.length
        ) {
          setActiveStepIdx(activeStepIdx + 1);
        }
      }
    } catch (error) {
      onNotify(error instanceof Error ? error.message : "更新学习步状态失败。");
    }
  }

  function inspectArchModule(mod: ArchitectureModule) {
    if (!workspaceId) return;
    setSelectedModuleId(mod.id);
    onFocusCodeRef.current({
      workspaceId,
      path: mod.anchor.path,
      startLine: mod.anchor.start_line,
      endLine: mod.anchor.end_line,
      symbol: mod.anchor.symbol,
      title: mod.role_label,
      drifted: false,
    });
  }

  if (!workspaceId) {
    return (
      <div className="conversation-column">
        <div className="empty-state">
          <h2>请先在左侧选择本地项目目录</h2>
          <p>绑定代码目录后，这里将自动提取零幻觉浅层架构图与可交互分步导览。</p>
        </div>
      </div>
    );
  }

  return (
    <div className="conversation-column learning-column">
      <div className="learning-scroll">
        {/* 第一张图：项目浅层架构图（讲清项目怎么运行） */}
        <section className="arch-overview-card" aria-label="项目浅层架构图">
          <div className="section-header-bar">
            <div>
              <div className="conversation-eyebrow">
                <span /> GRAPH 1 · 零幻觉项目浅层架构图
              </div>
              <h2>{workspaceName} · 入口与核心模块拓扑</h2>
            </div>
            <button
              type="button"
              className="quiet-button"
              onClick={() => void loadArchitecture(true)}
              disabled={archLoading}
            >
              <RefreshCw size={14} className={archLoading ? "spin" : ""} />
              <span>刷新拓扑</span>
            </button>
          </div>

          {archLoading && !architecture ? (
            <div className="drawer-loading">
              <LoaderCircle className="spin" size={18} /> 正在扫描仓库 AST 与 PageRank 中心度…
            </div>
          ) : architecture ? (
            <>
              <div className="arch-meta-row">
                <span>已索引安全文件：{architecture.total_files} 个</span>
                {architecture.entrypoints.length > 0 && (
                  <span>识别入口：{architecture.entrypoints.join("、")}</span>
                )}
                <span>点击任意模块卡片可在右侧打开源码锚点</span>
              </div>

              {architecture.mermaid && (
                <div className="markdown-mermaid-block">
                  <MermaidDiagram source={architecture.mermaid} />
                </div>
              )}

              <div className="arch-module-grid">
                {architecture.modules.map((mod) => (
                  <button
                    type="button"
                    key={mod.id}
                    className={`arch-module-card role-${mod.role} ${selectedModuleId === mod.id ? "arch-module-card-active" : ""}`}
                    onClick={() => inspectArchModule(mod)}
                  >
                    <div className="arch-module-top">
                      <b>{mod.path}</b>
                      <span className="arch-role-tag">{mod.role_label}</span>
                    </div>
                    <p>{mod.summary}</p>
                    <div className="arch-module-foot">
                      <span>入度 {mod.in_degree} · 出度 {mod.out_degree}</span>
                      {mod.key_symbols[0] && <code>{mod.key_symbols[0]}</code>}
                    </div>
                  </button>
                ))}
              </div>
            </>
          ) : null}
        </section>

        {/* 轻量目标与已有认知诊断 / 定制导览路线 */}
        <section className="tour-section-card" aria-label="分步代码学习导览">
          <div className="section-header-bar">
            <div>
              <div className="conversation-eyebrow">
                <span /> GRAPH 2 · 防漂移分步代码导览（CodeTour）
              </div>
              <h2>按你的目标与基础循序读代码</h2>
            </div>
            {plan && (
              <button
                type="button"
                className="quiet-button"
                onClick={() => setShowPlanCreator((prev) => !prev)}
              >
                <Compass size={14} />
                <span>{showPlanCreator ? "收起路线重设" : "调整学习目标"}</span>
              </button>
            )}
          </div>

          {(showPlanCreator || !plan) && !planLoading && (
            <form className="diagnosis-form" onSubmit={(event) => void handleGeneratePlan(event)}>
              <div className="diagnosis-row">
                <label className="diagnosis-group">
                  <span>1. 本次想学什么？</span>
                  <div className="choice-pills">
                    {[
                      ["overview", "了解项目全貌"],
                      ["feature", "追踪一条功能链路"],
                      ["concept", "深入某个关键概念"],
                    ].map(([val, label]) => (
                      <button
                        type="button"
                        key={val}
                        className={`choice-pill ${goalType === val ? "choice-pill-active" : ""}`}
                        onClick={() => setGoalType(val as "overview" | "feature" | "concept")}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </label>

                <label className="diagnosis-group">
                  <span>2. 你对当前仓库的基础？</span>
                  <div className="choice-pills">
                    {[
                      ["beginner", "首次打开仓库（先广度后调用链）"],
                      ["intermediate", "熟悉同类技术栈"],
                      ["experienced", "已读过部分源码（直奔核心）"],
                    ].map(([val, label]) => (
                      <button
                        type="button"
                        key={val}
                        className={`choice-pill ${backgroundLevel === val ? "choice-pill-active" : ""}`}
                        onClick={() =>
                          setBackgroundLevel(val as "beginner" | "intermediate" | "experienced")
                        }
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </label>
              </div>

              <div className="diagnosis-topic-row">
                <input
                  value={focusTopic}
                  onChange={(event) => setFocusTopic(event.target.value)}
                  placeholder={
                    goalType === "overview"
                      ? "可选：补充你最关心的模块关键词（留空则按全局中心度规划）"
                      : "输入想追踪的功能或概念关键词（用于注入 Personalized PageRank 种子偏置）"
                  }
                  maxLength={200}
                />
                <button type="submit" className="primary-button" disabled={creatingPlan || busy}>
                  {creatingPlan ? (
                    <LoaderCircle className="spin" size={15} />
                  ) : (
                    <Route size={15} />
                  )}
                  <span>生成分步导览</span>
                </button>
              </div>
            </form>
          )}

          {planLoading ? (
            <div className="drawer-loading">
              <LoaderCircle className="spin" size={18} /> 正在检查导览步骤与源码锚点状态…
            </div>
          ) : plan && plan.steps.length > 0 ? (
            <div className="codetour-container">
              <p className="plan-summary-banner">
                <Sparkles size={15} />
                <span>{plan.summary}</span>
              </p>

              {/* 步骤轨道 */}
              <div className="tour-step-rail" role="tablist" aria-label="学习导览步骤">
                {plan.steps.map((step, idx) => {
                  const active = idx === activeStepIdx;
                  return (
                    <button
                      type="button"
                      role="tab"
                      aria-selected={active}
                      key={step.step_id}
                      className={`tour-rail-item status-${step.status} ${active ? "tour-rail-active" : ""} ${step.drifted ? "tour-rail-drifted" : ""}`}
                      onClick={() => setActiveStepIdx(idx)}
                    >
                      <span className="tour-rail-num">{step.step_order}</span>
                      <span className="tour-rail-text">
                        <b>{step.path}</b>
                        <small>
                          {step.drifted
                            ? "源码已变更·待复核"
                            : step.status === "completed"
                              ? "已读懂"
                              : step.status === "skipped"
                                ? "已跳过"
                                : step.symbol || "核心片段"}
                        </small>
                      </span>
                    </button>
                  );
                })}
              </div>

              {/* 当前导览步详情卡 */}
              {currentStep && (
                <div className="tour-active-card">
                  <div className="tour-active-head">
                    <div>
                      <h3>{currentStep.title}</h3>
                      <div className="tour-anchor-bar">
                        <Code2 size={14} />
                        <code>
                          {currentStep.path}:L{currentStep.start_line}–L{currentStep.end_line}
                        </code>
                        {currentStep.symbol && (
                          <span className="tour-symbol-pill">{currentStep.symbol}</span>
                        )}
                        {currentStep.relocated && !currentStep.drifted && (
                          <span className="tour-heal-pill">
                            已自动跟随代码行平移重定位
                          </span>
                        )}
                        {currentStep.drifted && (
                          <span className="tour-drift-pill">
                            <AlertTriangle size={13} />
                            {currentStep.drift_reason || "关联源码已变更，建议复核"}
                          </span>
                        )}
                      </div>
                    </div>

                    <div className="tour-nav-btns">
                      <button
                        type="button"
                        className="quiet-button"
                        disabled={activeStepIdx === 0}
                        onClick={() => setActiveStepIdx((i) => Math.max(0, i - 1))}
                      >
                        <ArrowLeft size={14} /> 上一站
                      </button>
                      <button
                        type="button"
                        className="quiet-button"
                        disabled={activeStepIdx >= plan.steps.length - 1}
                        onClick={() =>
                          setActiveStepIdx((i) => Math.min(plan.steps.length - 1, i + 1))
                        }
                      >
                        下一站 <ArrowRight size={14} />
                      </button>
                    </div>
                  </div>

                  <div className="tour-guide-grid">
                    <div className="tour-guide-box">
                      <b>
                        <Layers size={14} /> 为什么看这一站
                      </b>
                      <p>{currentStep.why_it_matters}</p>
                    </div>
                    <div className="tour-guide-box">
                      <b>
                        <Compass size={14} /> 读代码抓手
                      </b>
                      <p>{currentStep.read_guide}</p>
                    </div>
                  </div>

                  <div className="tour-action-bar">
                    <button
                      type="button"
                      className="primary-button"
                      onClick={() => void handleStepStatus(currentStep, "completed")}
                    >
                      <CheckCircle2 size={15} />
                      <span>
                        {currentStep.status === "completed" ? "已标记读懂" : "标记本步已读懂"}
                      </span>
                    </button>
                    <button
                      type="button"
                      className="quiet-button"
                      onClick={() => void handleStepStatus(currentStep, "skipped")}
                    >
                      <FastForward size={14} />
                      <span>我已熟悉·跳过</span>
                    </button>
                    <button
                      type="button"
                      className="quiet-button quiet-button-accent"
                      onClick={() =>
                        onFocusCode({
                          workspaceId,
                          path: currentStep.path,
                          startLine: currentStep.start_line,
                          endLine: currentStep.end_line,
                          symbol: currentStep.symbol,
                          title: currentStep.title,
                          drifted: currentStep.drifted,
                        })
                      }
                    >
                      <Code2 size={14} />
                      <span>在右侧高亮这段源码</span>
                    </button>
                    <button
                      type="button"
                      className="quiet-button"
                      onClick={() =>
                        onAskAboutStep(
                          `我正在学习导览第 ${currentStep.step_order} 站「${currentStep.path}」中的 \`${currentStep.symbol}\`（第 ${currentStep.start_line}-${currentStep.end_line} 行）。请结合源码讲清它的核心输入输出、调用上下游与容易出错的边界。`,
                        )
                      }
                    >
                      <MessageSquarePlus size={14} />
                      <span>围绕本步向助手深问</span>
                    </button>
                  </div>

                  {/* M3 边读边验证卡插槽 */}
                  {renderPracticeSlot && renderPracticeSlot(currentStep)}
                </div>
              )}
            </div>
          ) : null}
        </section>
      </div>
    </div>
  );
}
