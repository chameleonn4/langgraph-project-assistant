import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  BookOpenText,
  Check,
  ChevronDown,
  Code2,
  FileCode2,
  FileSearch,
  GitBranch,
  Layers3,
  LoaderCircle,
  Maximize2,
  Minimize2,
  Sparkles,
  X,
} from "lucide-react";
import {
  api,
  type CitationAudit,
  type EvidenceChunkItem,
  type RetrievedMemory,
  type SnippetResponse,
  type ToolResult,
} from "../api";
import { nodeLabel } from "./ConversationPane";

export type ExternalCodeFocus = {
  workspaceId: string;
  path: string;
  startLine: number;
  endLine: number;
  symbol?: string;
  title?: string;
  drifted?: boolean;
};

type EvidenceInspectorProps = {
  mobileOpen: boolean;
  onCloseMobile: () => void;
  workspaceId: string | null;
  hasAskedQuestion: boolean;
  busy: boolean;
  turnLabel?: string;
  eventSteps: string[];
  retrievalPlan: string[];
  evidenceAssessment?: string | null;
  supportedEvidenceIds: string[];
  missingInformation: string[];
  citationAudit?: CitationAudit;
  toolResults: ToolResult[];
  retrievedMemories: RetrievedMemory[];
  memoryCandidates: string[];
  conversationSummary: string;
  activeEvidenceId: string | null;
  onSelectEvidenceId: (evidenceId: string | null) => void;
  externalFocus?: ExternalCodeFocus | null;
  onClearExternalFocus?: () => void;
  onOpenMemoryDrawer: () => void;
  isWide?: boolean;
  onToggleWide?: () => void;
};

const STATE_GRAPH_FLOW: Array<[string, string]> = [
  ["prepare_turn", "整理问题"],
  ["retrieve_memory", "记忆检索"],
  ["analyze", "分析与路由"],
  ["execute_tools", "代码工具"],
  ["assess_evidence", "充分度核查"],
  ["plan_followup", "缺口补查"],
  ["final_answer", "综合回答"],
  ["summarize", "会话摘要"],
  ["extract_memory", "偏好沉淀"],
];

export function computeEvidenceBannerState(params: {
  hasAskedQuestion: boolean;
  busy: boolean;
  eventSteps: string[];
  toolResults: ToolResult[];
  evidenceAssessment?: string | null;
}): {
  tone: "idle" | "active" | "good" | "warn";
  title: string;
  description: string;
} {
  const { hasAskedQuestion, busy, eventSteps, toolResults, evidenceAssessment } = params;
  const lastStep = eventSteps[eventSteps.length - 1] || "";

  if (!hasAskedQuestion && !busy && toolResults.length === 0) {
    return {
      tone: "idle",
      title: "尚未提问",
      description: "提出项目问题或点选左侧学习步骤后，这里会优先展示真实文件与行号依据。",
    };
  }

  if (busy) {
    const isFollowup =
      eventSteps.includes("plan_followup") &&
      (lastStep === "plan_followup" || lastStep === "execute_tools" || lastStep === "assess_evidence");
    if (isFollowup) {
      return {
        tone: "warn",
        title: "模型判断资料不足 · 正在补查",
        description: "首轮证据存在缺口，正在按缺失信息补充检索相关代码文件…",
      };
    }
    return {
      tone: "active",
      title: "正在查找项目资料",
      description: "正在分析问题并按需调用只读搜索与文件读取工具…",
    };
  }

  if (toolResults.length === 0) {
    return {
      tone: "idle",
      title: "本轮未使用项目资料",
      description: "本轮属于通用交流或无需检索源码的对话，未读取仓库文件。",
    };
  }

  if (evidenceAssessment === "insufficient") {
    return {
      tone: "warn",
      title: "模型判断现有资料不足",
      description: "已完成本轮工具查找，但现有片段尚不足以覆盖全部问题细节，请结合下方缺口说明核查。",
    };
  }

  return {
    tone: "good",
    title: "已定位项目代码依据",
    description: "下方列出本轮实际命中的源码片段；编号校验仅代表代码来源可定位，请对照上下文核实逻辑。",
  };
}

export default function EvidenceInspector({
  mobileOpen,
  onCloseMobile,
  workspaceId,
  hasAskedQuestion,
  busy,
  turnLabel,
  eventSteps,
  retrievalPlan,
  evidenceAssessment,
  supportedEvidenceIds,
  missingInformation,
  citationAudit,
  toolResults,
  retrievedMemories,
  memoryCandidates,
  conversationSummary,
  activeEvidenceId,
  onSelectEvidenceId,
  externalFocus,
  onClearExternalFocus,
  onOpenMemoryDrawer,
  isWide = false,
  onToggleWide,
}: EvidenceInspectorProps) {
  const [snippetLoading, setSnippetLoading] = useState(false);
  const [snippetError, setSnippetError] = useState("");
  const [snippetData, setSnippetData] = useState<SnippetResponse | null>(null);
  const [tallSource, setTallSource] = useState(false);
  const [snippetHighlight, setSnippetHighlight] = useState<{
    path: string;
    focusStart: number;
    focusEnd: number;
    symbol?: string;
    title?: string;
    drifted?: boolean;
  } | null>(null);

  const structuredChunks = useMemo(() => {
    const seen = new Set<string>();
    const list: EvidenceChunkItem[] = [];
    for (const res of toolResults) {
      for (const chunk of res.chunks || []) {
        const key = chunk.evidence_id || `${chunk.path}:${chunk.start_line}-${chunk.end_line}`;
        if (!seen.has(key)) {
          seen.add(key);
          list.push(chunk);
        }
      }
    }
    return list;
  }, [toolResults]);

  const omittedCount = useMemo(
    () => toolResults.reduce((acc, item) => acc + (item.omitted_ids?.length || 0), 0),
    [toolResults],
  );
  const dedupCount = useMemo(
    () => toolResults.filter((item) => item.deduplicated).length,
    [toolResults],
  );

  async function loadSourceWindow(target: {
    wsId: string;
    path: string;
    startLine: number;
    endLine: number;
    symbol?: string;
    title?: string;
    drifted?: boolean;
  }) {
    if (!target.wsId || !target.path) return;
    setSnippetLoading(true);
    setSnippetError("");
    const padBefore = Math.max(1, target.startLine - 12);
    const padAfter = Math.max(target.endLine + 12, target.startLine + 30);
    setSnippetHighlight({
      path: target.path,
      focusStart: target.startLine,
      focusEnd: target.endLine,
      symbol: target.symbol,
      title: target.title,
      drifted: target.drifted,
    });
    try {
      const params = new URLSearchParams({
        path: target.path,
        start: String(padBefore),
        end: String(padAfter),
      });
      const result = await api<SnippetResponse>(
        `/workspaces/${target.wsId}/snippet?${params.toString()}`,
      );
      setSnippetData(result);
    } catch (error) {
      setSnippetData(null);
      setSnippetError(error instanceof Error ? error.message : "无法读取源码片段。");
    } finally {
      setSnippetLoading(false);
    }
  }

  useEffect(() => {
    if (!externalFocus) return;
    void loadSourceWindow({
      wsId: externalFocus.workspaceId,
      path: externalFocus.path,
      startLine: externalFocus.startLine,
      endLine: externalFocus.endLine,
      symbol: externalFocus.symbol,
      title: externalFocus.title,
      drifted: externalFocus.drifted,
    });
  }, [
    externalFocus?.workspaceId,
    externalFocus?.path,
    externalFocus?.startLine,
    externalFocus?.endLine,
    externalFocus?.symbol,
    externalFocus?.drifted,
  ]);

  useEffect(() => {
    if (!activeEvidenceId || !workspaceId) return;
    const matched = structuredChunks.find((chunk) => chunk.evidence_id === activeEvidenceId);
    if (matched && matched.path) {
      void loadSourceWindow({
        wsId: workspaceId,
        path: matched.path,
        startLine: matched.start_line,
        endLine: matched.end_line,
        symbol: matched.symbol,
        title: `引用证据 ${matched.evidence_id.slice(0, 8)}`,
      });
    }
  }, [activeEvidenceId, structuredChunks, workspaceId]);

  const banner = computeEvidenceBannerState({
    hasAskedQuestion,
    busy,
    eventSteps,
    toolResults,
    evidenceAssessment,
  });

  const supportedSet = useMemo(() => new Set(supportedEvidenceIds), [supportedEvidenceIds]);
  const ungroundedIds = citationAudit?.ungrounded_ids || [];

  return (
    <>
      <aside
        className={`inspector ${mobileOpen ? "inspector-open" : ""}`}
        aria-label="代码依据与技术轨迹面板"
      >
        <div className="inspector-head">
          <div>
            <div className="inspector-kicker">
              <span className="inspector-signal" /> CODE EVIDENCE & TRACE
            </div>
            <h2>
              代码依据与核查
              {turnLabel ? <small className="inspector-turn-tag">{turnLabel}</small> : null}
            </h2>
          </div>
          <div className="inspector-head-actions">
            {onToggleWide && (
              <button
                type="button"
                className="quiet-button inspector-wide-btn"
                onClick={onToggleWide}
                title="也可直接拖动左侧分隔线自由调整宽度"
              >
                {isWide ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
                <span>{isWide ? "标准宽度" : "拉宽代码区"}</span>
              </button>
            )}
            <button
              type="button"
              className="icon-button inspector-close"
              onClick={onCloseMobile}
              aria-label="关闭代码依据面板"
            >
              <X size={18} />
            </button>
          </div>
        </div>

        <div className="inspector-scroll">
          {/* 外部导览/薄弱项聚焦源码阅读器或点击引用展开的源码上下文 */}
          {(snippetLoading || snippetData || snippetError) && snippetHighlight && (
            <section className="source-viewer-card" aria-label="源码上下文定位">
              <div className="source-viewer-head">
                <div className="source-viewer-title">
                  <Code2 size={15} />
                  <b title={snippetHighlight.path}>{snippetHighlight.path}</b>
                  <span>
                    L{snippetHighlight.focusStart}–L{snippetHighlight.focusEnd}
                  </span>
                  {snippetHighlight.symbol && <code>{snippetHighlight.symbol}</code>}
                </div>
                <div className="source-viewer-actions">
                  <button
                    type="button"
                    className="source-height-btn"
                    onClick={() => setTallSource((prev) => !prev)}
                  >
                    {tallSource ? "收起高度" : "增高窗口"}
                  </button>
                  <button
                    type="button"
                    className="icon-button source-viewer-close"
                    onClick={() => {
                      setSnippetData(null);
                      setSnippetHighlight(null);
                      setSnippetError("");
                      onSelectEvidenceId(null);
                      onClearExternalFocus?.();
                    }}
                    aria-label="收起源码上下文"
                  >
                    <X size={15} />
                  </button>
                </div>
              </div>
              {snippetHighlight.drifted && (
                <div className="drift-alert-bar">
                  <AlertTriangle size={14} />
                  <span>关联源码已变更，建议结合最新文件内容复核该步骤。</span>
                </div>
              )}
              {snippetLoading ? (
                <div className="source-viewer-loading">
                  <LoaderCircle className="spin" size={16} /> 正在读取原文件上下文…
                </div>
              ) : snippetError ? (
                <div className="source-viewer-error" role="alert">
                  {snippetError}
                </div>
              ) : snippetData ? (
                <div className={`source-viewer-body ${tallSource ? "source-viewer-body-tall" : ""}`}>
                  {snippetData.content.split("\n").map((lineText, offset) => {
                    const lineNo = snippetData.start_line + offset;
                    const inFocus =
                      lineNo >= snippetHighlight.focusStart && lineNo <= snippetHighlight.focusEnd;
                    return (
                      <div
                        key={lineNo}
                        className={`source-line ${inFocus ? "source-line-focus" : ""}`}
                      >
                        <span className="source-lineno">{lineNo}</span>
                        <span className="source-code">{lineText || " "}</span>
                      </div>
                    );
                  })}
                </div>
              ) : null}
            </section>
          )}

          {/* 首屏核心：证据状态横幅 */}
          <div className={`evidence-status-banner tone-${banner.tone}`} role="status">
            <div className="evidence-status-title">
              <span className="status-indicator-dot" />
              <b>{banner.title}</b>
            </div>
            <p>{banner.description}</p>
          </div>

          {/* 缺口说明（若有） */}
          {missingInformation.length > 0 && (
            <div className="missing-info-box">
              <div className="missing-info-head">
                <AlertTriangle size={14} />
                <b>当前识别到的信息缺口</b>
              </div>
              <ul>
                {missingInformation.map((gap, index) => (
                  <li key={`${index}-${gap}`}>{gap}</li>
                ))}
              </ul>
            </div>
          )}

          {/* 引用审计摘要（若有） */}
          {(citationAudit?.citations?.length || 0) > 0 && (
            <div className="citation-audit-box">
              <div className="citation-audit-stats">
                <span className="audit-pill located">
                  代码来源可定位：{citationAudit?.located_count || 0}
                </span>
                {(citationAudit?.truncated_count || 0) > 0 && (
                  <span className="audit-pill warn">
                    截断源待核对：{citationAudit?.truncated_count}
                  </span>
                )}
                {ungroundedIds.length > 0 && (
                  <span className="audit-pill stripped">
                    已剥离无效引用：{ungroundedIds.length}
                  </span>
                )}
              </div>
              <small>
                {citationAudit?.honesty_note ||
                  "引用编号校验通过仅代表代码来源可定位，不等同于结论逻辑已获验证。"}
              </small>
            </div>
          )}

          {/* 结构化证据块列表 */}
          <section className="inspector-section">
            <div className="inspector-section-heading">
              <span>
                <FileSearch size={15} /> 本轮源码证据卡片
              </span>
              <span className="count-pill">
                {structuredChunks.length || toolResults.length}
              </span>
            </div>

            {(omittedCount > 0 || dedupCount > 0) && (
              <div className="budget-notice-strip">
                {omittedCount > 0 && (
                  <span>单次 4k 预算已省略 {omittedCount} 个次要候选块</span>
                )}
                {dedupCount > 0 && (
                  <span>已自动拦截 {dedupCount} 次同参数重复检索</span>
                )}
              </div>
            )}

            {structuredChunks.length > 0 ? (
              <div className="chunk-card-list">
                {structuredChunks.map((chunk) => {
                  const selected = activeEvidenceId === chunk.evidence_id;
                  const isSupported = supportedSet.has(chunk.evidence_id);
                  return (
                    <div
                      key={chunk.evidence_id}
                      className={`chunk-card ${selected ? "chunk-card-selected" : ""}`}
                    >
                      <div className="chunk-card-top">
                        <span className="chunk-path" title={chunk.path}>
                          <FileCode2 size={14} />
                          <b>{chunk.path || "未知文件"}</b>
                        </span>
                        <span className="chunk-lines">
                          L{chunk.start_line}–{chunk.end_line}
                        </span>
                      </div>
                      <div className="chunk-card-tags">
                        {chunk.symbol && <code>{chunk.symbol}</code>}
                        <span className="chunk-id-tag">#{chunk.evidence_id.slice(0, 8)}</span>
                        {isSupported && (
                          <span className="chunk-badge good">支撑回答</span>
                        )}
                        {chunk.truncated && (
                          <span className="chunk-badge warn">预算截断·建议展开</span>
                        )}
                      </div>
                      <pre className="chunk-snippet">{chunk.snippet}</pre>
                      {workspaceId && chunk.path && (
                        <div className="chunk-card-actions">
                          <button
                            type="button"
                            className="chunk-open-btn"
                            onClick={() => {
                              onSelectEvidenceId(chunk.evidence_id);
                              void loadSourceWindow({
                                wsId: workspaceId,
                                path: chunk.path,
                                startLine: chunk.start_line,
                                endLine: chunk.end_line,
                                symbol: chunk.symbol,
                              });
                            }}
                          >
                            展开原文件上下文核对
                          </button>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            ) : toolResults.length > 0 ? (
              <div className="chunk-card-list">
                {toolResults.map((item, idx) => (
                  <details
                    className="evidence-card"
                    key={`${item.name}-${idx}`}
                    open={idx === 0}
                  >
                    <summary>
                      <FileCode2 size={14} />
                      <span className="evidence-name">
                        {item.file_paths?.length
                          ? item.file_paths.join(" · ")
                          : item.name === "read_project_doc"
                            ? "读取项目文件"
                            : "项目搜索结果"}
                      </span>
                      {item.truncated && (
                        <span className="chunk-badge warn">已截断</span>
                      )}
                      <ChevronDown size={14} className="evidence-chevron" />
                    </summary>
                    {workspaceId && item.file_paths?.[0] && (
                      <div className="evidence-detail-meta">
                        <button
                          type="button"
                          className="chunk-open-btn"
                          onClick={() =>
                            void loadSourceWindow({
                              wsId: workspaceId,
                              path: item.file_paths![0],
                              startLine: 1,
                              endLine: 60,
                            })
                          }
                        >
                          查看 {item.file_paths[0]} 前 60 行上下文
                        </button>
                      </div>
                    )}
                    <pre className="evidence-content">
                      {item.content || "工具已执行，暂无文本返回。"}
                    </pre>
                  </details>
                ))}
              </div>
            ) : null}
          </section>

          {/* 长期记忆命中摘要与快捷维护入口 */}
          <section className="inspector-section memory-section">
            <div className="inspector-section-heading">
              <span>
                <Layers3 size={15} /> 本轮长期记忆命中
              </span>
              <button
                type="button"
                className="inline-link-btn"
                onClick={onOpenMemoryDrawer}
                disabled={!workspaceId}
              >
                管理全部记忆
              </button>
            </div>
            {retrievedMemories.length > 0 ? (
              retrievedMemories.map((item, idx) => (
                <div className="memory-card" key={`${idx}-${item.content}`}>
                  <Sparkles size={13} className="memory-mark" />
                  <span>{item.content}</span>
                  {typeof item.score === "number" && (
                    <small>{Math.round(item.score * 100)}%</small>
                  )}
                </div>
              ))
            ) : (
              <div className="inspector-subtle-note">
                {busy ? "正在匹配当前项目的跨会话记忆…" : "本轮未命中额外的跨会话偏好记忆。"}
              </div>
            )}
            {memoryCandidates.length > 0 && (
              <div className="candidate-note">
                <Check size={13} /> 本轮提取了 {memoryCandidates.length} 条偏好候选
              </div>
            )}
          </section>

          {/* 第三张图（收拢为可展开技术细节）：本轮执行与预算轨迹 */}
          <details className="technical-details-drawer" open={busy}>
            <summary>
              <span>
                <GitBranch size={15} /> 技术细节：本轮 StateGraph 执行轨迹
              </span>
              <span className={`run-badge ${busy ? "running" : eventSteps.length ? "complete" : "idle"}`}>
                <i />
                {busy ? "运行中" : eventSteps.length ? `${eventSteps.length} 步` : "待机"}
              </span>
            </summary>

            <div className="technical-details-body">
              {retrievalPlan.length > 0 && (
                <div className="plan-strip">
                  <span className="plan-label">本轮工具调用计划</span>
                  {retrievalPlan.map((planItem, idx) => (
                    <code key={`${idx}-${planItem}`}>{planItem}</code>
                  ))}
                </div>
              )}

              <div className="graph-flow">
                {STATE_GRAPH_FLOW.map(([key, title], idx, list) => {
                  const completed = eventSteps.some(
                    (step) => step === key || step.startsWith(`${key}(`),
                  );
                  const isCurrent = busy && eventSteps[eventSteps.length - 1]?.startsWith(key);
                  const skippedBranch =
                    ["execute_tools", "assess_evidence", "plan_followup", "final_answer"].includes(key) &&
                    !eventSteps.some((step) => step === key);
                  return (
                    <div
                      className={`graph-node-row ${completed ? "node-done" : ""} ${isCurrent ? "node-current" : ""} ${skippedBranch && eventSteps.length ? "node-branch-idle" : ""}`}
                      key={key}
                    >
                      <span className="graph-node-rail">
                        <span className="graph-node-dot">
                          {completed ? <Check size={11} /> : isCurrent ? <span /> : <i />}
                        </span>
                        {idx < list.length - 1 && <span className="graph-node-line" />}
                      </span>
                      <span className="graph-node-title">{title}</span>
                      <code>{key}</code>
                    </div>
                  );
                })}
              </div>

              {eventSteps.length > 0 && (
                <div className="step-sequence-note">
                  实际顺序：{eventSteps.map((s) => nodeLabel(s)).join(" → ")}
                </div>
              )}

              {conversationSummary && (
                <div className="summary-section">
                  <div className="summary-title">
                    <BookOpenText size={14} /> 会话滚动压缩摘要
                  </div>
                  <p>{conversationSummary}</p>
                </div>
              )}
            </div>
          </details>
        </div>
      </aside>
      {mobileOpen && <div className="inspector-scrim" onClick={onCloseMobile} />}
    </>
  );
}
