import {
  type FormEvent,
  type KeyboardEvent,
  type RefObject,
  useMemo,
} from "react";
import {
  Activity,
  ArrowDown,
  Compass,
  FileSearch,
  FolderGit2,
  FolderPlus,
  GitBranch,
  Layers3,
  LoaderCircle,
  RotateCcw,
  Route,
  Send,
  ShieldCheck,
  Trash2,
  UserRound,
} from "lucide-react";
import type { CitationItem, Message, Thread, TurnRunSnapshot, Workspace } from "../api";
import MarkdownContent from "../MarkdownContent";

export const NODE_TITLES: Record<string, string> = {
  prepare_turn: "整理本轮问题",
  retrieve_memory: "检索项目长期记忆",
  "retrieve_memory(skip)": "跳过长期记忆检索",
  analyze: "分析问题与规划工具",
  plan_retrieval: "制定源码检索计划",
  execute_tools: "执行只读代码工具",
  assess_evidence: "核查代码依据充分度",
  plan_followup: "围绕缺口补充检索",
  final_answer: "结合证据生成回答",
  answer: "直接回答普通问题",
  answer_insufficient: "说明当前资料缺口",
  summarize: "压缩更新会话摘要",
  "summarize(skip)": "会话摘要无需更新",
  extract_memory: "提取长期记忆",
  "extract_memory(skip)": "跳过记忆提取",
  "extract_memory(disabled)": "自动记忆提取已关闭",
};

export function nodeLabel(node: string): string {
  const base = node.replace(/\(.*\)$/, "");
  return NODE_TITLES[node] || NODE_TITLES[base] || node.replaceAll("_", " ");
}

const GENERIC_TASK_CARDS = [
  {
    key: "overview",
    icon: Compass,
    title: "了解项目全貌",
    desc: "梳理项目入口、核心模块边界与主要数据流，附浅层架构图。",
    prompt:
      "请帮我梳理当前项目的整体结构：指出程序主入口、3-6 个核心模块各自的职责、关键数据流向及外部依赖，并用一张简洁的 Mermaid 图展示它们如何协作。",
  },
  {
    key: "trace",
    icon: Route,
    title: "追踪一个功能",
    desc: "顺着一条真实请求或命令，从入口函数一路读到状态落地。",
    prompt:
      "我想追踪当前项目里一条最具代表性的核心请求或命令调用链。请先按执行顺序列出涉及的文件与核心函数，讲清每一步输入什么、产出什么。",
  },
  {
    key: "concept",
    icon: Layers3,
    title: "解释一个概念",
    desc: "厘清项目中容易混淆的核心状态、配置边界或关键抽象。",
    prompt:
      "请找出当前代码库中最关键、也最容易让新成员混淆的 2-3 个核心概念或状态结构，结合具体代码位置对比它们的职责边界。",
  },
];

type ConversationPaneProps = {
  workspaceLoading: boolean;
  workspaceError: string;
  hasProject: boolean;
  loadingHistory: boolean;
  busy: boolean;
  activeThread: Thread | undefined;
  currentWorkspace: Workspace | null;
  messages: Message[];
  turnRuns: TurnRunSnapshot[];
  selectedTurnIndex: number | null;
  onSelectTurnIndex: (turnIndex: number) => void;
  activeCitations?: CitationItem[];
  activeEvidenceId?: string | null;
  onSelectEvidence: (evidenceId: string) => void;
  eventSteps: string[];
  input: string;
  onInputChange: (value: string) => void;
  onSendMessage: (event?: FormEvent, overridePrompt?: string) => void;
  onRepeatMessage: (messageIndex: number, text: string) => void;
  onDeleteThread: (thread: Thread) => void;
  onAddWorkspace: () => void;
  onRetryLoad: () => void;
  onSwitchToGuidedLearning?: () => void;
  showBottom: boolean;
  transcriptRef: RefObject<HTMLDivElement | null>;
  inputRef: RefObject<HTMLTextAreaElement | null>;
};

export default function ConversationPane({
  workspaceLoading,
  workspaceError,
  hasProject,
  loadingHistory,
  busy,
  activeThread,
  currentWorkspace,
  messages,
  turnRuns,
  selectedTurnIndex,
  onSelectTurnIndex,
  activeCitations,
  activeEvidenceId,
  onSelectEvidence,
  eventSteps,
  input,
  onInputChange,
  onSendMessage,
  onRepeatMessage,
  onDeleteThread,
  onAddWorkspace,
  onRetryLoad,
  onSwitchToGuidedLearning,
  showBottom,
  transcriptRef,
  inputRef,
}: ConversationPaneProps) {
  const effectiveWorkspaceName =
    activeThread?.workspace_name || currentWorkspace?.display_name || "尚未选择项目";
  const isCrossWorkspace = Boolean(
    activeThread &&
      currentWorkspace &&
      activeThread.workspace_id !== currentWorkspace.workspace_id,
  );

  const turnByAssistantMsgIdx = useMemo(() => {
    const map = new Map<number, TurnRunSnapshot>();
    let userOrdinal = -1;
    for (let idx = 0; idx < messages.length; idx += 1) {
      if (messages[idx].role === "user") {
        userOrdinal += 1;
      } else if (messages[idx].role === "assistant" && userOrdinal >= 0) {
        const found = turnRuns.find((run) => run.turn_index === userOrdinal);
        if (found) {
          map.set(idx, found);
        }
      }
    }
    return map;
  }, [messages, turnRuns]);

  function onComposerKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      onSendMessage();
    }
  }

  return (
    <div className="conversation-column">
      <div className="conversation-heading">
        <div className="conversation-heading-copy">
          <div className="conversation-eyebrow">
            <span /> 项目自由问答与源码求证
          </div>
          <h1>{activeThread?.title || (hasProject ? `${effectiveWorkspaceName} · 新提问` : "欢迎使用项目学习工作台")}</h1>
          <div className="conversation-project">
            <FolderGit2 size={14} />
            <span>本会话绑定项目：</span>
            <b>{effectiveWorkspaceName}</b>
            {isCrossWorkspace && currentWorkspace && (
              <em className="project-diff-pill">
                新建会话默认：{currentWorkspace.display_name}
              </em>
            )}
          </div>
        </div>
        <div className="conversation-heading-actions">
          {hasProject && onSwitchToGuidedLearning && (
            <button
              type="button"
              className="quiet-button quiet-button-accent"
              onClick={onSwitchToGuidedLearning}
              disabled={busy}
            >
              <Compass size={14} />
              <span>进入分步导览学习</span>
            </button>
          )}
          {activeThread && (
            <button
              type="button"
              className="quiet-button quiet-button-danger"
              onClick={() => onDeleteThread(activeThread)}
              disabled={busy}
            >
              <Trash2 size={14} />
              <span>删除此会话</span>
            </button>
          )}
        </div>
      </div>

      <div className="transcript" ref={transcriptRef}>
        {workspaceLoading ? (
          <div className="history-loading">
            <LoaderCircle className="spin" size={20} /> 正在连接本机学习工作台…
          </div>
        ) : workspaceError ? (
          <div className="empty-state">
            <h2>无法连接本机工作台服务</h2>
            <p role="alert">{workspaceError}</p>
            <button type="button" className="primary-button empty-action" onClick={onRetryLoad}>
              <RotateCcw size={16} /> 重试连接
            </button>
          </div>
        ) : !hasProject ? (
          <div className="empty-state">
            <div className="empty-mark">
              <FolderGit2 size={28} strokeWidth={1.7} />
            </div>
            <div className="empty-kicker">STEP 1 · 绑定本地仓库</div>
            <h2>先选择一个本地代码目录</h2>
            <p>
              点击下方按钮打开运行服务的本机目录选择器。工作台只做受限的只读搜索与代码片段读取，不会修改你的仓库文件，也不会读取 `.env` 与密钥文件。
            </p>
            <button type="button" className="primary-button empty-action" onClick={onAddWorkspace}>
              <FolderPlus size={16} /> 选择项目目录
            </button>
          </div>
        ) : loadingHistory ? (
          <div className="history-loading">
            <LoaderCircle className="spin" size={20} /> 正在恢复会话与代码依据…
          </div>
        ) : messages.length === 0 ? (
          <div className="empty-state">
            <div className="empty-mark">
              <GitBranch size={28} strokeWidth={1.7} />
            </div>
            <div className="empty-kicker">PROJECT WORKBENCH · {effectiveWorkspaceName}</div>
            <h2>从哪里开始读懂这个项目？</h2>
            <p>
              你可以直接自由提问，也可以选择下方常见学习任务。每次涉及仓库实现时，右侧都会列出命中的真实源码文件与行号，点击回答内的引用标签即可对照原文件核查。
            </p>
            <div className="suggestion-grid">
              {GENERIC_TASK_CARDS.map(({ key, icon: Icon, title, desc, prompt }) => (
                <div key={key} className="suggestion-card">
                  <div className="suggestion-card-top">
                    <span className="suggestion-icon">
                      <Icon size={17} />
                    </span>
                    <b>{title}</b>
                  </div>
                  <p>{desc}</p>
                  <div className="suggestion-card-actions">
                    <button
                      type="button"
                      className="suggestion-run-btn"
                      onClick={() => onSendMessage(undefined, prompt)}
                      disabled={busy}
                    >
                      直接提问
                    </button>
                    <button
                      type="button"
                      className="suggestion-fill-btn"
                      onClick={() => {
                        onInputChange(prompt);
                        inputRef.current?.focus();
                      }}
                      disabled={busy}
                    >
                      填入编辑
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </div>
        ) : (
          <div className="message-list">
            {messages.map((message, index) => {
              const archivedTurn = turnByAssistantMsgIdx.get(index);
              const isLatestAssistant =
                message.role === "assistant" && index === messages.length - 1;
              const citations = archivedTurn
                ? archivedTurn.citation_audit?.citations
                : isLatestAssistant
                  ? activeCitations
                  : undefined;
              const isTurnSelected =
                archivedTurn !== undefined &&
                (selectedTurnIndex === archivedTurn.turn_index ||
                  (selectedTurnIndex === null && isLatestAssistant));

              return (
                <article className={`message-row ${message.role}`} key={`${index}-${message.role}`}>
                  <div className={`message-avatar ${message.role}`}>
                    {message.role === "assistant" ? (
                      <GitBranch size={15} />
                    ) : (
                      <UserRound size={15} />
                    )}
                  </div>
                  <div className="message-body">
                    <div className="message-meta">
                      <b>{message.role === "assistant" ? "项目学习助手" : "你"}</b>
                      <span>
                        {message.role === "assistant"
                          ? `回答 · 基于 ${effectiveWorkspaceName}`
                          : "提问"}
                      </span>
                      {isLatestAssistant && busy && (
                        <span className="answer-status">
                          <LoaderCircle className="spin" size={13} /> 正在检索与推演…
                        </span>
                      )}
                    </div>

                    {message.content ? (
                      message.role === "assistant" ? (
                        <div className="message-content">
                          <MarkdownContent
                            content={message.content}
                            citations={citations}
                            activeEvidenceId={activeEvidenceId}
                            onSelectEvidence={(eid) => {
                              if (archivedTurn) {
                                onSelectTurnIndex(archivedTurn.turn_index);
                              }
                              onSelectEvidence(eid);
                            }}
                          />
                        </div>
                      ) : (
                        <div className="message-content user-message-content">{message.content}</div>
                      )
                    ) : (
                      <div className="thinking-line">
                        <span />
                        <span />
                        <span />
                        <small>正在查找项目源码并组织回答…</small>
                      </div>
                    )}

                    {message.role === "user" && (
                      <div className="message-actions">
                        <button
                          type="button"
                          className="repeat-run-button"
                          onClick={() => onRepeatMessage(index, message.content)}
                          disabled={busy || loadingHistory || !activeThread}
                        >
                          <RotateCcw size={13} />
                          <span>从此提问重新运行</span>
                        </button>
                      </div>
                    )}

                    {message.role === "assistant" && !busy && Boolean(message.content) && archivedTurn && (
                      <div className="answer-foot">
                        <button
                          type="button"
                          className={`inspect-turn-btn ${isTurnSelected ? "inspect-turn-active" : ""}`}
                          onClick={() => onSelectTurnIndex(archivedTurn.turn_index)}
                        >
                          <FileSearch size={13} />
                          <span>
                            {isTurnSelected
                              ? "右侧正在展示本轮依据"
                              : `查看第 ${archivedTurn.turn_index + 1} 轮代码依据`}
                          </span>
                        </button>
                        {archivedTurn.citation_audit?.located_count ? (
                          <span className="foot-meta-pill located">
                            {archivedTurn.citation_audit.located_count} 处代码来源可定位
                          </span>
                        ) : null}
                        {archivedTurn.citation_audit?.truncated_count ? (
                          <span className="foot-meta-pill warn">
                            {archivedTurn.citation_audit.truncated_count} 处截断源待展开核对
                          </span>
                        ) : null}
                      </div>
                    )}
                  </div>
                </article>
              );
            })}

            {busy && (
              <div className="inline-progress" role="status">
                <div className="inline-progress-icon">
                  <Activity size={15} />
                </div>
                <span>
                  {eventSteps.length
                    ? nodeLabel(eventSteps[eventSteps.length - 1])
                    : "正在初始化运行图…"}
                </span>
                <span className="progress-dots">
                  <i />
                  <i />
                  <i />
                </span>
              </div>
            )}
          </div>
        )}
      </div>

      {showBottom && (
        <button
          type="button"
          className="jump-bottom"
          onClick={() =>
            transcriptRef.current?.scrollTo({
              top: transcriptRef.current.scrollHeight,
              behavior: "smooth",
            })
          }
        >
          <ArrowDown size={15} /> 回到底部
        </button>
      )}

      <div className="composer-wrap">
        <form className="composer" onSubmit={(event) => onSendMessage(event)}>
          <textarea
            ref={inputRef}
            rows={2}
            value={input}
            onChange={(event) => onInputChange(event.target.value)}
            onKeyDown={onComposerKeyDown}
            placeholder={
              hasProject
                ? `围绕「${effectiveWorkspaceName}」自由提问（随时可用，不打断学习进度）…`
                : "请先选择一个本地项目目录…"
            }
            disabled={busy || !hasProject || workspaceLoading || Boolean(workspaceError)}
          />
          <div className="composer-bottom">
            <div className="composer-hints">
              <span>
                <kbd>Enter</kbd> 发送
              </span>
              <span>
                <kbd>Shift + Enter</kbd> 换行
              </span>
              <span className="composer-local">
                <ShieldCheck size={14} /> 本机只读工作区
              </span>
            </div>
            <button
              className={`send-button ${input.trim() && !busy ? "send-ready" : ""}`}
              type="submit"
              disabled={!input.trim() || busy || !hasProject || workspaceLoading || Boolean(workspaceError)}
              aria-label="发送问题"
            >
              {busy ? <LoaderCircle className="spin" size={16} /> : <Send size={16} />}
            </button>
          </div>
        </form>
        <p className="composer-disclaimer">
          引用编号校验通过仅代表代码位置可定位，不等同于结论已验证；请点击右侧源码片段核对关键实现。
        </p>
      </div>
    </div>
  );
}
