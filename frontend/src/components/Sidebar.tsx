import {
  Award,
  BookOpenCheck,
  BrainCircuit,
  Check,
  FolderGit2,
  FolderPlus,
  GitBranch,
  MessageSquareText,
  Plus,
  Search,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import type { Thread, Workspace } from "../api";

export type WorkbenchMode = "qa" | "learn" | "interview";

type SidebarProps = {
  mobileOpen: boolean;
  onCloseMobile: () => void;
  busy: boolean;
  workspaces: Workspace[];
  activeWorkspaceId: string | null;
  currentWorkspace: Workspace | null;
  activeThread: Thread | undefined;
  threads: Thread[];
  activeThreadId: string | null;
  searchTerm: string;
  onSearchTermChange: (value: string) => void;
  onAddWorkspace: () => void;
  onSwitchWorkspace: (workspaceId: string) => void;
  onRemoveWorkspace: (workspace: Workspace) => void;
  onNewThread: () => void;
  onOpenThread: (threadId: string) => void;
  onDeleteThread: (thread: Thread) => void;
  onOpenMemoryDrawer: () => void;
  mode?: WorkbenchMode;
  onModeChange?: (mode: WorkbenchMode) => void;
  weakConceptCount?: number;
  onContinueWeakSpot?: () => void;
  onOpenMasteryDrawer?: () => void;
};

export function shortTime(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "刚刚";
  return new Intl.DateTimeFormat("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  }).format(date);
}

export default function Sidebar({
  mobileOpen,
  onCloseMobile,
  busy,
  workspaces,
  activeWorkspaceId,
  currentWorkspace,
  activeThread,
  threads,
  activeThreadId,
  searchTerm,
  onSearchTermChange,
  onAddWorkspace,
  onSwitchWorkspace,
  onRemoveWorkspace,
  onNewThread,
  onOpenThread,
  onDeleteThread,
  onOpenMemoryDrawer,
  mode = "qa",
  onModeChange,
  weakConceptCount = 0,
  onContinueWeakSpot,
  onOpenMasteryDrawer,
}: SidebarProps) {
  const crossProjectActive = Boolean(
    activeThread && activeWorkspaceId && activeThread.workspace_id !== activeWorkspaceId,
  );

  return (
    <>
      <div
        className={`mobile-scrim ${mobileOpen ? "visible" : ""}`}
        onClick={onCloseMobile}
      />
      <aside className={`sidebar ${mobileOpen ? "sidebar-open" : ""}`} aria-label="项目与会话导航">
        <div className="sidebar-brand">
          <div className="brand-lockup">
            <div className="brand-mark">
              <GitBranch size={18} strokeWidth={2} />
            </div>
            <div className="brand-name">
              项目学习工作台
              <small>LANGGRAPH REPO TUTOR</small>
            </div>
          </div>
          <button
            type="button"
            className="icon-button sidebar-close"
            onClick={onCloseMobile}
            aria-label="关闭侧栏"
          >
            <X size={18} />
          </button>
        </div>

        <div className="project-current-card">
          <div className="project-current-top">
            <span>
              <FolderGit2 size={14} /> 新会话默认项目
            </span>
            {currentWorkspace && <span className="project-live-dot" title="工作区已就绪" />}
          </div>
          <b title={currentWorkspace?.canonical_path || ""}>
            {currentWorkspace?.display_name || "尚未选择本地项目"}
          </b>
          <small title={currentWorkspace?.canonical_path || ""}>
            {currentWorkspace?.canonical_path || "选择运行本服务的电脑上的代码目录"}
          </small>
          {crossProjectActive && activeThread && (
            <div className="cross-project-banner" role="status">
              当前打开的旧会话固定关联：<b>{activeThread.workspace_name}</b>
            </div>
          )}
          <button type="button" onClick={onAddWorkspace} disabled={busy}>
            <FolderPlus size={14} />
            <span>{currentWorkspace ? "打开其他项目目录" : "选择项目目录"}</span>
          </button>
        </div>

        <button
          type="button"
          className="new-thread-button"
          onClick={onNewThread}
          disabled={busy || !activeWorkspaceId}
        >
          <Plus size={16} />
          <span>新建项目问答</span>
        </button>

        {weakConceptCount > 0 && onContinueWeakSpot && (
          <button
            type="button"
            className="weak-spot-button"
            onClick={onContinueWeakSpot}
            disabled={busy}
          >
            <Sparkles size={15} />
            <span>从薄弱处继续学习（{weakConceptCount}）</span>
          </button>
        )}

        <div className="project-list-heading">
          <span>已登记项目</span>
          <span>{workspaces.length}</span>
        </div>
        <div className="project-list">
          {workspaces.map((workspace) => {
            const isDefault = workspace.workspace_id === activeWorkspaceId;
            return (
              <div
                key={workspace.workspace_id}
                className={`project-row ${isDefault ? "project-row-active" : ""}`}
              >
                <button
                  type="button"
                  className="project-select"
                  onClick={() => onSwitchWorkspace(workspace.workspace_id)}
                  disabled={busy}
                  title={workspace.canonical_path}
                >
                  <FolderGit2 size={15} />
                  <span>
                    <b>{workspace.display_name}</b>
                    <small>{workspace.thread_count} 个关联会话</small>
                  </span>
                  {isDefault && (
                    <span className="project-check" title="新会话默认项目">
                      <Check size={13} />
                    </span>
                  )}
                </button>
                <button
                  type="button"
                  className="project-delete"
                  onClick={() => onRemoveWorkspace(workspace)}
                  disabled={busy || workspace.thread_count > 0}
                  title={workspace.thread_count > 0 ? "请先删除该项目下的会话后再移除" : "移除项目记录"}
                  aria-label={`移除项目 ${workspace.display_name}`}
                >
                  <Trash2 size={13} />
                </button>
              </div>
            );
          })}
          {!workspaces.length && (
            <div className="project-list-empty">
              尚未添加项目。点击上方按钮选择本地代码目录。
            </div>
          )}
        </div>

        <div className="thread-search">
          <Search size={14} />
          <input
            value={searchTerm}
            onChange={(event) => onSearchTermChange(event.target.value)}
            placeholder="搜索历史问答会话…"
            aria-label="搜索历史会话"
          />
        </div>

        <div className="thread-list-label">
          <span>会话历史</span>
          <span>{threads.length}</span>
        </div>
        <div className="thread-list">
          {threads.length ? (
            threads.map((thread) => (
              <div
                key={thread.id}
                className={`thread-row ${activeThreadId === thread.id && mode === "qa" ? "thread-row-active" : ""}`}
              >
                <button
                  type="button"
                  className="thread-open-btn"
                  onClick={() => {
                    onModeChange?.("qa");
                    onOpenThread(thread.id);
                  }}
                  disabled={busy}
                >
                  <span className="thread-row-icon">
                    <MessageSquareText size={15} />
                  </span>
                  <span className="thread-row-copy">
                    <span>{thread.title}</span>
                    <small>
                      {thread.workspace_name} · {shortTime(thread.updated_at)}
                    </small>
                  </span>
                </button>
                <button
                  type="button"
                  className="thread-delete"
                  onClick={() => onDeleteThread(thread)}
                  disabled={busy}
                  title="删除此会话"
                  aria-label={`删除会话 ${thread.title}`}
                >
                  <Trash2 size={14} />
                </button>
              </div>
            ))
          ) : (
            <div className="thread-empty">
              {searchTerm ? "没有匹配的会话记录" : "发起提问后，历史会话会自动保存在这里"}
            </div>
          )}
        </div>

        <div className="sidebar-spacer" />

        <div className="sidebar-tools">
          {onOpenMasteryDrawer && (
            <button
              type="button"
              className="sidebar-tool-btn"
              onClick={onOpenMasteryDrawer}
              disabled={!currentWorkspace && !activeThread}
            >
              <Award size={16} />
              <div>
                <b>项目掌握账本</b>
                <span>查看判断依据与手动纠错</span>
              </div>
            </button>
          )}
          <button
            type="button"
            className="sidebar-tool-btn"
            onClick={onOpenMemoryDrawer}
            disabled={!currentWorkspace && !activeThread}
          >
            <BrainCircuit size={16} />
            <div>
              <b>项目长期记忆</b>
              <span>管理跨会话偏好与提取开关</span>
            </div>
          </button>
          {onModeChange && (
            <button
              type="button"
              className={`sidebar-tool-btn ${mode === "interview" ? "sidebar-tool-active" : ""}`}
              onClick={() => onModeChange(mode === "interview" ? "qa" : "interview")}
              disabled={!currentWorkspace && !activeThread}
            >
              <BookOpenCheck size={16} />
              <div>
                <b>项目深挖面试演练</b>
                <span>基于本地源码证据模拟追问</span>
              </div>
            </button>
          )}
        </div>
      </aside>
    </>
  );
}
