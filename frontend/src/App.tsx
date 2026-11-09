import { FormEvent, KeyboardEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  ArrowDown,
  ArrowUp,
  BookOpenText,
  Check,
  CheckCheck,
  ChevronDown,
  ChevronRight,
  CircleHelp,
  Clock3,
  Command,
  FileSearch,
  FolderGit2,
  FolderPlus,
  GitBranch,
  Layers3,
  LoaderCircle,
  LogOut,
  Menu,
  MessageSquareText,
  MoreHorizontal,
  Plus,
  RotateCcw,
  Search,
  Send,
  ShieldCheck,
  Sparkles,
  SquarePen,
  Trash2,
  X,
} from "lucide-react";
import { api, Message, RunEvent, Thread, ThreadDetail, ToolResult, User, Workspace, WorkspaceList, streamRun } from "./api";
import MarkdownContent from "./MarkdownContent";

type AuthMode = "login" | "register";
type TraceEvent = { node: string; payload: RunEvent };

const nodeTitles: Record<string, string> = {
  prepare_turn: "整理本轮问题",
  retrieve_memory: "检索长期记忆",
  analyze: "分析与选择路径",
  plan_retrieval: "生成检索计划",
  execute_tools: "执行 MCP 工具",
  assess_evidence: "检查证据充分度",
  plan_followup: "规划补充检索",
  final_answer: "综合资料并回答",
  summarize: "更新会话摘要",
  "summarize(skip)": "摘要暂不需要更新",
  extract_memory: "提取长期记忆",
  "extract_memory(skip)": "本轮跳过记忆提取",
};

const suggestions = [
  { icon: GitBranch, text: "一次提问会经过哪些 LangGraph 节点？" },
  { icon: BookOpenText, text: "这个项目如何恢复上一次的 checkpoint？" },
  { icon: Layers3, text: "thread_id 和 user_id 分别管理什么？" },
];

function nodeLabel(node: string) {
  const base = node.replace(/\(.*\)$/, "");
  return nodeTitles[node] || nodeTitles[base] || node.replaceAll("_", " ");
}

function shortTime(value: string) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "刚刚";
  return new Intl.DateTimeFormat("zh-CN", { hour: "2-digit", minute: "2-digit" }).format(date);
}

function App() {
  const [user, setUser] = useState<User | null>(null);
  const [authReady, setAuthReady] = useState(false);
  const [authMode, setAuthMode] = useState<AuthMode>("login");
  const [authError, setAuthError] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [authBusy, setAuthBusy] = useState(false);
  const [threads, setThreads] = useState<Thread[]>([]);
  const [workspaces, setWorkspaces] = useState<Workspace[]>([]);
  const [activeWorkspaceId, setActiveWorkspaceId] = useState<string | null>(null);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [trace, setTrace] = useState<TraceEvent[]>([]);
  const [runInfo, setRunInfo] = useState<RunEvent | null>(null);
  const [health, setHealth] = useState<"ready" | "offline">("offline");
  const [searchTerm, setSearchTerm] = useState("");
  const [mobileNav, setMobileNav] = useState(false);
  const [mobileInspector, setMobileInspector] = useState(false);
  const [showBottom, setShowBottom] = useState(false);
  const [notice, setNotice] = useState("");
  const transcriptRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  const refreshThreads = useCallback(async () => {
    const result = await api<Thread[]>("/threads");
    setThreads(result);
  }, []);

  const refreshWorkspaces = useCallback(async () => {
    const result = await api<WorkspaceList>("/workspaces");
    setWorkspaces(result.items);
    setActiveWorkspaceId(result.active_workspace_id);
  }, []);

  useEffect(() => {
    let alive = true;
    Promise.all([
      api<User>("/auth/me").catch(() => null),
      fetch("/api/health").then((response) => (response.ok ? response.json() : null)).catch(() => null),
    ]).then(([account, status]) => {
      if (!alive) return;
      setUser(account as User | null);
      setHealth((status as { status?: string } | null)?.status === "ready" ? "ready" : "offline");
      setAuthReady(true);
    });
    return () => {
      alive = false;
    };
  }, []);

  useEffect(() => {
    if (!user) return;
    Promise.all([refreshThreads(), refreshWorkspaces()]).catch((error: Error) => setNotice(error.message));
  }, [user, refreshThreads, refreshWorkspaces]);

  useEffect(() => {
    if (!activeId || busy) return;
    let alive = true;
    setLoadingHistory(true);
    api<ThreadDetail>(`/threads/${activeId}`)
      .then((detail) => {
        if (!alive) return;
        setMessages(detail.messages);
        setRunInfo({
          type: "history",
          conversation_summary: detail.conversation_summary,
          steps: detail.steps,
          retrieval_plan: detail.retrieval_plan,
          evidence_assessment: detail.evidence_assessment,
          retrieved_memories: detail.retrieved_memories,
          tool_results: detail.tool_results,
          memory_candidates: detail.memory_candidates,
        });
      })
      .catch((error: Error) => {
        if (alive) setNotice(error.message);
      })
      .finally(() => {
        if (alive) setLoadingHistory(false);
      });
    return () => {
      alive = false;
    };
  }, [activeId]);

  useEffect(() => {
    const element = transcriptRef.current;
    if (!element) return;
    const update = () => setShowBottom(element.scrollHeight - element.scrollTop - element.clientHeight > 220);
    element.addEventListener("scroll", update);
    update();
    return () => element.removeEventListener("scroll", update);
  }, [messages, trace, busy]);

  useEffect(() => {
    const element = transcriptRef.current;
    if (element && !showBottom) element.scrollTo({ top: element.scrollHeight, behavior: "smooth" });
  }, [messages, trace, showBottom]);

  useEffect(() => {
    if (!notice) return;
    const timer = window.setTimeout(() => setNotice(""), 4200);
    return () => window.clearTimeout(timer);
  }, [notice]);

  const filteredThreads = useMemo(() => {
    const query = searchTerm.trim().toLowerCase();
    return query ? threads.filter((thread) => thread.title.toLowerCase().includes(query)) : threads;
  }, [threads, searchTerm]);

  async function submitAuth(event: FormEvent) {
    event.preventDefault();
    setAuthError("");
    setAuthBusy(true);
    try {
      const account = await api<User>(`/auth/${authMode === "register" ? "register" : "login"}`, {
        method: "POST",
        body: JSON.stringify({ email, password }),
      });
      setUser(account);
      setPassword("");
    } catch (error) {
      setAuthError(error instanceof Error ? error.message : "暂时无法登录。");
    } finally {
      setAuthBusy(false);
    }
  }

  async function signOut() {
    await api<void>("/auth/logout", { method: "POST" }).catch(() => undefined);
    setUser(null);
    setThreads([]);
    setWorkspaces([]);
    setActiveWorkspaceId(null);
    setActiveId(null);
    setMessages([]);
    setTrace([]);
    setRunInfo(null);
  }

  async function newThread() {
    if (!activeWorkspaceId) {
      setNotice("请先选择一个分析项目目录。");
      return;
    }
    try {
      const thread = await api<Thread>("/threads", {
        method: "POST",
        body: JSON.stringify({ title: "新对话", workspace_id: activeWorkspaceId }),
      });
      setThreads((current) => [thread, ...current]);
      setActiveId(thread.id);
      setMessages([]);
      setTrace([]);
      setRunInfo(null);
      await refreshWorkspaces();
      setMobileNav(false);
      inputRef.current?.focus();
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "无法创建新会话。");
    }
  }

  async function openThread(id: string) {
    if (busy || id === activeId) {
      setMobileNav(false);
      return;
    }
    const selectedThread = threads.find((thread) => thread.id === id);
    if (selectedThread?.workspace_id && selectedThread.workspace_id !== activeWorkspaceId) {
      try {
        await api<Workspace>(`/workspaces/${selectedThread.workspace_id}/active`, { method: "PUT" });
        setActiveWorkspaceId(selectedThread.workspace_id);
        await refreshWorkspaces();
      } catch (error) {
        setNotice(error instanceof Error ? error.message : "无法切换到会话关联的项目。");
        return;
      }
    }
    setActiveId(id);
    setTrace([]);
    setRunInfo(null);
    setMobileNav(false);
  }

  async function switchWorkspace(workspaceId: string) {
    if (busy || !workspaceId || workspaceId === activeWorkspaceId) return;
    try {
      await api<Workspace>(`/workspaces/${workspaceId}/active`, { method: "PUT" });
      setActiveWorkspaceId(workspaceId);
      setActiveId(null);
      setMessages([]);
      setTrace([]);
      setRunInfo(null);
      await refreshWorkspaces();
      setMobileNav(false);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "无法切换分析项目。");
    }
  }

  async function addWorkspace() {
    if (busy) return;
    try {
      const workspace = await api<Workspace | { cancelled: true }>("/workspaces/select", { method: "POST" });
      if ("cancelled" in workspace) return;
      if (workspace.workspace_id !== activeWorkspaceId) {
        setActiveId(null);
        setMessages([]);
        setTrace([]);
        setRunInfo(null);
      }
      await refreshWorkspaces();
      setActiveWorkspaceId(workspace.workspace_id);
      setMobileNav(false);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "无法选择本地项目目录。");
    }
  }

  async function removeWorkspace(workspace: Workspace) {
    if (busy || workspace.thread_count > 0) return;
    try {
      await api<void>(`/workspaces/${workspace.workspace_id}`, { method: "DELETE" });
      if (activeWorkspaceId === workspace.workspace_id) {
        setActiveId(null);
        setMessages([]);
        setTrace([]);
        setRunInfo(null);
      }
      await refreshWorkspaces();
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "无法移除项目。");
    }
  }

  async function deleteThread(thread: Thread) {
    if (busy) return;
    if (!window.confirm(`确定删除会话“${thread.title}”吗？该会话及其运行记录将被删除。`)) return;
    try {
      await api<void>(`/threads/${thread.id}`, { method: "DELETE" });
      setThreads((current) => current.filter((item) => item.id !== thread.id));
      await refreshWorkspaces();
      if (activeId === thread.id) {
        setActiveId(null);
        setMessages([]);
        setTrace([]);
        setRunInfo(null);
      }
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "无法删除会话。");
    }
  }

  function removeThread(event: React.MouseEvent, thread: Thread) {
    event.stopPropagation();
    void deleteThread(thread);
  }

  async function runThreadPrompt(threadId: string, text: string, repeatMessageIndex?: number) {
    setBusy(true);
    setTrace([]);
    setRunInfo(null);
    let streamError = "";
    try {
      await streamRun(threadId, text, (item) => {
        if (item.type === "node_update") {
          const node = String(item.node || "");
          setTrace((current) => [...current, { node, payload: item }]);
          setRunInfo((current) => ({ ...(current || {}), ...item }));
        } else if (item.type === "done") {
          setRunInfo(item);
          setMessages((current) => {
            const next = [...current];
            const last = next[next.length - 1];
            if (last?.role === "assistant") next[next.length - 1] = { ...last, content: String(item.answer || "") };
            return next;
          });
        } else if (item.type === "error") {
          streamError = String(item.message || "本轮运行失败。");
        }
      }, repeatMessageIndex);
      if (streamError) throw new Error(streamError);
      await refreshThreads();
      await refreshWorkspaces();
    } catch (error) {
      const message = error instanceof Error ? error.message : "连接失败，请稍后再试。";
      if (repeatMessageIndex !== undefined) {
        try {
          const detail = await api<ThreadDetail>(`/threads/${threadId}`);
          setMessages(detail.messages);
          setRunInfo({
            type: "history",
            conversation_summary: detail.conversation_summary,
            steps: detail.steps,
            retrieval_plan: detail.retrieval_plan,
            evidence_assessment: detail.evidence_assessment,
            retrieved_memories: detail.retrieved_memories,
            tool_results: detail.tool_results,
            memory_candidates: detail.memory_candidates,
          });
        } catch {
          setNotice(message);
        }
        setNotice(message);
      } else {
        setMessages((current) => {
          const next = [...current];
          const last = next[next.length - 1];
          if (last?.role === "assistant" && !last.content) next[next.length - 1] = { ...last, content: message };
          else next.push({ role: "assistant", content: message });
          return next;
        });
      }
    } finally {
      setBusy(false);
    }
  }

  async function repeatMessage(messageIndex: number, text: string) {
    if (busy || !activeId) return;
    const hasLaterPrompt = messages.slice(messageIndex + 1).some((message) => message.role === "user");
    if (hasLaterPrompt && !window.confirm("重复运行会从这条提问创建新的会话分支，并移除它之后的对话。是否继续？")) return;
    const threadId = activeId;
    setMessages((current) => [
      ...current.slice(0, messageIndex + 1),
      { role: "assistant", content: "" },
    ]);
    await runThreadPrompt(threadId, text, messageIndex);
  }

  async function sendMessage(event?: FormEvent, suggestion?: string) {
    event?.preventDefault();
    const text = (suggestion ?? input).trim();
    if (!text || busy) return;
    if (!activeId && !activeWorkspaceId) {
      setNotice("请先选择一个分析项目目录。");
      return;
    }
    let threadId = activeId;
    try {
      if (!threadId) {
        const thread = await api<Thread>("/threads", {
          method: "POST",
          body: JSON.stringify({ title: "新对话", workspace_id: activeWorkspaceId }),
        });
        threadId = thread.id;
        setThreads((current) => [thread, ...current]);
        setActiveId(thread.id);
        void refreshWorkspaces();
      }
      setInput("");
      setMessages((current) => [...current, { role: "user", content: text }, { role: "assistant", content: "" }]);
      await runThreadPrompt(threadId, text);
    } catch (error) {
      const message = error instanceof Error ? error.message : "连接失败，请稍后再试。";
      setMessages((current) => {
        const next = [...current];
        const last = next[next.length - 1];
        if (last?.role === "assistant" && !last.content) next[next.length - 1] = { ...last, content: message };
        else next.push({ role: "assistant", content: message });
        return next;
      });
    }
  }

  function onComposerKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      void sendMessage();
    }
  }

  if (!authReady) {
    return <div className="boot-screen"><div className="brand-mark"><GitBranch size={20} /></div><LoaderCircle className="spin" size={18} /> 正在连接工作台</div>;
  }

  if (!user) {
    return (
      <main className="auth-page">
        <div className="auth-orbit auth-orbit-one" />
        <div className="auth-orbit auth-orbit-two" />
        <div className="auth-topline"><Brand /><span className="local-pill"><span /> 本地工作区</span></div>
        <section className="auth-layout">
          <div className="auth-story">
            <div className="eyebrow"><span className="eyebrow-line" /> LANGGRAPH · OBSERVABILITY</div>
            <h1>让每一次<br /><em>思考路径</em>都清晰可见。</h1>
            <p>一个为学习和实践打造的可视化工作台。让对话、工具、证据和记忆，在同一张画布上自然发生。</p>
            <div className="auth-feature-list">
              <div><span className="feature-icon"><Activity size={15} /></span><span><b>看见图的每一步</b><small>跟踪节点更新与工具调用</small></span></div>
              <div><span className="feature-icon"><ShieldCheck size={15} /></span><span><b>会话归属清晰</b><small>用户与对话彼此隔离</small></span></div>
              <div><span className="feature-icon"><Layers3 size={15} /></span><span><b>本地数据工作流</b><small>Checkpoint 与记忆各有边界</small></span></div>
            </div>
            <div className="auth-graph-preview" aria-hidden="true">
              <div className="preview-node preview-node-done"><Check size={12} /> prepare_turn</div>
              <span className="preview-edge" />
              <div className="preview-node preview-node-live"><span className="pulse-dot" /> analyze</div>
              <span className="preview-edge" />
              <div className="preview-node preview-node-muted">execute_tools</div>
            </div>
          </div>
          <form className="auth-card" onSubmit={submitAuth}>
            <div className="auth-card-icon"><Command size={19} /></div>
            <div className="auth-card-heading">
              <div className="section-kicker">YOUR PRIVATE WORKSPACE</div>
              <h2>{authMode === "register" ? "创建你的工作区" : "欢迎回来"}</h2>
              <p>{authMode === "register" ? "注册后，你的会话与长期记忆将独立保存。" : "登录后继续探索你的 LangGraph 会话。"}</p>
            </div>
            <label className="field-label" htmlFor="email">邮箱地址</label>
            <div className="input-wrap"><input id="email" type="email" value={email} onChange={(event) => setEmail(event.target.value)} placeholder="you@example.com" autoComplete="email" required /></div>
            <label className="field-label" htmlFor="password">密码</label>
            <div className="input-wrap"><input id="password" type="password" value={password} onChange={(event) => setPassword(event.target.value)} placeholder="至少 10 位字符" autoComplete={authMode === "register" ? "new-password" : "current-password"} minLength={10} required /></div>
            {authError && <div className="form-error"><CircleHelp size={15} />{authError}</div>}
            <button className="auth-submit" type="submit" disabled={authBusy}>
              {authBusy ? <LoaderCircle className="spin" size={17} /> : authMode === "register" ? <Sparkles size={16} /> : <ArrowUp size={16} />}
              {authBusy ? "请稍候" : authMode === "register" ? "创建账户" : "进入工作台"}
              {!authBusy && <ChevronRight size={16} className="button-arrow" />}
            </button>
            <div className="auth-switch">
              {authMode === "login" ? "还没有账户？" : "已经有账户？"}
              <button type="button" onClick={() => { setAuthMode(authMode === "login" ? "register" : "login"); setAuthError(""); }}>
                {authMode === "login" ? "创建一个" : "返回登录"}
              </button>
            </div>
            <div className="auth-card-footer"><ShieldCheck size={14} /> 密码使用 Argon2 安全哈希保存</div>
          </form>
        </section>
        <footer className="auth-footer"><span>GRAPH STUDIO · LOCAL LEARNING ENVIRONMENT</span><span>BUILT FOR CURIOUS MINDS <Sparkles size={12} /></span></footer>
      </main>
    );
  }

  const activeThread = threads.find((thread) => thread.id === activeId);
  const currentWorkspace = workspaces.find((workspace) => workspace.workspace_id === activeWorkspaceId) || null;
  const eventSteps = trace.map((item) => item.node).filter(Boolean);
  const evidence: ToolResult[] = runInfo?.tool_results || [];
  const memories = runInfo?.retrieved_memories || [];
  const candidates = runInfo?.memory_candidates || [];
  const retrievalPlan = runInfo?.retrieval_plan || [];
  const summary = String(runInfo?.conversation_summary || "");

  return (
    <div className="app-shell">
      <div className={`mobile-scrim ${mobileNav ? "visible" : ""}`} onClick={() => setMobileNav(false)} />
      <aside className={`sidebar ${mobileNav ? "sidebar-open" : ""}`}>
        <div className="sidebar-brand"><Brand /><button className="icon-button sidebar-close" onClick={() => setMobileNav(false)} aria-label="关闭侧栏"><X size={17} /></button></div>
        <div className="project-current-card">
          <div className="project-current-top"><span><FolderGit2 size={13} /> 当前分析项目</span><span className="project-live-dot" /></div>
          <b title={currentWorkspace?.canonical_path || ""}>{currentWorkspace?.display_name || "尚未选择项目"}</b>
          <small title={currentWorkspace?.canonical_path || ""}>{currentWorkspace?.canonical_path || "选择一个本地目录开始分析"}</small>
          <button onClick={() => void addWorkspace()} disabled={busy}><FolderPlus size={13} />选择项目目录</button>
        </div>
        <button className="new-thread-button" onClick={() => void newThread()} disabled={busy || !activeWorkspaceId}><Plus size={16} /><span>新建对话</span><kbd>⌘ K</kbd></button>
        <div className="project-list-heading"><span>最近项目</span><span>{workspaces.length}</span></div>
        <div className="project-list">
          {workspaces.slice(0, 5).map((workspace) => (
            <div key={workspace.workspace_id} className={`project-row ${workspace.workspace_id === activeWorkspaceId ? "project-row-active" : ""}`}>
              <button className="project-select" onClick={() => void switchWorkspace(workspace.workspace_id)} disabled={busy} title={workspace.canonical_path}>
                <FolderGit2 size={14} />
                <span><b>{workspace.display_name}</b><small>{workspace.thread_count} 个会话</small></span>
                {workspace.workspace_id === activeWorkspaceId && <span className="project-check"><Check size={12} /></span>}
              </button>
              <button className="project-delete" onClick={() => void removeWorkspace(workspace)} disabled={busy || workspace.thread_count > 0} title={workspace.thread_count ? "先删除关联会话" : "移除项目"} aria-label={`移除项目 ${workspace.display_name}`}><Trash2 size={12} /></button>
            </div>
          ))}
          {!workspaces.length && <div className="project-list-empty">登录后选择目录，项目会出现在这里。</div>}
        </div>
        <div className="nav-label-row"><span>你的空间</span><MoreHorizontal size={16} /></div>
        <button className="nav-item nav-item-active"><MessageSquareText size={16} /><span>所有会话</span><span className="nav-count">{threads.length}</span></button>
        <div className="thread-search"><Search size={14} /><input value={searchTerm} onChange={(event) => setSearchTerm(event.target.value)} placeholder="搜索会话" /><kbd>/</kbd></div>
        <div className="thread-list-label"><span>最近活动</span><span>{filteredThreads.length}</span></div>
        <div className="thread-list">
          {filteredThreads.length ? filteredThreads.map((thread) => (
            <button key={thread.id} className={`thread-row ${activeId === thread.id ? "thread-row-active" : ""}`} onClick={() => void openThread(thread.id)}>
              <span className="thread-row-icon"><MessageSquareText size={15} /></span>
              <span className="thread-row-copy"><span>{thread.title}</span><small>{thread.workspace_name} · {shortTime(thread.updated_at)}</small></span>
              <span className="thread-actions"><button className="thread-delete" onClick={(event) => void removeThread(event, thread)} title="删除会话" aria-label="删除会话"><Trash2 size={13} /></button></span>
            </button>
          )) : <div className="thread-empty">{searchTerm ? "没有匹配的会话" : "你的新对话会出现在这里"}</div>}
        </div>
        <div className="sidebar-spacer" />
        <div className="sidebar-guide"><div className="guide-icon"><CircleHelp size={16} /></div><div><b>探索 LangGraph</b><span>从一次可观察的运行开始</span></div><ChevronRight size={14} /></div>
        <div className="sidebar-bottom">
          <div className="user-avatar">{user.email[0]?.toUpperCase() || "U"}</div>
          <div className="user-copy"><b>{user.email.split("@")[0]}</b><span>{user.email}</span></div>
          <button className="icon-button logout-button" onClick={() => void signOut()} title="退出登录"><LogOut size={16} /></button>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left"><button className="icon-button mobile-menu" onClick={() => setMobileNav(true)} aria-label="打开侧栏"><Menu size={18} /></button><div className="breadcrumb"><span>工作区</span><ChevronRight size={13} /><b>对话</b></div></div>
          <div className="topbar-right"><div className={`connection-pill ${health}`}><span className="connection-dot" />{health === "ready" ? "本地运行中" : "服务未连接"}</div><span className="topbar-divider" /><span className="model-label"><span className="model-pulse" /> LANGGRAPH LAB</span><button className="icon-button mobile-inspector-toggle" onClick={() => setMobileInspector(true)} aria-label="打开运行观察"><Activity size={17} /></button></div>
        </header>

        <section className="workbench">
          <div className="conversation-column">
            <div className="conversation-heading">
              <div><div className="conversation-eyebrow"><span /> CONVERSATION</div><h1>{activeThread?.title || "开始一场新对话"}</h1><div className="conversation-project"><FolderGit2 size={12} /><span>当前项目</span><b>{activeThread?.workspace_name || currentWorkspace?.display_name || "未选择"}</b></div></div>
              <div className="conversation-heading-actions">
                {activeThread && <button className="quiet-button quiet-button-danger" onClick={() => void deleteThread(activeThread)} disabled={busy}><Trash2 size={14} /><span>删除会话</span></button>}
                <button className="quiet-button" onClick={() => void newThread()} disabled={busy}><SquarePen size={15} /><span>新会话</span></button>
              </div>
            </div>
            <div className="transcript" ref={transcriptRef}>
              {loadingHistory ? <div className="history-loading"><LoaderCircle className="spin" size={18} /> 正在恢复会话…</div> : messages.length === 0 ? (
                <div className="empty-state">
                  <div className="empty-mark"><GitBranch size={27} strokeWidth={1.6} /><span className="empty-mark-spark"><Sparkles size={12} /></span></div>
                  <div className="empty-kicker">A THOUGHTFUL SPACE TO BUILD</div>
                  <h2>让问题，沿着图走一遍。</h2>
                  <p>问一个关于 LangGraph、项目代码或记忆机制的问题。你可以在右侧观察每个节点如何协作。</p>
                  <div className="suggestion-grid">{suggestions.map(({ icon: Icon, text }) => <button key={text} className="suggestion-card" onClick={() => void sendMessage(undefined, text)} disabled={busy}><span><Icon size={16} /></span><b>{text}</b><ArrowUp size={14} className="suggestion-arrow" /></button>)}</div>
                </div>
              ) : (
                <div className="message-list">
                  {messages.map((message, index) => <article className={`message-row ${message.role}`} key={`${index}-${message.role}`}>
                    <div className={`message-avatar ${message.role}`}>{message.role === "assistant" ? <span className="mini-graph-mark"><i /><i /><i /></span> : user.email[0]?.toUpperCase()}</div>
                    <div className="message-body"><div className="message-meta"><b>{message.role === "assistant" ? "Graph Studio" : "你"}</b><span>{message.role === "assistant" ? "学习助手" : "提问"}</span>{message.role === "assistant" && busy && index === messages.length - 1 && <span className="answer-status"><LoaderCircle className="spin" size={12} /> 正在运行图节点</span>}</div>
                      {message.content ? message.role === "assistant" ? <div className="message-content"><MarkdownContent content={message.content} /></div> : <div className="message-content user-message-content">{message.content}</div> : <div className="thinking-line"><span /><span /><span /> <small>正在沿图执行…</small></div>}
                      {message.role === "user" && <div className="message-actions"><button className="repeat-run-button" onClick={() => void repeatMessage(index, message.content)} disabled={busy || loadingHistory || !activeId}><RotateCcw size={12} /><span>重复本次运行</span></button></div>}
                      {message.role === "assistant" && index === messages.length - 1 && !busy && !!message.content && <div className="answer-foot"><CheckCheck size={13} /> 本轮运行完成 <span>·</span> 节点与证据见右侧</div>}
                    </div>
                  </article>)}
                  {busy && <div className="inline-progress"><div className="inline-progress-icon"><Activity size={14} /></div><span>{eventSteps.length ? nodeLabel(eventSteps[eventSteps.length - 1]) : "正在启动运行图"}</span><span className="progress-dots"><i /><i /><i /></span></div>}
                </div>
              )}
            </div>
            {showBottom && <button className="jump-bottom" onClick={() => transcriptRef.current?.scrollTo({ top: transcriptRef.current.scrollHeight, behavior: "smooth" })}><ArrowDown size={15} />回到底部</button>}
            <div className="composer-wrap">
              <form className="composer" onSubmit={(event) => void sendMessage(event)}>
                <textarea ref={inputRef} rows={1} value={input} onChange={(event) => setInput(event.target.value)} onKeyDown={onComposerKeyDown} placeholder="向你的 LangGraph 学习助手提问…" disabled={busy} />
                <div className="composer-bottom"><div className="composer-hints"><span><kbd>↵</kbd> 发送</span><span><kbd>⇧ ↵</kbd> 换行</span><span className="composer-local"><ShieldCheck size={13} /> 本地会话</span></div><button className={`send-button ${input.trim() && !busy ? "send-ready" : ""}`} type="submit" disabled={!input.trim() || busy} aria-label="发送消息">{busy ? <LoaderCircle className="spin" size={16} /> : <Send size={16} />}</button></div>
              </form>
              <p className="composer-disclaimer">回答可能不准确。检查右侧检索轨迹与项目证据，让每一步都有据可循。</p>
            </div>
          </div>

          <aside className={`inspector ${mobileInspector ? "inspector-open" : ""}`}>
            <div className="inspector-head"><div><div className="inspector-kicker"><span className="inspector-signal" /> LIVE OBSERVER</div><h2>运行观察</h2></div><button className="icon-button inspector-close" onClick={() => setMobileInspector(false)} aria-label="关闭观察面板"><X size={17} /></button><button className="inspector-more" title="运行详情"><MoreHorizontal size={18} /></button></div>
            <div className="inspector-scroll">
              <div className="observer-card">
                <div className="observer-card-top"><span><GitBranch size={14} /> StateGraph</span><span className={`run-badge ${busy ? "running" : eventSteps.length ? "complete" : "idle"}`}><i />{busy ? "运行中" : eventSteps.length ? "已完成" : "等待运行"}</span></div>
                <div className="graph-flow">
                  {[
                    ["prepare_turn", "整理问题"], ["retrieve_memory", "记忆检索"], ["analyze", "分析与路由"], ["execute_tools", "MCP 工具"], ["assess_evidence", "证据评估"], ["plan_followup", "补充检索"], ["final_answer", "生成回答"], ["summarize", "更新摘要"], ["extract_memory", "提取记忆"],
                  ].map(([key, title], index, list) => {
                    const completed = eventSteps.some((step) => step === key || step.startsWith(`${key}(`));
                    const isCurrent = busy && eventSteps[eventSteps.length - 1] === key;
                    const skippedBranch = ["execute_tools", "assess_evidence", "plan_followup", "final_answer"].includes(key) && !eventSteps.some((step) => step === key);
                    return <div className={`graph-node-row ${completed ? "node-done" : ""} ${isCurrent ? "node-current" : ""} ${skippedBranch && eventSteps.length ? "node-branch-idle" : ""}`} key={key}>
                      <span className="graph-node-rail"><span className="graph-node-dot">{completed ? <Check size={11} /> : isCurrent ? <span /> : <i />}</span>{index < list.length - 1 && <span className="graph-node-line" />}</span>
                      <span className="graph-node-title">{title}</span><code>{key}</code>
                      {isCurrent && <span className="node-live-label">正在执行</span>}
                    </div>;
                  })}
                </div>
                {eventSteps.length > 0 && <div className="graph-run-foot"><span><Check size={12} /> {eventSteps.length} 个节点事件</span><span>{busy ? "正在接收更新" : "运行结束"}</span></div>}
              </div>

              <div className="inspector-section">
                <div className="inspector-section-heading"><span><FileSearch size={14} /> 工具与证据</span><span className="count-pill">{evidence.length}</span></div>
                {retrievalPlan.length > 0 && <div className="plan-strip"><span className="plan-label">检索计划</span>{retrievalPlan.map((item, index) => <code key={`${item}-${index}`}>{item}</code>)}</div>}
                {evidence.length ? evidence.map((item, index) => <details className="evidence-card" key={`${item.name}-${index}`} open={index === evidence.length - 1 && busy}>
                  <summary><span className="evidence-icon"><Search size={13} /></span><span className="evidence-name">{item.file_paths?.length ? item.file_paths.join(" · ") : item.name || "MCP 工具"}</span><ChevronDown size={14} className="evidence-chevron" /></summary>
                  <div className="evidence-detail-meta"><span>{item.name === "read_project_doc" ? "已读取文件" : "项目搜索命中"}</span>{item.file_paths?.map((path) => <code key={path}>{path}</code>)}</div>
                  <div className="evidence-content">{item.content || "工具已执行，暂无文本结果。"}</div>
                </details>) : <div className="inspector-empty"><span className="empty-outline-icon"><FileSearch size={15} /></span><span>{busy ? "等待图决定是否检索项目资料…" : "本轮尚未调用项目资料工具"}</span></div>}
                {runInfo?.evidence_assessment && <div className={`evidence-verdict ${runInfo.evidence_assessment === "sufficient" ? "verdict-good" : "verdict-warn"}`}><span />{runInfo.evidence_assessment === "sufficient" ? "当前证据可支撑回答" : "资料不足，正在补充检索"}</div>}
              </div>

              <div className="inspector-section memory-section">
                <div className="inspector-section-heading"><span><Layers3 size={14} /> 长期记忆</span><span className="count-pill">{memories.length}</span></div>
                {memories.length ? memories.map((item, index) => <div className="memory-card" key={`${index}-${item.content}`}><span className="memory-mark"><Sparkles size={12} /></span><span>{item.content}</span>{typeof item.score === "number" && <small>{Math.round(item.score * 100)}%</small>}</div>) : <div className="inspector-empty"><span className="empty-outline-icon"><Layers3 size={15} /></span><span>{busy ? "按当前问题匹配你的长期记忆…" : "尚无与本轮相关的记忆"}</span></div>}
                {candidates.length > 0 && <div className="candidate-note"><Check size={13} /> 本轮记录了 {candidates.length} 条记忆候选</div>}
              </div>

              {summary && <div className="inspector-section summary-section"><div className="inspector-section-heading"><span><BookOpenText size={14} /> 会话摘要</span><ChevronDown size={14} /></div><p>{summary}</p></div>}
              {trace.length > 0 && <div className="activity-section"><div className="inspector-section-heading"><span><Clock3 size={14} /> 本轮活动</span><span className="activity-live">{busy ? "LIVE" : "DONE"}</span></div><div className="activity-list">{trace.map((item, index) => <div className="activity-row" key={`${item.node}-${index}`}><span className="activity-point" /><span>{nodeLabel(item.node)}</span><code>{item.node}</code></div>)}</div></div>}
            </div>
            <div className="inspector-footer"><div className="footer-shield"><ShieldCheck size={14} /></div><span><b>账户、会话与项目分别隔离</b><small>thread_id 会固定关联 workspace_id</small></span><button className="icon-button" title="查看数据边界"><CircleHelp size={15} /></button></div>
          </aside>
        </section>
      </main>
      {mobileInspector && <div className="inspector-scrim" onClick={() => setMobileInspector(false)} />}
      {notice && <div className="toast"><CircleHelp size={16} />{notice}<button onClick={() => setNotice("")} aria-label="关闭提示"><X size={14} /></button></div>}
    </div>
  );
}

function Brand() {
  return <div className="brand-lockup"><div className="brand-mark"><GitBranch size={17} strokeWidth={2} /></div><div className="brand-name">graph<span>studio</span><small>LANGGRAPH LAB</small></div></div>;
}

export default App;
