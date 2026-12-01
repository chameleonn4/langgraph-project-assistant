import {
  type FormEvent,
  type PointerEvent as ReactPointerEvent,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { Activity, BookOpenCheck, ChevronRight, CircleAlert, Compass, Menu, MessageSquareText, X } from "lucide-react";
import {
  api,
  streamRun,
  type MasteryListResponse,
  type MasteryRecord,
  type Message,
  type RunEvent,
  type Thread,
  type ThreadDetail,
  type TurnRunSnapshot,
  type Workspace,
  type WorkspaceList,
} from "./api";
import ConversationPane from "./components/ConversationPane";
import EvidenceInspector, { type ExternalCodeFocus } from "./components/EvidenceInspector";
import InterviewPane from "./components/InterviewPane";
import LearningWorkbench from "./components/LearningWorkbench";
import MasteryDrawer from "./components/MasteryDrawer";
import MemoryDrawer from "./components/MemoryDrawer";
import PracticeCard from "./components/PracticeCard";
import Sidebar, { type WorkbenchMode } from "./components/Sidebar";

const DEFAULT_INSPECTOR_WIDTH = 430;
const WIDE_INSPECTOR_WIDTH = 680;
const MIN_INSPECTOR_WIDTH = 320;
const INSPECTOR_STORAGE_KEY = "workbench.inspectorWidth";

function readInitialInspectorWidth(): number {
  if (typeof window === "undefined") return DEFAULT_INSPECTOR_WIDTH;
  const saved = Number(window.localStorage.getItem(INSPECTOR_STORAGE_KEY));
  if (Number.isFinite(saved) && saved >= MIN_INSPECTOR_WIDTH && saved <= 960) {
    return saved;
  }
  return DEFAULT_INSPECTOR_WIDTH;
}

function App() {
  const [workspaceLoading, setWorkspaceLoading] = useState(true);
  const [workspaceError, setWorkspaceError] = useState("");
  const [threads, setThreads] = useState<Thread[]>([]);
  const [workspaces, setWorkspaces] = useState<Workspace[]>([]);
  const [activeWorkspaceId, setActiveWorkspaceId] = useState<string | null>(null);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [turnRuns, setTurnRuns] = useState<TurnRunSnapshot[]>([]);
  const [selectedTurnIndex, setSelectedTurnIndex] = useState<number | null>(null);
  const [activeEvidenceId, setActiveEvidenceId] = useState<string | null>(null);
  const [externalFocus, setExternalFocus] = useState<ExternalCodeFocus | null>(null);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [liveSteps, setLiveSteps] = useState<string[]>([]);
  const [runInfo, setRunInfo] = useState<RunEvent | null>(null);
  const [health, setHealth] = useState<"ready" | "offline">("offline");
  const [searchTerm, setSearchTerm] = useState("");
  const [mobileNav, setMobileNav] = useState(false);
  const [mobileInspector, setMobileInspector] = useState(false);
  const [memoryDrawerOpen, setMemoryDrawerOpen] = useState(false);
  const [masteryDrawerOpen, setMasteryDrawerOpen] = useState(false);
  const [weakConceptCount, setWeakConceptCount] = useState(0);
  const [weakRecords, setWeakRecords] = useState<MasteryRecord[]>([]);
  const [focusStepId, setFocusStepId] = useState<string | null>(null);
  const [mode, setMode] = useState<WorkbenchMode>("qa");
  const [showBottom, setShowBottom] = useState(false);
  const [notice, setNotice] = useState("");
  const [inspectorWidth, setInspectorWidth] = useState<number>(readInitialInspectorWidth);
  const [isResizing, setIsResizing] = useState(false);
  const transcriptRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const workbenchRef = useRef<HTMLElement>(null);
  const skipHistoryThreadIdRef = useRef<string | null>(null);

  const handleNotify = useCallback((msg: string) => {
    setNotice(msg);
  }, []);

  const handleFocusCode = useCallback((focus: ExternalCodeFocus) => {
    setExternalFocus(focus);
  }, []);

  const handleMasterySummaryChange = useCallback(
    (weakCnt: number, items: MasteryRecord[]) => {
      setWeakConceptCount(weakCnt);
      setWeakRecords(items.filter((item) => item.effective_status !== "mastered"));
    },
    [],
  );

  useEffect(() => {
    try {
      window.localStorage.setItem(INSPECTOR_STORAGE_KEY, String(Math.round(inspectorWidth)));
    } catch {
      // 忽略无存储权限环境
    }
  }, [inspectorWidth]);

  const startInspectorResize = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      event.preventDefault();
      const startX = event.clientX;
      const startWidth = inspectorWidth;
      setIsResizing(true);

      function onPointerMove(moveEvent: PointerEvent) {
        const delta = startX - moveEvent.clientX;
        const containerWidth = workbenchRef.current?.clientWidth || window.innerWidth - 280;
        const maxAllowed = Math.max(480, Math.min(960, Math.floor(containerWidth * 0.66)));
        const next = Math.min(maxAllowed, Math.max(MIN_INSPECTOR_WIDTH, startWidth + delta));
        setInspectorWidth(next);
      }

      function onPointerUp() {
        setIsResizing(false);
        window.removeEventListener("pointermove", onPointerMove);
        window.removeEventListener("pointerup", onPointerUp);
      }

      window.addEventListener("pointermove", onPointerMove);
      window.addEventListener("pointerup", onPointerUp);
    },
    [inspectorWidth],
  );

  const toggleWideInspector = useCallback(() => {
    setInspectorWidth((current) =>
      current >= WIDE_INSPECTOR_WIDTH - 40 ? DEFAULT_INSPECTOR_WIDTH : WIDE_INSPECTOR_WIDTH,
    );
  }, []);

  const refreshThreads = useCallback(async () => {
    const result = await api<Thread[]>("/threads");
    setThreads(result);
  }, []);

  const refreshWorkspaces = useCallback(async () => {
    const result = await api<WorkspaceList>("/workspaces");
    setWorkspaces(result.items);
    setActiveWorkspaceId(result.active_workspace_id);
  }, []);

  const loadWorkbench = useCallback(async () => {
    setWorkspaceLoading(true);
    setWorkspaceError("");
    try {
      await Promise.all([refreshThreads(), refreshWorkspaces(), api<{ status: string }>("/health")]);
      setHealth("ready");
    } catch (error) {
      setHealth("offline");
      setWorkspaceError(error instanceof Error ? error.message : "无法连接本机工作台服务。");
    } finally {
      setWorkspaceLoading(false);
    }
  }, [refreshThreads, refreshWorkspaces]);

  useEffect(() => {
    void loadWorkbench();
  }, [loadWorkbench]);

  useEffect(() => {
    if (!activeId || busy) return;
    if (skipHistoryThreadIdRef.current === activeId) {
      skipHistoryThreadIdRef.current = null;
      return;
    }
    let alive = true;
    setLoadingHistory(true);
    api<ThreadDetail>(`/threads/${activeId}`)
      .then((detail) => {
        if (!alive) return;
        setMessages(detail.messages);
        const archived = detail.turn_runs || [];
        setTurnRuns(archived);
        setSelectedTurnIndex(archived.length ? archived[archived.length - 1].turn_index : null);
        setActiveEvidenceId(null);
        setRunInfo({
          type: "history",
          conversation_summary: detail.conversation_summary,
          steps: detail.steps,
          retrieval_plan: detail.retrieval_plan,
          retrieval_round: detail.retrieval_round,
          evidence_assessment: detail.evidence_assessment,
          supported_evidence_ids: detail.supported_evidence_ids,
          missing_information: detail.missing_information,
          citation_audit: detail.citation_audit,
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
    const update = () =>
      setShowBottom(element.scrollHeight - element.scrollTop - element.clientHeight > 220);
    element.addEventListener("scroll", update);
    update();
    return () => element.removeEventListener("scroll", update);
  }, [messages, liveSteps, busy]);

  useEffect(() => {
    const element = transcriptRef.current;
    if (element && !showBottom) {
      element.scrollTo({ top: element.scrollHeight, behavior: "smooth" });
    }
  }, [messages, liveSteps, showBottom]);

  useEffect(() => {
    if (!notice) return;
    const timer = window.setTimeout(() => setNotice(""), 4600);
    return () => window.clearTimeout(timer);
  }, [notice]);

  const filteredThreads = useMemo(() => {
    const query = searchTerm.trim().toLowerCase();
    return query
      ? threads.filter(
          (thread) =>
            thread.title.toLowerCase().includes(query) ||
            thread.workspace_name.toLowerCase().includes(query),
        )
      : threads;
  }, [threads, searchTerm]);

  async function newThread() {
    if (!activeWorkspaceId) {
      setNotice("请先选择一个本地项目目录。");
      return;
    }
    try {
      const thread = await api<Thread>("/threads", {
        method: "POST",
        body: JSON.stringify({ title: "新对话", workspace_id: activeWorkspaceId }),
      });
      setThreads((current) => [thread, ...current]);
      setMode("qa");
      skipHistoryThreadIdRef.current = thread.id;
      setActiveId(thread.id);
      setMessages([]);
      setTurnRuns([]);
      setSelectedTurnIndex(null);
      setActiveEvidenceId(null);
      setExternalFocus(null);
      setLiveSteps([]);
      setRunInfo(null);
      await refreshWorkspaces();
      setMobileNav(false);
      inputRef.current?.focus();
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "无法创建新会话。");
    }
  }

  function openThread(id: string) {
    if (busy || id === activeId) {
      setMobileNav(false);
      return;
    }
    // 切换历史会话时保持该会话原本固定的 workspace，不篡改新会话默认项目
    setActiveId(id);
    setLiveSteps([]);
    setRunInfo(null);
    setTurnRuns([]);
    setSelectedTurnIndex(null);
    setActiveEvidenceId(null);
    setExternalFocus(null);
    setMobileNav(false);
  }

  async function switchWorkspace(workspaceId: string) {
    if (busy || !workspaceId || workspaceId === activeWorkspaceId) return;
    try {
      await api<Workspace>(`/workspaces/${workspaceId}/active`, { method: "PUT" });
      setActiveWorkspaceId(workspaceId);
      setActiveId(null);
      setMessages([]);
      setTurnRuns([]);
      setSelectedTurnIndex(null);
      setActiveEvidenceId(null);
      setExternalFocus(null);
      setLiveSteps([]);
      setRunInfo(null);
      await refreshWorkspaces();
      setMobileNav(false);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "无法切换默认项目。");
    }
  }

  async function addWorkspace() {
    if (busy) return;
    try {
      const workspace = await api<Workspace | { cancelled: true }>("/workspaces/select", {
        method: "POST",
      });
      if ("cancelled" in workspace) return;
      if (workspace.workspace_id !== activeWorkspaceId) {
        setActiveId(null);
        setMessages([]);
        setTurnRuns([]);
        setSelectedTurnIndex(null);
        setActiveEvidenceId(null);
        setExternalFocus(null);
        setLiveSteps([]);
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
        setTurnRuns([]);
        setSelectedTurnIndex(null);
        setActiveEvidenceId(null);
        setExternalFocus(null);
        setLiveSteps([]);
        setRunInfo(null);
      }
      await refreshWorkspaces();
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "无法移除项目。");
    }
  }

  async function deleteThread(thread: Thread) {
    if (busy) return;
    if (!window.confirm(`确定删除会话“${thread.title}”吗？该会话的消息与按轮证据归档将被一并删除。`)) {
      return;
    }
    try {
      await api<void>(`/threads/${thread.id}`, { method: "DELETE" });
      setThreads((current) => current.filter((item) => item.id !== thread.id));
      await refreshWorkspaces();
      if (activeId === thread.id) {
        setActiveId(null);
        setMessages([]);
        setTurnRuns([]);
        setSelectedTurnIndex(null);
        setActiveEvidenceId(null);
        setExternalFocus(null);
        setLiveSteps([]);
        setRunInfo(null);
      }
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "无法删除会话。");
    }
  }

  async function runThreadPrompt(threadId: string, text: string, repeatMessageIndex?: number) {
    setBusy(true);
    setLiveSteps([]);
    setRunInfo(null);
    setSelectedTurnIndex(null);
    setActiveEvidenceId(null);
    let streamError = "";

    try {
      await streamRun(
        threadId,
        text,
        (item) => {
          if (item.type === "node_update") {
            if (Array.isArray(item.steps)) {
              setLiveSteps(item.steps.map(String));
            } else if (item.node) {
              setLiveSteps((current) => [...current, String(item.node)]);
            }
            setRunInfo((current) => ({ ...(current || {}), ...item }));
          } else if (item.type === "done") {
            setRunInfo(item);
            if (Array.isArray(item.steps)) {
              setLiveSteps(item.steps.map(String));
            }
            if (item.turn_run) {
              const savedRun = item.turn_run;
              setTurnRuns((current) => {
                const kept = current.filter((entry) => entry.turn_index < savedRun.turn_index);
                return [...kept, savedRun];
              });
              setSelectedTurnIndex(savedRun.turn_index);
            }
            setMessages((current) => {
              const finalContent =
                String(item.answer || "").trim() ||
                "已完成本轮源码检索，但未返回有效文本结论；请查看右侧代码依据卡片或点击上方提问旁的「从此提问重新运行」。";
              const next = [...current];
              const last = next[next.length - 1];
              if (last?.role === "assistant") {
                next[next.length - 1] = { ...last, content: finalContent };
              } else {
                next.push({ role: "assistant", content: finalContent });
              }
              return next;
            });
          } else if (item.type === "error") {
            streamError = String(item.message || "本轮运行失败。");
          }
        },
        repeatMessageIndex,
      );
      if (streamError) throw new Error(streamError);
      await refreshThreads();
      await refreshWorkspaces();
    } catch (error) {
      const message = error instanceof Error ? error.message : "连接失败，请稍后再试。";
      setNotice(message);
      if (repeatMessageIndex !== undefined) {
        try {
          const detail = await api<ThreadDetail>(`/threads/${threadId}`);
          setMessages(detail.messages);
          const archived = detail.turn_runs || [];
          setTurnRuns(archived);
          setSelectedTurnIndex(archived.length ? archived[archived.length - 1].turn_index : null);
          setRunInfo({
            type: "history",
            conversation_summary: detail.conversation_summary,
            steps: detail.steps,
            retrieval_plan: detail.retrieval_plan,
            evidence_assessment: detail.evidence_assessment,
            supported_evidence_ids: detail.supported_evidence_ids,
            missing_information: detail.missing_information,
            citation_audit: detail.citation_audit,
            retrieved_memories: detail.retrieved_memories,
            tool_results: detail.tool_results,
            memory_candidates: detail.memory_candidates,
          });
        } catch {
          // 保持上方 toast 提示
        }
      } else {
        setMessages((current) => {
          const next = [...current];
          const last = next[next.length - 1];
          if (last?.role === "assistant" && !last.content) {
            next[next.length - 1] = { ...last, content: `运行未完成：${message}` };
          } else {
            next.push({ role: "assistant", content: `运行未完成：${message}` });
          }
          return next;
        });
      }
    } finally {
      setBusy(false);
    }
  }

  async function repeatMessage(messageIndex: number, text: string) {
    if (busy || !activeId) return;
    const hasLaterPrompt = messages
      .slice(messageIndex + 1)
      .some((message) => message.role === "user");
    if (
      hasLaterPrompt &&
      !window.confirm(
        "从此提问重新运行将回退到该轮之前的会话状态，并清理后续对话与对应的证据归档。是否继续？",
      )
    ) {
      return;
    }
    const priorUserCount = messages
      .slice(0, messageIndex)
      .filter((message) => message.role === "user").length;
    setTurnRuns((current) => current.filter((item) => item.turn_index < priorUserCount));
    const threadId = activeId;
    setMessages((current) => [
      ...current.slice(0, messageIndex + 1),
      { role: "assistant", content: "" },
    ]);
    await runThreadPrompt(threadId, text, messageIndex);
  }

  async function sendMessage(event?: FormEvent, overridePrompt?: string) {
    event?.preventDefault();
    const text = (overridePrompt ?? input).trim();
    if (!text || busy) return;
    if (!activeId && !activeWorkspaceId) {
      setNotice("请先选择一个本地项目目录。");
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
        skipHistoryThreadIdRef.current = thread.id;
        setThreads((current) => [thread, ...current]);
        setBusy(true);
        setActiveId(thread.id);
        void refreshWorkspaces();
      }
      if (!overridePrompt) setInput("");
      setMessages((current) => [
        ...current,
        { role: "user", content: text },
        { role: "assistant", content: "" },
      ]);
      await runThreadPrompt(threadId, text);
    } catch (error) {
      const message = error instanceof Error ? error.message : "连接失败，请稍后再试。";
      setNotice(message);
    }
  }

  const activeThread = threads.find((thread) => thread.id === activeId);
  const currentWorkspace =
    workspaces.find((workspace) => workspace.workspace_id === activeWorkspaceId) || null;
  const inspectedWorkspaceId = activeThread?.workspace_id || activeWorkspaceId;
  const inspectedWorkspaceName =
    activeThread?.workspace_name || currentWorkspace?.display_name || "";
  const hasProject = Boolean(activeId || activeWorkspaceId);

  const refreshMasterySummary = useCallback(async (wsId: string | null) => {
    if (!wsId) {
      setWeakConceptCount(0);
      setWeakRecords([]);
      return;
    }
    try {
      const res = await api<MasteryListResponse>(`/workspaces/${wsId}/mastery`);
      setWeakConceptCount(res.weak_count);
      setWeakRecords(
        res.items.filter((item) => item.effective_status !== "mastered"),
      );
    } catch {
      // 忽略后台静默刷新失败
    }
  }, []);

  useEffect(() => {
    void refreshMasterySummary(activeWorkspaceId || inspectedWorkspaceId);
  }, [activeWorkspaceId, inspectedWorkspaceId, refreshMasterySummary]);

  const selectedArchivedTurn = useMemo(() => {
    if (busy || selectedTurnIndex === null) return null;
    return turnRuns.find((item) => item.turn_index === selectedTurnIndex) || null;
  }, [busy, selectedTurnIndex, turnRuns]);

  const effectiveSteps = selectedArchivedTurn
    ? selectedArchivedTurn.steps
    : liveSteps.length
      ? liveSteps
      : runInfo?.steps || [];
  const effectiveToolResults = selectedArchivedTurn
    ? selectedArchivedTurn.tool_results
    : runInfo?.tool_results || [];
  const effectiveAssessment = selectedArchivedTurn
    ? selectedArchivedTurn.evidence_assessment
    : runInfo?.evidence_assessment;
  const effectiveSupportedIds = selectedArchivedTurn
    ? selectedArchivedTurn.supported_evidence_ids
    : runInfo?.supported_evidence_ids || [];
  const effectiveMissingInfo = selectedArchivedTurn
    ? selectedArchivedTurn.missing_information
    : runInfo?.missing_information || [];
  const effectiveCitationAudit = selectedArchivedTurn
    ? selectedArchivedTurn.citation_audit
    : runInfo?.citation_audit;
  const effectiveRetrievalPlan = selectedArchivedTurn
    ? selectedArchivedTurn.retrieval_plan
    : runInfo?.retrieval_plan || [];
  const effectiveMemories = selectedArchivedTurn
    ? selectedArchivedTurn.retrieved_memories
    : runInfo?.retrieved_memories || [];
  const effectiveCandidates = selectedArchivedTurn
    ? selectedArchivedTurn.memory_candidates
    : runInfo?.memory_candidates || [];
  const summary = String(runInfo?.conversation_summary || "");

  return (
    <div className="app-shell">
      <Sidebar
        mobileOpen={mobileNav}
        onCloseMobile={() => setMobileNav(false)}
        busy={busy}
        workspaces={workspaces}
        activeWorkspaceId={activeWorkspaceId}
        currentWorkspace={currentWorkspace}
        activeThread={activeThread}
        threads={filteredThreads}
        activeThreadId={activeId}
        searchTerm={searchTerm}
        onSearchTermChange={setSearchTerm}
        onAddWorkspace={() => void addWorkspace()}
        onSwitchWorkspace={(wsId) => void switchWorkspace(wsId)}
        onRemoveWorkspace={(ws) => void removeWorkspace(ws)}
        onNewThread={() => void newThread()}
        onOpenThread={openThread}
        onDeleteThread={(thread) => void deleteThread(thread)}
        onOpenMemoryDrawer={() => setMemoryDrawerOpen(true)}
        onOpenMasteryDrawer={() => setMasteryDrawerOpen(true)}
        weakConceptCount={weakConceptCount}
        onContinueWeakSpot={() => {
          const targetWs = activeWorkspaceId || inspectedWorkspaceId;
          const target = weakRecords[0];
          setMode("learn");
          if (target && targetWs) {
            setFocusStepId(target.concept_key);
            setExternalFocus({
              workspaceId: targetWs,
              path: target.path,
              startLine: target.start_line,
              endLine: target.end_line,
              symbol: target.symbol,
              title: target.title,
              drifted: target.drifted,
            });
          }
          setMobileNav(false);
        }}
        mode={mode}
        onModeChange={(nextMode) => setMode(nextMode)}
      />

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="icon-button mobile-menu"
              onClick={() => setMobileNav(true)}
              aria-label="打开项目侧栏"
            >
              <Menu size={18} />
            </button>
            <div className="breadcrumb">
              <span>本地学习工作台</span>
              <ChevronRight size={14} />
              <b>{inspectedWorkspaceName || "待选项目"}</b>
            </div>
          </div>

          {hasProject && (
            <div className="mode-tabs" role="tablist" aria-label="学习模式切换">
              <button
                type="button"
                role="tab"
                aria-selected={mode === "learn"}
                className={`mode-tab ${mode === "learn" ? "mode-tab-active" : ""}`}
                onClick={() => setMode("learn")}
              >
                <Compass size={14} /> 引导学习
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={mode === "qa"}
                className={`mode-tab ${mode === "qa" ? "mode-tab-active" : ""}`}
                onClick={() => setMode("qa")}
              >
                <MessageSquareText size={14} /> 自由问答
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={mode === "interview"}
                className={`mode-tab ${mode === "interview" ? "mode-tab-active" : ""}`}
                onClick={() => setMode("interview")}
              >
                <BookOpenCheck size={14} /> 面试演练
              </button>
            </div>
          )}

          <div className="topbar-right">
            <div className={`connection-pill ${health}`}>
              <span className="connection-dot" />
              {health === "ready" ? "本地服务已就绪" : "服务未连接"}
            </div>
            <button
              type="button"
              className="icon-button mobile-inspector-toggle"
              onClick={() => setMobileInspector(true)}
              aria-label="查看代码依据面板"
            >
              <Activity size={18} />
            </button>
          </div>
        </header>

        <section
          ref={workbenchRef}
          className={`workbench ${isResizing ? "workbench-resizing" : ""}`}
          style={{ ["--inspector-width" as string]: `${inspectorWidth}px` }}
        >
          {mode === "learn" ? (
            <LearningWorkbench
              workspaceId={activeWorkspaceId || inspectedWorkspaceId}
              workspaceName={currentWorkspace?.display_name || inspectedWorkspaceName}
              busy={busy}
              focusStepId={focusStepId}
              onFocusCode={handleFocusCode}
              onAskAboutStep={(promptText) => {
                setMode("qa");
                void sendMessage(undefined, promptText);
              }}
              onNotify={handleNotify}
              renderPracticeSlot={(step) => {
                const wsId = activeWorkspaceId || inspectedWorkspaceId;
                if (!wsId) return null;
                return (
                  <PracticeCard
                    workspaceId={wsId}
                    step={step}
                    onFocusCode={handleFocusCode}
                    onMasteryUpdated={() => void refreshMasterySummary(wsId)}
                    onNotify={handleNotify}
                  />
                );
              }}
            />
          ) : mode === "interview" ? (
            <InterviewPane
              workspaceId={activeWorkspaceId || inspectedWorkspaceId}
              workspaceName={currentWorkspace?.display_name || inspectedWorkspaceName}
              onFocusCode={handleFocusCode}
              onJumpToLearningStep={(stepOrConcept, focus) => {
                setFocusStepId(stepOrConcept);
                setExternalFocus(focus);
                setMode("learn");
              }}
              onMasteryChanged={() =>
                void refreshMasterySummary(activeWorkspaceId || inspectedWorkspaceId)
              }
              onNotify={handleNotify}
            />
          ) : (
            <ConversationPane
              workspaceLoading={workspaceLoading}
              workspaceError={workspaceError}
              hasProject={hasProject}
              loadingHistory={loadingHistory}
              busy={busy}
              activeThread={activeThread}
              currentWorkspace={currentWorkspace}
              messages={messages}
              turnRuns={turnRuns}
              selectedTurnIndex={selectedTurnIndex}
              onSelectTurnIndex={(idx) => setSelectedTurnIndex(idx)}
              activeCitations={effectiveCitationAudit?.citations}
              activeEvidenceId={activeEvidenceId}
              onSelectEvidence={(eid) => {
                setActiveEvidenceId(eid);
                setMobileInspector(true);
              }}
              eventSteps={effectiveSteps}
              input={input}
              onInputChange={setInput}
              onSendMessage={(event, promptText) => void sendMessage(event, promptText)}
              onRepeatMessage={(msgIdx, text) => void repeatMessage(msgIdx, text)}
              onDeleteThread={(thread) => void deleteThread(thread)}
              onAddWorkspace={() => void addWorkspace()}
              onRetryLoad={() => void loadWorkbench()}
              onSwitchToGuidedLearning={() => setMode("learn")}
              showBottom={showBottom}
              transcriptRef={transcriptRef}
              inputRef={inputRef}
            />
          )}

          <div
            className="inspector-resizer"
            role="separator"
            aria-orientation="vertical"
            aria-label="向左或向右拖动调整右侧代码面板宽度（双击切换宽屏）"
            title="拖动调整代码面板宽度 · 双击切换宽屏"
            onPointerDown={startInspectorResize}
            onDoubleClick={toggleWideInspector}
          >
            <span className="inspector-resizer-grip" />
          </div>

          <EvidenceInspector
            mobileOpen={mobileInspector}
            onCloseMobile={() => setMobileInspector(false)}
            workspaceId={inspectedWorkspaceId}
            hasAskedQuestion={messages.length > 0}
            busy={busy}
            turnLabel={
              selectedArchivedTurn ? `第 ${selectedArchivedTurn.turn_index + 1} 轮回答` : undefined
            }
            eventSteps={effectiveSteps}
            retrievalPlan={effectiveRetrievalPlan}
            evidenceAssessment={effectiveAssessment}
            supportedEvidenceIds={effectiveSupportedIds}
            missingInformation={effectiveMissingInfo}
            citationAudit={effectiveCitationAudit}
            toolResults={effectiveToolResults}
            retrievedMemories={effectiveMemories}
            memoryCandidates={effectiveCandidates}
            conversationSummary={summary}
            activeEvidenceId={activeEvidenceId}
            onSelectEvidenceId={setActiveEvidenceId}
            externalFocus={externalFocus}
            onClearExternalFocus={() => setExternalFocus(null)}
            onOpenMemoryDrawer={() => setMemoryDrawerOpen(true)}
            isWide={inspectorWidth >= WIDE_INSPECTOR_WIDTH - 40}
            onToggleWide={toggleWideInspector}
          />
        </section>
      </main>

      <MemoryDrawer
        open={memoryDrawerOpen}
        workspaceId={inspectedWorkspaceId}
        workspaceName={inspectedWorkspaceName}
        onClose={() => setMemoryDrawerOpen(false)}
        onNotify={handleNotify}
      />

      <MasteryDrawer
        open={masteryDrawerOpen}
        workspaceId={activeWorkspaceId || inspectedWorkspaceId}
        workspaceName={currentWorkspace?.display_name || inspectedWorkspaceName}
        onClose={() => setMasteryDrawerOpen(false)}
        onFocusCode={handleFocusCode}
        onSummaryChange={handleMasterySummaryChange}
        onNotify={handleNotify}
      />

      {notice && (
        <div className="toast" role="status">
          <CircleAlert size={16} />
          <span>{notice}</span>
          <button type="button" onClick={() => setNotice("")} aria-label="关闭提示">
            <X size={15} />
          </button>
        </div>
      )}
    </div>
  );
}

export default App;
