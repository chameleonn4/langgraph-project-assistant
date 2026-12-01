export type Thread = {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  workspace_id: string;
  workspace_name: string;
};

export type Workspace = {
  workspace_id: string;
  canonical_path: string;
  display_name: string;
  created_at: string;
  last_used_at: string;
  thread_count: number;
};

export type WorkspaceList = {
  items: Workspace[];
  active_workspace_id: string | null;
};

export type WorkbenchSettings = {
  auto_extract_memory: boolean;
};

export type Message = { role: "user" | "assistant"; content: string };

export type EvidenceChunkItem = {
  evidence_id: string;
  path: string;
  start_line: number;
  end_line: number;
  symbol: string;
  snippet: string;
  truncated?: boolean;
};

export type ToolResult = {
  name?: string;
  content?: string;
  file_paths?: string[];
  evidence_ids?: string[];
  chunks?: EvidenceChunkItem[];
  truncated?: boolean;
  omitted_ids?: string[];
  deduplicated?: boolean;
};

export type CitationStatus = "LOCATED" | "TRUNCATED_SOURCE" | "UNGROUNDED_ID";

export type CitationItem = {
  id: string;
  status: CitationStatus;
  label: string;
  path: string;
  start_line: number;
  end_line: number;
  symbol: string;
};

export type CitationAudit = {
  citations?: CitationItem[];
  located_count?: number;
  truncated_count?: number;
  ungrounded_ids?: string[];
  honesty_note?: string;
};

export type RetrievedMemory = { content?: string; score?: number };

export type TurnRunSnapshot = {
  turn_index: number;
  user_message_index: number;
  user_message: string;
  answer: string;
  evidence_assessment?: string | null;
  supported_evidence_ids: string[];
  missing_information: string[];
  tool_results: ToolResult[];
  citation_audit: CitationAudit;
  steps: string[];
  retrieval_plan: string[];
  retrieved_memories: RetrievedMemory[];
  memory_candidates: string[];
  created_at: string;
};

export type ThreadDetail = Thread & {
  workspace_path: string;
  messages: Message[];
  conversation_summary: string;
  steps: string[];
  retrieval_plan: string[];
  retrieval_round?: number;
  evidence_assessment?: string;
  supported_evidence_ids?: string[];
  missing_information?: string[];
  citation_audit?: CitationAudit;
  retrieved_memories: RetrievedMemory[];
  tool_results: ToolResult[];
  memory_candidates: string[];
  turn_runs?: TurnRunSnapshot[];
};

export type RunEvent = Record<string, unknown> & {
  type?: string;
  node?: string;
  turn_index?: number;
  answer?: string;
  message?: string;
  steps?: string[];
  retrieval_plan?: string[];
  retrieval_round?: number;
  evidence_assessment?: string;
  supported_evidence_ids?: string[];
  missing_information?: string[];
  citation_audit?: CitationAudit;
  tool_results?: ToolResult[];
  retrieved_memories?: RetrievedMemory[];
  memory_candidates?: string[];
  conversation_summary?: string;
  turn_run?: TurnRunSnapshot;
};

export type SnippetResponse = {
  path: string;
  start_line: number;
  end_line: number;
  total_lines: number;
  content: string;
  truncated_window: boolean;
};

export type MemoryRecord = {
  id: number;
  content: string;
  source_thread_id: string;
  workspace_id: string;
  created_at: string;
  updated_at: string;
};

export type MemoryListResponse = {
  items: MemoryRecord[];
  available: boolean;
  auto_extract_memory: boolean;
};

export type SmartAnchorInfo = {
  path: string;
  symbol: string;
  start_line: number;
  end_line: number;
  content_hash: string;
};

export type ArchitectureModule = {
  id: string;
  path: string;
  role: string;
  role_label: string;
  pagerank: number;
  in_degree: number;
  out_degree: number;
  line_count: number;
  key_symbols: string[];
  summary: string;
  anchor: SmartAnchorInfo;
};

export type ArchitectureOverview = {
  merkle_hash: string;
  total_files: number;
  entrypoints: string[];
  modules: ArchitectureModule[];
  mermaid: string;
  detected_traits: Record<string, Array<{ tag: string; path: string; line: number }>>;
  updated_at?: string;
};

export type LearningStepStatus = "pending" | "in_progress" | "completed" | "skipped";

export type LearningStep = {
  step_id: string;
  step_order: number;
  title: string;
  concept_key: string;
  summary: string;
  why_it_matters: string;
  read_guide: string;
  status: LearningStepStatus;
  path: string;
  symbol: string;
  start_line: number;
  end_line: number;
  content_hash: string;
  anchor_status: "exact" | "relocated" | "drifted";
  drifted: boolean;
  relocated: boolean;
  drift_reason: string;
  updated_at: string;
};

export type LearningPlan = {
  plan_id: string;
  workspace_id: string;
  goal_type: "overview" | "feature" | "concept";
  focus_topic: string;
  background_level: "beginner" | "intermediate" | "experienced";
  summary: string;
  mermaid_diagram: string;
  merkle_hash: string;
  created_at: string;
  updated_at: string;
  steps: LearningStep[];
};

export type PracticeQuestionType =
  | "explain_causality"
  | "predict_next"
  | "locate_responsibility";

export type ConceptConfusion = {
  pair: string;
  clarification: string;
};

export type PracticeDiagnosis = {
  score: number;
  max_score: number;
  mastery_status: "mastered" | "needs_review";
  strengths: string[];
  missing_points: string[];
  confused_concepts: ConceptConfusion[];
  next_action: string;
  review_anchor: SmartAnchorInfo;
  probes_used: number;
};

export type PracticeChallenge = {
  challenge_id: string;
  workspace_id: string;
  step_id: string;
  concept_key: string;
  title: string;
  question_type: PracticeQuestionType;
  prompt: string;
  path: string;
  symbol: string;
  start_line: number;
  end_line: number;
  hint_level_used: number;
  max_hints: number;
  delivered_hints: string[];
  probe_count: number;
  max_probes: number;
  status: "active" | "evaluated";
  conversation: Message[];
  diagnosis: PracticeDiagnosis | null;
};

export type MasteryRecord = {
  record_id: string;
  workspace_id: string;
  concept_key: string;
  title: string;
  status: "mastered" | "needs_review";
  effective_status: "mastered" | "needs_review" | "drifted_review";
  score: number;
  rationale: string;
  strengths: string[];
  confusions: ConceptConfusion[];
  manual_override: boolean;
  override_note: string;
  path: string;
  symbol: string;
  start_line: number;
  end_line: number;
  content_hash: string;
  anchor_status: "exact" | "relocated" | "drifted";
  drifted: boolean;
  relocated: boolean;
  drift_reason: string;
  updated_at: string;
};

export type MasteryListResponse = {
  items: MasteryRecord[];
  weak_count: number;
  mastered_count: number;
};

export type InterviewEvaluation = {
  factual_accuracy: number;
  engineering_reasoning: number;
  expression_clarity: number;
  overall_score: number;
  strengths: string[];
  gaps: string[];
  review_advice: string;
  anchor: SmartAnchorInfo;
  probes_used: number;
};

export type InterviewQuestion = {
  question_id: string;
  question_order: number;
  aspect_key: string;
  aspect_label: string;
  concept_key: string;
  prompt: string;
  path: string;
  symbol: string;
  start_line: number;
  end_line: number;
  probe_count: number;
  max_probes: number;
  status: "pending" | "active" | "completed";
  conversation: Message[];
  evaluation: InterviewEvaluation | null;
};

export type InterviewDimensionScore = {
  label: string;
  score: number;
  max_score: number;
};

export type InterviewQuestionSummary = {
  question_order: number;
  aspect_key: string;
  aspect_label: string;
  concept_key: string;
  prompt: string;
  factual_accuracy: number;
  engineering_reasoning: number;
  expression_clarity: number;
  overall_score: number;
  strengths: string[];
  gaps: string[];
  review_advice: string;
  anchor: SmartAnchorInfo;
  linked_step_id: string | null;
  linked_step_title: string | null;
};

export type InterviewReport = {
  target_role: string;
  seniority_level: string;
  dimensions: {
    factual_accuracy: InterviewDimensionScore;
    engineering_reasoning: InterviewDimensionScore;
    expression_clarity: InterviewDimensionScore;
  };
  overall_score: number;
  question_summaries: InterviewQuestionSummary[];
  weaknesses: InterviewQuestionSummary[];
  summary_verdict: string;
};

export type InterviewSession = {
  session_id: string;
  workspace_id: string;
  target_role: string;
  seniority_level: "junior" | "senior";
  jd_text: string;
  status: "active" | "completed";
  current_index: number;
  total_questions: number;
  meta: Record<string, unknown>;
  active_question: InterviewQuestion | null;
  questions: InterviewQuestion[];
  report: InterviewReport | null;
  created_at: string;
  updated_at: string;
};

export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (init.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const response = await fetch(`/api${path}`, {
    ...init,
    headers,
    credentials: "omit",
  });
  if (!response.ok) {
    const body = (await response.json().catch(() => ({}))) as { detail?: string };
    throw new Error(body.detail || `请求失败 (${response.status})`);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export async function streamRun(
  threadId: string,
  message: string,
  onEvent: (event: RunEvent) => void,
  repeatMessageIndex?: number,
): Promise<void> {
  const response = await fetch(`/api/threads/${threadId}/runs`, {
    method: "POST",
    credentials: "omit",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify({
      message,
      ...(repeatMessageIndex === undefined ? {} : { repeat_message_index: repeatMessageIndex }),
    }),
  });
  if (!response.ok) {
    const body = (await response.json().catch(() => ({}))) as { detail?: string };
    throw new Error(body.detail || `请求失败 (${response.status})`);
  }
  if (!response.body) throw new Error("浏览器未能读取运行事件流。");

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let receivedTerminal = false;

  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value, { stream: !done }).replace(/\r\n/g, "\n");
    let boundary = buffer.indexOf("\n\n");
    while (boundary >= 0) {
      const frame = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      const name = frame.match(/^event:\s*(.+)$/m)?.[1]?.trim();
      const data = frame.match(/^data:\s*(.+)$/m)?.[1];
      if (name && data) {
        if (name === "done" || name === "error") {
          receivedTerminal = true;
        }
        try {
          onEvent({ ...(JSON.parse(data) as Record<string, unknown>), type: name });
        } catch {
          receivedTerminal = true;
          onEvent({ type: "error", message: "运行事件格式无效。" });
        }
      }
      boundary = buffer.indexOf("\n\n");
    }
    if (done) break;
  }

  if (!receivedTerminal) {
    throw new Error("连接已中断：未收到服务端运行完成事件，请检查服务状态后重试。");
  }
}
