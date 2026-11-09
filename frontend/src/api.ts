export type User = { id: string; email: string };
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
export type Message = { role: "user" | "assistant"; content: string };
export type ToolResult = { name?: string; content?: string; file_paths?: string[] };
export type RetrievedMemory = { content?: string; score?: number };
export type ThreadDetail = Thread & {
  workspace_path: string;
  messages: Message[];
  conversation_summary: string;
  steps: string[];
  retrieval_plan: string[];
  evidence_assessment?: string;
  retrieved_memories: RetrievedMemory[];
  tool_results: ToolResult[];
  memory_candidates: string[];
};
export type RunEvent = Record<string, unknown> & {
  type?: string;
  node?: string;
  answer?: string;
  message?: string;
  steps?: string[];
  retrieval_plan?: string[];
  evidence_assessment?: string;
  tool_results?: ToolResult[];
  retrieved_memories?: RetrievedMemory[];
  memory_candidates?: string[];
  conversation_summary?: string;
};

export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (init.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const response = await fetch(`/api${path}`, {
    ...init,
    headers,
    credentials: "same-origin",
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
    credentials: "same-origin",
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
        try {
          onEvent({ ...(JSON.parse(data) as Record<string, unknown>), type: name });
        } catch {
          onEvent({ type: "error", message: "运行事件格式无效。" });
        }
      }
      boundary = buffer.indexOf("\n\n");
    }
    if (done) break;
  }
}
