import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import MarkdownContent from "./MarkdownContent";
import { streamRun, type CitationItem, type LearningStep } from "./api";
import EvidenceInspector, { computeEvidenceBannerState } from "./components/EvidenceInspector";
import Sidebar from "./components/Sidebar";
import PracticeCard from "./components/PracticeCard";

describe("Workbench M1-M4 Frontend Contracts", () => {
  it("renders inline [EVIDENCE:id] tags as located or truncated citation chips without touching code blocks", () => {
    const citations: CitationItem[] = [
      {
        id: "aaaa1111bbbb2222",
        status: "LOCATED",
        label: "代码来源可定位",
        path: "src/llm_demo.py",
        start_line: 45,
        end_line: 60,
        symbol: "ConversationState",
      },
      {
        id: "cccc3333dddd4444",
        status: "TRUNCATED_SOURCE",
        label: "来源曾受预算截断，建议展开原文件上下文核对",
        path: "src/web_app.py",
        start_line: 120,
        end_line: 180,
        symbol: "Registry",
      },
    ];
    const markdown = [
      "状态位于 [EVIDENCE:aaaa1111bbbb2222]，另有截断引用 [EVIDENCE:cccc3333dddd4444]。",
      "",
      "```text",
      "[EVIDENCE:aaaa1111bbbb2222] inside code fence stays literal",
      "```",
    ].join("\n");

    const html = renderToStaticMarkup(
      <MarkdownContent content={markdown} citations={citations} />,
    );

    expect(html).toContain("citation-chip-located");
    expect(html).toContain("llm_demo.py:45-60");
    expect(html).toContain("citation-chip-warn");
    expect(html).toContain("截断源");
    expect(html).toContain("[EVIDENCE:aaaa1111bbbb2222] inside code fence stays literal");
  });

  it("distinguishes all five evidence inspector states accurately without claiming verified conclusions", () => {
    const idle = computeEvidenceBannerState({
      hasAskedQuestion: false,
      busy: false,
      eventSteps: [],
      toolResults: [],
    });
    expect(idle.title).toBe("尚未提问");

    const searching = computeEvidenceBannerState({
      hasAskedQuestion: true,
      busy: true,
      eventSteps: ["prepare_turn", "analyze"],
      toolResults: [],
    });
    expect(searching.title).toBe("正在查找项目资料");

    const followup = computeEvidenceBannerState({
      hasAskedQuestion: true,
      busy: true,
      eventSteps: ["prepare_turn", "analyze", "execute_tools", "assess_evidence", "plan_followup"],
      toolResults: [{ name: "search_project_docs" }],
      evidenceAssessment: "insufficient",
    });
    expect(followup.title).toContain("正在补查");

    const noTools = computeEvidenceBannerState({
      hasAskedQuestion: true,
      busy: false,
      eventSteps: ["prepare_turn", "analyze", "answer"],
      toolResults: [],
    });
    expect(noTools.title).toBe("本轮未使用项目资料");

    const located = computeEvidenceBannerState({
      hasAskedQuestion: true,
      busy: false,
      eventSteps: ["prepare_turn", "execute_tools", "final_answer"],
      toolResults: [{ name: "search_project_docs", content: "hit" }],
      evidenceAssessment: "sufficient",
    });
    expect(located.title).toBe("已定位项目代码依据");
    expect(located.description).not.toContain("结论已验证");
  });

  it("detects premature SSE stream closure when neither done nor error event arrived", async () => {
    const encoder = new TextEncoder();
    const partialStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          encoder.encode('event: run_started\ndata: {"thread_id":"t1"}\n\n'),
        );
        controller.enqueue(
          encoder.encode('event: node_update\ndata: {"node":"analyze"}\n\n'),
        );
        controller.close();
      },
    });

    const originalFetch = globalThis.fetch;
    globalThis.fetch = vi.fn().mockResolvedValue(
      new Response(partialStream, {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      }),
    );

    try {
      const events: string[] = [];
      await expect(
        streamRun("t1", "测试断流", (ev) => {
          if (ev.type) events.push(ev.type);
        }),
      ).rejects.toThrow(/未收到服务端运行完成事件/);
      expect(events).toEqual(["run_started", "node_update"]);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  it("highlights cross-project historical threads and weak-spot learning entry in Sidebar and PracticeCard", () => {
    const sidebarHtml = renderToStaticMarkup(
      <Sidebar
        mobileOpen={false}
        onCloseMobile={() => {}}
        busy={false}
        workspaces={[
          {
            workspace_id: "ws-default",
            canonical_path: "D:/repo-default",
            display_name: "repo-default",
            created_at: "",
            last_used_at: "",
            thread_count: 1,
          },
        ]}
        activeWorkspaceId="ws-default"
        currentWorkspace={{
          workspace_id: "ws-default",
          canonical_path: "D:/repo-default",
          display_name: "repo-default",
          created_at: "",
          last_used_at: "",
          thread_count: 1,
        }}
        activeThread={{
          id: "t-old",
          title: "历史仓库问答",
          created_at: "",
          updated_at: "",
          workspace_id: "ws-old",
          workspace_name: "repo-legacy",
        }}
        threads={[]}
        activeThreadId="t-old"
        searchTerm=""
        onSearchTermChange={() => {}}
        onAddWorkspace={() => {}}
        onSwitchWorkspace={() => {}}
        onRemoveWorkspace={() => {}}
        onNewThread={() => {}}
        onOpenThread={() => {}}
        onDeleteThread={() => {}}
        onOpenMemoryDrawer={() => {}}
        weakConceptCount={2}
        onContinueWeakSpot={() => {}}
        onOpenMasteryDrawer={() => {}}
        mode="qa"
        onModeChange={() => {}}
      />,
    );

    expect(sidebarHtml).toContain("repo-default");
    expect(sidebarHtml).toContain("repo-legacy");
    expect(sidebarHtml).toContain("从薄弱处继续学习（2）");
    expect(sidebarHtml).toContain("项目掌握账本");
    expect(sidebarHtml).toContain("项目深挖面试演练");

    const step: LearningStep = {
      step_id: "s1",
      step_order: 1,
      title: "第 1 站：engine.py",
      concept_key: "engine.py::execute_job",
      summary: "核心任务执行",
      why_it_matters: "系统入口枢纽",
      read_guide: "关注锁边界",
      status: "in_progress",
      path: "engine.py",
      symbol: "execute_job",
      start_line: 5,
      end_line: 12,
      content_hash: "1234567890abcdef",
      anchor_status: "exact",
      drifted: false,
      relocated: false,
      drift_reason: "",
      updated_at: "",
    };

    const practiceHtml = renderToStaticMarkup(
      <PracticeCard
        workspaceId="ws-default"
        step={step}
        onFocusCode={() => {}}
        onMasteryUpdated={() => {}}
        onNotify={() => {}}
      />,
    );
    expect(practiceHtml).toContain("边读边验证");
    expect(practiceHtml).toContain("出一道理解检验题");

    const inspectorHtml = renderToStaticMarkup(
      <EvidenceInspector
        mobileOpen={false}
        onCloseMobile={() => {}}
        workspaceId="ws-default"
        hasAskedQuestion={false}
        busy={false}
        eventSteps={[]}
        retrievalPlan={[]}
        supportedEvidenceIds={[]}
        missingInformation={[]}
        toolResults={[]}
        retrievedMemories={[]}
        memoryCandidates={[]}
        conversationSummary=""
        activeEvidenceId={null}
        onSelectEvidenceId={() => {}}
        onOpenMemoryDrawer={() => {}}
        isWide={false}
        onToggleWide={() => {}}
      />,
    );
    expect(inspectorHtml).toContain("拉宽代码区");
  });
});
