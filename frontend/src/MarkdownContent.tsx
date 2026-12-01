import { isValidElement, useEffect, useId, useMemo, useState, type ComponentProps, type ReactNode } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import type { CitationItem } from "./api";

type MarkdownContentProps = {
  content: string;
  citations?: CitationItem[];
  activeEvidenceId?: string | null;
  onSelectEvidence?: (evidenceId: string) => void;
};

type MermaidBlockProps = { source: string };

function injectCitationLinks(markdown: string): string {
  const segments = markdown.split(/(```[\s\S]*?```)/g);
  return segments
    .map((segment) => {
      if (segment.startsWith("```")) return segment;
      return segment.replace(/\[EVIDENCE(?::|\s+id=)([A-Za-z0-9_-]+)\]/g, (_full, id: string) => {
        return `[EVIDENCE:${id}](#evidence-${id})`;
      });
    })
    .join("");
}

function basenameOf(path: string): string {
  const clean = path.replace(/\\/g, "/");
  const parts = clean.split("/");
  return parts[parts.length - 1] || clean;
}

export function MermaidDiagram({ source }: MermaidBlockProps) {
  const reactId = useId();
  const [svg, setSvg] = useState("");
  const [failed, setFailed] = useState(false);
  const id = `diagram-${reactId.replace(/[^a-zA-Z0-9_-]/g, "")}`;

  useEffect(() => {
    let active = true;
    setSvg("");
    setFailed(false);

    async function renderDiagram() {
      try {
        const { default: mermaid } = await import("mermaid");
        mermaid.initialize({ startOnLoad: false, securityLevel: "strict", theme: "neutral" });
        const result = await mermaid.render(id, source);
        if (active) setSvg(result.svg);
      } catch {
        if (active) setFailed(true);
      }
    }

    void renderDiagram();

    return () => {
      active = false;
    };
  }, [id, source]);

  if (svg) {
    return (
      <div
        className="markdown-mermaid-svg"
        role="img"
        aria-label="Mermaid 架构与流程图"
        dangerouslySetInnerHTML={{ __html: svg }}
      />
    );
  }

  return (
    <div className="markdown-mermaid-fallback">
      {failed && <span>图表无法解析，显示原始定义</span>}
      <pre><code>{source}</code></pre>
    </div>
  );
}

function MarkdownCode({ className, children, ...props }: ComponentProps<"code">) {
  return <code className={className} {...props}>{children}</code>;
}

function MarkdownPre({ children }: { children?: ReactNode }) {
  if (
    isValidElement<ComponentProps<"code">>(children) &&
    children.type === MarkdownCode &&
    /language-mermaid\b/.test(children.props.className ?? "")
  ) {
    const source = String(children.props.children).replace(/\n$/, "");
    return <div className="markdown-mermaid-block"><MermaidDiagram source={source} /></div>;
  }
  return <pre className="markdown-code-block">{children}</pre>;
}

export default function MarkdownContent({
  content,
  citations,
  activeEvidenceId,
  onSelectEvidence,
}: MarkdownContentProps) {
  const citationMap = useMemo(() => {
    const map = new Map<string, CitationItem>();
    for (const item of citations || []) {
      map.set(item.id, item);
    }
    return map;
  }, [citations]);

  const prepared = useMemo(() => injectCitationLinks(content), [content]);

  const components: Components = useMemo(
    () => ({
      code: MarkdownCode,
      pre: MarkdownPre,
      a: ({ href, children, ...rest }) => {
        if (href?.startsWith("#evidence-")) {
          const evidenceId = href.slice("#evidence-".length);
          const meta = citationMap.get(evidenceId);
          const isTruncated = meta?.status === "TRUNCATED_SOURCE";
          const isSelected = activeEvidenceId === evidenceId;
          const shortDisplay = meta?.path
            ? `${basenameOf(meta.path)}:${meta.start_line}${meta.end_line > meta.start_line ? `-${meta.end_line}` : ""}`
            : `证据 ${evidenceId.slice(0, 6)}`;
          const title = meta
            ? `${meta.path ? `${meta.path}:${meta.start_line}-${meta.end_line}` : evidenceId} · ${meta.label}`
            : `定位代码依据 ${evidenceId}`;
          return (
            <button
              type="button"
              className={`citation-chip ${isTruncated ? "citation-chip-warn" : "citation-chip-located"} ${isSelected ? "citation-chip-active" : ""}`}
              title={title}
              onClick={() => onSelectEvidence?.(evidenceId)}
            >
              <span className="citation-chip-dot" />
              <span>{shortDisplay}</span>
              {isTruncated && <em className="citation-chip-tag">截断源</em>}
            </button>
          );
        }
        return (
          <a href={href} target="_blank" rel="noreferrer" {...rest}>
            {children}
          </a>
        );
      },
    }),
    [citationMap, activeEvidenceId, onSelectEvidence],
  );

  return (
    <div className="markdown-body">
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
        {prepared}
      </ReactMarkdown>
    </div>
  );
}
