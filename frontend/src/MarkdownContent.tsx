import { isValidElement, useEffect, useId, useState, type ComponentProps, type ReactNode } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";

type MarkdownContentProps = { content: string };
type MermaidBlockProps = { source: string };

function MermaidDiagram({ source }: MermaidBlockProps) {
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
    return <div className="markdown-mermaid-svg" role="img" aria-label="Mermaid 流程图" dangerouslySetInnerHTML={{ __html: svg }} />;
  }

  return (
    <div className="markdown-mermaid-fallback">
      {failed && <span>图表无法解析，显示源代码</span>}
      <pre><code>{source}</code></pre>
    </div>
  );
}

function MarkdownCode({ className, children, ...props }: ComponentProps<"code">) {
  return <code className={className} {...props}>{children}</code>;
}

function MarkdownPre({ children }: { children?: ReactNode }) {
  if (isValidElement<ComponentProps<"code">>(children) && children.type === MarkdownCode && /language-mermaid\b/.test(children.props.className ?? "")) {
    const source = String(children.props.children).replace(/\n$/, "");
    return <div className="markdown-mermaid-block"><MermaidDiagram source={source} /></div>;
  }
  return <pre className="markdown-code-block">{children}</pre>;
}

const markdownComponents: Components = {
  code: MarkdownCode,
  pre: MarkdownPre,
};

export default function MarkdownContent({ content }: MarkdownContentProps) {
  return (
    <div className="markdown-body">
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={markdownComponents}>
        {content}
      </ReactMarkdown>
    </div>
  );
}
