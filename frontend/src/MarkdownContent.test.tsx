import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import MarkdownContent from "./MarkdownContent";

describe("MarkdownContent", () => {
  it("renders headings, emphasis, lists, and aligned code blocks as Markdown", () => {
    const content = [
      "## 总体架构",
      "",
      "系统由 **中央控制器** 协调。",
      "",
      "- 数据采集",
      "- 算法模块",
      "",
      "```text",
      "+-------+",
      "| Graph |",
      "+-------+",
      "```",
    ].join("\n");
    const html = renderToStaticMarkup(<MarkdownContent content={content} />);

    expect(html).toContain("<h2>总体架构</h2>");
    expect(html).toContain("<strong>中央控制器</strong>");
    expect(html).toContain("<ul>");
    expect(html).toContain('class="markdown-code-block"');
    expect(html).toContain('class="language-text"');
  });

  it("keeps Mermaid source visible until the client renders the diagram", () => {
    const content = ["```mermaid", "graph TD", "  A --> B", "```"].join("\n");
    const html = renderToStaticMarkup(<MarkdownContent content={content} />);

    expect(html).toContain("markdown-mermaid-block");
    expect(html).toContain("graph TD");
  });
});
