# 文件用途：定义六大工程切面探针矩阵与初/高级职级评估量表（MIT/CC-BY 工程规范提炼）。
"""Structured engineering probe matrix orthogonal to local repository ground truth."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SeniorityLevel = Literal["junior", "senior"]


@dataclass(frozen=True)
class EngineeringProbeSpec:
    aspect_key: str
    aspect_label: str
    jd_keywords: tuple[str, ...]
    junior_focus: str
    senior_focus: str
    motivation_template: str
    boundary_probe_template: str
    tradeoff_probe_template: str


ENGINEERING_PROBES: dict[str, EngineeringProbeSpec] = {
    "concurrency": EngineeringProbeSpec(
        aspect_key="concurrency",
        aspect_label="并发控制与锁边界",
        jd_keywords=(
            "并发", "异步", "锁", "线程", "协程", "高并发", "async", "asyncio", "lock", "thread", "concurrency",
        ),
        junior_focus="讲清代码中锁或异步调度的保护对象、加锁范围与阻塞规避方式。",
        senior_focus="深挖锁粒度竞争、取消传播（CancelledError）、死锁风险与多会话吞吐权衡。",
        motivation_template=(
            "在 `{path}` 的 `{symbol}`（L{start}–L{end}）中，代码使用了怎样的并发或同步原语？"
            "请结合真实源码说明它具体保护哪份共享状态，为什么不能省略这层控制？"
        ),
        boundary_probe_template=(
            "追问（边界与故障场景）：如果在 `{path}` 的执行中途客户端突然断开连接或并发发起同一资源的二次请求，"
            "当前锁或协程边界会发生什么？是否存在锁持有过久或状态半更新的风险？"
        ),
        tradeoff_probe_template=(
            "追问（工程权衡）：当前这种同步/加锁粒度放弃了什么并发度？如果负载增长十倍，你会如何重构锁边界而不破坏现有正确性？"
        ),
    ),
    "persistence": EngineeringProbeSpec(
        aspect_key="persistence",
        aspect_label="持久化与状态一致性",
        jd_keywords=(
            "数据库", "持久化", "事务", "一致性", "状态", "存储", "sqlite", "wal", "checkpoint", "database", "storage",
        ),
        junior_focus="讲清各状态表/存储库保存的数据内容、主键作用域以及恢复流程。",
        senior_focus="深挖多存储库之间的作用域隔离动机、分支重跑（Time-Travel）的数据对齐与崩溃一致性权衡。",
        motivation_template=(
            "查看 `{path}` 的 `{symbol}`（L{start}–L{end}）：这里的状态持久化采用了怎样的表结构或作用域划分？"
            "为什么要把不同生命周期的状态拆开存储，而不是塞进同一张表或同一个上下文？"
        ),
        boundary_probe_template=(
            "追问（边界与故障场景）：当用户在历史消息上触发重跑、删除会话或并发读写数据库时，"
            "`{path}` 如何防止残留脏快照或跨工作区串读？哪一步出异常会触发回滚？"
        ),
        tradeoff_probe_template=(
            "追问（工程权衡）：当前单机关系型/快照方案在跨库事务一致性上做了什么取舍？相比引入重型外部数据库，这样设计的收益与上限分别是什么？"
        ),
    ),
    "security": EngineeringProbeSpec(
        aspect_key="security",
        aspect_label="安全防线与路径隔离",
        jd_keywords=(
            "安全", "权限", "隔离", "沙箱", "鉴权", "注入", "越权", "security", "sandbox", "path", "auth", "mcp",
        ),
        junior_focus="讲清文件读取与接口访问的白名单/目录边界校验步骤。",
        senior_focus="深挖符号链接逃逸、TOCTOU 竞态（检查与打开间隙）、提示词注入与本机 Loopback 信任边界。",
        motivation_template=(
            "在 `{path}` 的 `{symbol}`（L{start}–L{end}）中，系统对外部输入或目录访问设置了哪些硬性防线？"
            "请结合具体代码行说明它是如何阻止越界读取或敏感信息泄露的。"
        ),
        boundary_probe_template=(
            "追问（边界与故障场景）：假设攻击者或恶意仓库在校验通过后利用符号链接替换目录，或者在源码注释里植入指令诱导模型越权，"
            "`{path}` 现有实现能拦住哪一层、哪一层仍需额外防线？"
        ),
        tradeoff_probe_template=(
            "追问（工程权衡）：为什么该工作台坚持只读工具契约与服务端原生目录选择，而不直接开放前端传入任意绝对路径或写文件工具？"
        ),
    ),
    "llm_budget": EngineeringProbeSpec(
        aspect_key="llm_budget",
        aspect_label="LLM 上下文预算与受控编排",
        jd_keywords=(
            "大模型", "上下文", "预算", "提示词", "幻觉", "agent", "langgraph", "llm", "token", "context", "prompt", "rag",
        ),
        junior_focus="讲清状态图循环上限、单次工具返回截断与最终回答禁用工具的控制流。",
        senior_focus="深挖工具调用配对裁剪（防孤儿 ToolMessage）、两层预算协同，以及引用审计为何不等同于结论正确。",
        motivation_template=(
            "结合 `{path}` 的 `{symbol}`（L{start}–L{end}），讲清该模块是如何约束模型上下文体积或检索循环次数的？"
            "如果完全放开给模型自主循环会出现什么工程事故？"
        ),
        boundary_probe_template=(
            "追问（边界与故障场景）：当历史消息裁剪或单次证据截断发生时，如何避免破坏 assistant tool_calls 与 ToolMessage 的成对结构，"
            "以及如何防止模型引用被截断掉的证据编号？"
        ),
        tradeoff_probe_template=(
            "追问（工程权衡）：即使 `[EVIDENCE:id]` 通过了后置存在性校验，为什么也只能标为“代码来源可定位”而不能声称“结论已验证”？这体现了怎样的可靠性权衡？"
        ),
    ),
    "retrieval_eval": EngineeringProbeSpec(
        aspect_key="retrieval_eval",
        aspect_label="代码检索策略与评测偏差控制",
        jd_keywords=(
            "检索", "向量", "评测", "排序", "分词", "search", "bm25", "fts5", "embedding", "benchmark", "ranking", "ast",
        ),
        junior_focus="讲清语法分块（AST/Markdown/YAML）与关键词/向量检索各自的工作流程。",
        senior_focus="深挖比较两种检索策略时如何冻结上下文预算以避免把 Token 成本差异误判为检索质量提升。",
        motivation_template=(
            "观察 `{path}` 的 `{symbol}`（L{start}–L{end}）：这里的代码分块或检索排序采用了什么算法？"
            "相比按固定字符数切分或简单子串匹配，它解决了源码检索中的什么痛点？"
        ),
        boundary_probe_template=(
            "追问（边界与故障场景）：面对超长函数、中文混合标识符或语法损坏的源码文件时，`{symbol}` 的分块与匹配会出现什么退化？代码是如何兜底的？"
        ),
        tradeoff_probe_template=(
            "追问（工程权衡）：如果要公平对比该检索策略与基线策略的真实效果，为什么必须严格对齐单次与整轮证据 Token 预算？否则会引入什么统计偏差？"
        ),
    ),
    "streaming_ui": EngineeringProbeSpec(
        aspect_key="streaming_ui",
        aspect_label="前后端流式状态同步与容错",
        jd_keywords=(
            "前端", "流式", "交互", "状态管理", "组件", "react", "typescript", "sse", "stream", "ui", "frontend", "fastapi",
        ),
        junior_focus="讲清前端如何消费 SSE 事件流、渲染进度节点并维护会话与工作区状态。",
        senior_focus="深挖 SSE 半途断流无终止事件、跨项目切换历史会话与乐观 UI 回滚的状态一致性设计。",
        motivation_template=(
            "在 `{path}` 的 `{symbol}`（L{start}–L{end}）中，服务端与客户端是如何通过事件流同步运行进度与最终结果的？"
            "为什么不直接等待整轮长连接一次性返回 JSON？"
        ),
        boundary_probe_template=(
            "追问（边界与故障场景）：如果服务端进程在发送若干 `node_update` 后异常中断、未发出 `done` 或 `error` 事件，"
            "或者用户在查看旧项目会话时切换默认工作区，状态应该如何隔离与恢复？"
        ),
        tradeoff_probe_template=(
            "追问（工程权衡）：当前按图节点级更新（而非逐 Token 裸流式拼接）在引用审计可靠性与首字延迟之间做了什么权衡？"
        ),
    ),
}


def compute_jd_aspect_bias(jd_text: str) -> dict[str, float]:
    """Compute topic selection bias weights from optional JD text without polluting ground truth."""

    clean = " ".join(str(jd_text or "").split()).casefold()
    if not clean:
        return {key: 1.0 for key in ENGINEERING_PROBES}

    bias: dict[str, float] = {}
    for key, spec in ENGINEERING_PROBES.items():
        hits = sum(clean.count(kw.casefold()) for kw in spec.jd_keywords)
        bias[key] = round(1.0 + min(3.0, hits * 0.65), 3)
    return bias
