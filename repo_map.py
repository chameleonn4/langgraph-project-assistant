# 文件用途：构建确定性符号依赖图、双模 Personalized PageRank 仓库地图与 Swimm 式防漂移智能锚点。
"""Deterministic repository dependency graph, Personalized PageRank, and SmartAnchor drift healing."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from project_docs import MAX_PROJECT_FILE_SIZE, _read_workspace_text, _workspace_terms
from repo_search import EvidenceChunk, _eligible_corpus, chunk_text, compute_content_hash

CODE_SUFFIXES = frozenset({".py", ".pyi", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".go", ".rs", ".java", ".cpp", ".c"})
DOC_SUFFIXES = frozenset({".md", ".mdx", ".markdown", ".rst", ".txt"})


@dataclass(frozen=True)
class SmartAnchor:
    path: str
    symbol: str
    start_line: int
    end_line: int
    content_hash: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnchorResolution:
    anchor: SmartAnchor
    status: str  # "exact" | "relocated" | "drifted"
    drifted: bool
    relocated: bool
    drift_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.anchor.to_dict(),
            "anchor_status": self.status,
            "drifted": self.drifted,
            "relocated": self.relocated,
            "drift_reason": self.drift_reason,
        }


@dataclass
class FileNode:
    path: str
    language: str
    line_count: int
    file_hash: str
    defined_symbols: list[str]
    chunks: list[EvidenceChunk]
    is_entrypoint: bool = False
    summary_hint: str = ""


class RepoGraph:
    """In-memory directed dependency graph over safe workspace files and symbols."""

    def __init__(
        self,
        root: Path,
        merkle_hash: str,
        files: dict[str, FileNode],
        out_edges: dict[str, dict[str, float]],
        in_edges: dict[str, dict[str, float]],
        traits: dict[str, list[dict[str, Any]]],
    ):
        self.root = root
        self.merkle_hash = merkle_hash
        self.files = files
        self.out_edges = out_edges
        self.in_edges = in_edges
        self.traits = traits

    def has_path(self, path: str) -> bool:
        normalized = path.replace("\\", "/").strip()
        return normalized in self.files

    def validate_anchor(
        self,
        path: str,
        symbol: str = "",
        *,
        strict_symbol: bool = False,
    ) -> SmartAnchor | None:
        """Symbol-table gate: reject any hallucinated path or ungrounded symbol."""

        normalized = str(path or "").replace("\\", "/").strip()
        node = self.files.get(normalized)
        if node is None or not node.chunks:
            return None
        clean_symbol = str(symbol or "").strip()
        if clean_symbol:
            exact = [c for c in node.chunks if c.symbol == clean_symbol]
            if exact:
                first, last = exact[0], exact[-1]
                combined = "\n".join(c.content for c in exact)
                return SmartAnchor(
                    path=normalized,
                    symbol=clean_symbol,
                    start_line=first.start_line,
                    end_line=last.end_line,
                    content_hash=compute_content_hash(combined),
                )
            lower_target = clean_symbol.casefold()
            partial = [
                c for c in node.chunks
                if c.symbol.casefold().endswith(f".{lower_target}") or lower_target in c.symbol.casefold()
            ]
            if partial and not strict_symbol:
                chosen = partial[0]
                return SmartAnchor(
                    path=normalized,
                    symbol=chosen.symbol,
                    start_line=chosen.start_line,
                    end_line=chosen.end_line,
                    content_hash=chosen.content_hash,
                )
            if strict_symbol:
                return None

        primary = next((c for c in node.chunks if c.symbol not in {"module", "file", "preamble"}), node.chunks[0])
        return SmartAnchor(
            path=normalized,
            symbol=primary.symbol,
            start_line=primary.start_line,
            end_line=primary.end_line,
            content_hash=primary.content_hash,
        )

    def pagerank(
        self,
        personalization: dict[str, float] | None = None,
        *,
        damping: float = 0.85,
        max_iter: int = 60,
        tol: float = 1e-7,
    ) -> dict[str, float]:
        """Run deterministic Personalized PageRank over workspace file nodes."""

        nodes = sorted(self.files.keys())
        n = len(nodes)
        if n == 0:
            return {}
        if personalization:
            raw_p = {node: max(0.0, float(personalization.get(node, 0.0))) for node in nodes}
            total_p = sum(raw_p.values())
            if total_p > 0:
                p_vec = {node: raw_p[node] / total_p for node in nodes}
            else:
                p_vec = self._default_prior(nodes)
        else:
            p_vec = self._default_prior(nodes)

        ranks = dict(p_vec)
        out_totals = {node: sum(self.out_edges.get(node, {}).values()) for node in nodes}

        for _ in range(max_iter):
            dangling_mass = sum(ranks[node] for node in nodes if out_totals[node] <= 0.0)
            next_ranks: dict[str, float] = {}
            for target in nodes:
                inbound = 0.0
                for src, weight in self.in_edges.get(target, {}).items():
                    denom = out_totals.get(src, 0.0)
                    if denom > 0:
                        inbound += ranks[src] * (weight / denom)
                next_ranks[target] = (
                    (1.0 - damping) * p_vec[target]
                    + damping * (inbound + dangling_mass * p_vec[target])
                )
            diff = sum(abs(next_ranks[node] - ranks[node]) for node in nodes)
            ranks = next_ranks
            if diff < tol:
                break
        return ranks

    def _default_prior(self, nodes: list[str]) -> dict[str, float]:
        weights: dict[str, float] = {}
        for path in nodes:
            suffix = Path(path).suffix.casefold()
            if self._is_test_path(path):
                weights[path] = 0.15
            elif self._is_auxiliary_path(path):
                weights[path] = 0.25
            elif suffix in CODE_SUFFIXES:
                depth_bonus = 1.25 if "/" not in path else 1.0
                weights[path] = depth_bonus
            elif suffix in DOC_SUFFIXES:
                weights[path] = 0.35
            else:
                weights[path] = 0.4
        total = sum(weights.values()) or 1.0
        return {node: weights[node] / total for node in nodes}

    @staticmethod
    def _is_test_path(path: str) -> bool:
        parts = [p.casefold() for p in path.split("/")]
        name = parts[-1] if parts else ""
        return (
            "tests" in parts
            or "test" in parts
            or "__tests__" in parts
            or name.startswith("test_")
            or name.endswith((".test.ts", ".test.tsx", ".spec.ts", ".spec.tsx", "_test.py"))
        )

    @staticmethod
    def _is_auxiliary_path(path: str) -> bool:
        parts = [p.casefold() for p in path.split("/")[:-1]]
        return any(
            seg in {"experiments", "benchmarks", "benchmark", "examples", "demos", "migrations"}
            for seg in parts
        )


_GRAPH_CACHE: dict[tuple[str, str], RepoGraph] = {}
MERKLE_SCHEMA_VERSION = "v2"


def compute_workspace_merkle(corpus: list[tuple[str, str]]) -> str:
    hasher = hashlib.sha256(f"{MERKLE_SCHEMA_VERSION}\n".encode("utf-8"))
    for path, content in sorted(corpus, key=lambda item: item[0]):
        file_digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        hasher.update(f"{path}:{file_digest}\n".encode("utf-8"))
    return hasher.hexdigest()[:24]


def _extract_summary_hint(path: str, content: str) -> str:
    lines = content.splitlines()
    for line in lines[:12]:
        stripped = line.strip()
        if stripped.startswith("# 文件用途："):
            return stripped.removeprefix("# 文件用途：").strip()[:100]
    suffix = Path(path).suffix.casefold()
    if suffix in {".py", ".pyi"}:
        try:
            tree = ast.parse(content)
            doc = ast.get_docstring(tree)
            if doc:
                return " ".join(doc.splitlines()[0].split())[:100]
        except SyntaxError:
            pass
    for line in lines[:15]:
        stripped = line.strip()
        if stripped.startswith("# ") and len(stripped) > 2:
            return stripped[2:].strip()[:100]
        if stripped.startswith("/**") or stripped.startswith("//"):
            cleaned = stripped.lstrip("/* ").rstrip("*/ ").strip()
            if cleaned:
                return cleaned[:100]
    return ""


def _resolve_python_module(module_name: str, current_path: str, level: int, known_paths: set[str]) -> str | None:
    current_parts = current_path.split("/")[:-1]
    if level > 0:
        up = level - 1
        base_parts = current_parts[: max(0, len(current_parts) - up)]
        target_parts = [*base_parts, *([p for p in module_name.split(".") if p] if module_name else [])]
    else:
        target_parts = [p for p in module_name.split(".") if p]
    if not target_parts:
        return None
    joined = "/".join(target_parts)
    for candidate in (f"{joined}.py", f"{joined}.pyi", f"{joined}/__init__.py"):
        if candidate in known_paths:
            return candidate
    return None


def _resolve_js_import(specifier: str, current_path: str, known_paths: set[str]) -> str | None:
    if not specifier.startswith("."):
        return None
    base_dir = Path(current_path).parent
    joined = os.path.normpath(str(base_dir / specifier)).replace("\\", "/")
    if joined.startswith(".."):
        return None
    candidates = [
        joined,
        f"{joined}.ts",
        f"{joined}.tsx",
        f"{joined}.js",
        f"{joined}.jsx",
        f"{joined}/index.ts",
        f"{joined}/index.tsx",
        f"{joined}/index.js",
    ]
    for cand in candidates:
        if cand in known_paths:
            return cand
    return None


TRAIT_PATTERNS: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    "concurrency": [
        ("asyncio_lock", re.compile(r"\basyncio\.Lock\b|\bthreading\.RLock\b|\basyncio\.Semaphore\b")),
        ("thread_offload", re.compile(r"\basyncio\.to_thread\b|\brun_in_executor\b")),
    ],
    "persistence": [
        ("sqlite_wal", re.compile(r"journal_mode\s*=\s*WAL|BEGIN\s+IMMEDIATE", re.IGNORECASE)),
        ("checkpointer", re.compile(r"\bAsyncSqliteSaver\b|\bcheckpointer\b|\bON\s+DELETE\s+CASCADE\b", re.IGNORECASE)),
    ],
    "security": [
        ("workspace_boundary", re.compile(r"\b_safe_workspace_doc_path\b|\bis_relative_to\b|\bis_symlink\b")),
        ("loopback_guard", re.compile(r"\bis_loopback\b|\bALLOWED_DOCS\b|\b_ensure_local_api_request\b")),
    ],
    "llm_budget": [
        ("token_budget", re.compile(r"\bRequestBudget\b|\bevidence_budget_tokens\b|\bMAX_RETRIEVAL_ROUNDS\b")),
        ("tool_choice_guard", re.compile(r'tool_choice\s*=\s*["\']none["\']|\baudit_citations\b')),
    ],
    "retrieval_eval": [
        ("fts5_bm25", re.compile(r"\bUSING\s+fts5\b|\bbm25\s*\(", re.IGNORECASE)),
        ("dense_embedding", re.compile(r"\bSentenceTransformer\b|\bLongTermMemoryStore\b|\bdedup_threshold\b")),
    ],
    "streaming_ui": [
        ("sse_stream", re.compile(r"text/event-stream|\bStreamingResponse\b|\bevent:\s*node_update\b")),
        ("react_state", re.compile(r"\buseState\b|\buseEffect\b|\bReactMarkdown\b")),
    ],
}


def build_repo_graph(root: str | Path) -> RepoGraph:
    """Build or fetch Merkle-cached RepoGraph for a safe workspace root."""

    canonical_root = Path(root).resolve()
    corpus = list(_eligible_corpus(canonical_root))
    merkle = compute_workspace_merkle(corpus)
    cache_key = (os.path.normcase(str(canonical_root)), merkle)
    cached = _GRAPH_CACHE.get(cache_key)
    if cached is not None:
        return cached

    known_paths = {path for path, _ in corpus}
    files: dict[str, FileNode] = {}
    symbol_owners: dict[str, list[str]] = {}
    out_edges: dict[str, dict[str, float]] = {path: {} for path, _ in corpus}
    in_edges: dict[str, dict[str, float]] = {path: {} for path, _ in corpus}
    traits: dict[str, list[dict[str, Any]]] = {key: [] for key in TRAIT_PATTERNS}

    parsed_py: dict[str, ast.Module] = {}

    for path, content in corpus:
        suffix = Path(path).suffix.casefold()
        chunks = chunk_text(path, content)
        defined_symbols = list(
            dict.fromkeys(
                c.symbol for c in chunks if c.symbol and c.symbol not in {"module", "file", "preamble", "line"}
            )
        )
        is_entry = False
        if suffix in {".py", ".pyi"}:
            if '__name__ == "__main__"' in content or "__name__ == '__main__'" in content:
                is_entry = True
            if "FastAPI(" in content or "argparse.ArgumentParser" in content:
                is_entry = True
            try:
                tree = ast.parse(content)
                parsed_py[path] = tree
                for stmt in tree.body:
                    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        symbol_owners.setdefault(stmt.name, []).append(path)
            except SyntaxError:
                pass
        elif suffix in {".ts", ".tsx", ".js", ".jsx"}:
            if "createRoot(" in content:
                is_entry = True
            for m in re.finditer(r"\bexport\s+(?:default\s+)?(?:function|class|const|type|interface)\s+([A-Za-z0-9_]+)", content):
                sym = m.group(1)
                if sym not in defined_symbols:
                    defined_symbols.append(sym)
                symbol_owners.setdefault(sym, []).append(path)

        files[path] = FileNode(
            path=path,
            language=suffix.lstrip(".") or "text",
            line_count=len(content.splitlines()),
            file_hash=compute_content_hash(content),
            defined_symbols=defined_symbols[:40],
            chunks=chunks,
            is_entrypoint=is_entry,
            summary_hint=_extract_summary_hint(path, content),
        )

        if not RepoGraph._is_test_path(path):
            for aspect, patterns in TRAIT_PATTERNS.items():
                for tag, regex in patterns:
                    match = regex.search(content)
                    if match:
                        line_no = content[: match.start()].count("\n") + 1
                        traits[aspect].append(
                            {
                                "tag": tag,
                                "path": path,
                                "line": line_no,
                            }
                        )

    def add_edge(src: str, dst: str, weight: float) -> None:
        if src == dst or src not in files or dst not in files:
            return
        out_edges[src][dst] = out_edges[src].get(dst, 0.0) + weight
        in_edges[dst][src] = in_edges[dst].get(src, 0.0) + weight

    for path, content in corpus:
        suffix = Path(path).suffix.casefold()
        if path in parsed_py:
            tree = parsed_py[path]
            referenced_names: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        resolved = _resolve_python_module(alias.name, path, 0, known_paths)
                        if resolved:
                            add_edge(path, resolved, 2.5)
                elif isinstance(node, ast.ImportFrom):
                    resolved = _resolve_python_module(node.module or "", path, node.level or 0, known_paths)
                    if resolved:
                        add_edge(path, resolved, 3.0)
                    for alias in node.names:
                        sub_mod = f"{node.module}.{alias.name}" if node.module else alias.name
                        sub_resolved = _resolve_python_module(sub_mod, path, node.level or 0, known_paths)
                        if sub_resolved:
                            add_edge(path, sub_resolved, 3.0)
                        referenced_names.add(alias.name)
                elif isinstance(node, ast.Name):
                    referenced_names.add(node.id)
                elif isinstance(node, ast.Attribute):
                    referenced_names.add(node.attr)

            for sym_name in referenced_names:
                owners = symbol_owners.get(sym_name, [])
                if 1 <= len(owners) <= 3:
                    for owner in owners:
                        add_edge(path, owner, 0.6)

        elif suffix in {".ts", ".tsx", ".js", ".jsx", ".mjs"}:
            for m in re.finditer(r"""(?:from|import)\s+["'](\.[^"']+)["']""", content):
                resolved = _resolve_js_import(m.group(1), path, known_paths)
                if resolved:
                    add_edge(path, resolved, 2.5)
            if "fetch(`/api" in content or 'fetch("/api' in content:
                if "web_app.py" in files:
                    add_edge(path, "web_app.py", 2.0)

        elif suffix in DOC_SUFFIXES:
            for m in re.finditer(r"\[[^\]]+\]\(([^)#]+)", content):
                ref = m.group(1).strip().replace("\\", "/")
                if ref in known_paths:
                    add_edge(path, ref, 0.8)

    graph = RepoGraph(
        root=canonical_root,
        merkle_hash=merkle,
        files=files,
        out_edges=out_edges,
        in_edges=in_edges,
        traits=traits,
    )
    if len(_GRAPH_CACHE) > 16:
        _GRAPH_CACHE.clear()
    _GRAPH_CACHE[cache_key] = graph
    return graph


def resolve_anchor_drift(root: str | Path, anchor: SmartAnchor) -> AnchorResolution:
    """Swimm-style two-tier SmartAnchor drift check: exact, auto-healed line shift, or drifted."""

    base = Path(root).resolve()
    try:
        content = _read_workspace_text(base, anchor.path, MAX_PROJECT_FILE_SIZE)
    except (OSError, UnicodeError, ValueError):
        return AnchorResolution(
            anchor=anchor,
            status="drifted",
            drifted=True,
            relocated=False,
            drift_reason="关联源码文件已移除或当前不可读取，建议刷新路线。",
        )

    chunks = chunk_text(anchor.path, content)
    if not chunks:
        return AnchorResolution(
            anchor=anchor,
            status="drifted",
            drifted=True,
            relocated=False,
            drift_reason="关联源码文件已为空，建议复核。",
        )

    symbol_chunks = [c for c in chunks if c.symbol == anchor.symbol] if anchor.symbol else []
    if symbol_chunks:
        first, last = symbol_chunks[0], symbol_chunks[-1]
        combined_hash = compute_content_hash("\n".join(c.content for c in symbol_chunks))
        if combined_hash == anchor.content_hash:
            if first.start_line == anchor.start_line and last.end_line == anchor.end_line:
                return AnchorResolution(anchor=anchor, status="exact", drifted=False, relocated=False)
            healed = SmartAnchor(
                path=anchor.path,
                symbol=anchor.symbol,
                start_line=first.start_line,
                end_line=last.end_line,
                content_hash=combined_hash,
            )
            return AnchorResolution(
                anchor=healed,
                status="relocated",
                drifted=False,
                relocated=True,
                drift_reason=f"行号已自动重定位至 L{healed.start_line}–L{healed.end_line}",
            )

        # Single-chunk hash match inside multi-chunk symbol
        for c in symbol_chunks:
            if c.content_hash == anchor.content_hash:
                if c.start_line == anchor.start_line and c.end_line == anchor.end_line:
                    return AnchorResolution(anchor=anchor, status="exact", drifted=False, relocated=False)
                healed = SmartAnchor(
                    path=anchor.path,
                    symbol=anchor.symbol,
                    start_line=c.start_line,
                    end_line=c.end_line,
                    content_hash=c.content_hash,
                )
                return AnchorResolution(
                    anchor=healed,
                    status="relocated",
                    drifted=False,
                    relocated=True,
                    drift_reason=f"行号已自动重定位至 L{healed.start_line}–L{healed.end_line}",
                )

        # Symbol still exists, but its implementation hash changed -> drifted
        updated_anchor = SmartAnchor(
            path=anchor.path,
            symbol=anchor.symbol,
            start_line=first.start_line,
            end_line=last.end_line,
            content_hash=anchor.content_hash,
        )
        return AnchorResolution(
            anchor=updated_anchor,
            status="drifted",
            drifted=True,
            relocated=False,
            drift_reason="关联符号的源码实现已变更，建议重新核对逻辑。",
        )

    # Check if the exact content hash moved to another symbol in the same file
    for c in chunks:
        if c.content_hash == anchor.content_hash:
            healed = SmartAnchor(
                path=anchor.path,
                symbol=c.symbol,
                start_line=c.start_line,
                end_line=c.end_line,
                content_hash=c.content_hash,
            )
            return AnchorResolution(
                anchor=healed,
                status="relocated",
                drifted=False,
                relocated=True,
                drift_reason=f"代码块已重定位至 {c.symbol} (L{c.start_line}–L{c.end_line})",
            )

    return AnchorResolution(
        anchor=anchor,
        status="drifted",
        drifted=True,
        relocated=False,
        drift_reason="原关联符号已在源码中重构或移除，建议复核。",
    )


def _classify_module_role(path: str, node: FileNode, in_deg: int, out_deg: int) -> str:
    lower = path.casefold()
    parts = lower.split("/")
    suffix = Path(path).suffix.casefold()
    if any(seg in {"frontend", "client", "web-ui", "ui"} for seg in parts[:-1]) or suffix in {
        ".tsx", ".jsx", ".vue", ".svelte", ".css", ".scss", ".html",
    }:
        return "interface"
    if node.is_entrypoint or (in_deg == 0 and out_deg > 0 and suffix in CODE_SUFFIXES):
        return "entrypoint"
    if any(tok in lower for tok in ("memory", "db", "store", "sqlite", "repo_search", "docs")):
        return "data_boundary"
    if in_deg >= 2:
        return "core_hub"
    return "domain_module"


ROLE_LABELS = {
    "entrypoint": "系统入口与调度层",
    "core_hub": "核心枢纽模块",
    "data_boundary": "检索、存储与安全边界",
    "interface": "前端交互层",
    "domain_module": "领域支撑模块",
}


def _mermaid_safe_id(index: int) -> str:
    return f"M{index}"


def _build_shallow_mermaid(selected_paths: list[str], graph: RepoGraph, roles: dict[str, str]) -> str:
    id_map = {path: _mermaid_safe_id(i + 1) for i, path in enumerate(selected_paths)}
    lines = ["flowchart TD"]
    for path in selected_paths:
        nid = id_map[path]
        role_tag = ROLE_LABELS.get(roles.get(path, "domain_module"), "模块")
        safe_label = f"{path} · {role_tag}".replace('"', "'")
        lines.append(f'    {nid}["{safe_label}"]')

    edge_pairs: list[tuple[float, str, str]] = []
    selected_set = set(selected_paths)
    for src in selected_paths:
        for dst, weight in graph.out_edges.get(src, {}).items():
            if dst in selected_set and src != dst:
                edge_pairs.append((weight, src, dst))
    edge_pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    for _, src, dst in edge_pairs[:14]:
        lines.append(f"    {id_map[src]} --> {id_map[dst]}")
    return "\n".join(lines)


def build_architecture_overview(root: str | Path, *, max_modules: int = 8) -> dict[str, Any]:
    """Generate a zero-hallucination global architecture overview via unbiased PageRank."""

    graph = build_repo_graph(root)
    ranks = graph.pagerank()
    primary_code = [
        path for path in graph.files
        if not RepoGraph._is_test_path(path)
        and not RepoGraph._is_auxiliary_path(path)
        and Path(path).suffix.casefold() in CODE_SUFFIXES
    ]
    non_test_code = [
        path for path in graph.files
        if not RepoGraph._is_test_path(path) and Path(path).suffix.casefold() in CODE_SUFFIXES
    ]
    candidate_pool = (
        primary_code
        if len(primary_code) >= min(4, max_modules)
        else non_test_code
        if non_test_code
        else [path for path in graph.files if not RepoGraph._is_test_path(path)]
        or list(graph.files.keys())
    )

    roles: dict[str, str] = {}
    for path in candidate_pool:
        in_d = len(graph.in_edges.get(path, {}))
        out_d = len(graph.out_edges.get(path, {}))
        roles[path] = _classify_module_role(path, graph.files[path], in_d, out_d)

    entrypoints = sorted(
        [p for p in candidate_pool if roles[p] == "entrypoint"],
        key=lambda p: (-len(graph.out_edges.get(p, {})), -ranks.get(p, 0.0), p),
    )
    hubs = sorted(
        [p for p in candidate_pool if p not in entrypoints],
        key=lambda p: (-ranks.get(p, 0.0), -len(graph.in_edges.get(p, {})), p),
    )

    selected: list[str] = []
    for p in entrypoints[:3]:
        if len(selected) < max_modules:
            selected.append(p)
    for p in hubs:
        if len(selected) >= max_modules:
            break
        if p not in selected:
            selected.append(p)

    modules: list[dict[str, Any]] = []
    for path in selected:
        fnode = graph.files[path]
        anchor = graph.validate_anchor(path)
        if anchor is None:
            continue
        in_d = len(graph.in_edges.get(path, {}))
        out_d = len(graph.out_edges.get(path, {}))
        role = roles[path]
        modules.append(
            {
                "id": path,
                "path": path,
                "role": role,
                "role_label": ROLE_LABELS.get(role, "核心模块"),
                "pagerank": round(ranks.get(path, 0.0), 4),
                "in_degree": in_d,
                "out_degree": out_d,
                "line_count": fnode.line_count,
                "key_symbols": fnode.defined_symbols[:6],
                "summary": fnode.summary_hint or f"包含 {', '.join(fnode.defined_symbols[:3]) or '模块逻辑'}",
                "anchor": anchor.to_dict(),
            }
        )

    mermaid = _build_shallow_mermaid([m["path"] for m in modules], graph, roles)
    detected_traits = {k: v[:4] for k, v in graph.traits.items() if v}

    return {
        "merkle_hash": graph.merkle_hash,
        "total_files": len(graph.files),
        "entrypoints": [m["path"] for m in modules if m["role"] == "entrypoint"],
        "modules": modules,
        "mermaid": mermaid,
        "detected_traits": detected_traits,
    }


def build_compact_symbol_map_hint(root: str | Path, *, max_files: int = 12) -> tuple[str, bool]:
    """Return a compact zero-hallucination module & symbol directory for LLM code retrieval."""

    overview = build_architecture_overview(root, max_modules=max_files)
    graph = build_repo_graph(root)
    has_source_code = any(
        Path(p).suffix.casefold() in CODE_SUFFIXES for p in graph.files
    )
    modules = overview.get("modules") or []
    if not modules:
        return "", has_source_code

    lines = ["当前仓库核心源码模块与符号导航（检索或读取代码时请优先定位以下真实路径与英文标识符）："]
    for mod in modules[:max_files]:
        syms = ", ".join(mod.get("key_symbols", [])[:6]) or "module"
        lines.append(f"- {mod['path']} [{mod['role_label']}]: {syms}")
    return "\n".join(lines), has_source_code


def compute_seed_weights(graph: RepoGraph, query_text: str) -> dict[str, float]:
    """Compute Personalized PageRank seed bias from a topic query or JD description."""

    clean = " ".join(str(query_text or "").split()).strip()
    if not clean:
        return {}
    try:
        terms = _workspace_terms(clean[:200])
    except ValueError:
        terms = [t.casefold() for t in re.findall(r"[A-Za-z0-9_]+", clean)]
    if not terms:
        return {}

    weights: dict[str, float] = {}
    for path, fnode in graph.files.items():
        if RepoGraph._is_test_path(path):
            continue
        haystack = f"{path} {' '.join(fnode.defined_symbols)} {fnode.summary_hint}".casefold()
        score = sum(haystack.count(term) * 2.5 for term in terms)
        if score == 0:
            body_sample = "\n".join(c.content[:400] for c in fnode.chunks[:4]).casefold()
            score = sum(body_sample.count(term) * 1.0 for term in terms)
        if score > 0:
            weights[path] = score
    return weights


def _topological_learning_order(paths: list[str], graph: RepoGraph, ranks: dict[str, float]) -> list[str]:
    """Order selected modules from entrypoint / high-caller down to foundational callees."""

    subset = set(paths)
    in_deg = {p: 0 for p in paths}
    adj: dict[str, list[str]] = {p: [] for p in paths}
    for src in paths:
        for dst in graph.out_edges.get(src, {}):
            if dst in subset and src != dst:
                adj[src].append(dst)
                in_deg[dst] += 1

    ordered: list[str] = []
    remaining = set(paths)
    while remaining:
        ready = [p for p in remaining if in_deg[p] == 0]
        if not ready:
            ready = list(remaining)
        ready.sort(
            key=lambda p: (
                0 if graph.files[p].is_entrypoint else 1,
                -len(adj[p]),
                -ranks.get(p, 0.0),
                p,
            )
        )
        chosen = ready[0]
        ordered.append(chosen)
        remaining.remove(chosen)
        for nxt in adj[chosen]:
            if nxt in remaining:
                in_deg[nxt] = max(0, in_deg[nxt] - 1)
    return ordered


async def generate_learning_plan(
    root: str | Path,
    *,
    goal_type: str = "overview",  # "overview" | "feature" | "concept"
    focus_topic: str = "",
    background_level: str = "beginner",  # "beginner" | "intermediate" | "experienced"
    llm: Any = None,
) -> dict[str, Any]:
    """Generate a Personalized PageRank + Symbol-Table-Gated CodeTour learning plan."""

    graph = build_repo_graph(root)
    overview = build_architecture_overview(root, max_modules=8)

    seed_weights = compute_seed_weights(graph, focus_topic) if focus_topic.strip() else {}
    ranks = graph.pagerank(seed_weights if seed_weights else None)

    primary_code_paths = [
        p for p in graph.files
        if not RepoGraph._is_test_path(p)
        and not RepoGraph._is_auxiliary_path(p)
        and Path(p).suffix.casefold() in CODE_SUFFIXES
    ]
    all_code_paths = [
        p for p in graph.files
        if not RepoGraph._is_test_path(p) and Path(p).suffix.casefold() in CODE_SUFFIXES
    ] or list(graph.files.keys())

    # 除非用户明确输入实验/评测相关词，否则默认导览优先聚焦主工程模块
    wants_auxiliary = any(
        kw in focus_topic.casefold()
        for kw in ("experiment", "swe_qa", "benchmark", "实验", "评测", "rag")
    )
    code_paths = (
        all_code_paths
        if wants_auxiliary or len(primary_code_paths) < 3
        else primary_code_paths
    )

    ranked_paths = sorted(
        code_paths,
        key=lambda p: (-ranks.get(p, 0.0), -seed_weights.get(p, 0.0), p),
    )

    if goal_type == "overview":
        target_count = 6 if background_level == "beginner" else 5
        selected_paths = [m["path"] for m in overview["modules"][:target_count]]
    else:
        target_count = 5
        selected_paths = ranked_paths[:target_count]

    if background_level == "beginner" and "README.md" in graph.files and goal_type == "overview":
        if "README.md" not in selected_paths:
            selected_paths = ["README.md", *selected_paths[: target_count - 1]]

    ordered_paths = _topological_learning_order(selected_paths, graph, ranks)
    roles = {
        p: _classify_module_role(
            p, graph.files[p], len(graph.in_edges.get(p, {})), len(graph.out_edges.get(p, {}))
        )
        for p in ordered_paths
    }
    plan_mermaid = _build_shallow_mermaid(ordered_paths, graph, roles)

    steps: list[dict[str, Any]] = []
    for index, path in enumerate(ordered_paths):
        fnode = graph.files[path]
        best_symbol = ""
        if focus_topic.strip() and fnode.defined_symbols:
            q_lower = focus_topic.casefold()
            matched_sym = next((s for s in fnode.defined_symbols if s.casefold() in q_lower or q_lower in s.casefold()), "")
            best_symbol = matched_sym or fnode.defined_symbols[0]
        elif fnode.defined_symbols:
            best_symbol = fnode.defined_symbols[0]

        anchor = graph.validate_anchor(path, best_symbol)
        if anchor is None:
            continue

        role_label = ROLE_LABELS.get(roles[path], "核心模块")
        callees = [dst for dst in graph.out_edges.get(path, {}) if dst in set(ordered_paths)]
        callers = [src for src in graph.in_edges.get(path, {}) if src in set(ordered_paths)]
        relation_desc = ""
        if callees:
            relation_desc = f"向下调用 {', '.join(callees[:3])}"
        elif callers:
            relation_desc = f"承接自 {', '.join(callers[:3])} 的调用"
        else:
            relation_desc = "提供独立支撑能力"

        concept_key = f"{path}::{anchor.symbol}" if anchor.symbol else path
        steps.append(
            {
                "step_order": index + 1,
                "title": f"第 {index + 1} 站：{path}（{role_label}）",
                "concept_key": concept_key,
                "summary": fnode.summary_hint or f"核心符号：{', '.join(fnode.defined_symbols[:4]) or anchor.symbol}",
                "why_it_matters": f"该文件在仓库图中处于「{role_label}」位置，{relation_desc}。",
                "read_guide": (
                    f"重点阅读 `{anchor.symbol}`（第 {anchor.start_line}–{anchor.end_line} 行），"
                    f"留意它的输入参数、状态读写边界以及异常分支。"
                ),
                "anchor": anchor.to_dict(),
            }
        )

    plan_summary = (
        f"基于仓库静态符号依赖图与 {'焦点 Personalized PageRank' if seed_weights else '全局中心度排序'}，"
        f"已为你生成 {len(steps)} 步可验证代码导览路线。"
    )

    if llm is not None and steps:
        try:
            prompt_payload = {
                "goal_type": goal_type,
                "focus_topic": focus_topic,
                "background_level": background_level,
                "steps": [
                    {
                        "step_order": s["step_order"],
                        "path": s["anchor"]["path"],
                        "symbol": s["anchor"]["symbol"],
                        "hint": s["summary"],
                    }
                    for s in steps
                ],
            }
            resp = await llm.ainvoke(
                [
                    SystemMessage(
                        "你是资深架构导师。根据给定的确定性代码路径与符号（严禁修改 path 或 symbol），"
                        "输出严格 JSON：{\"summary\": \"路线导语\", \"steps\": [{\"step_order\": 1, \"title\": \"简明标题\", "
                        "\"why_it_matters\": \"为什么先看这里\", \"read_guide\": \"阅读抓手\"}]}。"
                    ),
                    HumanMessage(json.dumps(prompt_payload, ensure_ascii=False)),
                ]
            )
            raw = getattr(resp, "content", "")
            if isinstance(raw, str):
                cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE | re.DOTALL)
                parsed = json.loads(cleaned)
                if isinstance(parsed, dict):
                    if isinstance(parsed.get("summary"), str) and parsed["summary"].strip():
                        plan_summary = parsed["summary"].strip()[:300]
                    by_order = {
                        int(item["step_order"]): item
                        for item in (parsed.get("steps") or [])
                        if isinstance(item, dict) and isinstance(item.get("step_order"), int)
                    }
                    for step in steps:
                        enriched = by_order.get(step["step_order"])
                        if enriched:
                            if isinstance(enriched.get("title"), str) and enriched["title"].strip():
                                step["title"] = enriched["title"].strip()[:80]
                            if isinstance(enriched.get("why_it_matters"), str) and enriched["why_it_matters"].strip():
                                step["why_it_matters"] = enriched["why_it_matters"].strip()[:240]
                            if isinstance(enriched.get("read_guide"), str) and enriched["read_guide"].strip():
                                step["read_guide"] = enriched["read_guide"].strip()[:240]
        except Exception:
            # 保持确定性静态图谱生成的零幻觉导览文案
            pass

    return {
        "goal_type": goal_type,
        "focus_topic": focus_topic.strip(),
        "background_level": background_level,
        "summary": plan_summary,
        "mermaid_diagram": plan_mermaid,
        "merkle_hash": graph.merkle_hash,
        "steps": steps,
    }
