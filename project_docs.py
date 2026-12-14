# 文件用途：提供只读 MCP 项目资料搜索、读取和证据长度限制。
"""Expose a small, read-only view of this project's teaching materials over MCP."""

from __future__ import annotations

import re
import os
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

from fastmcp import FastMCP

PROJECT_ROOT = Path(__file__).resolve().parent
ALLOWED_DOCS = (
    "README.md",
    "ARCHITECTURE.md",
    "RELEASE_NOTES.md",
    "main.py",
    "llm_demo.py",
    "memory.py",
    "project_docs.py",
    "repo_search.py",
    "request_budget.py",
    "repo_map.py",
    "learning_engine.py",
    "interview_probes.py",
    "interview_engine.py",
    "web_app.py",
    "requirements.txt",
    "tests/app/test_llm_demo.py",
)
MAX_QUERY_LENGTH = 200
MAX_RESULTS = 5
WEB_SEARCH_MAX_RESULTS = 16
DEFAULT_EVIDENCE_TOKENS_PER_TOOL_CALL = 4_000
WEB_EVIDENCE_TOKENS_PER_TOOL_CALL = 8_000
MAX_SNIPPET_LENGTH: int | None = None
MAX_DOCUMENT_LENGTH: int | None = None
MAX_PROJECT_FILES = 1500
MAX_PROJECT_FILE_SIZE: int | None = None
MAX_PROJECT_SCAN_BYTES: int | None = None
WORKSPACE_SUFFIXES = frozenset(
    {
        ".adoc", ".bat", ".c", ".cfg", ".cmd", ".conf", ".cpp", ".cs", ".css",
        ".dart", ".go", ".h", ".hpp", ".htm", ".html", ".ini", ".ipynb", ".java",
        ".js", ".json", ".jsx", ".kt", ".md", ".mdx", ".mjs", ".ps1", ".php",
        ".properties", ".py", ".pyi", ".rb", ".rst", ".rs", ".scss", ".sh", ".sql",
        ".svelte", ".swift", ".toml", ".ts", ".tsx", ".txt", ".vue", ".xml", ".yaml",
        ".yml",
    }
)
EXCLUDED_DIRECTORIES = frozenset(
    {
        ".git", ".hg", ".svn", ".venv", "venv", "env", "virtualenv", "node_modules",
        "bower_components", "site-packages", "vendor", "models", "model_cache", "model-cache",
        "huggingface", ".huggingface", ".cache", "cache", "caches", "__pycache__",
        ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", "dist", "build", "target",
        "coverage", "htmlcov", ".next", ".nuxt", ".turbo", "out", "generated", "artifacts",
        ".ssh", ".aws", ".azure", ".gnupg", "__pypackages__", ".nox", ".gradle",
        ".dart_tool", "cmake-build-debug", "cmake-build-release", "secrets", "credentials",
        "benchmark_data", "benchmarks_data", "deliverables", ".metrics", ".test-tmp",
        ".vscode", ".idea",
    }
)
EXCLUDED_FILENAMES = frozenset(
    {
        ".npmrc", ".pypirc", ".netrc", "id_rsa", "id_ed25519", "credentials", "credentials.json",
        "secrets", "secrets.json", "secret.txt",
    }
)
EXCLUDED_SUFFIXES = frozenset(
    {
        ".key", ".pem", ".p12", ".pfx", ".crt", ".cer", ".der", ".asc", ".gpg",
        ".jks", ".keystore", ".sqlite", ".sqlite3", ".db", ".wal", ".shm", ".pyc",
        ".pyo", ".pt", ".pth", ".safetensors", ".onnx", ".parquet",
    }
)


def _excluded_directory(name: str) -> bool:
    folded = name.casefold()
    return (
        folded in EXCLUDED_DIRECTORIES
        or folded.startswith((".venv", "venv", "virtualenv"))
        or "cache" in folded
        or folded.startswith(("env-", "env_", "env3"))
    )


def _safe_doc_path(root: Path, doc_id: str) -> Path:
    if doc_id not in ALLOWED_DOCS:
        raise ValueError("资料编号不在允许读取的项目文件列表中。")
    base = root.resolve()
    candidate = (base / doc_id).resolve()
    if not candidate.is_relative_to(base) or not candidate.is_file():
        raise ValueError("指定的项目资料不存在或不可读取。")
    return candidate


def _search(root: Path, query: str) -> str:
    text = " ".join(query.split())
    if not text:
        raise ValueError("query 不能为空。")
    if len(text) > MAX_QUERY_LENGTH:
        raise ValueError(f"query 最长为 {MAX_QUERY_LENGTH} 个字符。")
    terms = [term.casefold() for term in re.findall(r"[A-Za-z0-9_]+", text)]
    for phrase in re.findall(r"[\u3400-\u9fff]+", text):
        terms.extend(phrase[index:index + 2] for index in range(max(1, len(phrase) - 1)))
        if len(phrase) == 1:
            terms.append(phrase)
    matches: list[tuple[int, str, str]] = []
    for doc_id in ALLOWED_DOCS:
        if not (root / doc_id).is_file():
            continue
        path = _safe_doc_path(root, doc_id)
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError):
            continue
        for line_number, line in enumerate(lines, start=1):
            folded = line.casefold()
            score = sum(folded.count(term) for term in terms)
            if score:
                excerpt = line.strip() if MAX_SNIPPET_LENGTH is None else line.strip()[:MAX_SNIPPET_LENGTH]
                matches.append((score, doc_id, f"{doc_id}:{line_number}: {excerpt}"))
    matches.sort(key=lambda item: (-item[0], item[1], item[2]))
    if not matches:
        return "没有在允许搜索的项目资料中找到匹配内容。"
    return "\n".join(item[2] for item in matches[:MAX_RESULTS])


def _read(root: Path, doc_id: str) -> str:
    content = _safe_doc_path(root, doc_id).read_text(encoding="utf-8")
    if MAX_DOCUMENT_LENGTH is not None and len(content) > MAX_DOCUMENT_LENGTH:
        return content[:MAX_DOCUMENT_LENGTH] + "\n[资料已截断]"
    return content


def _excluded_relative_path(relative: Path) -> bool:
    parts = [part.casefold() for part in relative.parts]
    filename = parts[-1] if parts else ""
    if any(_excluded_directory(part) for part in parts[:-1]):
        return True
    if (
        filename.startswith(".env")
        or filename in EXCLUDED_FILENAMES
        or any(
            marker in filename
            for marker in (
                "secret", "credential", "private_key", "id_rsa", "id_ed25519",
                "password", "api_key", "apikey", "access_token",
            )
        )
    ):
        return True
    return Path(filename).suffix.casefold() in EXCLUDED_SUFFIXES


def _fixed_workspace_root(root: Path) -> Path:
    base = Path(root)
    if base.is_symlink() or getattr(base, "is_junction", lambda: False)():
        raise ValueError("项目根目录不能是符号链接或 junction。")
    try:
        resolved = base.resolve(strict=True)
    except (OSError, RuntimeError):
        raise ValueError("项目目录不存在或不可访问。") from None
    if os.path.normcase(str(resolved)) != os.path.normcase(str(base)):
        raise ValueError("项目根目录位置已发生变化。")
    return base


def _safe_workspace_doc_path(root: Path, doc_id: str) -> Path:
    """Resolve a relative workspace document and reject traversal or escaping links."""

    if not isinstance(doc_id, str) or not doc_id.strip() or len(doc_id) > 500:
        raise ValueError("资料编号无效。")
    normalized = doc_id.replace("\\", "/")
    relative = Path(normalized)
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in normalized.split("/")):
        raise ValueError("资料编号必须是项目内的相对文件路径。")
    if _excluded_relative_path(relative) or relative.suffix.casefold() not in WORKSPACE_SUFFIXES:
        raise ValueError("该文件类型或位置不在项目资料读取范围内。")
    base = _fixed_workspace_root(root)
    lexical = base
    for part in relative.parts:
        lexical = lexical / part
        if lexical.is_symlink() or getattr(lexical, "is_junction", lambda: False)():
            raise ValueError("不允许通过项目符号链接读取资料。")
    try:
        candidate = (base / relative).resolve(strict=True)
    except (OSError, RuntimeError):
        raise ValueError("指定的项目资料不存在或不可读取。") from None
    if not candidate.is_relative_to(base) or not candidate.is_file():
        raise ValueError("指定的项目资料不存在或不可读取。")
    if MAX_PROJECT_FILE_SIZE is not None and candidate.stat().st_size > MAX_PROJECT_FILE_SIZE:
        raise ValueError("该文件超过项目资料读取大小上限。")
    return candidate


def _gitignored_directory_rules(base: Path) -> tuple[set[str], set[str]]:
    """Parse simple directory rules (e.g. '/benchmark_data/', 'dist/') from root .gitignore."""

    root_dirs: set[str] = set()
    any_dirs: set[str] = set()
    gitignore = base / ".gitignore"
    try:
        if gitignore.is_symlink() or not gitignore.is_file():
            return root_dirs, any_dirs
        lines = gitignore.read_text(encoding="utf-8", errors="ignore").splitlines()[:400]
    except OSError:
        return root_dirs, any_dirs

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith(("#", "!")) or not line.endswith("/"):
            continue
        if any(ch in line for ch in ("*", "?", "[")):
            continue
        anchored = line.startswith("/")
        cleaned = line.strip("/").casefold()
        if not cleaned:
            continue
        if anchored or "/" in cleaned:
            root_dirs.add(cleaned)
        else:
            any_dirs.add(cleaned)
    return root_dirs, any_dirs


def _is_gitignored_relative(relative: Path, root_dirs: set[str], any_dirs: set[str]) -> bool:
    if not root_dirs and not any_dirs:
        return False
    folded_parts = [p.casefold() for p in relative.parts]
    if any_dirs and any(part in any_dirs for part in folded_parts):
        return True
    if root_dirs:
        rel_posix = "/".join(folded_parts)
        for prefix in root_dirs:
            if rel_posix == prefix or rel_posix.startswith(f"{prefix}/"):
                return True
    return False


def _workspace_files(root: Path):
    base = _fixed_workspace_root(root)
    root_ignored, any_ignored = _gitignored_directory_rules(base)
    count = 0
    queue: deque[Path] = deque([base])

    while queue:
        current_path = queue.popleft()
        try:
            with os.scandir(current_path) as it:
                entries = list(it)
        except OSError:
            continue

        dir_names: list[str] = []
        file_names: list[str] = []
        for entry in entries:
            try:
                if entry.is_symlink():
                    continue
                if entry.is_dir(follow_symlinks=False):
                    dir_names.append(entry.name)
                elif entry.is_file(follow_symlinks=False):
                    file_names.append(entry.name)
            except OSError:
                continue

        dir_names.sort(key=str.casefold)
        file_names.sort(key=str.casefold)

        for filename in file_names:
            relative = (current_path / filename).relative_to(base)
            if (
                _excluded_relative_path(relative)
                or _is_gitignored_relative(relative.parent, root_ignored, any_ignored)
                or relative.suffix.casefold() not in WORKSPACE_SUFFIXES
            ):
                continue
            try:
                path = _safe_workspace_doc_path(base, relative.as_posix())
            except (OSError, ValueError):
                continue
            yield relative.as_posix(), path
            count += 1
            if count >= MAX_PROJECT_FILES:
                return

        for name in dir_names:
            child = current_path / name
            relative = child.relative_to(base)
            if (
                _excluded_directory(name)
                or _excluded_relative_path(relative)
                or _is_gitignored_relative(relative, root_ignored, any_ignored)
            ):
                continue
            if child.is_symlink() or getattr(child, "is_junction", lambda: False)():
                continue
            try:
                resolved = child.resolve(strict=True)
            except (OSError, RuntimeError):
                continue
            if resolved.is_relative_to(base) and resolved.is_dir():
                queue.append(child)


def _workspace_terms(query: str) -> list[str]:
    text = " ".join(query.split())
    if not text:
        raise ValueError("query 不能为空。")
    if len(text) > MAX_QUERY_LENGTH:
        raise ValueError(f"query 最长为 {MAX_QUERY_LENGTH} 个字符。")
    terms = [term.casefold() for term in re.findall(r"[A-Za-z0-9_]+", text)]
    for phrase in re.findall(r"[\u3400-\u9fff]+", text):
        terms.extend(phrase[index:index + 2] for index in range(max(1, len(phrase) - 1)))
        if len(phrase) == 1:
            terms.append(phrase)
    return terms


def _search_workspace(root: Path, query: str) -> str:
    terms = _workspace_terms(query)
    matches: list[tuple[int, str, str]] = []
    scanned_bytes = 0
    for doc_id, _ in _workspace_files(root):
        try:
            content = _read_workspace_text(root, doc_id, MAX_PROJECT_FILE_SIZE)
            size = len(content.encode("utf-8"))
            if MAX_PROJECT_SCAN_BYTES is not None and scanned_bytes + size > MAX_PROJECT_SCAN_BYTES:
                break
            scanned_bytes += size
            lines = content.splitlines()
        except (OSError, UnicodeError, ValueError):
            continue
        for line_number, line in enumerate(lines, start=1):
            folded = line.casefold()
            score = sum(folded.count(term) for term in terms)
            if score:
                excerpt = line.strip() if MAX_SNIPPET_LENGTH is None else line.strip()[:MAX_SNIPPET_LENGTH]
                matches.append((score, doc_id, f"{doc_id}:{line_number}: {excerpt}"))
    matches.sort(key=lambda item: (-item[0], item[1], item[2]))
    if not matches:
        return "没有在当前项目的安全资料范围内找到匹配内容。"
    return "\n".join(item[2] for item in matches[:MAX_RESULTS])


def _read_workspace(root: Path, doc_id: str) -> str:
    content = _read_workspace_text(root, doc_id, MAX_DOCUMENT_LENGTH)
    if MAX_DOCUMENT_LENGTH is not None and len(content) > MAX_DOCUMENT_LENGTH:
        return content[:MAX_DOCUMENT_LENGTH] + "\n[资料已截断]"
    return content


MAX_SNIPPET_WINDOW_LINES = 200


def read_workspace_snippet(
    root: str | Path,
    doc_id: str,
    *,
    start_line: int = 1,
    end_line: int = 80,
) -> dict[str, object]:
    """Read a bounded, path-validated source snippet from a workspace file."""

    if type(start_line) is not int or type(end_line) is not int or start_line < 1 or end_line < start_line:
        raise ValueError("行号范围无效：start_line 和 end_line 必须是满足 1 <= start <= end 的正整数。")
    base = _fixed_workspace_root(Path(root))
    normalized_id = doc_id.replace("\\", "/")
    content = _read_workspace_text(base, normalized_id, MAX_PROJECT_FILE_SIZE)
    lines = content.splitlines()
    total_lines = len(lines)
    if total_lines == 0:
        return {
            "path": normalized_id,
            "start_line": 1,
            "end_line": 1,
            "total_lines": 0,
            "content": "",
            "truncated_window": False,
        }
    actual_start = min(start_line, total_lines)
    capped_end = min(end_line, actual_start + MAX_SNIPPET_WINDOW_LINES - 1, total_lines)
    snippet = "\n".join(lines[actual_start - 1 : capped_end])
    return {
        "path": normalized_id,
        "start_line": actual_start,
        "end_line": capped_end,
        "total_lines": total_lines,
        "content": snippet,
        "truncated_window": end_line > capped_end,
    }


def _read_workspace_text(root: Path, doc_id: str, limit: int | None) -> str:
    base = _fixed_workspace_root(root)
    path = _safe_workspace_doc_path(base, doc_id)
    with path.open("r", encoding="utf-8") as document:
        # Validate the opened file descriptor as well as the name. This closes
        # the symlink-swap gap between path validation and opening the file.
        current_root = base.resolve(strict=True)
        current_path = path.resolve(strict=True)
        if (
            os.path.normcase(str(current_root)) != os.path.normcase(str(base))
            or not current_path.is_relative_to(current_root)
        ):
            raise ValueError("项目资料不能逃逸当前工作区。")
        cursor = current_root
        for part in path.relative_to(base).parts:
            cursor = cursor / part
            if cursor.is_symlink() or getattr(cursor, "is_junction", lambda: False)():
                raise ValueError("不允许通过项目符号链接读取资料。")
        if not os.path.samestat(os.fstat(document.fileno()), os.stat(path)):
            raise ValueError("项目资料路径在读取期间发生变化。")
        content = document.read() if limit is None else document.read(limit + 1)
    return content


def _fits_evidence_budget(
    text: str,
    char_limit: int | None,
    token_limit: int | None,
    token_counter: Callable[[str], int] | None,
) -> bool:
    return (
        (char_limit is None or len(text) <= char_limit)
        and (token_limit is None or token_counter(text) <= token_limit)
    )


def _fit_prefix(
    content: str,
    *,
    prefix: str,
    suffix: str,
    char_limit: int | None,
    token_limit: int | None,
    token_counter: Callable[[str], int] | None,
) -> str:
    if _fits_evidence_budget(prefix + content, char_limit, token_limit, token_counter):
        return prefix + content
    low, high = 0, len(content)
    while low < high:
        middle = (low + high + 1) // 2
        if _fits_evidence_budget(prefix + content[:middle] + suffix, char_limit, token_limit, token_counter):
            low = middle
        else:
            high = middle - 1
    if not _fits_evidence_budget(prefix + suffix, char_limit, token_limit, token_counter):
        return ""
    return prefix + content[:low] + suffix


def _fit_evidence_blocks(
    blocks: list[str],
    *,
    char_limit: int | None,
    token_limit: int | None,
    token_counter: Callable[[str], int] | None,
) -> str:
    accepted = []
    for block in blocks:
        candidate = "\n\n".join([*accepted, block])
        if _fits_evidence_budget(candidate, char_limit, token_limit, token_counter):
            accepted.append(block)
            continue
        if accepted:
            break
        header, separator, content = block.partition("\n")
        if not separator:
            return ""
        return _fit_prefix(
            content,
            prefix=header + separator,
            suffix="\n[TRUNCATED]",
            char_limit=char_limit,
            token_limit=token_limit,
            token_counter=token_counter,
        )
    return "\n\n".join(accepted)


@contextmanager
def tuned_project_docs_server(
    root: str | Path = PROJECT_ROOT,
    *,
    dynamic: bool = False,
    token_counter: Callable[[str], int],
    tool_observer: Callable[[dict], None] | None = None,
    embedder: object = None,
    vector_cache_path: str | Path | None = None,
    search_limit: int | None = None,
    evidence_budget_tokens: int | None = DEFAULT_EVIDENCE_TOKENS_PER_TOOL_CALL,
    reranker: object = None,
    rerank_candidates: int | None = None,
):
    """Production code-first Hybrid (BM25 + Dense + Rerank) or FTS5 tools with per-call evidence budget."""
    from repo_search import DEFAULT_RERANK_CANDIDATES, Fts5RepositorySearch, HybridCodeRepositorySearch

    project_root = Path(root).resolve()
    if not project_root.is_dir():
        raise ValueError("项目目录不存在或不可访问。")

    def allowed_corpus():
        for doc_id in ALLOWED_DOCS:
            if not (project_root / doc_id).is_file():
                continue
            try:
                yield doc_id, _read(project_root, doc_id)
            except (OSError, UnicodeError, ValueError):
                continue

    effective_limit = search_limit if search_limit is not None else MAX_RESULTS
    if dynamic or embedder is not None or reranker is not None or search_limit is not None:
        index = HybridCodeRepositorySearch(
            project_root,
            corpus=None if dynamic else allowed_corpus(),
            embedder=embedder,
            vector_cache_path=vector_cache_path,
            code_first=True,
            default_limit=effective_limit,
            reranker=reranker,
            rerank_candidates=DEFAULT_RERANK_CANDIDATES if rerank_candidates is None else rerank_candidates,
        )
    else:
        index = Fts5RepositorySearch(project_root, corpus=allowed_corpus())
    try:
        yield build_project_docs_server(
            project_root,
            dynamic=dynamic,
            search_index=index,
            evidence_budget_tokens=evidence_budget_tokens,
            token_counter=token_counter,
            tool_observer=tool_observer,
        )
    finally:
        index.close()


def build_project_docs_server(
    root: str | Path = PROJECT_ROOT,
    *,
    dynamic: bool = False,
    search_index=None,
    evidence_budget_chars: int | None = None,
    evidence_budget_tokens: int | None = None,
    token_counter: Callable[[str], int] | None = None,
    tool_observer: Callable[[dict], None] | None = None,
) -> FastMCP:
    """Build bounded read-only project tools; dynamic mode is used for chosen workspaces."""

    project_root = Path(root).resolve()
    if not project_root.is_dir():
        raise ValueError("项目目录不存在或不可访问。")
    if evidence_budget_chars is not None and evidence_budget_chars < 1:
        raise ValueError("证据字符预算必须是正整数。")
    if evidence_budget_tokens is not None and evidence_budget_tokens < 1:
        raise ValueError("证据 token 预算必须是正整数。")
    if evidence_budget_tokens is not None and token_counter is None:
        raise ValueError("设置 token 预算时必须提供 token_counter。")
    if search_index is not None:
        index_root = getattr(search_index, "root", None)
        if index_root is None or Path(index_root).resolve() != project_root:
            raise ValueError("检索索引必须绑定到当前项目根目录。")
    server = FastMCP("LangGraph Workspace Docs" if dynamic else "LangGraph Project Docs")

    def bound_evidence(text: str) -> str:
        if _fits_evidence_budget(text, evidence_budget_chars, evidence_budget_tokens, token_counter):
            return text
        return _fit_prefix(
            text,
            prefix="",
            suffix="[TRUNCATED]",
            char_limit=evidence_budget_chars,
            token_limit=evidence_budget_tokens,
            token_counter=token_counter,
        )

    @server.tool
    def search_project_docs(query: str) -> str:
        """在当前仓库的源代码文件（函数/类/组件实现）与项目文档中搜索；query 建议同时包含英文代码标识符/模块名与技术关键词（最多 200 字符，返回最多 5 个源码优先证据块）。"""

        try:
            if search_index is not None:
                matches = search_index.search(query)
                if not matches:
                    if tool_observer is not None:
                        tool_observer({"tool": "search_project_docs", "query": query,
                                       "candidate_ids": [], "returned_ids": [], "omitted_ids": [],
                                       "token_limit": evidence_budget_tokens, "partial_block": False})
                    return "没有在当前项目的安全资料范围内找到匹配内容。"
                blocks = [
                    (
                        f"[EVIDENCE id={item.evidence_id} path={item.path} "
                        f"lines={item.start_line}-{item.end_line} symbol={item.symbol}]\n"
                        f"{item.content}"
                    )
                    for item in matches
                ]
                bounded = _fit_evidence_blocks(
                    blocks,
                    char_limit=evidence_budget_chars,
                    token_limit=evidence_budget_tokens,
                    token_counter=token_counter,
                )
                if tool_observer is not None:
                    returned_ids = re.findall(r"^\[EVIDENCE id=([0-9a-f]{16})\b", bounded, re.MULTILINE)
                    tool_observer({
                        "tool": "search_project_docs", "query": query,
                        "candidate_ids": [item.evidence_id for item in matches],
                        "returned_ids": returned_ids,
                        "omitted_ids": [item.evidence_id for item in matches if item.evidence_id not in returned_ids],
                        "token_limit": evidence_budget_tokens,
                        "returned_tokens": token_counter(bounded) if token_counter else None,
                        "partial_block": "[TRUNCATED]" in bounded,
                    })
                return bounded or "本轮证据预算不足以包含证据 ID。"
            result = _search_workspace(project_root, query) if dynamic else _search(project_root, query)
            return bound_evidence(result)
        except ValueError as exc:
            return f"搜索输入无效：{exc}"

    @server.tool
    def read_project_doc(doc_id: str) -> str:
        """读取一份仓库内的源代码文件或说明文档全文；doc_id 必须是项目相对文件路径（如 llm_demo.py 或 frontend/src/App.tsx）。"""

        try:
            result = _read_workspace(project_root, doc_id) if dynamic else _read(project_root, doc_id)
            bounded = bound_evidence(result)
            if tool_observer is not None:
                tool_observer({
                    "tool": "read_project_doc", "doc_id": doc_id,
                    "character_truncated": "[资料已截断]" in result,
                    "token_truncated": bounded != result,
                    "token_limit": evidence_budget_tokens,
                    "returned_tokens": token_counter(bounded) if token_counter else None,
                })
            return bounded
        except ValueError as exc:
            return f"读取被拒绝：{exc}"
        except UnicodeError:
            return "读取被拒绝：该文件不是有效的 UTF-8 文本。"

    return server
