# 文件用途：提供只读 MCP 项目资料搜索、读取和证据长度限制。
"""Expose a small, read-only view of this project's teaching materials over MCP."""

from __future__ import annotations

import re
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

from fastmcp import FastMCP

PROJECT_ROOT = Path(__file__).resolve().parent
ALLOWED_DOCS = (
    "README.md",
    "CLAUDE.md",
    "main.py",
    "llm_demo.py",
    "memory.py",
    "project_docs.py",
    "requirements.txt",
    "tests/app/test_llm_demo.py",
)
MAX_QUERY_LENGTH = 200
MAX_RESULTS = 5
DEFAULT_EVIDENCE_TOKENS_PER_TOOL_CALL = 4_000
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
        "coverage", ".next", ".nuxt", ".turbo", "out", "generated", "artifacts",
        ".ssh", ".aws", ".azure", ".gnupg", "__pypackages__", ".nox", ".gradle",
        ".dart_tool", "cmake-build-debug", "cmake-build-release", "secrets", "credentials",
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


def _workspace_files(root: Path):
    base = _fixed_workspace_root(root)
    count = 0
    for current, directories, filenames in os.walk(base, topdown=True, followlinks=False):
        current_path = Path(current)
        directories.sort(key=str.casefold)
        filenames.sort(key=str.casefold)
        safe_directories = []
        for name in directories:
            child = current_path / name
            relative = child.relative_to(base)
            if _excluded_directory(name) or _excluded_relative_path(relative):
                continue
            if child.is_symlink() or getattr(child, "is_junction", lambda: False)():
                continue
            try:
                resolved = child.resolve(strict=True)
            except (OSError, RuntimeError):
                continue
            if resolved.is_relative_to(base) and resolved.is_dir():
                safe_directories.append(name)
        directories[:] = safe_directories
        for filename in filenames:
            relative = (current_path / filename).relative_to(base)
            if _excluded_relative_path(relative) or relative.suffix.casefold() not in WORKSPACE_SUFFIXES:
                continue
            try:
                path = _safe_workspace_doc_path(base, relative.as_posix())
            except (OSError, ValueError):
                continue
            yield relative.as_posix(), path
            count += 1
            if count >= MAX_PROJECT_FILES:
                return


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
):
    """Production FTS5/BM25 tools with the selected per-call evidence budget."""
    from repo_search import Fts5RepositorySearch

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

    index = Fts5RepositorySearch(project_root, corpus=None if dynamic else allowed_corpus())
    try:
        yield build_project_docs_server(
            project_root,
            dynamic=dynamic,
            search_index=index,
            evidence_budget_tokens=DEFAULT_EVIDENCE_TOKENS_PER_TOOL_CALL,
            token_counter=token_counter,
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
        """在当前项目安全资料范围内搜索；query 最多 200 字符，最多返回 5 个证据块。"""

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
        """读取一份项目内安全资料；doc_id 必须是搜索结果中的项目相对文件路径。"""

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
