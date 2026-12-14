# 文件用途：实现项目源码分块，以及基线、FTS5/BM25 与 BM25 × 向量 + Rerank 混合检索。
"""Comparable baseline, SQLite FTS5/BM25 and hybrid (BM25 + dense + rerank) repository search."""

from __future__ import annotations

import ast
import hashlib
import logging
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from project_docs import (
    MAX_PROJECT_FILE_SIZE,
    MAX_PROJECT_SCAN_BYTES,
    MAX_RESULTS,
    _read_workspace_text,
    _workspace_files,
    _workspace_terms,
)

MAX_CHUNK_LINES = 120
CHUNK_OVERLAP_LINES = 12
GENERIC_CHUNK_LINES = 80
BRACE_CODE_SUFFIXES = frozenset(
    {
        ".ts", ".tsx", ".js", ".jsx", ".mjs",
        ".go", ".rs", ".java", ".kt", ".cs", ".cpp", ".c", ".h", ".hpp",
    }
)
SOURCE_CODE_SUFFIXES = frozenset(
    {
        ".py", ".pyi", ".ts", ".tsx", ".js", ".jsx", ".mjs",
        ".go", ".rs", ".java", ".kt", ".cs", ".cpp", ".c", ".h", ".hpp",
        ".rb", ".php", ".swift", ".dart", ".vue", ".svelte", ".sql", ".sh", ".ps1",
    }
)
RRF_K = 60
EMBEDDING_PASSAGE_CHARS = 1800
EMBEDDING_BATCH_SIZE = 64
DEFAULT_RERANK_CANDIDATES = 40
# A failed remote call disables that stage for this long instead of for the index lifetime.
DENSE_RETRY_SECONDS = 60.0
RERANK_RETRY_SECONDS = 60.0

logger = logging.getLogger(__name__)


def compute_content_hash(content: str) -> str:
    """Compute a whitespace-resilient SHA-256 fingerprint for drift detection."""

    normalized = "\n".join(line.rstrip() for line in content.strip("\n").splitlines())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class EvidenceChunk:
    evidence_id: str
    path: str
    start_line: int
    end_line: int
    symbol: str
    content: str

    @property
    def content_hash(self) -> str:
        return compute_content_hash(self.content)


def _evidence_id(path: str, start_line: int, end_line: int, symbol: str, content: str) -> str:
    source = f"{path}\0{start_line}\0{end_line}\0{symbol}\0{content}"
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]


def _make_chunk(path: str, start_line: int, end_line: int, symbol: str, content: str) -> EvidenceChunk:
    clean = content.strip("\n")
    return EvidenceChunk(
        evidence_id=_evidence_id(path, start_line, end_line, symbol, clean),
        path=path,
        start_line=start_line,
        end_line=end_line,
        symbol=symbol,
        content=clean,
    )


def _line_chunks(
    path: str,
    lines: list[str],
    start: int,
    end: int,
    symbol: str,
    *,
    max_lines: int,
    overlap: int,
) -> list[EvidenceChunk]:
    chunks = []
    cursor = start
    while cursor <= end:
        chunk_end = min(end, cursor + max_lines - 1)
        content = "\n".join(lines[cursor - 1:chunk_end])
        if content.strip():
            chunks.append(_make_chunk(path, cursor, chunk_end, symbol, content))
        if chunk_end == end:
            break
        cursor = chunk_end - overlap + 1
    return chunks


def _ast_start(node: ast.AST) -> int:
    starts = [getattr(node, "lineno", 1)]
    starts.extend(getattr(item, "lineno", starts[0]) for item in getattr(node, "decorator_list", []))
    return min(starts)


class _PythonChunkBuilder:
    def __init__(self, path: str, lines: list[str]):
        self.path = path
        self.lines = lines
        self.chunks: list[EvidenceChunk] = []
        self.covered = [False] * len(lines)

    def add_range(self, start: int, end: int, symbol: str) -> None:
        start = max(1, start)
        end = min(len(self.lines), end)
        if start > end:
            return
        self.chunks.extend(
            _line_chunks(
                self.path, self.lines, start, end, symbol,
                max_lines=MAX_CHUNK_LINES,
                overlap=CHUNK_OVERLAP_LINES,
            )
        )
        for line_number in range(start, end + 1):
            self.covered[line_number - 1] = True

    def process_class(self, node: ast.ClassDef, parent: str = "") -> None:
        class_name = f"{parent}.{node.name}" if parent else node.name
        children = [
            child for child in node.body
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]
        class_end = getattr(node, "end_lineno", _ast_start(node))
        if not children:
            self.add_range(_ast_start(node), class_end, class_name)
            return

        cursor = _ast_start(node)
        for child in children:
            child_start = _ast_start(child)
            if cursor < child_start:
                self._add_nonempty_range(cursor, child_start - 1, class_name)
            child_end = getattr(child, "end_lineno", child_start)
            if isinstance(child, ast.ClassDef):
                self.process_class(child, class_name)
            else:
                self.add_range(child_start, child_end, f"{class_name}.{child.name}")
            cursor = child_end + 1
        self._add_nonempty_range(cursor, class_end, class_name)

    def _add_nonempty_range(self, start: int, end: int, symbol: str) -> None:
        if start <= end and "\n".join(self.lines[start - 1:end]).strip():
            self.add_range(start, end, symbol)

    def add_module_gaps(self) -> None:
        index = 0
        while index < len(self.lines):
            if self.covered[index] or not self.lines[index].strip():
                index += 1
                continue
            start = index + 1
            while index < len(self.lines) and not self.covered[index]:
                index += 1
            self.chunks.extend(
                _line_chunks(
                    self.path, self.lines, start, index, "module",
                    max_lines=GENERIC_CHUNK_LINES,
                    overlap=CHUNK_OVERLAP_LINES,
                )
            )

    def build(self, tree: ast.Module) -> list[EvidenceChunk]:
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                self.process_class(node)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.add_range(_ast_start(node), getattr(node, "end_lineno", node.lineno), node.name)
        self.add_module_gaps()
        return self.chunks


def _python_chunks(path: str, text: str) -> list[EvidenceChunk] | None:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, TypeError):
        return None
    lines = text.splitlines()
    if not lines:
        return []
    return _PythonChunkBuilder(path, lines).build(tree)


def _markdown_chunks(path: str, text: str) -> list[EvidenceChunk] | None:
    lines = text.splitlines()
    headings = []
    for index, line in enumerate(lines, start=1):
        match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if match:
            headings.append((index, len(match.group(1)), match.group(2).strip()))
    if not headings:
        return None
    chunks = []
    if headings[0][0] > 1:
        chunks.extend(_line_chunks(path, lines, 1, headings[0][0] - 1, "preamble", max_lines=MAX_CHUNK_LINES, overlap=CHUNK_OVERLAP_LINES))
    for heading_index, (start, level, title) in enumerate(headings):
        end = len(lines)
        for next_start, next_level, _ in headings[heading_index + 1:]:
            if next_level <= level:
                end = next_start - 1
                break
        chunks.extend(_line_chunks(path, lines, start, end, title, max_lines=MAX_CHUNK_LINES, overlap=CHUNK_OVERLAP_LINES))
    return chunks


def _yaml_chunks(path: str, text: str) -> list[EvidenceChunk] | None:
    lines = text.splitlines()
    keys = []
    for index, line in enumerate(lines, start=1):
        match = re.match(r"^([A-Za-z0-9_.-]+)\s*:\s*(?:#.*)?$", line)
        if match:
            keys.append((index, match.group(1)))
    if not keys:
        return None
    chunks = []
    if keys[0][0] > 1:
        chunks.extend(_line_chunks(path, lines, 1, keys[0][0] - 1, "preamble", max_lines=MAX_CHUNK_LINES, overlap=CHUNK_OVERLAP_LINES))
    for key_index, (start, key) in enumerate(keys):
        end = keys[key_index + 1][0] - 1 if key_index + 1 < len(keys) else len(lines)
        chunks.extend(_line_chunks(path, lines, start, end, key, max_lines=MAX_CHUNK_LINES, overlap=CHUNK_OVERLAP_LINES))
    return chunks


_BRACE_DECL_PATTERNS = (
    re.compile(
        r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)\b"
    ),
    re.compile(
        r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+|public\s+|private\s+|final\s+)*(?:class|interface|type|enum|struct|trait)\s+([A-Za-z_$][A-Za-z0-9_$]*)\b"
    ),
    re.compile(
        r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?::[^=]+)?=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*=>"
    ),
    re.compile(
        r"^\s*func\s+(?:\([^)]+\)\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*\("
    ),
    re.compile(
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\b"
    ),
)


def _strip_line_comments_and_strings(line: str) -> str:
    cleaned = re.sub(r"//.*$", "", line)
    cleaned = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|`(?:\\.|[^`\\])*`', '""', cleaned)
    return cleaned


def _brace_language_chunks(path: str, text: str) -> list[EvidenceChunk] | None:
    lines = text.splitlines()
    if not lines:
        return []
    declarations: list[tuple[int, int, str]] = []
    idx = 0
    total = len(lines)

    while idx < total:
        line = lines[idx]
        matched_symbol = ""
        for pattern in _BRACE_DECL_PATTERNS:
            m = pattern.match(line)
            if m:
                matched_symbol = m.group(1)
                break
        if not matched_symbol:
            idx += 1
            continue

        start_line = idx + 1
        depth = 0
        opened = False
        scan = idx
        while scan < total:
            sanitized = _strip_line_comments_and_strings(lines[scan])
            opens = sanitized.count("{")
            closes = sanitized.count("}")
            if opens > 0:
                opened = True
            depth += opens - closes
            if opened and depth <= 0:
                break
            if not opened and ";" in sanitized and scan >= idx:
                break
            if not opened and scan - idx >= 6:
                break
            scan += 1

        end_line = min(total, scan + 1)
        declarations.append((start_line, end_line, matched_symbol))
        idx = max(idx + 1, end_line)

    if not declarations:
        return None

    covered = [False] * total
    chunks: list[EvidenceChunk] = []
    for start, end, symbol in declarations:
        chunks.extend(
            _line_chunks(
                path,
                lines,
                start,
                end,
                symbol,
                max_lines=MAX_CHUNK_LINES,
                overlap=CHUNK_OVERLAP_LINES,
            )
        )
        for ln in range(start, end + 1):
            covered[ln - 1] = True

    cursor = 0
    while cursor < total:
        if covered[cursor] or not lines[cursor].strip():
            cursor += 1
            continue
        gap_start = cursor + 1
        while cursor < total and not covered[cursor]:
            cursor += 1
        chunks.extend(
            _line_chunks(
                path,
                lines,
                gap_start,
                cursor,
                "module",
                max_lines=GENERIC_CHUNK_LINES,
                overlap=CHUNK_OVERLAP_LINES,
            )
        )

    chunks.sort(key=lambda item: (item.start_line, item.end_line))
    return chunks


def _expand_identifier_tokens(text: str) -> str:
    """Split camelCase, PascalCase, snake_case, and path segments into FTS tokens."""

    raw_words = re.findall(r"[A-Za-z][A-Za-z0-9_]*", text)
    expanded: list[str] = []
    for word in raw_words:
        for part in word.split("_"):
            if not part:
                continue
            expanded.append(part.casefold())
            subparts = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", part).split()
            if len(subparts) > 1:
                expanded.extend(sp.casefold() for sp in subparts if len(sp) >= 2)
    return " ".join(dict.fromkeys(expanded))


def chunk_text(path: str, text: str) -> list[EvidenceChunk]:
    """Split supported project text using syntax appropriate to its file type."""

    suffix = Path(path).suffix.casefold()
    if suffix in {".py", ".pyi"}:
        parsed = _python_chunks(path, text)
        if parsed is not None:
            return parsed
    elif suffix in BRACE_CODE_SUFFIXES:
        parsed = _brace_language_chunks(path, text)
        if parsed is not None:
            return parsed
    elif suffix in {".md", ".mdx", ".markdown"}:
        parsed = _markdown_chunks(path, text)
        if parsed is not None:
            return parsed
    elif suffix in {".yaml", ".yml"}:
        parsed = _yaml_chunks(path, text)
        if parsed is not None:
            return parsed
    lines = text.splitlines()
    return _line_chunks(
        path, lines, 1, len(lines), "file",
        max_lines=GENERIC_CHUNK_LINES,
        overlap=CHUNK_OVERLAP_LINES,
    )


def _eligible_corpus(root: Path) -> Iterable[tuple[str, str]]:
    scanned_bytes = 0
    for relative, _ in _workspace_files(root):
        try:
            content = _read_workspace_text(root, relative, MAX_PROJECT_FILE_SIZE)
            size = len(content.encode("utf-8"))
            if MAX_PROJECT_SCAN_BYTES is not None and scanned_bytes + size > MAX_PROJECT_SCAN_BYTES:
                break
            scanned_bytes += size
        except (OSError, UnicodeError, ValueError):
            continue
        yield relative, content


class BaselineRepositorySearch:
    """Current workspace line-scoring retrieval with evidence identifiers."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()

    def search(self, query: str, *, limit: int = MAX_RESULTS) -> list[EvidenceChunk]:
        terms = _workspace_terms(query)
        matches: list[tuple[int, str, str, int, str]] = []
        for path, content in _eligible_corpus(self.root):
            for line_number, line in enumerate(content.splitlines(), start=1):
                folded = line.casefold()
                score = sum(folded.count(term) for term in terms)
                if score:
                    excerpt = line.strip()
                    rendered = f"{path}:{line_number}: {excerpt}"
                    matches.append((score, path, rendered, line_number, excerpt))
        matches.sort(key=lambda item: (-item[0], item[1], item[2]))
        return [
            _make_chunk(path, line, line, "line", content)
            for _, path, _, line, content in matches[:max(1, limit)]
        ]

    def close(self) -> None:
        return None


class Fts5RepositorySearch:
    """In-memory syntax-aware chunk index ranked with FTS5's BM25 function."""

    def __init__(self, root: str | Path, *, corpus: Iterable[tuple[str, str]] | None = None):
        self.root = Path(root).resolve()
        try:
            self.connection = sqlite3.connect(":memory:", check_same_thread=False)
            self.connection.execute(
                "CREATE VIRTUAL TABLE repository_chunks USING fts5("
                "evidence_id UNINDEXED, path UNINDEXED, symbol UNINDEXED, "
                "start_line UNINDEXED, end_line UNINDEXED, content UNINDEXED, "
                "search_text, tokenize='unicode61 remove_diacritics 2')"
            )
        except sqlite3.OperationalError as exc:
            raise RuntimeError("This Python SQLite build does not include FTS5.") from exc
        self._lock = threading.RLock()
        try:
            self._build_index(corpus)
        except Exception:
            self.connection.close()
            raise

    def _build_index(self, corpus: Iterable[tuple[str, str]] | None = None) -> None:
        records = []
        seen: set[str] = set()
        for path, content in (_eligible_corpus(self.root) if corpus is None else corpus):
            for chunk in chunk_text(path, content):
                if chunk.evidence_id in seen:
                    continue
                seen.add(chunk.evidence_id)
                search_text = f"{path} {chunk.symbol}\n{chunk.content}"
                records.append((
                    chunk.evidence_id,
                    chunk.path,
                    chunk.symbol,
                    chunk.start_line,
                    chunk.end_line,
                    chunk.content,
                    search_text,
                ))
        self.connection.executemany(
            "INSERT INTO repository_chunks "
            "(evidence_id, path, symbol, start_line, end_line, content, search_text) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            records,
        )
        self.connection.commit()

    def search(self, query: str, *, limit: int = MAX_RESULTS) -> list[EvidenceChunk]:
        terms = _workspace_terms(query)
        match_query = " OR ".join(f'"{term.replace(chr(34), chr(34) * 2)}"' for term in dict.fromkeys(terms))
        if not match_query:
            return []
        with self._lock:
            rows = self.connection.execute(
                "SELECT evidence_id, path, start_line, end_line, symbol, content "
                "FROM repository_chunks WHERE repository_chunks MATCH ? "
                "ORDER BY bm25(repository_chunks), path, start_line LIMIT ?",
                (match_query, max(1, limit)),
            ).fetchall()
        return [EvidenceChunk(*row) for row in rows]

    def close(self) -> None:
        with self._lock:
            self.connection.close()


def _is_test_file_path(path: str) -> bool:
    parts = [p.casefold() for p in path.replace("\\", "/").split("/")]
    name = parts[-1] if parts else ""
    return (
        "tests" in parts
        or "test" in parts
        or "__tests__" in parts
        or name.startswith("test_")
        or name.endswith((".test.ts", ".test.tsx", ".spec.ts", ".spec.tsx", "_test.py"))
    )


def _is_auxiliary_file_path(path: str) -> bool:
    parts = [p.casefold() for p in path.replace("\\", "/").split("/")[:-1]]
    return any(seg in {"experiments", "benchmarks", "benchmark", "examples"} for seg in parts)


def is_source_code_path(path: str) -> bool:
    return Path(path).suffix.casefold() in SOURCE_CODE_SUFFIXES


def is_doc_focused_query(query: str) -> bool:
    folded = query.casefold()
    return any(
        kw in folded
        for kw in ("readme", "release_notes", "changelog", "安装步骤", "环境变量模板", "启动命令", "发布说明")
    )


def _passage_text(chunk: EvidenceChunk) -> str:
    return f"file: {chunk.path} | symbol: {chunk.symbol}\n{chunk.content[:EMBEDDING_PASSAGE_CHARS]}"


class HybridCodeRepositorySearch:
    """Code-first hybrid search: FTS5 BM25 + cached dense vectors fused by RRF, then optional rerank.

    Each stage degrades on its own: without vectors the search is BM25-only, and when
    the reranker fails the RRF order is kept. A failed stage is retried after a cooldown.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        corpus: Iterable[tuple[str, str]] | None = None,
        embedder: Any = None,
        vector_cache_path: str | Path | None = None,
        code_first: bool = True,
        default_limit: int = MAX_RESULTS,
        max_per_file_first_pass: int = 3,
        min_dense_similarity: float = 0.18,
        reranker: Any = None,
        rerank_candidates: int = DEFAULT_RERANK_CANDIDATES,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.root = Path(root).resolve()
        self.embedder = embedder
        self.reranker = reranker
        self.code_first = code_first
        self.default_limit = max(1, int(default_limit))
        self.max_per_file_first_pass = max(1, int(max_per_file_first_pass))
        self.min_dense_similarity = min_dense_similarity
        self.rerank_candidates = max(1, int(rerank_candidates))
        self.vector_cache_path = Path(vector_cache_path) if vector_cache_path else None
        self._clock = clock
        self._lock = threading.RLock()
        self._chunks: list[EvidenceChunk] = []
        self._chunk_by_id: dict[str, EvidenceChunk] = {}
        self._dense_matrix: Any = None
        self._dense_retry_at = 0.0
        self._rerank_retry_at = 0.0
        self.last_search_stats: dict[str, Any] = {}

        try:
            self.connection = sqlite3.connect(":memory:", check_same_thread=False)
            self.connection.execute(
                "CREATE VIRTUAL TABLE repository_chunks USING fts5("
                "evidence_id UNINDEXED, path UNINDEXED, symbol UNINDEXED, "
                "start_line UNINDEXED, end_line UNINDEXED, content UNINDEXED, "
                "search_text, tokenize='unicode61 remove_diacritics 2')"
            )
        except sqlite3.OperationalError as exc:
            raise RuntimeError("This Python SQLite build does not include FTS5.") from exc

        try:
            self._build_index(corpus)
        except Exception:
            self.connection.close()
            raise

    def _build_index(self, corpus: Iterable[tuple[str, str]] | None = None) -> None:
        records = []
        seen: set[str] = set()
        for path, content in (_eligible_corpus(self.root) if corpus is None else corpus):
            for chunk in chunk_text(path, content):
                if chunk.evidence_id in seen:
                    continue
                seen.add(chunk.evidence_id)
                self._chunks.append(chunk)
                self._chunk_by_id[chunk.evidence_id] = chunk
                expanded = _expand_identifier_tokens(f"{path} {chunk.symbol} {chunk.content[:1200]}")
                search_text = f"{path} {chunk.symbol} {expanded}\n{chunk.content}"
                records.append(
                    (
                        chunk.evidence_id,
                        chunk.path,
                        chunk.symbol,
                        chunk.start_line,
                        chunk.end_line,
                        chunk.content,
                        search_text,
                    )
                )
        self.connection.executemany(
            "INSERT INTO repository_chunks "
            "(evidence_id, path, symbol, start_line, end_line, content, search_text) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            records,
        )
        self.connection.commit()

    def _ensure_dense_vectors(self) -> Any:
        if self.embedder is None or not self._chunks:
            return None
        with self._lock:
            if self._dense_matrix is not None:
                return self._dense_matrix
            if self._clock() < self._dense_retry_at:
                return None
            cache_conn: sqlite3.Connection | None = None
            try:
                import numpy as np

                model_tag = str(getattr(self.embedder, "model_name", "custom-embedder"))
                cached_map: dict[str, Any] = {}
                if self.vector_cache_path is not None:
                    self.vector_cache_path.parent.mkdir(parents=True, exist_ok=True)
                    cache_conn = sqlite3.connect(str(self.vector_cache_path), timeout=15)
                    cache_conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS code_chunk_vectors (
                            model_name TEXT NOT NULL,
                            evidence_id TEXT NOT NULL,
                            dimension INTEGER NOT NULL,
                            embedding BLOB NOT NULL,
                            PRIMARY KEY (model_name, evidence_id)
                        )
                        """
                    )
                    placeholders = ",".join("?" for _ in self._chunks)
                    rows = cache_conn.execute(
                        f"SELECT evidence_id, dimension, embedding FROM code_chunk_vectors "
                        f"WHERE model_name = ? AND evidence_id IN ({placeholders})",
                        [model_tag, *(c.evidence_id for c in self._chunks)],
                    ).fetchall()
                    for eid, dim, blob in rows:
                        cached_map[eid] = np.frombuffer(blob, dtype="float32", count=int(dim)).copy()

                missing = [c for c in self._chunks if c.evidence_id not in cached_map]
                # Persist each batch at once so a failure part-way keeps the vectors already paid for.
                for start in range(0, len(missing), EMBEDDING_BATCH_SIZE):
                    batch = missing[start:start + EMBEDDING_BATCH_SIZE]
                    encoded = np.asarray(
                        self.embedder.encode([_passage_text(c) for c in batch], is_query=False),
                        dtype="float32",
                    )
                    if encoded.ndim == 1:
                        encoded = encoded.reshape(1, -1)
                    if encoded.shape[0] != len(batch):
                        raise ValueError("Embedding 返回的向量数量与代码块数量不一致。")
                    to_insert = []
                    for chunk, vec in zip(batch, encoded):
                        cached_map[chunk.evidence_id] = vec
                        to_insert.append(
                            (model_tag, chunk.evidence_id, int(vec.shape[0]), vec.tobytes())
                        )
                    if cache_conn is not None:
                        cache_conn.executemany(
                            "INSERT OR REPLACE INTO code_chunk_vectors "
                            "(model_name, evidence_id, dimension, embedding) VALUES (?, ?, ?, ?)",
                            to_insert,
                        )
                        cache_conn.commit()

                ordered = [cached_map[c.evidence_id] for c in self._chunks]
                self._dense_matrix = np.vstack(ordered).astype("float32")
                return self._dense_matrix
            except Exception as exc:
                self._dense_retry_at = self._clock() + DENSE_RETRY_SECONDS
                logger.warning(
                    "代码向量构建失败，%.0f 秒内仅使用 BM25 检索：%s", DENSE_RETRY_SECONDS, exc
                )
                return None
            finally:
                if cache_conn is not None:
                    cache_conn.close()

    def _fts_candidates(self, query: str, candidate_limit: int = 40) -> list[EvidenceChunk]:
        terms = _workspace_terms(query)
        expanded_terms = _expand_identifier_tokens(query).split()
        all_terms = list(dict.fromkeys([*terms, *expanded_terms]))
        match_query = " OR ".join(f'"{t.replace(chr(34), chr(34) * 2)}"' for t in all_terms if t)
        if not match_query:
            return []
        with self._lock:
            rows = self.connection.execute(
                "SELECT evidence_id, path, start_line, end_line, symbol, content "
                "FROM repository_chunks WHERE repository_chunks MATCH ? "
                "ORDER BY bm25(repository_chunks), path, start_line LIMIT ?",
                (match_query, candidate_limit),
            ).fetchall()
        return [EvidenceChunk(*row) for row in rows]

    def _dense_candidates(self, query: str, candidate_limit: int = 40) -> list[tuple[EvidenceChunk, float]]:
        matrix = self._ensure_dense_vectors()
        if matrix is None:
            return []
        try:
            import numpy as np

            q_vec = np.asarray(self.embedder.encode([query], is_query=True), dtype="float32")
            if q_vec.ndim == 2:
                q_vec = q_vec[0]
            if matrix.shape[1] != q_vec.shape[0]:
                return []
            scores = matrix @ q_vec
            ranked_indices = np.argsort(-scores)[:candidate_limit]
            hits: list[tuple[EvidenceChunk, float]] = []
            for idx in ranked_indices:
                sim = float(scores[int(idx)])
                if sim >= self.min_dense_similarity:
                    hits.append((self._chunks[int(idx)], sim))
            return hits
        except Exception as exc:
            logger.warning("查询向量计算失败，本次仅使用 BM25 检索：%s", exc)
            return []

    def _rerank(
        self,
        query: str,
        ranked_chunks: list[EvidenceChunk],
        weight: Callable[[EvidenceChunk], float],
        candidate_limit: int,
    ) -> tuple[list[EvidenceChunk], bool]:
        """Reorder the RRF head by reranker relevance; keep the RRF order when it fails."""

        if self.reranker is None or not ranked_chunks or self._clock() < self._rerank_retry_at:
            return ranked_chunks, False
        head = ranked_chunks[:candidate_limit]
        try:
            scores = [float(value) for value in self.reranker.score(query, [_passage_text(c) for c in head])]
            if len(scores) != len(head):
                raise ValueError("Rerank 返回的分数数量与候选数量不一致。")
        except Exception as exc:
            self._rerank_retry_at = self._clock() + RERANK_RETRY_SECONDS
            logger.warning("Rerank 失败，%.0f 秒内沿用 RRF 排序：%s", RERANK_RETRY_SECONDS, exc)
            return ranked_chunks, False
        order = sorted(range(len(head)), key=lambda i: (-(scores[i] * weight(head[i])), i))
        return [head[i] for i in order] + ranked_chunks[len(head):], True

    def _diversify_by_file(self, pool: list[EvidenceChunk]) -> list[EvidenceChunk]:
        counts: dict[str, int] = {}
        primary: list[EvidenceChunk] = []
        overflow: list[EvidenceChunk] = []
        for chunk in pool:
            used = counts.get(chunk.path, 0)
            if used < self.max_per_file_first_pass:
                counts[chunk.path] = used + 1
                primary.append(chunk)
            else:
                overflow.append(chunk)
        return [*primary, *overflow]

    def search(self, query: str, *, limit: int | None = None) -> list[EvidenceChunk]:
        effective_limit = max(1, self.default_limit if limit is None else limit)
        fts_hits = self._fts_candidates(query, candidate_limit=max(60, effective_limit * 5))
        dense_hits = self._dense_candidates(query, candidate_limit=max(60, effective_limit * 5))
        self.last_search_stats = {
            "bm25_hits": len(fts_hits), "dense_hits": len(dense_hits), "reranked": False,
        }
        if not fts_hits and not dense_hits:
            return []

        q_folded = query.casefold()
        wants_tests = any(tok in q_folded for tok in ("test", "unittest", "vitest", "测试", "单测"))
        wants_aux = any(tok in q_folded for tok in ("experiment", "swe_qa", "benchmark", "实验", "评测"))
        doc_query = is_doc_focused_query(query)

        rrf_scores: dict[str, float] = {}
        for rank, chunk in enumerate(fts_hits, start=1):
            rrf_scores[chunk.evidence_id] = rrf_scores.get(chunk.evidence_id, 0.0) + 1.0 / (RRF_K + rank)
        for rank, (chunk, sim) in enumerate(dense_hits, start=1):
            rrf_scores[chunk.evidence_id] = (
                rrf_scores.get(chunk.evidence_id, 0.0)
                + (1.25 / (RRF_K + rank))
                + sim * 0.008
            )

        def path_weight(c: EvidenceChunk) -> float:
            if _is_test_file_path(c.path) and not wants_tests:
                return 0.62
            if _is_auxiliary_file_path(c.path) and not wants_aux:
                return 0.80
            if is_source_code_path(c.path) and not doc_query:
                return 1.32
            return 1.0

        def adjusted_score(eid: str) -> tuple[float, str, int]:
            c = self._chunk_by_id[eid]
            return (-(rrf_scores[eid] * path_weight(c)), c.path, c.start_line)

        ranked_ids = sorted(rrf_scores.keys(), key=adjusted_score)
        ranked_chunks = [self._chunk_by_id[eid] for eid in ranked_ids]
        ranked_chunks, reranked = self._rerank(
            query, ranked_chunks, path_weight, max(self.rerank_candidates, effective_limit)
        )
        self.last_search_stats["reranked"] = reranked

        if not self.code_first or doc_query or effective_limit == 1:
            return ranked_chunks[:effective_limit]

        code_pool = self._diversify_by_file([c for c in ranked_chunks if is_source_code_path(c.path)])
        doc_pool = [c for c in ranked_chunks if not is_source_code_path(c.path)]

        if not code_pool:
            return ranked_chunks[:effective_limit]

        # Reserve at least (limit - 1) slots for real source code, and cap docs at 1 slot
        # when source code hits exist so Markdown walls never waste the 4k token budget!
        min_code_slots = max(1, effective_limit - 1)
        selected: list[EvidenceChunk] = list(code_pool[:min_code_slots])
        if len(selected) < effective_limit and doc_pool:
            selected.append(doc_pool[0])
        if len(selected) < effective_limit:
            used = {c.evidence_id for c in selected}
            for extra in code_pool[min_code_slots:]:
                if extra.evidence_id not in used:
                    selected.append(extra)
                    used.add(extra.evidence_id)
                    if len(selected) >= effective_limit:
                        break
        return selected[:effective_limit]

    def close(self) -> None:
        with self._lock:
            self._dense_matrix = None
            self.connection.close()
