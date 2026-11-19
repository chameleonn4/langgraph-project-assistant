# 文件用途：实现项目源码分块，以及基线和 FTS5/BM25 检索。
"""Comparable baseline and SQLite FTS5/BM25 search over repository snapshots."""

from __future__ import annotations

import ast
import hashlib
import re
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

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


@dataclass(frozen=True)
class EvidenceChunk:
    evidence_id: str
    path: str
    start_line: int
    end_line: int
    symbol: str
    content: str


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


def chunk_text(path: str, text: str) -> list[EvidenceChunk]:
    """Split supported project text using syntax appropriate to its file type."""

    suffix = Path(path).suffix.casefold()
    if suffix in {".py", ".pyi"}:
        parsed = _python_chunks(path, text)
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
