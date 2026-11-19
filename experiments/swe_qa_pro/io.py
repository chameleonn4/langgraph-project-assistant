# 文件用途：读取并校验 SWE-QA-Pro 实验使用的 JSONL 文件。
"""Shared JSON Lines validation for SWE-QA-Pro input and run artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} in {path}.") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Line {line_number} in {path} must contain a JSON object.")
            rows.append(row)
    return rows
