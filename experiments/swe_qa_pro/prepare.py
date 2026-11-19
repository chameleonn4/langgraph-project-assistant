# 文件用途：准备固定版本的 SWE-QA-Pro 问题集和仓库源码快照。
"""Prepare a pinned SWE-QA-Pro sample and its repository source snapshots."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable
from urllib.parse import urlsplit

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError
from .io import load_jsonl as _load_jsonl

DATASET_ID = "TIGER-Lab/SWE-QA-Pro-Bench"
DATASET_REVISION = "596892dac60b6f500f01a7dc2becb9f66593b7b7"
SOURCE_REPOSITORY = "TIGER-AI-Lab/SWE-QA-Pro"
SOURCE_REVISION = "93ac6a4f3af3fe3f86580f62142f47e97e2cc897"
REPOSITORY_LIST_PATH = "eval/repos.txt"
OFFICIAL_JUDGE_PROMPT_PATH = "eval/prompts/judge_prompt.txt"
OFFICIAL_JUDGE_PROMPT_SOURCE = (
    f"https://raw.githubusercontent.com/{SOURCE_REPOSITORY}/"
    f"{SOURCE_REVISION}/{OFFICIAL_JUDGE_PROMPT_PATH}"
)
DEFAULT_SEED = 2026
DEFAULT_PER_REPO = 2
REQUIRED_FIELDS = ("repo", "commit_id", "cluster", "qa_type", "question", "answer")
COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class RepositoryPin:
    repo: str
    url: str
    commit_id: str


@dataclass(frozen=True)
class ExtractionStats:
    file_count: int
    skipped_symlinks: int


def _download_dataset_path() -> Path:
    request = {
        "repo_id": DATASET_ID,
        "filename": "data/test.jsonl",
        "repo_type": "dataset",
        "revision": DATASET_REVISION,
    }
    try:
        return Path(hf_hub_download(**request, local_files_only=True))
    except LocalEntryNotFoundError:
        return Path(hf_hub_download(**request))


def _cached_pins(manifest: dict[str, Any] | None) -> dict[str, RepositoryPin] | None:
    if not isinstance(manifest, dict) or manifest.get("source_revision") != SOURCE_REVISION:
        return None
    repositories = manifest.get("repositories")
    if not isinstance(repositories, list) or not repositories:
        return None
    lines = []
    for item in repositories:
        if not isinstance(item, dict) or not item.get("repo") or not item.get("commit_id"):
            return None
        lines.append(f"https://github.com/{item['repo']} {item['commit_id']}")
    return parse_repo_manifest("\n".join(lines))


def _validate_judge_prompt(prompt: str) -> None:
    required = ("{question}", "{reference}", "{candidate}")
    if not prompt or any(field not in prompt for field in required):
        raise ValueError("Judge rubric is missing required answer placeholders.")


def _prepare_judge_prompt(
    output_dir: Path,
    old_manifest: dict[str, Any] | None,
) -> tuple[str, str]:
    prompt_path = output_dir / "judge_prompt.txt"
    if (
        prompt_path.is_file()
        and isinstance(old_manifest, dict)
        and old_manifest.get("judge_prompt_source") == OFFICIAL_JUDGE_PROMPT_SOURCE
    ):
        cached_prompt = prompt_path.read_text(encoding="utf-8")
        cached_hash = hashlib.sha256(cached_prompt.encode("utf-8")).hexdigest()
        if cached_hash == old_manifest.get("judge_prompt_sha256"):
            _validate_judge_prompt(cached_prompt)
            return cached_prompt, OFFICIAL_JUDGE_PROMPT_SOURCE

    prompt = _fetch_pinned_judge_prompt()
    _validate_judge_prompt(prompt)
    prompt = prompt.replace("\r\n", "\n").replace("\r", "\n")
    prompt_path.write_bytes(prompt.encode("utf-8"))
    return prompt, OFFICIAL_JUDGE_PROMPT_SOURCE


def parse_repo_manifest(text: str) -> dict[str, RepositoryPin]:
    """Parse the benchmark's URL/commit manifest and reject ambiguous pins."""

    pins: dict[str, RepositoryPin] = {}
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        pin = _parse_repo_pin(line, line_number)
        repo = pin.repo
        if repo in pins:
            raise ValueError(f"Duplicate repository pin: {repo}.")
        pins[repo] = pin
    if not pins:
        raise ValueError("Repository manifest is empty.")
    return pins


def _parse_repo_pin(line: str, line_number: int) -> RepositoryPin:
    parts = line.split()
    if len(parts) != 2:
        raise ValueError(f"Invalid repository manifest line {line_number}.")
    url, commit_id = parts
    parsed = urlsplit(url)
    repo_parts = parsed.path.strip("/").split("/")
    valid_url = (
        parsed.scheme == "https"
        and parsed.netloc.casefold() == "github.com"
        and len(repo_parts) == 2
        and all(repo_parts)
    )
    if not valid_url or not COMMIT_PATTERN.fullmatch(commit_id):
        raise ValueError(f"Invalid repository URL or commit on line {line_number}.")
    repo = "/".join(repo_parts).removesuffix(".git")
    return RepositoryPin(repo=repo, url=f"https://github.com/{repo}", commit_id=commit_id)


def validate_dataset_rows(
    rows: Iterable[dict[str, Any]],
    pins: dict[str, RepositoryPin],
) -> list[dict[str, Any]]:
    """Validate benchmark records against the pinned source repository list."""

    validated = []
    seen_questions: set[tuple[str, str]] = set()
    for row_number, row in enumerate(rows, start=1):
        _validate_dataset_row(row, row_number, pins, seen_questions)
        validated.append(dict(row))
    if not validated:
        raise ValueError("Dataset contains no questions.")
    return validated


def _validate_dataset_row(
    row: Any,
    row_number: int,
    pins: dict[str, RepositoryPin],
    seen_questions: set[tuple[str, str]],
) -> None:
    _validate_row_shape(row, row_number)
    repo = row["repo"]
    pin = pins.get(repo)
    if pin is None:
        raise ValueError(f"Dataset repository is not in the pinned source manifest: {repo}.")
    if row["commit_id"].casefold() != pin.commit_id:
        raise ValueError(f"Dataset commit for {repo} does not match the repository manifest.")
    key = (repo, row["question"])
    if key in seen_questions:
        raise ValueError(f"Duplicate question in dataset for {repo}.")
    seen_questions.add(key)


def _validate_row_shape(row: Any, row_number: int) -> None:
    if not isinstance(row, dict) or any(field not in row for field in REQUIRED_FIELDS):
        raise ValueError(f"Dataset row {row_number} is missing required fields.")
    text_fields = ("repo", "commit_id", "question", "answer")
    if any(not isinstance(row[field], str) or not row[field].strip() for field in text_fields):
        raise ValueError(f"Dataset row {row_number} contains an empty or invalid text field.")
    if not isinstance(row["cluster"], dict) or not isinstance(row["qa_type"], dict):
        raise ValueError(f"Dataset row {row_number} has invalid cluster or qa_type metadata.")


def _question_strata(row: dict[str, Any]) -> tuple[str, str, str]:
    qa_type = row.get("qa_type") if isinstance(row.get("qa_type"), dict) else {}
    cluster = row.get("cluster") if isinstance(row.get("cluster"), dict) else {}
    return (
        str(qa_type.get("class_name", "")),
        str(qa_type.get("sub_class_name", "")),
        str(cluster.get("name", "")),
    )


def _stable_candidates(repo: str, candidates: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    return sorted(
        candidates,
        key=lambda row: hashlib.sha256(
            f"{seed}\0{repo}\0{row['commit_id']}\0{row['question']}".encode("utf-8")
        ).hexdigest(),
    )


def _diversity_score(row: dict[str, Any], chosen: list[dict[str, Any]]) -> tuple[int, int, int]:
    class_name, sub_class, cluster_name = _question_strata(row)
    chosen_strata = [_question_strata(item) for item in chosen]
    return (
        int(bool(class_name) and all(item[0] != class_name for item in chosen_strata)),
        int(bool(sub_class) and all(item[1] != sub_class for item in chosen_strata)),
        int(bool(cluster_name) and all(item[2] != cluster_name for item in chosen_strata)),
    )


def _choose_diverse(candidates: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    remaining = list(candidates)
    chosen = []
    for _ in range(count):
        index, row = max(
            enumerate(remaining),
            key=lambda pair: (_diversity_score(pair[1], chosen), -pair[0]),
        )
        chosen.append(row)
        remaining.pop(index)
    return chosen


def _case_id(row: dict[str, Any]) -> str:
    value = f"{row['repo']}\0{row['commit_id']}\0{row['question']}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def select_questions(
    rows: Iterable[dict[str, Any]],
    *,
    per_repo: int = DEFAULT_PER_REPO,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Select a stable content-hash sample independently within each repo."""

    if isinstance(per_repo, bool) or per_repo < 1:
        raise ValueError("per_repo must be a positive integer.")
    grouped = _group_questions(rows)
    selected = []
    for repo in sorted(grouped):
        candidates = grouped[repo]
        if len(candidates) < per_repo:
            raise ValueError(f"Repository {repo} must have at least {per_repo} questions.")
        ordered = _stable_candidates(repo, candidates, seed)
        chosen = _choose_diverse(ordered, per_repo)
        for row in chosen:
            item = dict(row)
            item["case_id"] = _case_id(row)
            selected.append(item)
    return selected


def _group_questions(rows: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        values = tuple(row.get(field) for field in ("repo", "commit_id", "question"))
        if not all(isinstance(value, str) and value.strip() for value in values):
            raise ValueError("Each question needs non-empty repo, commit_id, and question fields.")
        grouped.setdefault(row["repo"], []).append(row)
    if not grouped:
        raise ValueError("Dataset contains no questions.")
    return grouped


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _fetch_pinned_repository_manifest(timeout: float = 30) -> str:
    url = (
        f"https://raw.githubusercontent.com/{SOURCE_REPOSITORY}/"
        f"{SOURCE_REVISION}/{REPOSITORY_LIST_PATH}"
    )
    return _fetch_text(url, timeout=timeout)


def _fetch_pinned_judge_prompt(timeout: float = 10) -> str:
    return _fetch_text(OFFICIAL_JUDGE_PROMPT_SOURCE, timeout=timeout)


def _fetch_text(url: str, *, timeout: float = 30, attempts: int = 3) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "swe-qa-eval-preparation"})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt + 1 == attempts:
                raise
            time.sleep(0.5 * (2 ** attempt))
    raise RuntimeError("Text download retry loop ended unexpectedly.")


def _safe_extract_github_archive(archive_path: Path, source_root: Path) -> ExtractionStats:
    """Extract regular files from one GitHub zipball, ignoring symlink entries."""

    stats = ExtractionStats(0, 0)
    archive_root: str | None = None
    source_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            parts = _archive_member_parts(member.filename, archive_root)
            if archive_root is None:
                archive_root = parts[0]
            if len(parts) == 1:
                continue
            target = source_root.joinpath(*parts[1:])
            if _is_archive_symlink(member):
                stats = ExtractionStats(stats.file_count, stats.skipped_symlinks + 1)
            elif member.is_dir():
                _windows_io_path(target).mkdir(parents=True, exist_ok=True)
            else:
                _extract_archive_file(archive, member, target)
                stats = ExtractionStats(stats.file_count + 1, stats.skipped_symlinks)
    if stats.file_count == 0:
        raise ValueError("Repository archive contained no files.")
    return stats


def _archive_member_parts(raw_name: str, archive_root: str | None) -> tuple[str, ...]:
    if "\\" in raw_name:
        raise ValueError("Archive contains a non-portable path.")
    parts = PurePosixPath(raw_name).parts
    unsafe = (
        not parts
        or raw_name.startswith("/")
        or any(part in {"", ".", ".."} or ":" in part for part in parts)
    )
    if unsafe:
        raise ValueError("Archive contains an unsafe path.")
    if archive_root is not None and parts[0] != archive_root:
        raise ValueError("Archive has multiple root directories.")
    return parts


def _is_archive_symlink(member: zipfile.ZipInfo) -> bool:
    return (member.external_attr >> 16) & 0o170000 == 0o120000


def _extract_archive_file(archive: zipfile.ZipFile, member: zipfile.ZipInfo, target: Path) -> None:
    io_target = _windows_io_path(target)
    io_target.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(member) as source, io_target.open("wb") as output:
        shutil.copyfileobj(source, output, length=1024 * 1024)


def _windows_io_path(path: Path) -> Path:
    """Use the Win32 extended-length form for long Windows filesystem paths."""

    absolute = Path(os.path.abspath(path))
    value = str(absolute)
    if os.name != "nt" or len(value) < 240 or value.startswith("\\\\?\\"):
        return absolute
    if value.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + value.lstrip("\\"))
    return Path("\\\\?\\" + value)


def _download_snapshot(pin: RepositoryPin, repository_dir: Path, timeout: float = 60) -> str:
    metadata_path = repository_dir / "snapshot.json"
    source_root = repository_dir / "source"
    if metadata_path.is_file() and source_root.is_dir():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("repo") == pin.repo and metadata.get("commit_id") == pin.commit_id:
            return "skipped"
        raise ValueError(f"Existing snapshot does not match pinned source: {pin.repo}.")
    if repository_dir.exists():
        raise ValueError(f"Unverified snapshot directory already exists: {repository_dir}.")

    repository_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{repository_dir.name}-", dir=repository_dir.parent) as temp_name:
        staging = Path(temp_name)
        archive_path = staging / "source.zip"
        final_staging = staging / "snapshot"
        source_root = final_staging / "source"
        final_staging.mkdir()
        archive_url = f"https://github.com/{pin.repo}/archive/{pin.commit_id}.zip"
        request = urllib.request.Request(archive_url, headers={"User-Agent": "swe-qa-eval-preparation"})
        with urllib.request.urlopen(request, timeout=timeout) as response, archive_path.open("wb") as archive_file:
            shutil.copyfileobj(response, archive_file, length=1024 * 1024)
        extraction = _safe_extract_github_archive(archive_path, source_root)
        metadata = {
            "repo": pin.repo,
            "commit_id": pin.commit_id,
            "source_url": pin.url,
            "archive_url": archive_url,
            "file_count": extraction.file_count,
            "skipped_symlinks": extraction.skipped_symlinks,
        }
        (final_staging / "snapshot.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(final_staging, repository_dir)
    return "downloaded"


def _question_files(
    output_dir: Path,
    rows: list[dict[str, Any]],
    selected: list[dict[str, Any]],
) -> tuple[Path, Path, Path, list[dict[str, Any]]]:
    all_rows = [{**row, "case_id": _case_id(row)} for row in rows]
    selected_ids = {row["case_id"] for row in selected}
    heldout_rows = [row for row in all_rows if row["case_id"] not in selected_ids]
    all_path = output_dir / f"questions_{len(rows)}_all.jsonl"
    selected_path = output_dir / f"questions_{len(selected)}.jsonl"
    heldout_path = output_dir / f"questions_{len(heldout_rows)}_heldout.jsonl"
    _write_jsonl(all_path, all_rows)
    _write_jsonl(selected_path, selected)
    _write_jsonl(heldout_path, heldout_rows)
    return all_path, selected_path, heldout_path, heldout_rows


def _prepare_snapshots(
    output_dir: Path,
    repositories: list[str],
    pins: dict[str, RepositoryPin],
    download: bool,
) -> list[dict[str, str]]:
    snapshots = []
    for repo in repositories:
        pin = pins[repo]
        target = output_dir / "repositories" / repo.replace("/", "__")
        if download:
            status = _download_snapshot(pin, target)
            print(f"{status}: {repo} @ {pin.commit_id}", flush=True)
        else:
            status = _verify_existing_snapshot(target, pin)
        snapshots.append({"repo": repo, "commit_id": pin.commit_id, "status": status})
    return snapshots


def _verify_existing_snapshot(target: Path, pin: RepositoryPin) -> str:
    metadata_path = target / "snapshot.json"
    if not metadata_path.is_file():
        return "missing"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("repo") != pin.repo or metadata.get("commit_id") != pin.commit_id:
        raise ValueError(f"Existing snapshot does not match pinned source: {pin.repo}.")
    return "verified"


def prepare_benchmark(
    output_dir: Path,
    *,
    per_repo: int = DEFAULT_PER_REPO,
    seed: int = DEFAULT_SEED,
    download_repositories: bool = True,
) -> dict[str, Any]:
    """Download pinned benchmark metadata, select cases, and optionally snapshots."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_path = _download_dataset_path()
    old_manifest_path = output_dir / "selection_manifest.json"
    old_manifest = json.loads(old_manifest_path.read_text(encoding="utf-8")) if old_manifest_path.is_file() else None
    pins = _cached_pins(old_manifest) or parse_repo_manifest(_fetch_pinned_repository_manifest())
    rows = validate_dataset_rows(_load_jsonl(source_path), pins)
    if set(row["repo"] for row in rows) != set(pins):
        raise ValueError("Dataset repositories do not match the pinned repository manifest.")
    selected = select_questions(rows, per_repo=per_repo, seed=seed)
    all_questions_path, questions_path, heldout_path, heldout_rows = _question_files(
        output_dir, rows, selected
    )
    judge_prompt_file = output_dir / "judge_prompt.txt"
    _, judge_prompt_source = _prepare_judge_prompt(output_dir, old_manifest)
    selected_repositories = sorted({row["repo"] for row in selected})
    snapshots = _prepare_snapshots(output_dir, selected_repositories, pins, download_repositories)
    manifest = _build_selection_manifest(
        output_dir, selected, rows, selected_repositories, pins, snapshots,
        seed, per_repo, questions_path, heldout_path, heldout_rows, all_questions_path,
        judge_prompt_file, judge_prompt_source,
    )
    (output_dir / "selection_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def _build_selection_manifest(
    output_dir: Path,
    selected: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    repositories: list[str],
    pins: dict[str, RepositoryPin],
    snapshots: list[dict[str, str]],
    seed: int,
    per_repo: int,
    questions_path: Path,
    heldout_path: Path,
    heldout_rows: list[dict[str, Any]],
    all_questions_path: Path,
    judge_prompt_file: Path,
    judge_prompt_source: str,
) -> dict[str, Any]:
    return {
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "source_repository": SOURCE_REPOSITORY,
        "source_revision": SOURCE_REVISION,
        "selection_seed": seed,
        "questions_per_repo": per_repo,
        "question_count": len(selected),
        "full_dataset_count": len(rows),
        "repository_count": len(repositories),
        "questions_file": questions_path.name,
        "heldout_questions_file": heldout_path.name,
        "heldout_question_count": len(heldout_rows),
        "full_dataset_file": all_questions_path.name,
        "judge_prompt_file": judge_prompt_file.name,
        "judge_prompt_source": judge_prompt_source,
        "judge_prompt_sha256": hashlib.sha256(judge_prompt_file.read_bytes()).hexdigest(),
        "repositories": [
            {
                "repo": repo,
                "commit_id": pins[repo].commit_id,
                "snapshot_path": f"repositories/{repo.replace('/', '__')}/source",
            }
            for repo in repositories
        ],
        "snapshots": snapshots,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark_data/swe_qa_pro"))
    parser.add_argument("--per-repo", type=int, default=DEFAULT_PER_REPO)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--skip-repositories", action="store_true")
    args = parser.parse_args(argv)
    manifest = prepare_benchmark(
        args.output_dir,
        per_repo=args.per_repo,
        seed=args.seed,
        download_repositories=not args.skip_repositories,
    )
    print(
        f"Prepared {manifest['question_count']} questions from "
        f"{manifest['repository_count']} repositories in {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
