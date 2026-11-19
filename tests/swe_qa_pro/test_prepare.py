# 文件用途：验证基准数据准备、版本固定和源码归档安全。
from __future__ import annotations

import unittest
import io
import hashlib
import json
import urllib.error
import tempfile
import stat
import zipfile
from pathlib import Path
from unittest.mock import patch
from huggingface_hub.errors import LocalEntryNotFoundError

from experiments.swe_qa_pro.prepare import (
    OFFICIAL_JUDGE_PROMPT_SOURCE,
    RepositoryPin,
    _download_snapshot,
    _cached_pins,
    _fetch_text,
    _download_dataset_path,
    _prepare_judge_prompt,
    _safe_extract_github_archive,
    _archive_member_parts,
    _windows_io_path,
    _verify_existing_snapshot,
    parse_repo_manifest,
    prepare_benchmark,
    select_questions,
    validate_dataset_rows,
)


def make_row(repo: str, index: int, commit_id: str = "a" * 40) -> dict:
    return {
        "repo": repo,
        "commit_id": commit_id,
        "cluster": {"name": "cluster"},
        "qa_type": {"name": "type"},
        "question": f"Question {index} for {repo}?",
        "answer": f"Reference answer {index}.",
    }


class BenchmarkPreparationTests(unittest.TestCase):
    def test_selects_a_stable_number_of_questions_per_repository(self):
        rows = [
            make_row("owner/alpha", index)
            for index in range(5)
        ] + [
            make_row("owner/beta", index)
            for index in range(5)
        ]

        first = select_questions(rows, per_repo=2, seed=2026)
        second = select_questions(rows, per_repo=2, seed=2026)

        self.assertEqual(first, second)
        self.assertEqual(len(first), 4)
        self.assertEqual(
            {repo: sum(row["repo"] == repo for row in first) for repo in {row["repo"] for row in rows}},
            {"owner/alpha": 2, "owner/beta": 2},
        )
        self.assertEqual(len({row["case_id"] for row in first}), 4)

    def test_rejects_repo_commit_that_disagrees_with_source_manifest(self):
        rows = [make_row("owner/alpha", 0, commit_id="b" * 40)]
        pins = parse_repo_manifest(
            "https://github.com/owner/alpha aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        )

        with self.assertRaisesRegex(ValueError, "commit"):
            validate_dataset_rows(rows, pins)

    def test_parses_official_repository_pins(self):
        pins = parse_repo_manifest(
            "# pinned sources\n"
            "https://github.com/owner/alpha aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n"
            "https://github.com/owner/beta bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\n"
        )

        self.assertEqual(set(pins), {"owner/alpha", "owner/beta"})
        self.assertEqual(pins["owner/alpha"].commit_id, "a" * 40)

    def test_repo_manifest_rejects_bad_urls_commits_duplicates_and_empty_input(self):
        bad_lines = (
            "https://example.com/owner/repo " + "a" * 40,
            "https://github.com/owner/repo " + "z" * 40,
            "https://github.com/owner/repo/tree/main " + "a" * 40,
        )
        for line in bad_lines:
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse_repo_manifest(line)
        valid = "https://github.com/owner/repo " + "a" * 40
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            parse_repo_manifest(valid + "\n" + valid)
        with self.assertRaisesRegex(ValueError, "empty"):
            parse_repo_manifest("# only a comment")

    def test_dataset_validation_rejects_malformed_duplicate_and_unknown_rows(self):
        pins = parse_repo_manifest("https://github.com/owner/alpha " + "a" * 40)
        valid = make_row("owner/alpha", 0)
        invalid_rows = (
            {},
            {**valid, "cluster": "not-an-object"},
            {**valid, "repo": "owner/unknown"},
        )
        for row in invalid_rows:
            with self.subTest(row=row), self.assertRaises(ValueError):
                validate_dataset_rows([row], pins)
        with self.assertRaisesRegex(ValueError, "Duplicate question"):
            validate_dataset_rows([valid, valid], pins)

    def test_selection_rejects_empty_invalid_count_and_malformed_rows(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            select_questions([], per_repo=0)
        with self.assertRaisesRegex(ValueError, "no questions"):
            select_questions([])
        with self.assertRaisesRegex(ValueError, "repo, commit_id"):
            select_questions([{"repo": "owner/repo", "question": "missing commit"}])

    def test_rejects_insufficient_questions_for_a_repository(self):
        with self.assertRaisesRegex(ValueError, "at least 2"):
            select_questions([make_row("owner/alpha", 0)], per_repo=2, seed=2026)

    def test_selection_prefers_distinct_question_types_within_each_repository(self):
        rows = []
        for index, class_name in enumerate(("What", "Where", "Why", "How")):
            row = make_row("owner/alpha", index)
            row["qa_type"] = {"class_name": class_name, "sub_class_name": f"sub-{index}"}
            row["cluster"] = {"name": f"cluster-{index}"}
            rows.append(row)

        selected = select_questions(rows, per_repo=2, seed=2026)

        self.assertEqual(len({row["qa_type"]["class_name"] for row in selected}), 2)
        self.assertEqual(len({row["cluster"]["name"] for row in selected}), 2)

    def test_extracts_nested_files_without_explicit_directory_entries(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            archive_path = root / "repo.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("repo-main/src/pkg/module.py", "answer = 42\n")

            source_root = root / "source"
            stats = _safe_extract_github_archive(archive_path, source_root)

            self.assertEqual(stats.file_count, 1)
            self.assertEqual((source_root / "src/pkg/module.py").read_text(encoding="utf-8"), "answer = 42\n")

    def test_archive_rejects_traversal_and_multiple_roots(self):
        invalid_archives = (
            (["repo-main/../outside.py"], "unsafe path"),
            (["repo-main/a.py", "other-main/b.py"], "multiple root"),
            (["repo-main/C:/outside.py"], "unsafe path"),
        )
        for entries, message in invalid_archives:
            with self.subTest(message=message), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                archive_path = root / "repo.zip"
                with zipfile.ZipFile(archive_path, "w") as archive:
                    for entry in entries:
                        archive.writestr(entry, "value = 1\n")
                with self.assertRaisesRegex(ValueError, message):
                    _safe_extract_github_archive(archive_path, root / "source")

    def test_archive_member_parser_rejects_windows_paths_and_root_mismatch(self):
        invalid_names = (
            (r"repo-main\file.py", "non-portable"),
            ("other-main/file.py", "multiple root"),
        )
        for name, message in invalid_names:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, message):
                _archive_member_parts(name, "repo-main")

    def test_windows_path_adapter_preserves_short_absolute_paths(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "short.txt"

            self.assertEqual(_windows_io_path(path), path.resolve())

    @unittest.skipUnless(__import__("os").name == "nt", "Windows long-path behavior")
    def test_extracts_archive_paths_longer_than_legacy_windows_limit(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            archive_path = root / "repo.zip"
            archive_name = f"repo-main/{'a' * 100}/{'b' * 100}/{'c' * 80}.txt"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr(archive_name, "long path works\n")

            source_root = root / "source"
            stats = _safe_extract_github_archive(archive_path, source_root)
            extracted = source_root / ("a" * 100) / ("b" * 100) / (("c" * 80) + ".txt")

            self.assertGreater(len(str(extracted)), 260)
            self.assertEqual(stats.file_count, 1)
            io_extracted = _windows_io_path(extracted)
            self.assertEqual(io_extracted.read_text(encoding="utf-8"), "long path works\n")
            io_extracted.unlink()
            for directory in (extracted.parent, extracted.parent.parent, source_root):
                _windows_io_path(directory).rmdir()

    def test_skips_symlink_entries_and_reports_them(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            archive_path = root / "repo.zip"
            symlink = zipfile.ZipInfo("repo-main/link.py")
            symlink.external_attr = (stat.S_IFLNK | 0o777) << 16
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("repo-main/module.py", "value = 1\n")
                archive.writestr(symlink, "module.py")

            source_root = root / "source"
            stats = _safe_extract_github_archive(archive_path, source_root)

            self.assertEqual(stats.file_count, 1)
            self.assertEqual(stats.skipped_symlinks, 1)
            self.assertFalse((source_root / "link.py").exists())

    def test_repeated_download_skips_a_verified_snapshot(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repository_dir = Path(temp_dir) / "owner__repo"
            source_root = repository_dir / "source"
            source_root.mkdir(parents=True)
            (source_root / "module.py").write_text("value = 42\n", encoding="utf-8")
            (repository_dir / "snapshot.json").write_text(
                '{"repo":"owner/repo","commit_id":"' + "a" * 40 + '"}',
                encoding="utf-8",
            )

            status = _download_snapshot(
                RepositoryPin("owner/repo", "https://github.com/owner/repo", "a" * 40),
                repository_dir,
            )

            self.assertEqual(status, "skipped")
            self.assertEqual((source_root / "module.py").read_text(encoding="utf-8"), "value = 42\n")

    def test_unverified_existing_snapshot_is_preserved_and_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repository_dir = Path(temp_dir) / "owner__repo"
            repository_dir.mkdir()
            sentinel = repository_dir / "keep.txt"
            sentinel.write_text("user data\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Unverified snapshot"):
                _download_snapshot(
                    RepositoryPin("owner/repo", "https://github.com/owner/repo", "a" * 40),
                    repository_dir,
                )

            self.assertEqual(sentinel.read_text(encoding="utf-8"), "user data\n")

    def test_text_download_retries_a_transient_connection_failure(self):
        response = io.BytesIO(b"pinned text")
        with patch(
            "experiments.swe_qa_pro.prepare.urllib.request.urlopen",
            side_effect=[urllib.error.URLError("temporary reset"), response],
        ) as urlopen, patch("experiments.swe_qa_pro.prepare.time.sleep"):
            text = _fetch_text("https://example.com/pinned.txt")

        self.assertEqual(text, "pinned text")
        self.assertEqual(urlopen.call_count, 2)

    def test_dataset_loader_uses_pinned_local_cache_before_network(self):
        with patch(
            "experiments.swe_qa_pro.prepare.hf_hub_download",
            side_effect=[LocalEntryNotFoundError("not cached"), "C:/cache/test.jsonl"],
        ) as download:
            path = _download_dataset_path()

        self.assertEqual(path, Path("C:/cache/test.jsonl"))
        self.assertTrue(download.call_args_list[0].kwargs["local_files_only"])
        self.assertFalse(download.call_args_list[1].kwargs.get("local_files_only", False))

    def test_pinned_repo_manifest_can_be_reused_from_prepared_manifest(self):
        manifest = {
            "source_revision": "93ac6a4f3af3fe3f86580f62142f47e97e2cc897",
            "repositories": [{
                "repo": "owner/alpha",
                "commit_id": "a" * 40,
                "snapshot_path": "repositories/owner__alpha/source",
            }],
        }

        pins = _cached_pins(manifest)

        self.assertEqual(pins["owner/alpha"].commit_id, "a" * 40)

    def test_cached_repo_manifest_rejects_unpinned_and_incomplete_data(self):
        wrong_revision = {"source_revision": "other", "repositories": [{"repo": "owner/a", "commit_id": "a" * 40}]}
        incomplete = {"source_revision": "93ac6a4f3af3fe3f86580f62142f47e97e2cc897", "repositories": [{"repo": "owner/a"}]}
        self.assertIsNone(_cached_pins(wrong_revision))
        self.assertIsNone(_cached_pins(incomplete))

    def test_snapshot_verification_checks_commit_pin(self):
        pin = RepositoryPin("owner/repo", "https://github.com/owner/repo", "a" * 40)
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self.assertEqual(_verify_existing_snapshot(root, pin), "missing")
            (root / "snapshot.json").write_text(json.dumps({"repo": pin.repo, "commit_id": pin.commit_id}), encoding="utf-8")
            self.assertEqual(_verify_existing_snapshot(root, pin), "verified")
            (root / "snapshot.json").write_text(json.dumps({"repo": pin.repo, "commit_id": "b" * 40}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match"):
                _verify_existing_snapshot(root, pin)

    def test_pinned_official_judge_prompt_is_cached_by_revision_and_hash(self):
        prompt = (
            "Score correctness completeness relevance clarity reasoning.\n"
            "Question:{question}\nReference:{reference}\nCandidate:{candidate}\n"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            with patch("experiments.swe_qa_pro.prepare._fetch_pinned_judge_prompt", return_value=prompt) as fetch:
                first_text, first_source = _prepare_judge_prompt(output_dir, None)
            self.assertEqual(
                hashlib.sha256((output_dir / "judge_prompt.txt").read_bytes()).hexdigest(),
                hashlib.sha256(first_text.encode("utf-8")).hexdigest(),
            )
            manifest = {
                "judge_prompt_source": OFFICIAL_JUDGE_PROMPT_SOURCE,
                "judge_prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            }
            with patch("experiments.swe_qa_pro.prepare._fetch_pinned_judge_prompt", side_effect=AssertionError("unexpected fetch")):
                second_text, second_source = _prepare_judge_prompt(output_dir, manifest)

        self.assertEqual(fetch.call_count, 1)
        self.assertEqual(first_text, prompt)
        self.assertEqual(second_text, prompt)
        self.assertEqual(first_source, OFFICIAL_JUDGE_PROMPT_SOURCE)
        self.assertEqual(second_source, OFFICIAL_JUDGE_PROMPT_SOURCE)

    def test_judge_prompt_download_failure_does_not_write_a_local_substitute(self):
        with tempfile.TemporaryDirectory() as temp_dir, patch(
            "experiments.swe_qa_pro.prepare._fetch_pinned_judge_prompt",
            side_effect=urllib.error.URLError("offline"),
        ):
            output_dir = Path(temp_dir)
            with self.assertRaises(urllib.error.URLError):
                _prepare_judge_prompt(output_dir, None)

            self.assertFalse((output_dir / "judge_prompt.txt").exists())

    def test_prepare_benchmark_writes_sample_and_pinned_prompt_manifest(self):
        commit_a = "a" * 40
        commit_b = "b" * 40
        rows = []
        for repo, commit_id in (("owner/alpha", commit_a), ("owner/beta", commit_b)):
            for index in range(4):
                row = make_row(repo, index, commit_id)
                row["qa_type"] = {
                    "class_name": f"class-{index}",
                    "sub_class_name": f"sub-{index}",
                }
                row["cluster"] = {"name": f"cluster-{index}"}
                rows.append(row)

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "dataset.jsonl"
            source.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            output = root / "prepared"
            repo_text = (
                f"https://github.com/owner/alpha {commit_a}\n"
                f"https://github.com/owner/beta {commit_b}\n"
            )
            prompt = (
                "Score correctness completeness relevance clarity reasoning.\n"
                "Question:{question}\nReference:{reference}\nCandidate:{candidate}\n"
            )
            with patch("experiments.swe_qa_pro.prepare._download_dataset_path", return_value=source), patch(
                "experiments.swe_qa_pro.prepare._fetch_pinned_repository_manifest", return_value=repo_text
            ), patch("experiments.swe_qa_pro.prepare._fetch_pinned_judge_prompt", return_value=prompt):
                manifest = prepare_benchmark(output, download_repositories=False)

            selected = [
                json.loads(line)
                for line in (output / manifest["questions_file"]).read_text(encoding="utf-8").splitlines()
            ]
            heldout = [
                json.loads(line)
                for line in (output / manifest["heldout_questions_file"]).read_text(encoding="utf-8").splitlines()
            ]
            prompt_bytes = (output / manifest["judge_prompt_file"]).read_bytes()
            self.assertEqual(len(selected), 4)
            self.assertEqual(len(heldout), 4)
            self.assertFalse({row["case_id"] for row in selected} & {row["case_id"] for row in heldout})
            self.assertEqual(manifest["heldout_question_count"], 4)
            self.assertEqual(manifest["repository_count"], 2)
            self.assertEqual(manifest["judge_prompt_source"], OFFICIAL_JUDGE_PROMPT_SOURCE)
            self.assertEqual(hashlib.sha256(prompt_bytes).hexdigest(), manifest["judge_prompt_sha256"])

    def test_prepare_benchmark_downloads_only_selected_repository_pins(self):
        commit_id = "a" * 40
        rows = [
            make_row(repo, index, commit_id)
            for repo in ("owner/alpha", "owner/beta")
            for index in range(3)
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "dataset.jsonl"
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            output = root / "prepared"
            repo_text = "\n".join(
                f"https://github.com/{repo} {commit_id}"
                for repo in ("owner/alpha", "owner/beta")
            )
            prompt = "Question:{question}\nReference:{reference}\nCandidate:{candidate}"
            with patch("experiments.swe_qa_pro.prepare._download_dataset_path", return_value=source), patch(
                "experiments.swe_qa_pro.prepare._fetch_pinned_repository_manifest", return_value=repo_text
            ), patch("experiments.swe_qa_pro.prepare._fetch_pinned_judge_prompt", return_value=prompt), patch(
                "experiments.swe_qa_pro.prepare._download_snapshot", return_value="downloaded"
            ) as download:
                manifest = prepare_benchmark(output, download_repositories=True)

        self.assertEqual(download.call_count, 2)
        self.assertEqual({call.args[0].repo for call in download.call_args_list}, {"owner/alpha", "owner/beta"})
        self.assertEqual({snapshot["status"] for snapshot in manifest["snapshots"]}, {"downloaded"})

    def test_prepare_benchmark_reuses_a_cached_repo_manifest(self):
        commit_id = "a" * 40
        rows = [make_row("owner/alpha", index, commit_id) for index in range(3)]
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "dataset.jsonl"
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            output = root / "prepared"
            output.mkdir()
            prompt = "Question:{question}\nReference:{reference}\nCandidate:{candidate}"
            prompt_path = output / "judge_prompt.txt"
            prompt_path.write_bytes(prompt.encode("utf-8"))
            (output / "selection_manifest.json").write_text(json.dumps({
                "source_revision": "93ac6a4f3af3fe3f86580f62142f47e97e2cc897",
                "judge_prompt_source": OFFICIAL_JUDGE_PROMPT_SOURCE,
                "judge_prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "repositories": [{"repo": "owner/alpha", "commit_id": commit_id}],
            }), encoding="utf-8")
            with patch("experiments.swe_qa_pro.prepare._download_dataset_path", return_value=source), patch(
                "experiments.swe_qa_pro.prepare._fetch_pinned_repository_manifest", side_effect=AssertionError("must use cache")
            ), patch("experiments.swe_qa_pro.prepare._fetch_pinned_judge_prompt", side_effect=AssertionError("must use cache")):
                manifest = prepare_benchmark(output, download_repositories=False)

        self.assertEqual(manifest["snapshots"][0]["status"], "missing")
        self.assertEqual(manifest["judge_prompt_source"], OFFICIAL_JUDGE_PROMPT_SOURCE)


if __name__ == "__main__":
    unittest.main()
