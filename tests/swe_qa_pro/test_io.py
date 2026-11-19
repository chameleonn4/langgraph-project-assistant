# 文件用途：验证 JSONL 输入格式、错误内容和行号提示。
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from experiments.swe_qa_pro.io import load_jsonl


class JsonLinesTests(unittest.TestCase):
    def test_loads_json_objects_and_skips_blank_lines(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "cases.jsonl"
            path.write_text('{"case_id":"one"}\n\n{"question":"中文"}\n', encoding="utf-8")

            self.assertEqual(load_jsonl(path), [{"case_id": "one"}, {"question": "中文"}])

    def test_reports_invalid_json_with_its_line_number(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "bad.jsonl"
            path.write_text('{"ok":true}\nnot-json\n', encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "line 2"):
                load_jsonl(path)

    def test_rejects_non_object_json_lines(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "bad.jsonl"
            path.write_text('[1,2,3]\n', encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "JSON object"):
                load_jsonl(path)


if __name__ == "__main__":
    unittest.main()
