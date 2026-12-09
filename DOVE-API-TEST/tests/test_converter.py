from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "raw_data"
    / "extract_json_to_jsonl.py"
)
SPEC = importlib.util.spec_from_file_location("extract_json_to_jsonl", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class ConverterTest(unittest.TestCase):
    def test_json_array_preserves_all_objects(self) -> None:
        records = [
            {"id": "a", "LLM_answer": "first"},
            {"id": "b", "LLM_answer": "second"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.json"
            path.write_text(json.dumps(records), encoding="utf-8")
            self.assertEqual(MODULE.load_records(path), records)

    def test_jsonl_preserves_all_objects(self) -> None:
        records = [
            {"id": "a", "LLM_answer": "first"},
            {"id": "b", "LLM_answer": "second"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.jsonl"
            path.write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(MODULE.load_records(path), records)

    def test_output_uses_same_named_model_directory(self) -> None:
        source = Path("raw_data") / "candidate.json"
        output_root = Path("inputs")
        self.assertEqual(
            MODULE.output_path(source, output_root),
            Path("inputs/candidate/candidate.jsonl"),
        )

    def test_written_output_is_jsonl(self) -> None:
        records = [{"id": "a"}, {"id": "b"}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate" / "candidate.jsonl"
            MODULE.write_jsonl(records, path)
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual([json.loads(line) for line in lines], records)


if __name__ == "__main__":
    unittest.main()
