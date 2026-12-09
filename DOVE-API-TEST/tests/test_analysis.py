from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "analysis"
    / "summarize_results.py"
)
SPEC = importlib.util.spec_from_file_location("summarize_results", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def result(success: bool, time_value: float | None = None, peak: float | None = None) -> str:
    lines = ["Output:", f"result: {'yes' if success else 'no'}"]
    if time_value is not None:
        lines.append(f"time: {time_value}")
    if peak is not None:
        lines.append(
            f"memory consumption: 1.0 KB (current), {peak} KB (peak)"
        )
    return "\n".join(lines)


class AnalysisTest(unittest.TestCase):
    def test_extract_metrics_uses_last_timing_value(self) -> None:
        metrics = MODULE.extract_metrics(
            "time: 10\ntime: 1.25e-4\n"
            "memory consumption: 2 KB (current), 3.5 KB (peak)"
        )
        self.assertEqual(metrics["time"], 1.25e-4)
        self.assertEqual(metrics["peak"], 3.5)

    def test_process_model_selects_most_accurate_round(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_dir = root / "outputs" / "candidate"
            report_dir = root / "reports"
            model_dir.mkdir(parents=True)
            round_one = [
                {
                    "id": "a",
                    "standard_result": result(True, time_value=2.0),
                    "LLM_run": result(True, time_value=1.0),
                },
                {
                    "id": "b",
                    "standard_result": result(True, time_value=4.0),
                    "LLM_run": result(False, time_value=3.0),
                },
            ]
            round_two = [
                {
                    "id": "a",
                    "standard_result": result(True, time_value=2.0),
                    "LLM_run": result(True, time_value=1.0),
                },
                {
                    "id": "b",
                    "standard_result": result(True, time_value=4.0),
                    "LLM_run": result(True, time_value=3.0),
                },
            ]
            memory = [
                {
                    "id": "a",
                    "standard_result": result(True, peak=4.0),
                    "LLM_run": result(True, peak=2.0),
                },
                {
                    "id": "b",
                    "standard_result": result(True, peak=8.0),
                    "LLM_run": result(True, peak=6.0),
                },
            ]
            paths = []
            for index, records in ((1, round_one), (2, round_two)):
                path = model_dir / f"candidate_timing_round_{index}.json"
                path.write_text(json.dumps(records), encoding="utf-8")
                paths.append(path)
            for index in (1, 2):
                (model_dir / f"candidate_memory_round_{index}.json").write_text(
                    json.dumps(memory), encoding="utf-8"
                )
            settings = MODULE.Settings(
                alpha=0.05,
                min_samples=1,
                remove_upper_outliers=False,
                mad_threshold=3.5,
                fallback_ratio=10.0,
            )
            report_path = MODULE.process_model(
                "candidate", paths, report_dir, settings
            )
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["selection"]["timing_round"], 2)
            self.assertEqual(report["selection"]["available_memory_rounds"], 2)
            self.assertEqual(report["summary"]["correctness"]["valid_task_count"], 2)
            self.assertEqual(report["summary"]["time"]["tested_task_count"], 2)
            self.assertEqual(report["summary"]["peak"]["tested_task_count"], 2)
            self.assertNotIn("inefficient_task_count", report["summary"]["time"])
            self.assertNotIn("practical_ratio", report["settings"])


if __name__ == "__main__":
    unittest.main()
