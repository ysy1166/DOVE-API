from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import build_templates
import collect_timing_pairs
import filter_pairs


VALID_TEMPLATE = '''
"""
<QUESTION_FILL>
"""
import time
import tracemalloc

values = [1, 2, 3]
tracemalloc.start()
start_time = time.perf_counter()
for _ in range(1):
    answer = <ANSWER_FILL>
end_time = time.perf_counter()
current, peak = tracemalloc.get_traced_memory()
tracemalloc.stop()

your_computed_result = answer
expected_result = <EXPECTED_FILL>
is_correct = your_computed_result == expected_result
print(f"result: {'yes' if is_correct else 'no'}")
print(f"time: {end_time - start_time}")
print(
    f"memory consumption: {current / 1024:.3f} KB (current), "
    f"{peak / 1024:.3f} KB (peak)"
)
'''.strip()


class CollectionTest(unittest.TestCase):
    def test_pseudonyms_are_stable_and_salt_dependent(self) -> None:
        first = collect_timing_pairs.pseudonymize_identifier(123, "a" * 16)
        self.assertEqual(
            first,
            collect_timing_pairs.pseudonymize_identifier(123, "a" * 16),
        )
        self.assertNotEqual(
            first,
            collect_timing_pairs.pseudonymize_identifier(123, "b" * 16),
        )
        self.assertNotIn("123", first)

    def test_api_key_redaction_preserves_surrounding_code(self) -> None:
        source = 'token = "sk-' + "a" * 24 + '"'
        self.assertEqual(
            collect_timing_pairs.redact_api_keys(source),
            'token = "REDACTED_API_KEY"',
        )


class FilteringTest(unittest.TestCase):
    def test_filter_removes_invalid_and_duplicate_pairs(self) -> None:
        data = pd.DataFrame([
            {"answer_id": "a", "question_id": "q", "ce1": "x", "ce2": "y", "t1": 1, "t2": 2},
            {"answer_id": "a", "question_id": "q", "ce1": "x", "ce2": "y", "t1": 1, "t2": 2},
            {"answer_id": "b", "question_id": "q", "ce1": "x", "ce2": "x", "t1": 1, "t2": 3},
            {"answer_id": "c", "question_id": "q", "ce1": "x", "ce2": "z", "t1": np.inf, "t2": 3},
            {"answer_id": "d", "question_id": "q", "ce1": "x", "ce2": "z", "t1": 2, "t2": 1},
        ])
        result = filter_pairs.filter_records(data, min_speedup=1.5)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["answer_id"], "a")


class TemplateTest(unittest.TestCase):
    def test_valid_template_contract(self) -> None:
        build_templates.validate_template(VALID_TEMPLATE, "sum(values)")

    def test_reference_leak_is_rejected(self) -> None:
        leaked = VALID_TEMPLATE.replace("values = [1, 2, 3]", "sum(values)")
        with self.assertRaisesRegex(ValueError, "leaked"):
            build_templates.validate_template(leaked, "sum(values)")

    def test_code_fences_are_removed_without_fixed_slicing(self) -> None:
        self.assertEqual(
            build_templates.strip_code_fence("```python\nvalue = 1\n```"),
            "value = 1",
        )

    def test_prompt_input_is_sanitized_before_model_use(self) -> None:
        secret = "sk-" + "a" * 24
        source = (
            f"<p>Contact person@example.org at https://internal.example/path "
            f"using {secret} from /home/private/data.</p>"
        )
        sanitized = build_templates.sanitize_prompt_text(source)
        self.assertNotIn(secret, sanitized)
        self.assertNotIn("person@example.org", sanitized)
        self.assertNotIn("internal.example", sanitized)
        self.assertNotIn("/home/private", sanitized)
        self.assertIn("REDACTED_API_KEY", sanitized)


if __name__ == "__main__":
    unittest.main()
