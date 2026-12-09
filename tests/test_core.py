from pathlib import Path

from DOVE_API.code_utils import materialize_question_model
from DOVE_API.metrics import compute_reports_score
from DOVE_API.cli_online import load_jsonl, load_records, merge_model_answers


def test_template_fill_semantics():
    template = "# <QUESTION_FILL>\nanswer = <ANSWER_FILL>\nexpected = <EXPECTED_FILL>"
    prompt = materialize_question_model(template, question="Q")
    code = materialize_question_model(template, question="Q", answer="x", expected="y")
    assert "Q" in prompt
    assert "<QUESTION_FILL>" not in prompt
    assert "<ANSWER_FILL>" not in prompt
    assert "<EXPECTED_FILL>" not in prompt
    assert "answer = \n" in prompt
    assert "x" in code and "y" in code
    assert "<ANSWER_FILL>" not in code and "<EXPECTED_FILL>" not in code


def test_model_answers_join_by_id():
    templates = [{"id": 1}, {"id": 2}]
    answer_path = Path("tests/.baseline_answers.jsonl")
    answer_path.write_text('{"id": 1, "LLM_answer": "x"}\n{"id": 2, "LLM_answer": "y"}\n')
    try:
        merged = merge_model_answers(templates, str(answer_path))
        assert [row["LLM_answer"] for row in merged] == ["x", "y"]
    finally:
        answer_path.unlink(missing_ok=True)


def test_report_score_counts_only_selected_regressions():
    score = compute_reports_score(
        [
            {"optimized": True, "best": {"correct_rate": 1.0, "time_speedup_vs_origin": 2.0}},
            {"optimized": False, "best": {"correct_rate": 1.0, "time_speedup_vs_origin": None}},
        ]
    )
    assert score["optimization_rate"] == 0.5
    assert score["regression_rate"] == 0.0


def test_jsonl_loader_requires_object_records(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_text('{"id": 1}\n\n{"id": 2}\n', encoding="utf-8")
    assert [row["id"] for row in load_jsonl(str(path))] == [1, 2]

    invalid = tmp_path / "invalid.jsonl"
    invalid.write_text('[1, 2]\n', encoding="utf-8")
    try:
        load_jsonl(str(invalid))
    except ValueError as exc:
        assert "line 1" in str(exc)
    else:
        raise AssertionError("non-object JSONL records must be rejected")


def test_model_input_layout(tmp_path):
    from DOVE_API.cli_online import merge_model_answers

    template = [{"id": "a", "question_model": "<ANSWER_FILL>"}]
    answer_file = tmp_path / "model.jsonl"
    answer_file.write_text('{"id":"a","LLM_answer":"x"}\n', encoding="utf-8")
    assert merge_model_answers(template, str(answer_file))[0]["LLM_answer"] == "x"
