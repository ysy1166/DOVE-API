from __future__ import annotations

import re
from typing import Any, Dict


               
ANSWER_LINE_PATTERN = re.compile(
    r"\n(?P<indent>[ \t]+)answer[ \t]*=[ \t]*(?P<rhs>.*)$",                
    re.MULTILINE,
)


def strip_code_fence(text: str) -> str:                             
    text = str(text).strip()

    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines)

    return text.strip()


def normalize_answer_snippet(answer: str) -> str:                
    answer = strip_code_fence(answer)

    if answer.startswith("answer"):
        match = re.match(r"answer\s*=\s*(.*)", answer, flags=re.DOTALL)
        if match:
            answer = match.group(1).strip()

                                                                         
                                                                
    return "\n".join(line.rstrip() for line in answer.splitlines()).strip()


def make_template_from_standard_code(standard_answer: str) -> str:                                      
    match = ANSWER_LINE_PATTERN.search(standard_answer)

    if not match:
        raise ValueError("Cannot find line matching `answer = ...` in standard_answer.")

    indent = match.group("indent")
    new_line = f"{indent}answer = <FILL_HERE>"

    start, end = match.span()
    return standard_answer[:start] + new_line + standard_answer[end:]


def materialize_code(template_code: str, answer: str) -> str:                     
    answer = normalize_answer_snippet(answer)

    if "<FILL_HERE>" in template_code:
        return template_code.replace("<FILL_HERE>", answer, 1)

    match = ANSWER_LINE_PATTERN.search(template_code)
    if not match:
        raise ValueError("Cannot materialize code: no `<FILL_HERE>` or `answer = ...` line found.")

    indent = match.group("indent")
    new_line = f"{indent}answer = {answer}"

    start, end = match.span()
    return template_code[:start] + new_line + template_code[end:]


def materialize_question_model(
    template_code: str,
    question: str = "",
    answer: str = "",
    expected: str = "",
) -> str:
    """Fill the explicit question-model placeholders without changing code shape."""
    replacements = {
        "<QUESTION_FILL>": str(question or ""),
        "<ANSWER_FILL>": str(answer or ""),
        "<EXPECTED_FILL>": str(expected or ""),
    }
    result = str(template_code)
    for marker, value in replacements.items():
        result = result.replace(marker, value)
    return result


def get_sample_id(sample: dict) -> str:            
    return str(sample.get("sample_id") or sample.get("id") or sample.get("question_id") or "unknown")


def get_question_id(sample: dict) -> str | None:          
    value = sample.get("question_id")
    return str(value) if value is not None else None


def sample_to_template_code(sample: dict) -> str:                
    if sample.get("question_model"):
        return str(sample["question_model"])

    if sample.get("template_code"):
        return sample["template_code"]

    standard_answer = sample.get("standard_answer")
    if not standard_answer:
        raise ValueError("Sample must contain either `template_code` or `standard_answer`.")

    return make_template_from_standard_code(standard_answer)


def sample_to_llm_answer(sample: dict) -> str:                      
    value = sample.get("llm_answer", None)

    if value is None:
        value = sample.get("LLM_answer", None)

    if value is None:
        raise ValueError("Sample must contain `llm_answer` or `LLM_answer`.")

    return strip_code_fence(str(value)).strip()


def prepare_template_sample(template: Dict[str, Any], model_answer: str) -> Dict[str, Any]:
    """Adapt a std_data record to the optimizer's internal sample contract."""
    sample = dict(template)
    sample["question_description"] = sample.get("question", sample.get("question_description", ""))
    sample["LLM_answer"] = str(model_answer)
    sample["expected_result"] = sample.get("expected", sample.get("expected_result", ""))
    return sample
