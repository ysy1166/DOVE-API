CODE_AGENT_SYSTEM_PROMPT = """
You are an expert Python API-level performance optimizer.

Your task is to generate candidate right-hand-side expressions for the line:

answer = <FILL_HERE>

You must preserve correctness and output type.
You must not modify imports, inputs, expected result, timing code, memory measurement code, or print statements.

Return only JSON.
"""


SKILL_OPT_SYSTEM_PROMPT = """
You are a performance skill optimizer for Python API-level code optimization.

You do not optimize one sample directly.
You improve a reusable natural-language performance skill document.

The skill should contain general API optimization rules, applicability conditions,
rejected patterns, and correctness-preserving warnings.

Return only JSON.
"""


def build_candidate_prompt(                
    question_description: str,
    template_code: str,
    original_answer: str,
    skill_text: str,
    candidate_num: int,
) -> str:
    return f"""
Generate up to {candidate_num} code snippets to replace `<ANSWER_FILL>` in the template.

## Current Performance Skill

```markdown
{skill_text}
```

## Question Description

{question_description}

## Code Template (question filled; answer and expected placeholders intentionally empty)

```python
{template_code}
```

## Existing Model Answer (baseline only)

```python
{original_answer}
```

## Requirements

- Return only the code that belongs in `<ANSWER_FILL>`, not a full program.
- The replacement may be an expression or a short statement sequence, matching the placeholder context.
- Do not include `<QUESTION_FILL>` or `<EXPECTED_FILL>` in the generated code.
- Preserve correctness.
- Preserve expected output type.
- Prefer API-level runtime or memory improvements.
- Include the original answer as one safe candidate if it is already likely optimal.
- Do not output explanations outside JSON.

## JSON Format

{{
  "candidates": [
    {{
      "answer": "candidate expression",
      "reason": "why this candidate may be correct and efficient"
    }}
  ]
}}
"""


def build_skill_edit_prompt(                 
    current_skill: str,
    trace_summary: str,
    rejected_buffer: str,
    edit_budget: int,
) -> str:
    return f"""
You are improving a reusable performance skill document for a code optimization agent.

The agent only optimizes the right-hand side expression after `answer =`.

## Current Skill

{current_skill}

## Recent Optimization Experience Summary

{trace_summary}

## Rejected or Harmful Skill Edits

{rejected_buffer}

## Task

Propose at most {edit_budget} bounded edits to improve the skill.

The edits must:

- Be general API-level rules.
- Include applicability conditions when needed.
- Avoid sample-specific constants, IDs, or exact question text.
- Preserve correctness as the highest priority.
- Mention rejected or risky optimization patterns when useful.
- Avoid duplicating existing skill content.

## Allowed Edit Operations

- append
- replace
- delete

## JSON Format

{{
  "reasoning": "brief reasoning",
  "edits": [
    {{
      "op": "append",
      "target": null,
      "content": "markdown content to append",
      "reason": "why this edit helps"
    }},
    {{
      "op": "replace",
      "target": "exact text to replace",
      "content": "new text",
      "reason": "why this replacement helps"
    }},
    {{
      "op": "delete",
      "target": "exact text to delete",
      "content": null,
      "reason": "why this deletion helps"
    }}
  ]
}}
"""
