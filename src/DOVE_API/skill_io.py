from __future__ import annotations

from pathlib import Path


DEFAULT_SKILL = """# API Performance Optimization Skill

- Optimize only the expression after `answer =`.
- Preserve correctness before improving runtime or memory.
- Keep the original answer when no safe faster candidate is known.
"""


def load_skill(path: str) -> str:                     
    skill_path = Path(path)

    if not skill_path.exists():
        skill_path.parent.mkdir(parents=True, exist_ok=True)
        skill_path.write_text(DEFAULT_SKILL, encoding="utf-8")

    return skill_path.read_text(encoding="utf-8")


def save_skill(path: str, text: str) -> None:               
    skill_path = Path(path)
    skill_path.parent.mkdir(parents=True, exist_ok=True)
    skill_path.write_text(text, encoding="utf-8")
