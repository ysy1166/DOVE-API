from __future__ import annotations

from typing import List

from DOVE_API.schemas import SkillEdit


def apply_skill_edits(                      
    skill_text: str,
    edits: List[SkillEdit],
    max_skill_length_chars: int = 12000,
) -> str:
    new_text = skill_text

    for edit in edits:
        if edit.op == "append":
            if edit.content:
                content = edit.content.strip()

                if content and content not in new_text:
                    new_text = new_text.rstrip() + "\n\n" + content + "\n"

        elif edit.op == "replace":
            if not edit.target:
                continue

            if edit.target not in new_text:
                continue

            new_text = new_text.replace(edit.target, edit.content or "", 1)

        elif edit.op == "delete":
            if not edit.target:
                continue

            if edit.target not in new_text:
                continue

            new_text = new_text.replace(edit.target, "", 1)

    if len(new_text) > max_skill_length_chars:
        new_text = new_text[:max_skill_length_chars].rstrip()

    return new_text
