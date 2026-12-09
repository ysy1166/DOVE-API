from __future__ import annotations

import json
import os
import re
from typing import List

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from DOVE_API.prompts import CODE_AGENT_SYSTEM_PROMPT, SKILL_OPT_SYSTEM_PROMPT
from DOVE_API.schemas import Candidate


load_dotenv()


def _build_llm() -> ChatOpenAI:
    """Create the configured chat client without provider-specific defaults."""
    api_key = os.getenv("LLM_API_KEY")
    model_name = os.getenv("LLM_MODEL")
    if not api_key or not model_name:
        raise RuntimeError(
            "LLM_API_KEY and LLM_MODEL must be set when mock mode is disabled."
        )

    return ChatOpenAI(
        api_key=api_key,
        model=model_name,
        temperature=0.2,
        base_url=os.getenv("LLM_BASE_URL") or None,
    )


def _fix_invalid_json_escapes(json_str: str) -> str:
    """
    Escape invalid JSON backslash sequences.
    """
                        
                                                 
    return re.sub(
        r'\\(?!["\\/bfnrtu]|u[0-9a-fA-F]{4})', 
        r'\\\\', 
        json_str
    )


import json_repair        

def extract_json_object(text: str) -> dict:
    """Extract the first JSON object from a model response."""
    text = text.strip()

                          
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*", "", text).strip()
        text = re.sub(r"```\s* $ ", "", text).strip()

                    
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    json_str = match.group(0) if match else text

                                              
    try:
        result = json_repair.loads(json_str)
        
                      
        if isinstance(result, dict):
            return result
            
                                           
                                                  
        if isinstance(result, list):
            print("Warning: wrapped list response as a candidate dictionary.")
            return {"candidates": result}
            
                    
        raise ValueError(f"Parsed result is neither a dict nor a list, got: {type(result)}")
        
    except Exception as e:
        print(f"JSON repair failed: {e}")
        print(f"Raw JSON content:\n{json_str}")
        raise


def mock_generate_candidates(original_answer: str) -> List[Candidate]:
    """Generate deterministic candidates for local tests."""
    candidates = [
        Candidate(
            answer=original_answer,
            reason="Keep original answer as a safe baseline.",
        )
    ]

    if "sum([" in original_answer and "])" in original_answer:
        candidates.append(
            Candidate(
                answer=original_answer.replace("sum([", "sum(").replace("])", ")"),
                reason="Avoid constructing an intermediate list.",
            )
        )

    if "sorted(" in original_answer and "[:k]" in original_answer:
        candidates.append(
            Candidate(
                answer="heapq.nlargest(k, nums)",
                reason="Use heapq.nlargest for top-k when k is small.",
            )
        )

    if "np.zeros" in original_answer:
        candidates.append(
            Candidate(
                answer=original_answer,
                reason="np.zeros is already the safe correct choice for zero arrays.",
            )
        )

    return candidates


def generate_candidates(
    prompt: str,
    original_answer: str,
    candidate_num: int,
    mock_llm: bool = False,
) -> List[Candidate]:
    """Generate candidate code snippets with one retry."""
    if mock_llm:
        return mock_generate_candidates(original_answer)[:candidate_num]

    llm = _build_llm()

                                    
    def _invoke_and_parse():
        response = llm.invoke([
            ("system", CODE_AGENT_SYSTEM_PROMPT),
            ("user", prompt),
        ])
        data = extract_json_object(response.content)
        return data.get("candidates", [])

    raw_candidates = []
    max_attempts = 2                       
    
    for attempt in range(max_attempts):
        try:
            raw_candidates = _invoke_and_parse()
            break             
        except Exception as e:
            print(f"Candidate parsing attempt {attempt + 1} failed: {e}")
            if attempt == 0:
                print("Retrying candidate generation.")
            else:
                print("Candidate generation failed after retry; skipping sample.")
                return []                       

                 
    candidates: List[Candidate] = []

    for item in raw_candidates:
        if not isinstance(item, dict):
            continue

        answer = str(item.get("answer", "")).strip()
        reason = str(item.get("reason", "")).strip()

        if answer:
            candidates.append(Candidate(answer=answer, reason=reason))

    if not any(c.answer.strip() == original_answer.strip() for c in candidates):
        candidates.insert(
            0,
            Candidate(
                answer=original_answer,
                reason="Original answer included as safety baseline.",
            ),
        )

    return candidates[:candidate_num]


def propose_skill_edits(
    prompt: str,
    mock_llm: bool = False,
) -> List[dict]:
    """Generate skill-document edit proposals."""
    if mock_llm:
        return [
            {
                "op": "append",
                "target": None,
                "content": (
                    "## Learned Safety Rule\n\n"
                    "- If a faster candidate changes initialized values, output type, or relies on undefined variables, reject it even if its runtime is lower."
                ),
                "reason": "Mock edit to test online skill evolution."
            }
        ]

    llm = _build_llm()

    response = llm.invoke(
        [
            ("system", SKILL_OPT_SYSTEM_PROMPT),
            ("user", prompt),
        ]
    )

    data = extract_json_object(response.content)
    edits = data.get("edits", [])

    return edits if isinstance(edits, list) else []
