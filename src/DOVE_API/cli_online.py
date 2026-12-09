from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List

import yaml

from DOVE_API.online_graph import build_online_DOVE_API_graph
from DOVE_API.skill_io import load_skill


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    """Load a newline-delimited JSON file containing object records."""
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_no}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(
                    f"Invalid JSONL record at line {line_no}: expected an object"
                )
            records.append(value)
    return records


def load_records(path: str) -> List[Dict[str, Any]]:
    """Backward-compatible alias for the strict JSONL loader."""
    return load_jsonl(path)


def merge_model_answers(templates: List[Dict[str, Any]], answer_path: str) -> List[Dict[str, Any]]:
    answers = load_jsonl(answer_path)
    by_id = {str(row.get("id")): row for row in answers}
    merged = []
    missing = []
    for template in templates:
        key = str(template.get("id"))
        answer = by_id.get(key, {}).get("LLM_answer")
        if answer is None:
            missing.append(key)
            continue
        row = dict(template)
        row["LLM_answer"] = answer
        merged.append(row)
    if missing:
        raise ValueError(f"Missing LLM_answer for {len(missing)} template ids; first: {missing[:5]}")
    return merged


def load_config(path: str) -> Dict[str, Any]:                
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_initial_state(
    samples: List[Dict[str, Any]],
    config: Dict[str, Any],
    out_dir: str,
    initial_skill: str,
    mock_llm: bool = False,
) -> Dict[str, Any]:
    """Create the serializable state consumed by the online optimizer."""
    return {
        "samples": samples,
        "config": config,
        "out_dir": out_dir,
        "mock_llm": mock_llm,
        "current_skill": initial_skill,
        "current_skill_version": "S_0",
        "best_skill": initial_skill,
        "best_skill_version": "S_0",
        "cursor": 0,
        "processed_count": 0,
        "update_index": 0,
        "online_reports": [],
        "experience_buffer": [],
        "replay_buffer": [],
        "rejected_buffer": [],
        "skill_logs": [],
    }


def main() -> None:                         
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model-name",
        required=True,
        help="Model directory and answer-file name under the input root.",
    )
    parser.add_argument("--input-dir", default="input", help="Input root directory.")
    parser.add_argument("--template", help="Optional template JSONL path; defaults to <input-dir>/template.jsonl.")
    parser.add_argument("--model-answers", help="Optional baseline JSONL path; defaults to <input-dir>/<model-name>/<model-name>.jsonl.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--initial-skill", required=True, help="Path to the initial skill document.")
    parser.add_argument("--out-dir", required=True, help="Output root directory.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of stream samples.")
    parser.add_argument("--mock-llm", action="store_true", help="Use mock LLM for local testing.")

    args = parser.parse_args()

    config = load_config(args.config)
    template_path = Path(args.template) if args.template else Path(args.input_dir) / "template.jsonl"
    answer_path = (
        Path(args.model_answers)
        if args.model_answers
        else Path(args.input_dir) / args.model_name / f"{args.model_name}.jsonl"
    )
    if not template_path.exists():
        raise FileNotFoundError(f"Template JSONL not found: {template_path}")
    if not answer_path.exists():
        raise FileNotFoundError(f"Model answer JSONL not found: {answer_path}")
    samples = merge_model_answers(load_jsonl(str(template_path)), str(answer_path))

    if args.limit is not None:
        samples = samples[: args.limit]              

    online_cfg = config.get("DOVE_API", {})

    if bool(online_cfg.get("shuffle_stream", False)):
        seed = int(online_cfg.get("random_seed", 42))
        random.Random(seed).shuffle(samples)           

    if not samples:
        raise ValueError("No samples loaded.")        

    initial_skill = load_skill(args.initial_skill)           

    model_out_dir = Path(args.out_dir) / args.model_name
    model_out_dir.mkdir(parents=True, exist_ok=True)

    graph = build_online_DOVE_API_graph()



    initial_state = build_initial_state(
        samples=samples,
        config=config,
        out_dir=str(model_out_dir),
        initial_skill=initial_skill,
        mock_llm=args.mock_llm,
    )

    final_state = graph.invoke(
        initial_state,
        config={
            "recursion_limit": max(1000, len(samples) * 20),
        },
    )

    print("[DONE] DOVE-API finished.")
    print(f"Processed samples: {final_state.get('processed_count')}")
    print(f"Final skill version: {final_state.get('current_skill_version')}")
    print(f"Best skill version: {final_state.get('best_skill_version')}")
    print(f"Outputs saved to: {model_out_dir}")


if __name__ == "__main__":
    main()
