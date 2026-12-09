from __future__ import annotations

import json
from typing import Any, Dict, List


def summarize_recent_traces(                    
    traces: List[Dict[str, Any]],
    recent_limit: int = 50,
) -> str:
    recent = traces[-recent_limit:]

    success = []
    failed = []
    regressions = []
    incorrect_candidates = []

    for trace in recent:
        best_speedup = trace.get("best_time_speedup_vs_origin")
        optimized = trace.get("optimized", False)

        item = {
            "sample_id": trace.get("sample_id"),
            "question_id": trace.get("question_id"),
            "original_answer": trace.get("original_answer"),
            "selected_answer": trace.get("selected_answer"),
            "optimized": optimized,
            "best_speedup": best_speedup,
            "best_memory_ratio": trace.get("best_memory_peak_ratio_vs_origin"),
        }

        if optimized:
            success.append(item)
        elif best_speedup is not None and best_speedup < 1.0:
            regressions.append(item)
        else:
            failed.append(item)

        for cand in trace.get("candidates", []):
            if cand.get("correct_rate", 0.0) < 1.0:
                incorrect_candidates.append(
                    {
                        "sample_id": trace.get("sample_id"),
                        "answer": cand.get("answer"),
                        "reason": cand.get("reason"),
                    }
                )

    summary = {
        "recent_trace_count": len(recent),
        "success_count": len(success),
        "failed_or_no_gain_count": len(failed),
        "regression_count": len(regressions),
        "incorrect_candidate_count": len(incorrect_candidates),
        "success_examples": success[:10],
        "failed_examples": failed[:10],
        "regression_examples": regressions[:10],
        "incorrect_candidate_examples": incorrect_candidates[:10],
    }

    return json.dumps(summary, ensure_ascii=False, indent=2)


def append_jsonl(path: str, obj: Dict[str, Any]) -> None:                      
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
