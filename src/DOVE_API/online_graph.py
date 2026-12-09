from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from langgraph.graph import END, StateGraph

from DOVE_API.code_agent_graph import run_code_perf_agent
from DOVE_API.llm import propose_skill_edits
from DOVE_API.metrics import compute_reports_score
from DOVE_API.prompts import build_skill_edit_prompt
from DOVE_API.schemas import OnlinePerfSkillOptState, SkillEdit, SkillEvolutionLog
from DOVE_API.skill_editor import apply_skill_edits
from DOVE_API.trace_store import summarize_recent_traces


def ensure_output_files(out_dir: str) -> Dict[str, str]:                 
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)

    files = {
        "final_skill": str(path / "final_skill.md"),
        "final_answers": str(path / "final_optimized_answers.jsonl"),
    }

    return files


def init_node(state: OnlinePerfSkillOptState) -> OnlinePerfSkillOptState:               
    state["cursor"] = int(state.get("cursor", 0))
    state["processed_count"] = int(state.get("processed_count", 0))
    state["update_index"] = int(state.get("update_index", 0))

    state.setdefault("current_skill_version", "S_0")
    state.setdefault("best_skill_version", state["current_skill_version"])
    state.setdefault("best_skill", state["current_skill"])

    state.setdefault("online_reports", [])
    state.setdefault("experience_buffer", [])
    state.setdefault("replay_buffer", [])
    state.setdefault("rejected_buffer", [])
    state.setdefault("skill_logs", [])

    ensure_output_files(state["out_dir"])

    

    return state


def process_next_sample_node(state: OnlinePerfSkillOptState) -> OnlinePerfSkillOptState:                   
    cursor = state["cursor"]
    sample = state["samples"][cursor]          

                                       
                                       

             


    result = run_code_perf_agent(
        sample=sample,
        config=state["config"],
        skill_text=state["current_skill"],
        skill_version=state["current_skill_version"],
        stream_index=cursor,
        mock_llm=state.get("mock_llm", False),
    )

    report = result["report"]
    trace = result["trace"]

    state["latest_report"] = report
    state["latest_trace"] = trace

    return state


def record_experience_node(state: OnlinePerfSkillOptState) -> OnlinePerfSkillOptState:                      
    cfg = state["config"]
    online_cfg = cfg.get("DOVE_API", {})
    replay_size = int(online_cfg.get("replay_buffer_size", 80))

    report = state["latest_report"]
    trace = state["latest_trace"]

    state.setdefault("online_reports", []).append(report)
    state.setdefault("experience_buffer", []).append(trace)

    sample = state["samples"][state["cursor"]]
    state.setdefault("replay_buffer", []).append(sample)

    if len(state["replay_buffer"]) > replay_size:
        state["replay_buffer"] = state["replay_buffer"][-replay_size:]

    state["processed_count"] = int(state.get("processed_count", 0)) + 1

    return state


def should_update(state: OnlinePerfSkillOptState) -> str:                   
    online_cfg = state["config"].get("DOVE_API", {})
    update_interval = int(online_cfg.get("update_interval", 20))

    processed_count = int(state.get("processed_count", 0))

    if processed_count > 0 and processed_count % update_interval == 0:
        return "summarize_traces"

    return "advance_cursor"


def summarize_traces_node(state: OnlinePerfSkillOptState) -> OnlinePerfSkillOptState:                 
    online_cfg = state["config"].get("DOVE_API", {})
    recent_limit = int(online_cfg.get("recent_trace_limit", 50))

    summary = summarize_recent_traces(
        traces=state.get("experience_buffer", []),
        recent_limit=recent_limit,
    )

    state["trace_summary"] = summary

    return state


def propose_skill_edits_node(state: OnlinePerfSkillOptState) -> OnlinePerfSkillOptState:                      
    online_cfg = state["config"].get("DOVE_API", {})
    edit_budget = int(online_cfg.get("edit_budget", 3))

    rejected_text = json.dumps(
        state.get("rejected_buffer", [])[-10:],
        ensure_ascii=False,
        indent=2,
    )

    prompt = build_skill_edit_prompt(
        current_skill=state["current_skill"],
        trace_summary=state["trace_summary"],
        rejected_buffer=rejected_text,
        edit_budget=edit_budget,
    )

    edits = propose_skill_edits(
        prompt=prompt,
        mock_llm=state.get("mock_llm", False),
    )

    state["proposed_edits"] = edits[:edit_budget]

    return state


def apply_edits_node(state: OnlinePerfSkillOptState) -> OnlinePerfSkillOptState:                  
    online_cfg = state["config"].get("DOVE_API", {})
    max_len = int(online_cfg.get("max_skill_length_chars", 12000))

    parsed_edits: List[SkillEdit] = []

    for raw in state.get("proposed_edits", []):
        try:
            parsed_edits.append(SkillEdit(**raw))
        except Exception:
            continue

    candidate_skill = apply_skill_edits(
        skill_text=state["current_skill"],
        edits=parsed_edits,
        max_skill_length_chars=max_len,
    )

    state["candidate_skill"] = candidate_skill

    return state


def evaluate_skill_on_replay(                    
    samples: List[Dict[str, Any]],
    config: Dict[str, Any],
    skill_text: str,
    skill_version: str,
    mock_llm: bool,
    eval_limit: int,
) -> Dict[str, Any]:
    selected_samples = samples[-eval_limit:] if eval_limit > 0 else samples

    reports = []

    for idx, sample in enumerate(selected_samples):
        try:
            result = run_code_perf_agent(
                sample=sample,
                config=config,
                skill_text=skill_text,
                skill_version=skill_version,
                stream_index=idx,
                mock_llm=mock_llm,
            )
            reports.append(result["report"])
        except Exception as exc:
            reports.append(
                {
                    "error": str(exc),
                    "optimized": False,
                    "best": {
                        "correct_rate": 0.0,
                        "time_speedup_vs_origin": None,
                    },
                }
            )

    score = compute_reports_score(reports)

    return {
        "score": score,
        "reports": reports,
    }


def replay_gate_node(state: OnlinePerfSkillOptState) -> OnlinePerfSkillOptState:                      
    online_cfg = state["config"].get("DOVE_API", {})

    eval_limit = int(online_cfg.get("replay_eval_limit", 30))
    accept_epsilon = float(online_cfg.get("accept_epsilon", 0.001))
    max_regression_rate = float(online_cfg.get("max_candidate_regression_rate", 0.25))

    current_eval = evaluate_skill_on_replay(
        samples=state.get("replay_buffer", []),
        config=state["config"],
        skill_text=state["current_skill"],
        skill_version=state["current_skill_version"],
        mock_llm=state.get("mock_llm", False),
        eval_limit=eval_limit,
    )

    candidate_version = f"S_{int(state.get('update_index', 0)) + 1}"

    candidate_eval = evaluate_skill_on_replay(
        samples=state.get("replay_buffer", []),
        config=state["config"],
        skill_text=state["candidate_skill"],
        skill_version=candidate_version,
        mock_llm=state.get("mock_llm", False),
        eval_limit=eval_limit,
    )

    current_score = current_eval["score"]
    candidate_score = candidate_eval["score"]

    state["current_replay_score"] = current_score
    state["candidate_replay_score"] = candidate_score

    accepted = (
        candidate_score["score"] > current_score["score"] + accept_epsilon
        and candidate_score["regression_rate"] <= max_regression_rate
    )

    parsed_edits = []
    for raw in state.get("proposed_edits", []):
        try:
            parsed_edits.append(SkillEdit(**raw))
        except Exception:
            continue

    old_version = state["current_skill_version"]
    new_version = candidate_version if accepted else old_version

    reason = "accepted by replay gate" if accepted else "rejected by replay gate"

    log = SkillEvolutionLog(
        update_index=int(state.get("update_index", 0)) + 1,
        processed_count=int(state.get("processed_count", 0)),
        from_skill_version=old_version,
        to_skill_version=new_version,
        accepted=accepted,
        proposed_edits=parsed_edits,
        current_score=current_score,
        candidate_score=candidate_score,
        reason=reason,
    )

    state.setdefault("skill_logs", []).append(log.model_dump())

    if accepted:
        state["current_skill"] = state["candidate_skill"]
        state["current_skill_version"] = candidate_version
        state["best_skill"] = state["candidate_skill"]
        state["best_skill_version"] = candidate_version

    else:
        state.setdefault("rejected_buffer", []).append(
            {
                "update_index": int(state.get("update_index", 0)) + 1,
                "reason": reason,
                "proposed_edits": state.get("proposed_edits", []),
                "current_score": current_score,
                "candidate_score": candidate_score,
            }
        )

    state["update_index"] = int(state.get("update_index", 0)) + 1

    return state

from tqdm import tqdm
def advance_cursor_node(state: OnlinePerfSkillOptState) -> OnlinePerfSkillOptState:              
                                                       
    

    current = state["cursor"]
    total = len(state.get("samples", []))
    
         
    state["cursor"] = int(state.get("cursor", 0)) + 1
    
                    
    current = state["cursor"]
    total = len(state.get("samples", []))
    
                     
    if total > 0:
                         
                                        
        if not hasattr(state, '_pbar') or state['_pbar'] is None or state['_pbar'].total != total:
            state['_pbar'] = tqdm(
                total=total, 
                desc="Processing samples", 
                initial=current-1,
                mininterval=0.0,                              
                smoothing=0.1                       
            )
        
        state['_pbar'].update(1)
        
                         
        if current >= total:
            state['_pbar'].close()
            state['_pbar'] = None

    return state


def has_more_samples(state: OnlinePerfSkillOptState) -> str:               
    if int(state.get("cursor", 0)) < len(state.get("samples", [])):
        return "process_next_sample"

    return "finalize"


def finalize_node(state: OnlinePerfSkillOptState) -> OnlinePerfSkillOptState:                 
    files = ensure_output_files(state["out_dir"])

    Path(files["final_skill"]).write_text(state["current_skill"], encoding="utf-8")

    answers = [
        {
            "id": report.get("sample_id"),
            "question_id": report.get("question_id"),
            "answer": report.get("best_answer"),
        }
        for report in state.get("online_reports", [])
    ]
    with Path(files["final_answers"]).open("w", encoding="utf-8") as handle:
        for answer in answers:
            handle.write(json.dumps(answer, ensure_ascii=False) + "\n")

    return state


def build_online_DOVE_API_graph():                  
    workflow = StateGraph(OnlinePerfSkillOptState)

    workflow.add_node("init", init_node)       
    workflow.add_node("process_next_sample", process_next_sample_node)                                      
    workflow.add_node("record_experience", record_experience_node)      
    workflow.add_node("summarize_traces", summarize_traces_node)      
    workflow.add_node("propose_skill_edits", propose_skill_edits_node)          
    workflow.add_node("apply_edits", apply_edits_node)  
    workflow.add_node("replay_gate", replay_gate_node)
    workflow.add_node("advance_cursor", advance_cursor_node)
    workflow.add_node("finalize", finalize_node)

    workflow.set_entry_point("init")

    workflow.add_edge("init", "process_next_sample")
    workflow.add_edge("process_next_sample", "record_experience")

    workflow.add_conditional_edges(
        "record_experience",
        should_update,
        {
            "summarize_traces": "summarize_traces",
            "advance_cursor": "advance_cursor",
        },
    )

    workflow.add_edge("summarize_traces", "propose_skill_edits")
    workflow.add_edge("propose_skill_edits", "apply_edits")
    workflow.add_edge("apply_edits", "replay_gate")
    workflow.add_edge("replay_gate", "advance_cursor")

    workflow.add_conditional_edges(
        "advance_cursor",
        has_more_samples,
        {
            "process_next_sample": "process_next_sample",
            "finalize": "finalize",
        },
    )

    workflow.add_edge("finalize", END)

         
          
                           
                                                   
                                                                        
                                           
                            
                               

    

    return workflow.compile()
