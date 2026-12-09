from __future__ import annotations

from typing import Any, Dict, List

from langgraph.graph import END, StateGraph

from DOVE_API.code_utils import (
    get_question_id,
    get_sample_id,
    materialize_question_model,
    normalize_answer_snippet,
    sample_to_llm_answer,
    sample_to_template_code,
)
from DOVE_API.llm import generate_candidates
from DOVE_API.metrics import (
    aggregate_runs,
    is_candidate_acceptable,
    score_candidate,
)
from DOVE_API.prompts import build_candidate_prompt
from DOVE_API.runner import run_repeated
from DOVE_API.schemas import (
    BenchmarkResult,
    CandidateRun,
    CodePerfAgentState,
    OptimizationTrace,
)


def prepare_node(state: CodePerfAgentState) -> CodePerfAgentState:                    
    sample = state["sample"]

    template_code = sample_to_template_code(sample)
    original_answer = sample_to_llm_answer(sample)
    question = sample.get("question", sample.get("question_description", ""))
    expected = sample.get("expected", sample.get("expected_result", ""))
    original_code = materialize_question_model(
        template_code, question=question, answer=original_answer, expected=expected
    )
    prompt_template_code = materialize_question_model(template_code, question=question)

                                                   
                                                       
                                                   
    
             

                                                                                       

                      
                    
                    
             

                                      
                                            

                     
                                  
                                                 
                                
                                                 
                    

                               
                                                                            

                                                                                              
                                         
                                                                                              
                        
               
                      
                     
                    
             

                                      
                                            

                     
                                  
                                                  
                                
                                                 
                    

                               
                                                                            

                                                                                              
                                         
                                                                                              

    state["template_code"] = template_code
    state["prompt_template_code"] = prompt_template_code
    state["original_answer"] = original_answer
    state["original_code"] = original_code

    return state


def evaluate_original_node(state: CodePerfAgentState) -> CodePerfAgentState:                 
    config = state["config"]
    bench_cfg = config["benchmark"]

    runs = run_repeated(             
        code=state["original_code"],
        repeats=int(bench_cfg.get("repeats", 5)),
        python_bin=bench_cfg.get("python_bin", "python"),
        timeout_seconds=int(bench_cfg.get("timeout_seconds", 10)),
    )

    result = aggregate_runs(                       
        answer=state["original_answer"],
        code=state["original_code"],
        runs=runs,
    )

    state["original_benchmark"] = result 

    return state


def generate_candidates_node(state: CodePerfAgentState) -> CodePerfAgentState:                       
    config = state["config"]
    sample = state["sample"]

    candidate_num = int(config["code_agent"].get("candidate_num", 5))

    prompt = build_candidate_prompt(          
        question_description=sample.get("question", sample.get("question_description", "")),
        template_code=state.get("prompt_template_code", state["template_code"]),
        original_answer=state["original_answer"],
        skill_text=state["skill_text"],
        candidate_num=candidate_num,
    )

                             

                        

                  

           
                 
     

                        

           
                   

    candidates = generate_candidates(       
        prompt=prompt,
        original_answer=state["original_answer"],
        candidate_num=candidate_num,
        mock_llm=state.get("mock_llm", False),
    )

    state["candidates"] = candidates

    return state


                                                                                                    
                              
                                     
                                   

                                          


                                                                        
               
                        

                                            

                                         
                        

                                      
                                                                 

                            
                      

                          

              
                                                                                                                
                                  
                             
                                  
                                    
                              
                                 
                                                                   
                   
               
                      

                              
                        
                                                       
                                                               
                                                                        
           

                                                                  

                               
                           
                            
                                                                     
           

                                                
                           
                                                                  
                                                                                                  
                                                                         
                                                                  
                                                                      
           

                            

                                             

                  
def evaluate_candidates_node(state: CodePerfAgentState) -> CodePerfAgentState:
    """
    Run candidates in the sandbox and apply configured acceptance thresholds.
    """
                          
    config = state["config"]                            
    bench_cfg = config["benchmark"]                                              
    sel_cfg = config["selection"]                                                 
    origin = state["original_benchmark"]                                 

                                    
    template_code = state["template_code"]

                     
    results: List[BenchmarkResult] = []                            
    seen = set()                                                             

                          
    for cand in state["candidates"]:
                                            
        answer = normalize_answer_snippet(cand.answer) 

                                              
        if answer in seen:
            continue

                                     
        seen.add(answer)

                        
        try:
                                                               
            code = materialize_question_model(
                template_code,
                question=state["sample"].get("question", state["sample"].get("question_description", "")),
                answer=answer,
                expected=state["sample"].get("expected", state["sample"].get("expected_result", "")),
            )
        except Exception as exc:
                                                     
            results.append(
                BenchmarkResult(
                    answer=answer,                       
                    code="",                                 
                    score=-1e9,                                              
                    reason=f"code materialization failed: {exc}",             
                )
            )
                                           
            continue

                              
        runs = run_repeated(
            code=code,                                    
            repeats=int(bench_cfg.get("repeats", 5)),                                
            python_bin=bench_cfg.get("python_bin", "python"),                                   
            timeout_seconds=int(bench_cfg.get("timeout_seconds", 10)),                          
        )

                                                   
        br = aggregate_runs(answer=answer, code=code, runs=runs)

                        
        br = score_candidate(
            candidate=br,                                 
            origin=origin,                                             
            memory_weight=float(sel_cfg.get("memory_weight", 0.2)),                         
        )

                                           
        br.accepted = is_candidate_acceptable(
            candidate=br,                                  
            min_speedup=float(sel_cfg.get("min_speedup", 1.02)),                               
            max_memory_regression_ratio=float(sel_cfg.get("max_memory_regression_ratio", 1.10)),                           
            require_correct=bool(sel_cfg.get("require_correct", True)),                            
            use_p_value=bool(sel_cfg.get("use_p_value", False)),                                     
            p_value_alpha=float(sel_cfg.get("p_value_alpha", 0.05)),                           
        )

                                
        results.append(br)

                                                  
    state["candidate_benchmarks"] = results

                                     
    return state

def select_best_node(state: CodePerfAgentState) -> CodePerfAgentState:                       
    origin = state["original_benchmark"]
    candidates = state.get("candidate_benchmarks", [])

    acceptable = [c for c in candidates if c.accepted]

    if acceptable:
        best = max(acceptable, key=lambda x: x.score)
        optimized = True
    else:
                                                                           
        best = origin
        optimized = False

    state["best_benchmark"] = best
    state["best_answer"] = best.answer
    state["best_code"] = best.code
    state["optimized"] = optimized

    return state


def report_node(state: CodePerfAgentState) -> CodePerfAgentState:                                     
    sample = state["sample"]
    origin = state["original_benchmark"]
    best = state["best_benchmark"]

    sample_id = get_sample_id(sample)
    question_id = get_question_id(sample)
    stream_index = int(state.get("stream_index", -1))
    skill_version = state.get("skill_version", "S_0")

    candidate_runs: List[CandidateRun] = []

    for idx, c in enumerate(state.get("candidate_benchmarks", [])):
        candidate_runs.append(
            CandidateRun(
                candidate_id=idx,
                answer=c.answer,
                correct_rate=c.correct_rate,
                median_time=c.median_time,
                median_memory_peak_kb=c.median_memory_peak_kb,
                time_speedup_vs_origin=c.time_speedup_vs_origin,
                memory_peak_ratio_vs_origin=c.memory_peak_ratio_vs_origin,
                p_value_time_vs_origin=c.p_value_time_vs_origin,
                score=c.score,
                accepted=c.accepted,
                reason=c.reason,
            )
        )

    trace = OptimizationTrace(
        sample_id=sample_id,
        question_id=question_id,
        stream_index=stream_index,
        skill_version=skill_version,
        original_answer=state["original_answer"],
        selected_answer=state["best_answer"],
        optimized=bool(state["optimized"]),
        original_correct_rate=origin.correct_rate,
        original_median_time=origin.median_time,
        original_median_memory_peak_kb=origin.median_memory_peak_kb,
        best_correct_rate=best.correct_rate,
        best_median_time=best.median_time,
        best_median_memory_peak_kb=best.median_memory_peak_kb,
        best_time_speedup_vs_origin=best.time_speedup_vs_origin,
        best_memory_peak_ratio_vs_origin=best.memory_peak_ratio_vs_origin,
        candidates=candidate_runs,
    )

    report = {
        "sample_id": sample_id,
        "question_id": question_id,
        "stream_index": stream_index,
        "skill_version": skill_version,
        "optimized": bool(state["optimized"]),
        "original_answer": state["original_answer"],
        "best_answer": state["best_answer"],
        "original": {
            "correct_rate": origin.correct_rate,
            "median_time": origin.median_time,
            "mean_time": origin.mean_time,
            "median_memory_peak_kb": origin.median_memory_peak_kb,
            "mean_memory_peak_kb": origin.mean_memory_peak_kb,
        },
        "best": {
            "correct_rate": best.correct_rate,
            "median_time": best.median_time,
            "mean_time": best.mean_time,
            "median_memory_peak_kb": best.median_memory_peak_kb,
            "mean_memory_peak_kb": best.mean_memory_peak_kb,
            "time_speedup_vs_origin": best.time_speedup_vs_origin,
            "memory_peak_ratio_vs_origin": best.memory_peak_ratio_vs_origin,
            "p_value_time_vs_origin": best.p_value_time_vs_origin,
            "score": best.score,
            "accepted": best.accepted,
            "reason": best.reason,
        },
        "candidates": [c.model_dump() for c in candidate_runs],
    }

    state["report"] = report
    state["trace"] = trace

    return state


def build_code_perf_agent_graph():                            
    workflow = StateGraph(CodePerfAgentState)

    workflow.add_node("prepare", prepare_node)          
    workflow.add_node("evaluate_original", evaluate_original_node)                
    workflow.add_node("generate_candidates", generate_candidates_node)        
    workflow.add_node("evaluate_candidates", evaluate_candidates_node)              
    workflow.add_node("select_best", select_best_node)                     
    workflow.add_node("report", report_node)          

    workflow.set_entry_point("prepare")

    workflow.add_edge("prepare", "evaluate_original")
    workflow.add_edge("evaluate_original", "generate_candidates")
    workflow.add_edge("generate_candidates", "evaluate_candidates")
    workflow.add_edge("evaluate_candidates", "select_best")
    workflow.add_edge("select_best", "report")
    workflow.add_edge("report", END)

         
          
                                 
                                                            
                                                                        
                                                    
                            
                               

    return workflow.compile()


_CODE_AGENT_GRAPH = None


def run_code_perf_agent(                             
    sample: Dict[str, Any],
    config: Dict[str, Any],
    skill_text: str,
    skill_version: str = "S_0",
    stream_index: int = -1,
    mock_llm: bool = False,
) -> Dict[str, Any]:
    global _CODE_AGENT_GRAPH

    if _CODE_AGENT_GRAPH is None:
        _CODE_AGENT_GRAPH = build_code_perf_agent_graph()

    initial_state: CodePerfAgentState = {
        "sample": sample,
        "config": config,
        "skill_text": skill_text,
        "skill_version": skill_version,
        "stream_index": stream_index,
        "mock_llm": mock_llm,
    }

                                                   
             

    final_state = _CODE_AGENT_GRAPH.invoke(initial_state)

    return {
        "report": final_state["report"],
        "trace": final_state["trace"].model_dump(),
    }
