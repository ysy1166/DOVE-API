from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, TypedDict

from pydantic import BaseModel, Field


class Candidate(BaseModel):                    
    answer: str
    reason: str = ""


class RunResult(BaseModel):                                         
    ok: bool
    stdout: str = ""
    stderr: str = ""
    returncode: int = 0
    timeout: bool = False

    result_yes: bool = False
    time_seconds: Optional[float] = None
    memory_current_kb: Optional[float] = None
    memory_peak_kb: Optional[float] = None


class BenchmarkResult(BaseModel):                                 
    answer: str    
    code: str = ""    
    runs: List[RunResult] = Field(default_factory=list)                          

    correct_rate: float = 0.0                                                    
    median_time: Optional[float] = None                                               
    mean_time: Optional[float] = None                                                  
    median_memory_peak_kb: Optional[float] = None
    mean_memory_peak_kb: Optional[float] = None

    time_speedup_vs_origin: Optional[float] = None                                                          
    memory_peak_ratio_vs_origin: Optional[float] = None
    p_value_time_vs_origin: Optional[float] = None

    score: float = 0.0
    accepted: bool = False
    reason: str = ""

                                                             

class CandidateRun(BaseModel):                                            
    candidate_id: int
    answer: str
    correct_rate: float
    median_time: Optional[float] = None
    median_memory_peak_kb: Optional[float] = None
    time_speedup_vs_origin: Optional[float] = None
    memory_peak_ratio_vs_origin: Optional[float] = None
    p_value_time_vs_origin: Optional[float] = None
    score: float = 0.0
    accepted: bool = False
    reason: str = ""


class OptimizationTrace(BaseModel):                                                                         
    sample_id: str
    question_id: Optional[str] = None
    stream_index: int = -1
    skill_version: str = "S_0"

    original_answer: str
    selected_answer: str
    optimized: bool

    original_correct_rate: float
    original_median_time: Optional[float] = None
    original_median_memory_peak_kb: Optional[float] = None

    best_correct_rate: float
    best_median_time: Optional[float] = None
    best_median_memory_peak_kb: Optional[float] = None
    best_time_speedup_vs_origin: Optional[float] = None
    best_memory_peak_ratio_vs_origin: Optional[float] = None

    candidates: List[CandidateRun] = Field(default_factory=list)


class SkillEdit(BaseModel):                                              
    op: Literal["append", "replace", "delete"]
    target: Optional[str] = None
    content: Optional[str] = None
    reason: str = ""


class SkillEvolutionLog(BaseModel):                                                              
    update_index: int
    processed_count: int
    from_skill_version: str
    to_skill_version: str
    accepted: bool

    proposed_edits: List[SkillEdit] = Field(default_factory=list)
    current_score: Dict[str, float] = Field(default_factory=dict)
    candidate_score: Dict[str, float] = Field(default_factory=dict)
    reason: str = ""

                                                             

class CodePerfAgentState(TypedDict, total=False):        
    sample: Dict[str, Any]                          
    config: Dict[str, Any]                                        
    skill_text: str                                    
    skill_version: str        
    stream_index: int       
    mock_llm: bool            

    template_code: str      
    prompt_template_code: str
    original_answer: str      
    original_code: str      
    original_benchmark: BenchmarkResult          

    candidates: List[Candidate]        
    candidate_benchmarks: List[BenchmarkResult]               

    best_benchmark: BenchmarkResult          
    best_answer: str      
    best_code: str      
    optimized: bool       

    report: Dict[str, Any]      
    trace: OptimizationTrace      


class OnlinePerfSkillOptState(TypedDict, total=False):                                                                                 
    samples: List[Dict[str, Any]]                               
    config: Dict[str, Any]                                     
    out_dir: str                     
    mock_llm: bool            

    cursor: int
    processed_count: int

    current_skill: str
    current_skill_version: str
    best_skill: str
    best_skill_version: str

    update_index: int

    online_reports: List[Dict[str, Any]]
    experience_buffer: List[Dict[str, Any]]
    replay_buffer: List[Dict[str, Any]]
    rejected_buffer: List[Dict[str, Any]]
    skill_logs: List[Dict[str, Any]]

    latest_report: Dict[str, Any]
    latest_trace: Dict[str, Any]

    trace_summary: str
    proposed_edits: List[Dict[str, Any]]
    candidate_skill: str

    current_replay_score: Dict[str, float]
    candidate_replay_score: Dict[str, float]
