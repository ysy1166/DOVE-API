"""Shared benchmark constants."""
from pathlib import Path


TIMEOUT = 120
TOTAL_ROUNDS = 30
PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = str(PROJECT_DIR / "inputs")
OUTPUT_FILE = str(PROJECT_DIR / "outputs")
REFERENCE_DIRNAME = "reference"
TIME_TEMPLATE_NAME = "timing_templates.jsonl"
MEMORY_TEMPLATE_NAME = "memory_templates.jsonl"
EXPERT_DATA_NAME = "reference_answers.jsonl"
CHECKPOINT_NAME = "benchmark_checkpoint.json"
ANSWER_MARKER = "<ANSWER_FILL>"
TIME_BENCHMARK_STARTS = {"# __STD_BENCHMARK_START__"}
TIME_BENCHMARK_ENDS = {"# __STD_BENCHMARK_END__"}

MAX_WORKERS_CAP = 22
MAX_CONCURRENT_EXECUTIONS = 22
MAX_UNIQUE_MEM_PER_PROC = 8 * 1024**3
GLOBAL_MEM_GATE_PCT = 82
GLOBAL_MEM_KILL_PCT = 95
MEM_POLL_INTERVAL = 0.05

CORES_PER_SANDBOX = 1
ENABLE_AFFINITY = True
