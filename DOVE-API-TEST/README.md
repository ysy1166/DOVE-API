# DOVE-API-TEST

DOVE-API-TEST is the evaluation harness for measuring the functional
correctness, execution time, and peak memory consumption of generated Python
answers. It joins benchmark templates, reference answers, and candidate answers
by task identifier, executes each answer in an isolated child process, and
produces paired statistical summaries.

## Repository Layout

```text
DOVE-API-TEST/
├── analysis/
│   └── summarize_results.py
├── inputs/
│   ├── reference/
│   │   ├── memory_templates.jsonl
│   │   ├── reference_answers.jsonl
│   │   └── timing_templates.jsonl
│   └── <model-name>/
│       └── <model-name>.jsonl
├── outputs/
├── raw_data/
│   └── extract_json_to_jsonl.py
├── runner/
│   ├── benchmark_runner.py      # CLI coordinator
│   ├── benchmark_config.py      # shared constants
│   ├── benchmark_compat.py      # compatibility shims
│   ├── benchmark_execution.py   # isolated execution and resource limits
│   ├── benchmark_io.py          # input/output and checkpoints
│   ├── benchmark_worker.py      # measurement workers
│   └── run_benchmark.sh
└── tests/
```

## Evaluation Pipeline

```mermaid
flowchart LR
    A[Reference templates] --> D[Join records by ID]
    B[Reference answers] --> D
    C[Candidate answers] --> D
    D --> E[Isolated execution]
    E --> F[Correctness checks]
    E --> G[Repeated timing]
    E --> H[Peak memory]
    F --> I[Round selection]
    G --> J[Paired statistics]
    H --> J
    I --> J
    J --> K[Summary report]
```

## Installation

Python 3.10 or newer is required. Linux is recommended because the runner uses
Linux CPU affinity and topology interfaces to validate physical-core isolation.

Create an isolated Python environment and install the evaluation dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r DOVE-API-TEST/requirements.txt
```

To install the main method and its development dependencies in the same
environment, also run:

```bash
python -m pip install -e ".[stats,dev]"
```

The runner automatically limits native numerical-library threads through
`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
`NUMEXPR_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, and `threadpoolctl`.

The benchmark executes generated Python code. Run it only in a controlled
environment with appropriate operating-system isolation. Process separation,
temporary working directories, timeouts, and memory limits are reliability
controls; they are not a security sandbox for untrusted code.

## Input Format

Each candidate is represented by one directory whose name identifies the
candidate and one same-named JSONL file:

```text
inputs/<model-name>/<model-name>.jsonl
```

Every line must contain one JSON object:

```json
{"id": "task-001", "LLM_answer": "candidate_expression"}
```

The converter accepts a JSON array or JSONL stream, preserves every object,
and creates the required directory layout without filtering identifiers:

```bash
python DOVE-API-TEST/raw_data/extract_json_to_jsonl.py \
  <source-directory> \
  --output-dir DOVE-API-TEST/inputs
```

## Running the Benchmark

The default command uses 30 timing rounds, 30 memory rounds, warm-up execution,
and exactly one concurrent benchmark process:

```bash
bash DOVE-API-TEST/runner/run_benchmark.sh \
  DOVE-API-TEST/inputs \
  DOVE-API-TEST/outputs
```

Run selected candidates or a small validation subset:

```bash
bash DOVE-API-TEST/runner/run_benchmark.sh \
  DOVE-API-TEST/inputs \
  DOVE-API-TEST/outputs \
  --models <model-name> \
  --limit 10 \
  --rounds 2
```

For each candidate, the runner writes one peak-memory file and one timing file
for every round under `outputs/<model-name>/`. Completed files are detected
automatically, and unfinished work is tracked in an atomic checkpoint.

`--rounds` controls both timing and memory rounds. Use `--memory-rounds` only
when the memory experiment intentionally requires a different round count.

### Execution Architecture

The runner uses three process levels:

1. The coordinator discovers inputs, validates matching IDs, creates the task
   queue, manages the checkpoint, and records completed output files.
2. A worker process handles one output-file task at a time. A task is one
   complete timing or memory round for one candidate.
3. Every reference or candidate answer is executed in a new child process. The
   child receives a fresh globals dictionary and a temporary working directory.
   Its complete process tree is monitored and terminated on timeout or memory
   limit violations.

The default timeout is 120 seconds per measured execution. The default unique
memory limit is 8 GiB per execution tree. New executions wait when system memory
usage exceeds 82 percent, and active executions are terminated if system memory
usage exceeds 95 percent.

### Warm-up

Warm-up is enabled by default. For every reference and candidate answer, the
execution child first runs the complete generated program once and discards its
output. It then runs the program again in a fresh globals dictionary and a new
temporary directory; only this second execution is recorded.

This design warms imported libraries, native kernels, allocator state, and
interpreter paths while keeping program variables and temporary files separate
from the measured execution. Disable it only for a controlled ablation:

```bash
bash DOVE-API-TEST/runner/run_benchmark.sh \
  DOVE-API-TEST/inputs \
  DOVE-API-TEST/outputs \
  --no-warmup
```

### Execution Order

Reference and candidate executions are intentionally alternated to reduce bias
from cache state, temperature, and background drift.

- In odd-numbered timing rounds, the reference answer runs first for every task.
- In even-numbered timing rounds, the candidate answer runs first.
- In odd-numbered memory rounds, the reference answer runs first.
- In even-numbered memory rounds, the candidate answer runs first.

The default 30 timing rounds and 30 memory rounds therefore each contain 15
rounds in each ordering. Every round is stored independently, so interrupted
runs can resume without repeating completed rounds. Memory statistics use these
30 actual measurements and do not duplicate a single observation.

### CPU Affinity and Concurrency

Without CPU arguments, the runner creates one worker and permits one measured
execution at a time. It selects one logical CPU for the benchmark and, when the
available topology permits, a logical CPU from a different physical core for
the worker. This is the recommended reproducibility mode.

Multiple concurrent benchmark executions are enabled only by explicitly
providing both CPU lists:

```bash
bash DOVE-API-TEST/runner/run_benchmark.sh \
  DOVE-API-TEST/inputs \
  DOVE-API-TEST/outputs \
  --benchmark-cpus <benchmark-cpu-list> \
  --worker-cpus <worker-cpu-list>
```

The number of benchmark CPUs determines the maximum number of concurrent
measurements, subject to the internal safety cap. CPU affinity is applied with
`os.sched_setaffinity`; `psutil` is used as the fallback and for process-tree
memory monitoring. Native BLAS, OpenMP, MKL, NumExpr, and Accelerate thread pools
are restricted to the CPU count assigned to each benchmark process.

Inspect the available logical CPUs and physical-core mapping before choosing a
manual layout:

```bash
taskset -pc $$
lscpu -e=CPU,CORE,SOCKET,NODE,ONLINE
cat /sys/devices/system/cpu/cpu<id>/topology/thread_siblings_list
```

For rigorous measurements:

1. Select benchmark CPUs from different physical `CORE` values.
2. Keep worker CPUs disjoint from benchmark CPUs.
3. Do not use an SMT sibling of any benchmark CPU for another benchmark or a
   worker.
4. Prefer one distinct worker CPU per benchmark CPU when running concurrently.
5. Keep the machine otherwise idle and disable dynamic workloads on the chosen
   cores.
6. Prefer the default single-concurrency mode when maximum reproducibility is
   more important than throughput.

The runner rejects overlapping CPU lists and, on Linux, rejects physical-core
sharing detected through `thread_siblings_list`. `--allow-smt-sharing` bypasses
part of this protection and is not recommended for reported measurements.

## Statistical Analysis

```bash
python DOVE-API-TEST/analysis/summarize_results.py \
  --input-dir DOVE-API-TEST/outputs \
  --output-dir DOVE-API-TEST/analysis/reports
```

The analyzer always uses every ID found in the benchmark outputs. It selects the
timing round with the largest number of correct tasks, uses that correct task set
across all available timing rounds, and computes paired Wilcoxon signed-rank
tests. P-values are adjusted independently per metric with the
Benjamini-Hochberg procedure. Reports include correctness, tested-task coverage,
significance direction, median ratios, and rank-biserial effect sizes.

## Analysis and Tests

`analysis/` and `tests/` have different responsibilities and are separated by
standard public-repository convention:

- `analysis/` is part of the research method. It reads experimental outputs and
  produces the reported statistical results.
- `tests/` is software quality control. It uses small synthetic fixtures to
  verify parsers, conversion behavior, round selection, and report generation.
  It does not evaluate candidate models or contribute data to paper results.

Keeping them separate prevents unit-test fixtures from being mistaken for
experimental data and allows continuous-integration systems to discover tests
without executing the research analysis pipeline.

## Reproducibility

Timing measurements are sensitive to hardware, process placement, background
load, numerical-library threading, and software versions. For comparable runs:

1. Use the same Python and dependency versions.
2. Keep the timing-round count and warm-up policy fixed.
3. Reserve disjoint CPU sets for benchmark and worker processes.
4. Avoid concurrent workloads on the selected CPUs.
5. Retain raw runner outputs until the statistical report is verified.

Record `python --version`, `python -m pip freeze`, CPU topology, selected CPU
lists, timing-round count, and warm-up policy with each reported experiment.
Run `benchmark_runner.py --help` and `summarize_results.py --help` for all
settings.

## Tests

```bash
python -m unittest discover -s DOVE-API-TEST/tests -v
```
