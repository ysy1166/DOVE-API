# DOVE-API

DOVE-API is an online, self-evolving framework for performance optimization of
LLM-generated Python expressions. It combines a per-sample optimization graph
with an online skill-evolution graph. Candidate answers are generated,
executed in an isolated benchmark worker, checked for correctness, and scored
by runtime and memory. Skill edits are accepted only after replay evaluation.

## Method Overview

The inner graph preserves the executable template and replaces only
`<ANSWER_FILL>`. The generation prompt fills `<QUESTION_FILL>` while leaving
`<ANSWER_FILL>` and `<EXPECTED_FILL>` empty. During evaluation, the baseline or
candidate answer is inserted into `<ANSWER_FILL>` and the reference expression
is inserted into `<EXPECTED_FILL>`.

![Per-sample optimization graph](code_perf_agent_graph.png)

The outer graph maintains an experience buffer, proposes bounded skill edits,
and applies a replay gate to prevent regressions.

![Online skill-evolution graph](online_graph.png)

## Installation

```bash
python -m pip install -e .
```

Copy `.env.example` to `.env` and provide `LLM_API_KEY` and `LLM_MODEL` for the
API-compatible chat service used for an experiment. `LLM_BASE_URL` is optional.
Keep `.env` local; it is excluded from version control.

## Repository Layout

| Path | Description |
| --- | --- |
| `src/DOVE_API/` | Package implementation and LangGraph workflows |
| `input/template.jsonl` | Shared executable template records |
| `input/<model-name>/<model-name>.jsonl` | Model-specific baseline answers |
| `configs/` | YAML experiment configurations |
| `skills/` | Initial Markdown optimization skills |
| `outputs/` | Per-model final answers and skill artifacts |
| `DOVE-API-TEST/` | Independent correctness, runtime, and peak-memory evaluation harness |
| `DataCollect/` | Standalone collection, filtering, anonymization, and template construction tools |
| `tests/` | Unit tests for loading, filling, and scoring |

## Input Contract

All data inputs are strict JSONL streams. The template file contains one JSON
object per line with `id`, `question`, `expected`, and `question_model`. Each
model directory contains a same-named JSONL file with `id` and `LLM_answer`.
Records are joined by the string representation of `id`; incomplete joins are
rejected.

`DataCollect/` is the preprocessing workflow for constructing
`input/template.jsonl`: it collects timing pairs, pseudonymizes database
identifiers, filters records, and constructs validated templates. See
[`DataCollect/README.md`](DataCollect/README.md) for setup and usage. This step is
not required when using an existing `input/template.jsonl` file.

## Running an Experiment

The model name selects both the input directory and output directory. For
example, `--model-name <model-name>` loads
`input/<model-name>/<model-name>.jsonl` and writes to
`outputs/<model-name>/`.

```bash
env -u ALL_PROXY -u all_proxy python -m DOVE_API.cli_online \
  --model-name <model-name> \
  --input-dir input \
  --config configs/default.yaml \
  --initial-skill skills/perf_skill.md \
  --out-dir outputs \
  --limit 60
```

Use `--template` or `--model-answers` only when overriding the standard layout.
Use `--mock-llm` for deterministic local tests; it is not a model evaluation.

## Configuration

`configs/default.yaml` controls candidate generation, benchmark repetitions,
timeouts, acceptance thresholds, memory weighting, skill-update intervals, and
replay-gate limits. The most important parameters are:

```yaml
code_agent:
  candidate_num: 5
benchmark:
  repeats: 5
  timeout_seconds: 20
selection:
  min_speedup: 1.02
  require_correct: true
DOVE_API:
  update_interval: 20
  replay_eval_limit: 30
  accept_epsilon: 0.001
```

## Outputs

Each model run writes only the public final artifacts:

- `outputs/<model-name>/final_optimized_answers.jsonl`: one selected answer per line;
- `outputs/<model-name>/final_skill.md`: the accepted Markdown skill.

Intermediate traces remain in memory and are not required for publication.

## Independent Evaluation with DOVE-API-TEST

`DOVE-API-TEST/` is the standalone evaluation harness used to compare generated
answers with the reference implementation. It joins candidates and reference
records by `id`, runs each expression in an isolated child process, and measures
functional correctness, execution time, and peak memory. Timing and memory are
collected in repeated paired rounds, with reference-first and candidate-first
execution orders alternated between rounds to reduce measurement bias.

Candidate answers must be stored as:

```text
DOVE-API-TEST/inputs/<model-name>/<model-name>.jsonl
```

with one record per line:

```json
{"id": "task-001", "LLM_answer": "candidate_expression"}
```

The main DOVE-API output uses the field name `answer` in
`final_optimized_answers.jsonl`; rename that field to `LLM_answer` when preparing
an evaluation input. Install the benchmark dependencies and run a small
validation first:

```bash
python -m pip install -r DOVE-API-TEST/requirements.txt
bash DOVE-API-TEST/runner/run_benchmark.sh \
  DOVE-API-TEST/inputs \
  DOVE-API-TEST/outputs \
  --models <model-name> \
  --limit 10 \
  --rounds 2
```

For the full benchmark, omit `--limit` and `--rounds`; the default is 30 timing
rounds and 30 memory rounds with one concurrent measured process. Then generate
the per-model statistical reports:

```bash
python DOVE-API-TEST/analysis/summarize_results.py \
  --input-dir DOVE-API-TEST/outputs \
  --output-dir DOVE-API-TEST/analysis/reports
```

The evaluator executes generated Python code and is not a security sandbox. Run
it only in a controlled environment. See
[`DOVE-API-TEST/README.md`](DOVE-API-TEST/README.md) for the complete input
contract, process-isolation model, CPU-affinity guidance, checkpoint behavior,
and statistical methodology.

## Reproducibility and Tests

The method overview, input contract, configuration, and evaluation workflow are
documented above. Detailed benchmark reproducibility guidance is available in
[`DOVE-API-TEST/README.md`](DOVE-API-TEST/README.md). Run the main package unit
tests with:

```bash
python -m pytest -q
```

Run the evaluation-harness unit tests separately with:

```bash
python -m unittest discover -s DOVE-API-TEST/tests -v
```
