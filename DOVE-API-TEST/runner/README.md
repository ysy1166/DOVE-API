# Benchmark Runner

The runner is split by responsibility while retaining
`benchmark_runner.py` as the command-line entry point:

| File | Responsibility |
| --- | --- |
| `benchmark_runner.py` | CLI parsing, task scheduling, and checkpoint coordination |
| `benchmark_config.py` | Shared defaults, limits, paths, and template markers |
| `benchmark_compat.py` | Dataset compatibility shims and preloaded execution globals |
| `benchmark_execution.py` | CPU affinity, resource monitoring, and isolated execution |
| `benchmark_io.py` | JSONL loading, template rendering, model discovery, and atomic writes |
| `benchmark_worker.py` | Paired measurements, round processing, and worker lifecycle |

The runner joins reference templates, reference answers, and candidate JSONL
records by `id`. Each answer is executed in a child process with timeout,
memory, and CPU-affinity controls. Timing is collected over repeated rounds;
peak memory is collected over the same number of repeated rounds by default.

The default configuration uses one concurrent benchmark process, one warm-up
execution before every recorded execution, 30 timing rounds, and 30 memory
rounds. Odd rounds execute the reference first; even rounds execute the
candidate first for both metrics. `--rounds` controls both metrics, while
`--memory-rounds` can override the memory count.

```bash
bash DOVE-API-TEST/runner/run_benchmark.sh \
  DOVE-API-TEST/inputs \
  DOVE-API-TEST/outputs
```

Candidate inputs must follow this layout:

```text
inputs/<model-name>/<model-name>.jsonl
```

Useful options include `--models`, `--rounds`, `--limit`, `--overwrite`,
`--benchmark-cpus`, and `--worker-cpus`. The launcher uses the active Python
interpreter by default; set `PYTHON_BIN` to select another interpreter.

Multiple concurrent measurements require both `--benchmark-cpus` and
`--worker-cpus`. Use different physical cores for all benchmark CPUs, keep
worker CPUs disjoint, and avoid SMT siblings. The runner validates this topology
on Linux before starting the experiment.

See the parent README for the full input schema, analysis procedure, and
reproducibility guidance.
