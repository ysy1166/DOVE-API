#!/usr/bin/env python3
"""CLI coordinator for the multi-process benchmark runner."""
from __future__ import annotations

import argparse
import multiprocessing as mp
from multiprocessing import Process, Queue
from pathlib import Path
from queue import Empty

from benchmark_config import (
    ANSWER_MARKER,
    CHECKPOINT_NAME,
    CORES_PER_SANDBOX,
    ENABLE_AFFINITY,
    EXPERT_DATA_NAME,
    GLOBAL_MEM_GATE_PCT,
    GLOBAL_MEM_KILL_PCT,
    INPUT_FILE,
    MAX_WORKERS_CAP,
    MEMORY_TEMPLATE_NAME,
    MEM_POLL_INTERVAL,
    OUTPUT_FILE,
    PROJECT_DIR,
    REFERENCE_DIRNAME,
    TIMEOUT,
    TIME_BENCHMARK_ENDS,
    TIME_BENCHMARK_STARTS,
    TIME_TEMPLATE_NAME,
    TOTAL_ROUNDS,
    MAX_CONCURRENT_EXECUTIONS,
    MAX_UNIQUE_MEM_PER_PROC,
)
from benchmark_compat import (
    PRELOADED_GLOBALS,
    get_preloaded_globals,
    install_compat_modules,
)
from benchmark_execution import (
    HAS_PSUTIL,
    _exec_in_fresh_context,
    _kill_process_tree,
    _process_tree_unique_memory,
    _run_code_in_process,
    _thread_siblings,
    _wait_for_memory,
    allocate_core_groups,
    default_cpu_layout,
    execute_code,
    get_allowed_cpus,
    is_standard_valid,
    limit_threads,
    parse_cpu_list,
    set_affinity,
    validate_cpu_isolation,
)
from benchmark_io import (
    _discover_models,
    _find_model_answer_file,
    _instrument_time_template,
    _is_complete_output,
    _load_joined_records,
    _read_jsonl,
    _read_checkpoint,
    _records_by_id,
    _relative_output,
    _replace_answer,
    _write_json_atomic,
    _write_checkpoint,
)
from benchmark_worker import (
    _run_answer_pair,
    process_memory_round,
    process_time_round,
    worker_main,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Join JSONL inputs by id and write separate memory and timing "
            "JSON files for every model and measurement round."
        )
    )
    parser.add_argument("input", nargs="?", type=Path, default=Path(INPUT_FILE))
    parser.add_argument("output", nargs="?", type=Path, default=Path(OUTPUT_FILE))
    parser.add_argument("--rounds", type=int, default=TOTAL_ROUNDS)
    parser.add_argument(
        "--memory-rounds",
        type=int,
        default=None,
        help="memory rounds (default: use the value of --rounds)",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument(
        "--benchmark-cpus",
        default=None,
        help=(
            "CPU list used only by measured child processes, for example "
            "'8' or '6,8,10,12,14'"
        ),
    )
    parser.add_argument(
        "--worker-cpus",
        default=None,
        help="CPU list used by workers and resource monitors",
    )
    parser.add_argument(
        "--allow-smt-sharing",
        action="store_true",
        help="allow benchmark workers to use both logical CPUs of one core",
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=None,
        help="checkpoint JSON path (default: OUTPUT/benchmark_checkpoint.json)",
    )
    parser.add_argument(
        "--refresh-checkpoint", action="store_true",
        help=(
            "deprecated compatibility flag; input/output discovery now runs "
            "automatically on every startup"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="rerun rounds whose output JSON file already exists",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="disable the default one warm-up execution before each measurement",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir, output_dir = args.input.resolve(), args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = (
        args.checkpoint.resolve()
        if args.checkpoint is not None
        else output_dir / CHECKPOINT_NAME
    )
    reference_dir = input_dir / REFERENCE_DIRNAME
    time_templates = reference_dir / TIME_TEMPLATE_NAME
    memory_templates = reference_dir / MEMORY_TEMPLATE_NAME
    expert_path = reference_dir / EXPERT_DATA_NAME
    required = [time_templates, memory_templates, expert_path]
    missing_files = [str(path) for path in required if not path.is_file()]
    if missing_files:
        raise SystemExit(f"Missing benchmark input files: {missing_files}")
    if args.rounds < 1:
        raise SystemExit("--rounds must be at least 1")
    memory_rounds = args.memory_rounds if args.memory_rounds is not None else args.rounds
    if memory_rounds < 1:
        raise SystemExit("--memory-rounds must be at least 1")

    allowed_cpus = get_allowed_cpus()
    explicit_cpu_layout = (
        args.benchmark_cpus is not None or args.worker_cpus is not None
    )
    if explicit_cpu_layout and (
        args.benchmark_cpus is None or args.worker_cpus is None
    ):
        raise SystemExit(
            "--benchmark-cpus and --worker-cpus must be supplied together"
        )
    try:
        if explicit_cpu_layout:
            benchmark_cpus = parse_cpu_list(args.benchmark_cpus)
            worker_cpus = parse_cpu_list(args.worker_cpus)
            unavailable = (set(benchmark_cpus) | set(worker_cpus)) - set(allowed_cpus)
            if unavailable:
                raise ValueError(
                    f"requested CPUs are outside this scope: {sorted(unavailable)}"
                )
            validate_cpu_isolation(
                benchmark_cpus,
                worker_cpus,
                allow_smt_sharing=args.allow_smt_sharing,
            )
        else:
            benchmark_cpus, worker_cpus, default_isolated = default_cpu_layout(
                allowed_cpus
            )
            if not default_isolated:
                print(
                    "Warning: only one physical CPU core is available; the "
                    "worker and benchmark process will share it."
                )
    except ValueError as error:
        raise SystemExit(f"Invalid CPU layout: {error}") from error

    # Validate that timing, memory, and expert sources describe the same IDs.
    time_order, _ = _records_by_id(time_templates, "question_model")
    memory_order, _ = _records_by_id(memory_templates, "question_model")
    expert_order, _ = _records_by_id(expert_path, "expert")
    if time_order != memory_order or time_order != expert_order:
        if set(time_order) != set(memory_order) or set(time_order) != set(expert_order):
            raise SystemExit("Timing, memory, and reference JSONL ID sets differ")
        raise SystemExit("Timing, memory, and reference JSONL ID order differs")

    selected_models = set(args.models) if args.models else None
    models = _discover_models(input_dir, selected_models)
    model_specs = []
    desired_outputs = {}
    for model_name, answer_path in models:
        model_output_dir = output_dir / model_name
        output_prefix = model_name
        memory_paths = []
        for round_index in range(1, memory_rounds + 1):
            memory_path = model_output_dir / f"{output_prefix}_memory_round_{round_index}.json"
            memory_name = _relative_output(memory_path, output_dir)
            desired_outputs[memory_name] = memory_path
            memory_paths.append((round_index, memory_path, memory_name))
        time_paths = []
        for round_index in range(1, args.rounds + 1):
            time_path = model_output_dir / f"{output_prefix}_timing_round_{round_index}.json"
            time_name = _relative_output(time_path, output_dir)
            desired_outputs[time_name] = time_path
            time_paths.append((round_index, time_path, time_name))
        model_specs.append((
            model_name, answer_path, memory_paths, time_paths,
        ))

    checkpoint_created = not checkpoint_path.exists()
    pending = _read_checkpoint(checkpoint_path) if not checkpoint_created else set()
    discovered_missing = {
        name for name, path in desired_outputs.items()
        if not _is_complete_output(path)
    }

    pending_before = set(pending)
    if args.overwrite:
        pending.update(desired_outputs)
    else:
        # Every startup is an automatic refresh: valid same-named outputs are
        # skipped, while newly discovered or previously incomplete files are
        # added without requiring a manual checkpoint command.
        pending.update(discovered_missing)

    # A result may have been atomically written immediately before a previous
    # interruption. Trust valid outputs for the current inputs and remove their
    # stale checkpoint entries. Keep unmapped entries for temporarily absent
    # input models so they can be resumed if those inputs return.
    if not args.overwrite:
        pending = {
            name for name in pending
            if (
                name not in desired_outputs
                or not _is_complete_output(output_dir / name)
            )
        }
    added_count = len(pending - pending_before)
    if added_count or args.refresh_checkpoint:
        print(
            f"Checkpoint refresh: added {added_count} pending files; "
            f"found {len(desired_outputs) - len(discovered_missing)} complete files"
        )
    _write_checkpoint(checkpoint_path, pending)

    memory_tasks_by_round = {
        round_index: [] for round_index in range(1, memory_rounds + 1)
    }
    time_tasks_by_round = {round_index: [] for round_index in range(1, args.rounds + 1)}
    scheduled_names = set()
    for model_name, answer_path, memory_paths, time_paths in model_specs:
        for round_index, memory_path, memory_name in memory_paths:
            if memory_name not in pending:
                continue
            scheduled_names.add(memory_name)
            memory_tasks_by_round[round_index].append((
                "memory", round_index, memory_path, memory_name, model_name,
                answer_path, memory_templates, expert_path,
            ))
        for round_index, path, name in time_paths:
            if name not in pending:
                continue
            scheduled_names.add(name)
            time_tasks_by_round[round_index].append((
                "time", round_index, path, name, model_name, answer_path,
                time_templates, expert_path,
            ))

    # Interleave models by output type/round instead of letting one model fill
    # the entire worker pool first. Each task maps exactly to one checkpoint file.
    tasks = []
    for round_index in range(1, max(memory_rounds, args.rounds) + 1):
        tasks.extend(memory_tasks_by_round.get(round_index, []))
        tasks.extend(time_tasks_by_round.get(round_index, []))

    unscheduled = pending - scheduled_names
    if unscheduled:
        print(
            f"Warning: {len(unscheduled)} checkpoint entries do not match the "
            "current inputs and were retained"
        )
    if not tasks:
        print(f"No pending benchmark tasks; checkpoint entries={len(pending)}")
        return

    benchmark_core_groups = allocate_core_groups(benchmark_cpus)[:len(tasks)]
    worker_core_groups = [
        [worker_cpus[index % len(worker_cpus)]]
        for index in range(len(benchmark_core_groups))
    ]
    concurrent_execution_limit = min(
        MAX_CONCURRENT_EXECUTIONS, len(benchmark_core_groups)
    )
    execution_gate = mp.BoundedSemaphore(concurrent_execution_limit)
    task_queue, result_queue = Queue(), Queue()
    for task in tasks:
        task_queue.put(task)
    for _ in benchmark_core_groups:
        task_queue.put(None)

    print("=" * 60)
    print(f"Input: {input_dir} | Output: {output_dir}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Tasks: {len(time_order)} | Models: {[name for name, _ in models]}")
    print(
        f"Memory rounds: {memory_rounds} | Timing rounds: {args.rounds} | "
        f"Pending files: {len(pending)} | "
        f"Warmup: {'disabled' if args.no_warmup else 'enabled'}"
    )
    print(f"Scheduled files: {len(tasks)} | Workers: {len(benchmark_core_groups)} | "
          f"Concurrent execution limit: {concurrent_execution_limit}")
    print(
        f"Available CPUs: {allowed_cpus} | Worker CPUs: {worker_cpus} | "
        f"Benchmark CPUs: {benchmark_cpus}"
    )
    print(f"Per-process memory limit: "
          f"{MAX_UNIQUE_MEM_PER_PROC // 1024 // 1024}MB")
    print("=" * 60)

    workers = [Process(target=worker_main,
                       args=(worker_core_groups[index],
                             benchmark_core_groups[index], task_queue,
                             result_queue, execution_gate, args.limit,
                             not args.no_warmup))
               for index in range(len(benchmark_core_groups))]
    for worker in workers:
        worker.start()

    completed_tasks = successful_tasks = completed_files = 0
    while completed_tasks < len(tasks):
        try:
            status, target, output_name, message = result_queue.get(timeout=30)
        except Empty:
            if not any(worker.is_alive() for worker in workers):
                print("Warning: all workers exited before all tasks completed")
                break
            continue
        if status == "file_ok":
            if output_name in pending:
                pending.remove(output_name)
                _write_checkpoint(checkpoint_path, pending)
            completed_files += 1
            print(
                f"File completed [{completed_files}]: {output_name} | "
                f"checkpoint entries remaining={len(pending)}",
                flush=True,
            )
        elif status == "task_done":
            completed_tasks += 1
            successful_tasks += 1
            print(
                f"Task completed [{completed_tasks}/{len(tasks)}]: "
                f"{target} ({message})",
                flush=True,
            )
        else:
            completed_tasks += 1
            print(
                f"Task failed [{completed_tasks}/{len(tasks)}]: "
                f"{target}\n{message}",
                flush=True,
            )

    for worker in workers:
        worker.join(timeout=5)
        if worker.is_alive():
            worker.terminate()
    print(
        f"Benchmark finished: successful tasks={successful_tasks}/{completed_tasks} | "
        f"completed files={completed_files} | checkpoint entries={len(pending)}"
    )


if __name__ == "__main__":
    main()
