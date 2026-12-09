"""Paired benchmark rounds and worker process entry point."""
from __future__ import annotations

import os
import traceback

from benchmark_config import TIMEOUT
from benchmark_execution import (
    execute_code,
    is_standard_valid,
    limit_threads,
    set_affinity,
)
from benchmark_io import _load_joined_records, _replace_answer, _write_json_atomic


def _run_answer_pair(
    template,
    record_id,
    expert,
    llm_answer,
    execution_gate,
    standard_first: bool,
    warmup: bool,
    benchmark_core_ids,
):
    standard_code = _replace_answer(template, expert)
    llm_code = (
        None if llm_answer is None else _replace_answer(template, llm_answer)
    )

    def run_standard():
        return execute_code(
            standard_code, TIMEOUT, execution_gate, warmup=warmup,
            benchmark_core_ids=benchmark_core_ids,
        )

    def run_llm():
        if llm_code is None:
            return f"Error:\nmissing LLM_answer for id {record_id}"
        return execute_code(
            llm_code, TIMEOUT, execution_gate, warmup=warmup,
            benchmark_core_ids=benchmark_core_ids,
        )

    if standard_first:
        standard_run, llm_run = run_standard(), run_llm()
    else:
        llm_run, standard_run = run_llm(), run_standard()
    return standard_run, llm_run


def process_memory_round(
    joined_records,
    model_name: str,
    round_index: int,
    tag: str,
    execution_gate,
    warmup: bool,
    benchmark_core_ids,
    limit: int | None = None,
) -> list[dict]:
    if limit is not None:
        joined_records = joined_records[:limit]
    results = []
    standard_first = round_index % 2 == 1
    for index, (record_id, template, expert, llm_answer) in enumerate(joined_records, 1):
        standard_run, llm_run = _run_answer_pair(
            template, record_id, expert, llm_answer, execution_gate,
            standard_first, warmup, benchmark_core_ids,
        )
        results.append({
            "id": record_id,
            "model": model_name,
            "test_type": "memory",
            "round": round_index,
            "standard_result": standard_run,
            "LLM_run": llm_run,
        })
        print(f"  {tag}[memory {round_index}]({index}/{len(joined_records)}) "
              f"id={record_id} "
              f"std={'✓' if is_standard_valid(standard_run) else '⚠'} "
              f"llm={'✓' if is_standard_valid(llm_run) else '✗'}", flush=True)
    return results


def process_time_round(
    joined_records,
    model_name: str,
    round_index: int,
    tag: str,
    execution_gate,
    warmup: bool,
    benchmark_core_ids,
    limit: int | None = None,
) -> list[dict]:
    if limit is not None:
        joined_records = joined_records[:limit]
    results = []
    standard_first = round_index % 2 == 1
    for index, (record_id, template, expert, llm_answer) in enumerate(joined_records, 1):
        standard_run, llm_run = _run_answer_pair(
            template, record_id, expert, llm_answer, execution_gate,
            standard_first, warmup, benchmark_core_ids,
        )
        results.append({
            "id": record_id,
            "model": model_name,
            "test_type": "time",
            "round": round_index,
            "standard_result": standard_run,
            "LLM_run": llm_run,
        })
        print(f"  {tag}[time {round_index}]({index}/{len(joined_records)}) "
              f"id={record_id} "
              f"std={'✓' if is_standard_valid(standard_run) else '⚠'} "
              f"llm={'✓' if is_standard_valid(llm_run) else '✗'}", flush=True)
    return results


def worker_main(
    worker_core_ids, benchmark_core_ids, task_queue, result_queue,
    execution_gate, limit, warmup,
) -> None:
    set_affinity(worker_core_ids, strict=True)
    limit_threads(len(benchmark_core_ids))
    worker_affinity = sorted(worker_core_ids) if worker_core_ids else "all"
    benchmark_affinity = (
        sorted(benchmark_core_ids) if benchmark_core_ids else "inherited"
    )
    print(
        f"Worker PID {os.getpid()}: worker CPUs={worker_affinity}, "
        f"benchmark CPUs={benchmark_affinity}",
        flush=True,
    )
    record_cache = {}
    while True:
        task = task_queue.get()
        if task is None:
            return
        (test_type, round_index, target, output_name, model_name, answer_path,
         template_path, expert_path) = task
        try:
            cache_key = (test_type, answer_path, template_path, expert_path)
            if cache_key not in record_cache:
                record_cache[cache_key] = _load_joined_records(
                    template_path, expert_path, answer_path, test_type
                )
            records, missing_count = record_cache[cache_key]
            tag = (
                f"[PID{os.getpid()}|worker{worker_affinity}|"
                f"bench{benchmark_affinity}|{model_name}] "
            )

            if test_type == "memory":
                result = process_memory_round(
                    records, model_name, round_index, tag, execution_gate, warmup,
                    benchmark_core_ids, limit,
                )
            else:
                result = process_time_round(
                    records, model_name, round_index, tag,
                    execution_gate, warmup, benchmark_core_ids, limit,
                )
            _write_json_atomic(target, result)
            result_queue.put(("file_ok", model_name, output_name, None))
            result_queue.put((
                "task_done",
                model_name,
                None,
                f"{test_type}"
                + (f" round={round_index}" if round_index is not None else "")
                + f", missing_llm_answers={missing_count}",
            ))
        except Exception:
            result_queue.put(("task_error", model_name, None, traceback.format_exc()))
