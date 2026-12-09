"""CPU placement, resource monitoring, and isolated code execution."""
from __future__ import annotations

import multiprocessing as mp
import os
import re
import sys
import tempfile
import time
import traceback
from io import StringIO
from multiprocessing import Process, Queue
from pathlib import Path
from queue import Empty

from threadpoolctl import threadpool_limits

from benchmark_compat import PRELOADED_GLOBALS, install_compat_modules
from benchmark_config import (
    CORES_PER_SANDBOX,
    ENABLE_AFFINITY,
    GLOBAL_MEM_GATE_PCT,
    GLOBAL_MEM_KILL_PCT,
    MAX_CONCURRENT_EXECUTIONS,
    MAX_UNIQUE_MEM_PER_PROC,
    MAX_WORKERS_CAP,
    MEM_POLL_INTERVAL,
)


try:
    mp.set_start_method("fork", force=True)
except RuntimeError:
    pass

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False
    print("Warning: psutil is unavailable; memory limits are disabled.", file=sys.stderr)


def get_allowed_cpus() -> list[int]:
    try:
        return sorted(os.sched_getaffinity(0))
    except AttributeError:
        return list(range(os.cpu_count() or 4))


def set_affinity(core_ids, strict: bool = False) -> None:
    if not ENABLE_AFFINITY or not core_ids:
        return
    try:
        os.sched_setaffinity(0, set(core_ids))
        return
    except (AttributeError, OSError) as error:
        if HAS_PSUTIL:
            try:
                psutil.Process().cpu_affinity(list(core_ids))
                return
            except Exception as fallback_error:
                if strict:
                    raise RuntimeError(
                        f"cannot bind PID {os.getpid()} to CPUs {core_ids}"
                    ) from fallback_error
        if strict:
            raise RuntimeError(
                f"cannot bind PID {os.getpid()} to CPUs {core_ids}"
            ) from error


def limit_threads(count: int) -> None:
    count = max(1, count)
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = str(count)


def allocate_core_groups(cpus: list[int]) -> list[list[int]]:
    count = min(len(cpus) // CORES_PER_SANDBOX, MAX_WORKERS_CAP)
    return [cpus[i * CORES_PER_SANDBOX:(i + 1) * CORES_PER_SANDBOX]
            for i in range(max(1, count))]


def parse_cpu_list(value: str) -> list[int]:
    """Parse Linux CPU-list syntax such as ``0-3,8,10-12``."""

    cpus = set()
    for raw_part in value.split(","):
        part = raw_part.strip()
        if not part:
            raise ValueError(f"invalid empty CPU-list component in {value!r}")
        if "-" in part:
            fields = part.split("-")
            if len(fields) != 2:
                raise ValueError(f"invalid CPU range {part!r}")
            start, end = (int(field) for field in fields)
            if start < 0 or end < start:
                raise ValueError(f"invalid CPU range {part!r}")
            cpus.update(range(start, end + 1))
        else:
            cpu = int(part)
            if cpu < 0:
                raise ValueError(f"invalid CPU number {part!r}")
            cpus.add(cpu)
    if not cpus:
        raise ValueError("CPU list cannot be empty")
    return sorted(cpus)


def _thread_siblings(cpu: int) -> set[int]:
    path = Path(
        f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
    )
    try:
        return set(parse_cpu_list(path.read_text(encoding="ascii").strip()))
    except (OSError, ValueError):
        return {cpu}


def validate_cpu_isolation(
    benchmark_cpus: list[int],
    worker_cpus: list[int],
    allow_smt_sharing: bool = False,
) -> None:
    """Reject benchmark layouts that share a physical core with each other/workers."""

    benchmark_set, worker_set = set(benchmark_cpus), set(worker_cpus)
    overlap = benchmark_set & worker_set
    if overlap:
        raise ValueError(f"benchmark and worker CPUs overlap: {sorted(overlap)}")

    for cpu in benchmark_cpus:
        siblings = _thread_siblings(cpu)
        other_benchmarks = (siblings & benchmark_set) - {cpu}
        if other_benchmarks and not allow_smt_sharing:
            raise ValueError(
                f"benchmark CPU {cpu} shares a physical core with benchmark "
                f"CPU(s) {sorted(other_benchmarks)}"
            )
        sibling_workers = siblings & worker_set
        if sibling_workers:
            raise ValueError(
                f"benchmark CPU {cpu} shares a physical core with worker "
                f"CPU(s) {sorted(sibling_workers)}"
            )


def default_cpu_layout(allowed_cpus: list[int]) -> tuple[list[int], list[int], bool]:
    benchmark_cpu = allowed_cpus[0]
    benchmark_siblings = _thread_siblings(benchmark_cpu)
    for worker_cpu in allowed_cpus[1:]:
        if worker_cpu not in benchmark_siblings:
            return [benchmark_cpu], [worker_cpu], True
    return [benchmark_cpu], [benchmark_cpu], False


def _process_tree_unique_memory(process) -> int:
    total = 0
    try:
        processes = [process, *process.children(recursive=True)]
        for item in processes:
            try:
                info = item.memory_full_info()
                total += getattr(info, "uss", info.rss)
            except psutil.Error:
                pass
    except psutil.Error:
        pass
    return total


def _kill_process_tree(process: Process) -> None:
    if HAS_PSUTIL and process.pid:
        try:
            parent = psutil.Process(process.pid)
            for child in parent.children(recursive=True):
                try:
                    child.kill()
                except psutil.Error:
                    pass
        except psutil.Error:
            pass
    if process.is_alive():
        process.terminate()
        process.join(timeout=2)
    if process.is_alive():
        process.kill()
        process.join()


def _wait_for_memory(timeout: int) -> bool:
    if not HAS_PSUTIL:
        return True
    start = time.time()
    while psutil.virtual_memory().percent > GLOBAL_MEM_GATE_PCT:
        if time.time() - start > timeout:
            return False
        time.sleep(0.5)
    return True


def _exec_in_fresh_context(code: str) -> None:
    """Execute one program with fresh globals and an isolated working directory."""

    with tempfile.TemporaryDirectory(prefix="runner_benchmark_") as directory:
        old_cwd = os.getcwd()
        os.chdir(directory)
        try:
            namespace = dict(PRELOADED_GLOBALS)
            namespace["__runner_benchmark_clock"] = time
            exec(code, namespace, namespace)
        finally:
            os.chdir(old_cwd)


def _run_code_in_process(
    code: str,
    result_queue: Queue,
    warmup: bool,
    benchmark_core_ids,
) -> None:
    try:
        set_affinity(benchmark_core_ids, strict=True)
    except Exception:
        result_queue.put(("", traceback.format_exc()))
        return
    install_compat_modules()
    old_stdout, old_stderr = sys.stdout, sys.stderr
    thread_limit = max(1, len(benchmark_core_ids or []))
    with threadpool_limits(limits=thread_limit):
        if warmup:
            sys.stdout, sys.stderr = StringIO(), StringIO()
            try:
                _exec_in_fresh_context(code)
            except BaseException:
                pass

        sys.stdout, sys.stderr = StringIO(), StringIO()
        try:
            _exec_in_fresh_context(code)
        except MemoryError:
            sys.stderr.write("MemoryError: code allocation failed\n")
        except BaseException:
            traceback.print_exc(file=sys.stderr)
    output, error = sys.stdout.getvalue(), sys.stderr.getvalue()
    sys.stdout, sys.stderr = old_stdout, old_stderr
    try:
        result_queue.put((output, error))
    except Exception:
        pass


def execute_code(
    code: str,
    timeout: int,
    execution_gate,
    warmup: bool = True,
    benchmark_core_ids=None,
) -> str:
    if not code or not code.strip():
        return "Error:\nempty code"
    if not _wait_for_memory(timeout):
        return "Error:\nMemoryError: timed out while waiting for available memory"

    with execution_gate:
        queue = Queue()
        process = Process(
            target=_run_code_in_process,
            args=(code, queue, warmup, benchmark_core_ids),
        )
        process.start()
        monitored = None
        if HAS_PSUTIL:
            try:
                monitored = psutil.Process(process.pid)
            except psutil.Error:
                pass
        start = time.time()
        effective_timeout = timeout * (2 if warmup else 1)
        kill_reason = None
        while process.is_alive():
            if time.time() - start > effective_timeout:
                kill_reason = (
                    f"TimeoutError: execution exceeded {effective_timeout} seconds "
                    f"(warmup={'enabled' if warmup else 'disabled'})"
                )
                break
            if HAS_PSUTIL and monitored is not None:
                unique_memory = _process_tree_unique_memory(monitored)
                if unique_memory > MAX_UNIQUE_MEM_PER_PROC:
                    kill_reason = ("MemoryError: process memory limit exceeded "
                                   f"({unique_memory // 1024 // 1024}MB > "
                                   f"{MAX_UNIQUE_MEM_PER_PROC // 1024 // 1024}MB)")
                    break
                if psutil.virtual_memory().percent > GLOBAL_MEM_KILL_PCT:
                    kill_reason = "MemoryError: system memory limit exceeded"
                    break
            time.sleep(MEM_POLL_INTERVAL)

        if kill_reason:
            _kill_process_tree(process)
            return f"Error:\n{kill_reason}"
        process.join(timeout=3)
        try:
            output, error = queue.get(timeout=2)
        except Empty:
            return "Error:\nno output captured"

    parts = []
    if output.strip():
        parts.append("Output:\n" + output.strip())
    if error.strip():
        parts.append("Error:\n" + error.strip())
    return "\n".join(parts) if parts else "No output"


def is_standard_valid(output: str) -> bool:
    return bool(re.search(r"(?:^|\n)result:\s*yes\b", output or "", re.I))
