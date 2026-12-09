from __future__ import annotations

import atexit
import contextlib
import io
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import traceback
from pathlib import Path
from typing import List

from DOVE_API.schemas import RunResult


RESULT_PATTERN = re.compile(r"result:\s*(yes|no)", re.IGNORECASE)
TIME_PATTERN = re.compile(r"time:\s*([0-9eE.\+\-]+)", re.IGNORECASE)
MEM_PATTERN = re.compile(
    r"memory consumption:\s*([0-9eE.\+\-]+)\s*KB\s*\(current\),\s*"
    r"([0-9eE.\+\-]+)\s*KB\s*\(peak\)",
    re.IGNORECASE,
)


def parse_stdout(stdout: str) -> dict:
    result_match = RESULT_PATTERN.search(stdout)
    time_match = TIME_PATTERN.search(stdout)
    memory_match = MEM_PATTERN.search(stdout)
    return {
        "result_yes": bool(result_match and result_match.group(1).lower() == "yes"),
        "time_seconds": float(time_match.group(1)) if time_match else None,
        "memory_current_kb": float(memory_match.group(1)) if memory_match else None,
        "memory_peak_kb": float(memory_match.group(2)) if memory_match else None,
    }


_WORKER_SOURCE = r'''
import contextlib
import io
import json
import os
import sys
import traceback

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

def build_globals():
    namespace = {"__name__": "__main__", "__package__": None}
    import datetime, functools, itertools, json as json_module, math, random, re, time, tracemalloc
    namespace.update({
        "datetime": datetime,
        "functools": functools,
        "itertools": itertools,
        "json": json_module,
        "math": math,
        "random": random,
        "re": re,
        "time": time,
        "tracemalloc": tracemalloc,
    })
    for name, module_name in {
        "np": "numpy",
        "pd": "pandas",
        "torch": "torch",
        "cv2": "cv2",
        "Image": "PIL.Image",
    }.items():
        try:
            module = __import__(module_name, fromlist=[name])
            namespace[name] = module
        except Exception:
            pass
    return namespace

BASE_GLOBALS = build_globals()

def execute(code):
    stdout, stderr = io.StringIO(), io.StringIO()
    result = {"ok": True, "returncode": 0}
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            exec(compile(code, "<benchmark>", "exec"), dict(BASE_GLOBALS))
        except BaseException:
            result["ok"] = False
            result["returncode"] = 1
            traceback.print_exc()
    result.update({"stdout": stdout.getvalue(), "stderr": stderr.getvalue()})
    return result

sys.stdout.write("READY\n")
sys.stdout.flush()
for line in sys.stdin:
    request = json.loads(line)
    if request.get("cmd") == "shutdown":
        break
    sys.stdout.write(json.dumps(execute(request.get("code", ""))) + "\n")
    sys.stdout.flush()
'''


class _PersistentSandbox:
    def __init__(self, python_bin: str):
        self.python_bin = python_bin
        self._lock = threading.Lock()
        directory = tempfile.mkdtemp(prefix="dove_api_worker_")
        self.worker_file = str(Path(directory) / "worker.py")
        Path(self.worker_file).write_text(_WORKER_SOURCE, encoding="utf-8")
        self._start()

    def _start(self) -> None:
        environment = os.environ.copy()
        environment["PYTHONHASHSEED"] = "0"
        self.process = subprocess.Popen(
            [self.python_bin, self.worker_file],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=environment,
        )
        if self.process.stdout.readline().strip() != "READY":
            raise RuntimeError("Benchmark worker failed to start")

    def _restart(self) -> None:
        self.process.kill()
        self._start()

    def run(self, code: str, timeout_seconds: int) -> dict:
        with self._lock:
            try:
                self.process.stdin.write(json.dumps({"code": code}) + "\n")
                self.process.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                self._restart()
                self.process.stdin.write(json.dumps({"code": code}) + "\n")
                self.process.stdin.flush()

            response_queue = queue.Queue()
            threading.Thread(
                target=lambda: response_queue.put(self.process.stdout.readline()),
                daemon=True,
            ).start()
            try:
                line = response_queue.get(timeout=timeout_seconds)
            except queue.Empty:
                self._restart()
                return {"ok": False, "stderr": "TimeoutExpired", "timeout": True}
            if not line:
                self._restart()
                return {"ok": False, "stderr": "Worker exited", "timeout": False}
            result = json.loads(line)
            result["timeout"] = False
            return result

    def close(self) -> None:
        try:
            self.process.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
            self.process.stdin.flush()
            self.process.wait(timeout=3)
        except Exception:
            if self.process.poll() is None:
                self.process.kill()


_SANDBOX = None
_SANDBOX_LOCK = threading.Lock()


def _get_sandbox(python_bin: str) -> _PersistentSandbox:
    global _SANDBOX
    with _SANDBOX_LOCK:
        if _SANDBOX is None or _SANDBOX.python_bin != python_bin:
            if _SANDBOX is not None:
                _SANDBOX.close()
            _SANDBOX = _PersistentSandbox(python_bin)
            atexit.register(_SANDBOX.close)
        return _SANDBOX


def run_python_code(
    code: str,
    python_bin: str = sys.executable,
    timeout_seconds: int = 10,
) -> RunResult:
    if not python_bin:
        python_bin = sys.executable
    result = _get_sandbox(python_bin).run(code, timeout_seconds)
    if result.get("timeout"):
        return RunResult(ok=False, stderr=result.get("stderr", "TimeoutExpired"), timeout=True)
    parsed = parse_stdout(result.get("stdout", ""))
    return RunResult(
        ok=result.get("ok", False),
        stdout=result.get("stdout", ""),
        stderr=result.get("stderr", ""),
        returncode=result.get("returncode", 1),
        **parsed,
    )


def run_repeated(
    code: str,
    repeats: int = 5,
    python_bin: str = sys.executable,
    timeout_seconds: int = 10,
) -> List[RunResult]:
    return [
        run_python_code(code, python_bin=python_bin, timeout_seconds=timeout_seconds)
        for _ in range(repeats)
    ]
