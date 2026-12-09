from __future__ import annotations

import math
import statistics
from typing import Dict, List, Optional

from DOVE_API.schemas import BenchmarkResult, RunResult


def safe_median(values: List[float]) -> Optional[float]:               
    values = [v for v in values if v is not None]

    if not values:
        return None

    return statistics.median(values)


def safe_mean(values: List[float]) -> Optional[float]:               
    values = [v for v in values if v is not None]

    if not values:
        return None

    return statistics.mean(values)


def try_mannwhitneyu_p_value(a: List[float], b: List[float]) -> Optional[float]:                                   
    a = [x for x in a if x is not None]
    b = [x for x in b if x is not None]

    if len(a) < 2 or len(b) < 2:
        return None

    try:
        from scipy.stats import mannwhitneyu

        result = mannwhitneyu(a, b, alternative="two-sided")
        return float(result.pvalue)
    except Exception:
        return None


def aggregate_runs(answer: str, code: str, runs: List[RunResult]) -> BenchmarkResult:                   
    correct_runs = [r for r in runs if r.ok and r.result_yes]

    times = [
        r.time_seconds
        for r in correct_runs
        if r.time_seconds is not None
    ]

    peak_mems = [
        r.memory_peak_kb
        for r in correct_runs
        if r.memory_peak_kb is not None
    ]

    correct_rate = len(correct_runs) / len(runs) if runs else 0.0

    return BenchmarkResult(
        answer=answer,
        code=code,
        runs=runs,
        correct_rate=correct_rate,
        median_time=safe_median(times),
        mean_time=safe_mean(times),
        median_memory_peak_kb=safe_median(peak_mems),
        mean_memory_peak_kb=safe_mean(peak_mems),
    )


def score_candidate(                     
    candidate: BenchmarkResult,
    origin: BenchmarkResult,
    memory_weight: float = 0.2,
) -> BenchmarkResult:
    if candidate.correct_rate < 1.0:
        candidate.score = -1e9
        candidate.reason = "incorrect candidate"
        return candidate

    if candidate.median_time is None or origin.median_time is None:
        candidate.score = -1e9
        candidate.reason = "missing time metric"
        return candidate

    if candidate.median_time <= 0:
        candidate.score = -1e9
        candidate.reason = "invalid time metric"
        return candidate

    time_speedup = origin.median_time / candidate.median_time
    candidate.time_speedup_vs_origin = time_speedup

    memory_ratio = None
    if (
        candidate.median_memory_peak_kb is not None
        and origin.median_memory_peak_kb is not None
        and origin.median_memory_peak_kb > 0
    ):
        memory_ratio = candidate.median_memory_peak_kb / origin.median_memory_peak_kb
        candidate.memory_peak_ratio_vs_origin = memory_ratio

    origin_times = [
        r.time_seconds
        for r in origin.runs
        if r.ok and r.result_yes and r.time_seconds is not None
    ]

    candidate_times = [
        r.time_seconds
        for r in candidate.runs
        if r.ok and r.result_yes and r.time_seconds is not None
    ]

    candidate.p_value_time_vs_origin = try_mannwhitneyu_p_value(
        origin_times,
        candidate_times,
    )

    memory_gain = 0.0
    if memory_ratio is not None:
        memory_gain = 1.0 - memory_ratio

    candidate.score = math.log(max(time_speedup, 1e-9)) + memory_weight * memory_gain
    candidate.reason = "scored successfully"

    return candidate


def is_candidate_acceptable(                   
    candidate: BenchmarkResult,
    min_speedup: float = 1.02,
    max_memory_regression_ratio: float = 1.10,
    require_correct: bool = True,
    use_p_value: bool = False,
    p_value_alpha: float = 0.05,
) -> bool:
    if require_correct and candidate.correct_rate < 1.0:
        return False

    if candidate.time_speedup_vs_origin is None:
        return False

    if candidate.time_speedup_vs_origin < min_speedup:
        return False

    if (
        candidate.memory_peak_ratio_vs_origin is not None
        and candidate.memory_peak_ratio_vs_origin > max_memory_regression_ratio
    ):
        return False

    if use_p_value:
        if candidate.p_value_time_vs_origin is None:
            return False

        if candidate.p_value_time_vs_origin > p_value_alpha:
            return False

    return True


def compute_reports_score(reports: List[Dict]) -> Dict[str, float]:                   
    if not reports:
        return {
            "score": 0.0,
            "optimization_rate": 0.0,
            "correct_rate": 0.0,
            "avg_speedup": 1.0,
            "regression_rate": 1.0,
            "sample_count": 0.0,
        }

    optimized_count = 0
    correct_count = 0
    regression_count = 0
    speedups = []

    for report in reports:
        best = report.get("best", {})

        if report.get("optimized"):
            optimized_count += 1

        if best.get("correct_rate", 0.0) >= 1.0:
            correct_count += 1

        speedup = best.get("time_speedup_vs_origin")

        if speedup is not None:
            speedups.append(float(speedup))

            if speedup < 1.0:
                regression_count += 1

    n = len(reports)
    optimization_rate = optimized_count / n
    correct_rate = correct_count / n
    regression_rate = regression_count / n
    avg_speedup = sum(speedups) / len(speedups) if speedups else 1.0

    score = (
        1.0 * optimization_rate
        + 0.5 * max(0.0, avg_speedup - 1.0)
        + 0.3 * correct_rate
        - 1.0 * regression_rate
    )

    return {
        "score": float(score),
        "optimization_rate": float(optimization_rate),
        "correct_rate": float(correct_rate),
        "avg_speedup": float(avg_speedup),
        "regression_rate": float(regression_rate),
        "sample_count": float(n),
    }
