#!/usr/bin/env python3
"""Summarize repeated benchmark measurements with paired statistical tests."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DEFAULT_INPUT_DIR = PROJECT_DIR / "outputs"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "reports"
RUN_FILE_PATTERN = "*_timing_round_*.json"
RUN_FILE_REGEX = re.compile(r"^(?P<model>.+)_timing_round_(?P<round>\d+)$")
MEMORY_FILE_REGEX = re.compile(r"^(?P<model>.+)_memory_round_(?P<round>\d+)$")
NUMBER_PATTERN = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
TIME_REGEX = re.compile(rf"\btime\s*:\s*({NUMBER_PATTERN})(?![\w.])", re.IGNORECASE)
MEMORY_REGEX = re.compile(
    rf"memory\s+consumption\s*:\s*({NUMBER_PATTERN})\s*KB\s*"
    rf"\(\s*current\s*\)\s*,\s*({NUMBER_PATTERN})\s*KB\s*"
    rf"\(\s*peak\s*\)",
    re.IGNORECASE,
)
SUCCESS_REGEX = re.compile(r"Output\s*:\s*result\s*:\s*yes\b", re.IGNORECASE)


@dataclass(frozen=True)
class Settings:
    alpha: float
    min_samples: int
    remove_upper_outliers: bool
    mad_threshold: float
    fallback_ratio: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select the most accurate timing round for each model and summarize "
            "paired timing and peak-memory measurements."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Benchmark output directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for per-model summary reports.",
    )
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--min-samples", type=int, default=20)
    parser.add_argument("--mad-threshold", type=float, default=3.5)
    parser.add_argument("--fallback-ratio", type=float, default=10.0)
    parser.add_argument("--keep-outliers", action="store_true")
    return parser.parse_args()


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        converted = float(value)
        return converted if math.isfinite(converted) else None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(json_ready(value), ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_json_array(path: Path) -> list[dict[str, Any]]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read {path}: {error}") from error
    if not isinstance(value, list):
        raise ValueError(f"{path}: expected a JSON array")
    return [record for record in value if isinstance(record, dict)]


def parse_run_filename(path: Path) -> tuple[str, int] | None:
    match = RUN_FILE_REGEX.fullmatch(path.stem)
    if match is None:
        return None
    return match.group("model"), int(match.group("round"))


def parse_memory_filename(path: Path) -> tuple[str, int] | None:
    match = MEMORY_FILE_REGEX.fullmatch(path.stem)
    if match is None:
        return None
    return match.group("model"), int(match.group("round"))


def discover_runs(input_dir: Path) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(input_dir.rglob(RUN_FILE_PATTERN)):
        parsed = parse_run_filename(path)
        if path.is_file() and parsed is not None:
            groups[parsed[0]].append(path)
    for paths in groups.values():
        paths.sort(key=lambda path: parse_run_filename(path)[1])
    return dict(groups)


def extract_metrics(text: Any) -> dict[str, float]:
    if not isinstance(text, str):
        return {}
    metrics: dict[str, float] = {}
    time_matches = list(TIME_REGEX.finditer(text))
    if time_matches:
        metrics["time"] = float(time_matches[-1].group(1))
    memory_match = MEMORY_REGEX.search(text)
    if memory_match:
        metrics["current_memory"] = float(memory_match.group(1))
        metrics["peak"] = float(memory_match.group(2))
    return {
        key: value
        for key, value in metrics.items()
        if math.isfinite(value) and value >= 0
    }


def is_successful(text: Any) -> bool:
    return isinstance(text, str) and SUCCESS_REGEX.search(text) is not None


def result_text(record: dict[str, Any], kind: str) -> Any:
    if kind == "reference":
        return record.get("reference_result", record.get("standard_result"))
    return record.get("model_result", record.get("LLM_run"))


def record_id(record: dict[str, Any]) -> str | None:
    value = record.get("id")
    return None if value is None else str(value)


def round_summary(path: Path) -> dict[str, Any]:
    records = [
        record for record in load_json_array(path) if record_id(record) is not None
    ]
    correct_ids = {
        record_id(record)
        for record in records
        if is_successful(result_text(record, "model"))
    }
    paired_count = 0
    for record in records:
        reference = extract_metrics(result_text(record, "reference")).get("time")
        candidate = extract_metrics(result_text(record, "model")).get("time")
        if reference is not None and candidate is not None:
            paired_count += 1
    parsed = parse_run_filename(path)
    return {
        "path": path,
        "round": parsed[1],
        "records": records,
        "correct_ids": correct_ids,
        "paired_count": paired_count,
    }


def select_best_round(
    paths: list[Path],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    summaries = [round_summary(path) for path in paths]
    best = max(
        summaries,
        key=lambda item: (
            len(item["correct_ids"]),
            item["paired_count"],
            -item["round"],
        ),
    )
    return best, summaries


def append_pairs(
    records: list[dict[str, Any]],
    selected_ids: set[str],
    metric: str,
    destination: dict[str, list[tuple[float, float]]],
) -> None:
    for record in records:
        item_id = record_id(record)
        if item_id not in selected_ids:
            continue
        reference = extract_metrics(result_text(record, "reference")).get(metric)
        candidate = extract_metrics(result_text(record, "model")).get(metric)
        if reference is None or candidate is None:
            continue
        destination[item_id].append((reference, candidate))


def discover_memory_runs(
    model_name: str, timing_summaries: list[dict[str, Any]]
) -> list[Path]:
    parent_dirs = {summary["path"].parent for summary in timing_summaries}
    if len(parent_dirs) != 1:
        return []
    paths = []
    for path in next(iter(parent_dirs)).glob(f"{model_name}_memory_round_*.json"):
        parsed = parse_memory_filename(path)
        if path.is_file() and parsed is not None and parsed[0] == model_name:
            paths.append(path)
    return sorted(paths, key=lambda path: parse_memory_filename(path)[1])


def collect_pairs(
    model_name: str,
    timing_summaries: list[dict[str, Any]],
    selected_ids: set[str],
    memory_paths: list[Path],
) -> dict[str, dict[str, list[tuple[float, float]]]]:
    pairs = {
        "time": defaultdict(list),
        "peak": defaultdict(list),
    }
    for summary in timing_summaries:
        append_pairs(summary["records"], selected_ids, "time", pairs["time"])
    for memory_path in memory_paths:
        append_pairs(
            load_json_array(memory_path), selected_ids, "peak", pairs["peak"]
        )
    if not memory_paths:
        print(f"Warning: memory measurement rounds not found for {model_name}")
    return pairs


def upper_outlier_mask(
    values: np.ndarray, mad_threshold: float, fallback_ratio: float
) -> np.ndarray:
    if len(values) < 3:
        return np.ones(len(values), dtype=bool)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    if mad > 0:
        modified_z = 0.6745 * (values - median) / mad
        return modified_z <= mad_threshold
    if median > 0:
        return values <= median * fallback_ratio
    return np.ones(len(values), dtype=bool)


def prepare_pairs(
    pairs: list[tuple[float, float]], settings: Settings
) -> tuple[np.ndarray, np.ndarray]:
    if not pairs:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    values = np.asarray(pairs, dtype=float)
    reference, candidate = values[:, 0], values[:, 1]
    valid = np.isfinite(reference) & np.isfinite(candidate) & (reference >= 0) & (candidate >= 0)
    reference, candidate = reference[valid], candidate[valid]
    if settings.remove_upper_outliers:
        mask = upper_outlier_mask(
            reference, settings.mad_threshold, settings.fallback_ratio
        ) & upper_outlier_mask(candidate, settings.mad_threshold, settings.fallback_ratio)
        reference, candidate = reference[mask], candidate[mask]
    return reference, candidate


def rank_biserial(reference: np.ndarray, candidate: np.ndarray) -> float:
    differences = candidate - reference
    differences = differences[differences != 0]
    if len(differences) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(differences))
    positive = float(ranks[differences > 0].sum())
    negative = float(ranks[differences < 0].sum())
    return (positive - negative) / (positive + negative)


def task_statistics(
    item_id: str, pairs: list[tuple[float, float]], settings: Settings
) -> dict[str, Any]:
    reference, candidate = prepare_pairs(pairs, settings)
    result: dict[str, Any] = {
        "id": item_id,
        "sample_count": len(reference),
        "tested": False,
        "p_value": None,
        "adjusted_p_value": None,
        "reference_median": None,
        "candidate_median": None,
        "median_ratio": None,
        "rank_biserial": None,
    }
    if len(reference) == 0:
        return result
    reference_median = float(np.median(reference))
    candidate_median = float(np.median(candidate))
    result.update(
        reference_median=reference_median,
        candidate_median=candidate_median,
        median_ratio=(
            candidate_median / reference_median if reference_median > 0 else None
        ),
        rank_biserial=rank_biserial(reference, candidate),
    )
    if len(reference) < settings.min_samples:
        return result
    if np.allclose(reference, candidate, rtol=0, atol=0):
        p_value = 1.0
    else:
        p_value = float(
            stats.wilcoxon(candidate, reference, alternative="two-sided").pvalue
        )
    result.update(tested=True, p_value=p_value)
    return result


def apply_bh(results: list[dict[str, Any]]) -> None:
    tested = [result for result in results if result["p_value"] is not None]
    if not tested:
        return
    ordered = sorted(enumerate(tested), key=lambda item: item[1]["p_value"])
    adjusted = [1.0] * len(ordered)
    running = 1.0
    for position in range(len(ordered) - 1, -1, -1):
        rank = position + 1
        value = ordered[position][1]["p_value"] * len(ordered) / rank
        running = min(running, value)
        adjusted[position] = min(1.0, running)
    for (_, result), value in zip(ordered, adjusted):
        result["adjusted_p_value"] = value


def percentage(count: int, denominator: int) -> float | None:
    return count / denominator * 100.0 if denominator > 0 else None


def geometric_mean(values: list[float]) -> float | None:
    valid = [value for value in values if value is not None and value > 0]
    return float(np.exp(np.mean(np.log(valid)))) if valid else None


def directional_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    ratios = [result["median_ratio"] for result in results if result["median_ratio"]]
    return {
        "median_pair_count": len(results),
        "mean_reference_median": (
            float(np.mean([result["reference_median"] for result in results]))
            if results
            else None
        ),
        "mean_candidate_median": (
            float(np.mean([result["candidate_median"] for result in results]))
            if results
            else None
        ),
        "mean_median_difference": (
            float(
                np.mean(
                    [
                        result["candidate_median"] - result["reference_median"]
                        for result in results
                    ]
                )
            )
            if results
            else None
        ),
        "ratio_task_count": len(ratios),
        "geometric_mean_median_ratio": geometric_mean(ratios),
    }


def summarize_metric(
    results: list[dict[str, Any]], denominator: int, settings: Settings
) -> dict[str, Any]:
    tested = [result for result in results if result["tested"]]
    significant = [
        result
        for result in tested
        if result["adjusted_p_value"] is not None
        and result["adjusted_p_value"] < settings.alpha
    ]
    larger = [
        result
        for result in significant
        if result["candidate_median"] > result["reference_median"]
    ]
    smaller = [
        result
        for result in significant
        if result["candidate_median"] < result["reference_median"]
    ]
    ratios = [result["median_ratio"] for result in tested if result["median_ratio"]]
    effects = [result["rank_biserial"] for result in tested]
    larger_summary = directional_summary(larger)
    smaller_summary = directional_summary(smaller)
    return {
        "tested_task_count": len(tested),
        "tested_percentage": percentage(len(tested), denominator),
        "skipped_task_count": len(results) - len(tested),
        "skipped_percentage": percentage(len(results) - len(tested), denominator),
        "significant_task_count": len(significant),
        "significant_percentage": percentage(len(significant), denominator),
        "significantly_larger_count": len(larger),
        "significantly_larger_percentage": percentage(len(larger), denominator),
        "significantly_larger_median_pair_count": larger_summary["median_pair_count"],
        "significantly_larger_mean_standard_median": larger_summary["mean_reference_median"],
        "significantly_larger_mean_llm_median": larger_summary["mean_candidate_median"],
        "significantly_larger_mean_median_difference": larger_summary["mean_median_difference"],
        "significantly_larger_ratio_task_count": larger_summary["ratio_task_count"],
        "significantly_larger_geometric_mean_median_ratio": larger_summary["geometric_mean_median_ratio"],
        "significantly_smaller_count": len(smaller),
        "significantly_smaller_percentage": percentage(len(smaller), denominator),
        "significantly_smaller_median_pair_count": smaller_summary["median_pair_count"],
        "significantly_smaller_mean_standard_median": smaller_summary["mean_reference_median"],
        "significantly_smaller_mean_llm_median": smaller_summary["mean_candidate_median"],
        "significantly_smaller_mean_median_difference": smaller_summary["mean_median_difference"],
        "significantly_smaller_ratio_task_count": smaller_summary["ratio_task_count"],
        "significantly_smaller_geometric_mean_median_ratio": smaller_summary["geometric_mean_median_ratio"],
        "ratio_task_count": len(ratios),
        "geometric_mean_median_ratio": geometric_mean(ratios),
        "median_of_median_ratios": float(np.median(ratios)) if ratios else None,
        "mean_rank_biserial": float(np.mean(effects)) if effects else None,
        "median_rank_biserial": float(np.median(effects)) if effects else None,
    }


def process_model(
    model_name: str,
    paths: list[Path],
    output_dir: Path,
    settings: Settings,
) -> Path:
    best, summaries = select_best_round(paths)
    inferred_ids = {
        record_id(record)
        for summary in summaries
        for record in summary["records"]
        if record_id(record) is not None
    }
    task_ids = inferred_ids
    selected_ids = set(best["correct_ids"])
    memory_paths = discover_memory_runs(model_name, summaries)
    pairs = collect_pairs(
        model_name, summaries, selected_ids, memory_paths
    )
    metric_results: dict[str, list[dict[str, Any]]] = {}
    for metric in ("time", "peak"):
        results = [
            task_statistics(item_id, pairs[metric].get(item_id, []), settings)
            for item_id in sorted(selected_ids)
        ]
        apply_bh(results)
        metric_results[metric] = results
    denominator = len(task_ids)
    report = {
        "model": model_name,
        "selection": {
            "timing_round": best["round"],
            "timing_file": best["path"].name,
            "available_timing_rounds": len(paths),
            "available_memory_rounds": len(memory_paths),
        },
        "settings": {
            "alpha": settings.alpha,
            "min_samples": settings.min_samples,
            "benjamini_hochberg_correction": True,
            "upper_outlier_filter": settings.remove_upper_outliers,
        },
        "summary": {
            "correctness": {
                "total_task_count": denominator,
                "valid_task_count": len(selected_ids),
                "invalid_or_missing_task_count": denominator - len(selected_ids),
                "correctness_percentage": percentage(len(selected_ids), denominator),
            },
            "time": summarize_metric(metric_results["time"], denominator, settings),
            "peak": summarize_metric(metric_results["peak"], denominator, settings),
        },
    }
    report_path = output_dir / model_name / "summary_report.json"
    write_json(report_path, report)
    print(
        f"{model_name}: selected round {best['round']}, "
        f"correct tasks={len(selected_ids)}/{denominator}, report={report_path}"
    )
    return report_path


def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not input_dir.is_dir():
        print(f"Error: input directory does not exist: {input_dir}")
        return 1
    if not 0 < args.alpha < 1:
        print("Error: --alpha must be between 0 and 1")
        return 1
    if args.min_samples < 1:
        print("Error: --min-samples must be positive")
        return 1
    try:
        groups = discover_runs(input_dir)
    except ValueError as error:
        print(f"Error: {error}")
        return 1
    if not groups:
        print(f"Error: no timing result files found in {input_dir}")
        return 1
    settings = Settings(
        alpha=args.alpha,
        min_samples=args.min_samples,
        remove_upper_outliers=not args.keep_outliers,
        mad_threshold=args.mad_threshold,
        fallback_ratio=args.fallback_ratio,
    )
    failures = 0
    for model_name, paths in sorted(groups.items()):
        try:
            process_model(model_name, paths, output_dir, settings)
        except Exception as error:
            failures += 1
            print(f"Error: failed to process {model_name}: {type(error).__name__}: {error}")
    print(f"Analysis complete: models={len(groups)}, failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
