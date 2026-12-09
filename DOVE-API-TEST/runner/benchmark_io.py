"""Benchmark input discovery, template rendering, and checkpoint I/O."""
from __future__ import annotations

import json
from pathlib import Path

from benchmark_config import (
    ANSWER_MARKER,
    CHECKPOINT_NAME,
    EXPERT_DATA_NAME,
    MEMORY_TEMPLATE_NAME,
    REFERENCE_DIRNAME,
    TIME_BENCHMARK_ENDS,
    TIME_BENCHMARK_STARTS,
    TIME_TEMPLATE_NAME,
)


def _read_jsonl(path: Path) -> list[dict]:
    """Read one-object-per-line JSON, normalizing neither IDs nor fields."""

    records = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{line_number}: record is not an object")
            records.append(item)
    return records


def _records_by_id(path: Path, value_field: str) -> tuple[list[str], dict[str, str]]:
    """Return stable source order and an ID-keyed value mapping."""

    order = []
    mapping = {}
    for line_number, item in enumerate(_read_jsonl(path), start=1):
        record_id = item.get("id")
        value = item.get(value_field)
        if record_id is None or not isinstance(value, str):
            raise ValueError(
                f"{path}:{line_number}: expected fields 'id' and {value_field!r}"
            )
        key = str(record_id)
        if key in mapping:
            raise ValueError(f"{path}:{line_number}: duplicate id {key}")
        order.append(key)
        mapping[key] = value
    return order, mapping


def _replace_answer(template: str, answer: str) -> str:
    """Replace one answer marker while preserving standalone-line indentation."""

    if template.count(ANSWER_MARKER) != 1:
        raise ValueError(
            f"template must contain exactly one {ANSWER_MARKER}; "
            f"found {template.count(ANSWER_MARKER)}"
        )
    rendered = []
    for line in template.splitlines(keepends=True):
        if line.strip() == ANSWER_MARKER:
            indent = line[: len(line) - len(line.lstrip())]
            newline = "\n" if line.endswith("\n") else ""
            rendered.append(indent + answer.replace("\n", "\n" + indent) + newline)
        else:
            rendered.append(line.replace(ANSWER_MARKER, answer))
    return "".join(rendered)


def _instrument_time_template(template: str) -> str:
    """Turn the timing template markers into a measured ``time:`` output."""

    start_count = end_count = 0
    rendered = []
    for line in template.splitlines(keepends=True):
        stripped = line.strip()
        indent = line[: len(line) - len(line.lstrip())]
        newline = "\n" if line.endswith("\n") else ""
        if stripped in TIME_BENCHMARK_STARTS:
            start_count += 1
            rendered.append(
                indent
                + "__runner_benchmark_t0 = __runner_benchmark_clock.perf_counter()"
                + newline
            )
        elif stripped in TIME_BENCHMARK_ENDS:
            end_count += 1
            rendered.append(
                indent
                + "__runner_benchmark_elapsed = "
                + "__runner_benchmark_clock.perf_counter() - __runner_benchmark_t0"
                + newline
            )
        else:
            rendered.append(line)
    if start_count != 1 or end_count != 1:
        raise ValueError(
            "timing template must contain exactly one benchmark marker pair; "
            f"found start={start_count}, end={end_count}"
        )
    result = "".join(rendered)
    if not result.endswith("\n"):
        result += "\n"
    # Keep ``result:`` first so the existing output analyzer can continue to
    # recognize ``Output:\nresult: yes`` before parsing the timing metric.
    result += 'print(f"time: {__runner_benchmark_elapsed}")\n'
    return result


def _find_model_answer_file(model_dir: Path) -> Path:
    """Find the JSONL answer file associated with a model directory."""

    preferred = model_dir / f"{model_dir.name}.jsonl"
    if preferred.is_file():
        return preferred
    candidates = sorted(model_dir.glob("*.jsonl"))
    if len(candidates) != 1:
        raise ValueError(
            f"{model_dir}: expected one model answer JSONL file, found "
            f"{[path.name for path in candidates]}"
        )
    return candidates[0]


def _discover_models(input_dir: Path, selected_models: set[str] | None) -> list[tuple[str, Path]]:
    models = []
    for model_dir in sorted(path for path in input_dir.iterdir() if path.is_dir()):
        if model_dir.name == REFERENCE_DIRNAME:
            continue
        if selected_models is not None and model_dir.name not in selected_models:
            continue
        models.append((model_dir.name, _find_model_answer_file(model_dir)))
    if not models:
        raise ValueError(f"no model answer directories found in {input_dir}")
    return models


def _load_joined_records(
    template_path: Path,
    expert_path: Path,
    answer_path: Path,
    test_type: str,
) -> tuple[list[tuple[str, str, str, str | None]], int]:
    order, templates = _records_by_id(template_path, "question_model")
    expert_order, experts = _records_by_id(expert_path, "expert")
    _, answers = _records_by_id(answer_path, "LLM_answer")
    if order != expert_order:
        if set(order) != set(expert_order):
            missing = sorted(set(order) - set(expert_order))
            extra = sorted(set(expert_order) - set(order))
            raise ValueError(
                "template/expert IDs differ: "
                f"missing experts={missing[:3]}, extra experts={extra[:3]}"
            )
    rows = []
    for record_id in order:
        template = templates[record_id]
        if test_type == "time":
            template = _instrument_time_template(template)
        rows.append((record_id, template, experts[record_id], answers.get(record_id)))
    return rows, sum(answer is None for _, _, _, answer in rows)


def _write_json_atomic(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=2)
        file.write("\n")
    temporary.replace(path)


def _write_checkpoint(path: Path, pending: set[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "version": 1,
        "pending": sorted(pending),
    }
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _read_checkpoint(path: Path) -> set[str]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read checkpoint {path}: {error}") from error
    if not isinstance(data, dict) or not isinstance(data.get("pending"), list):
        raise ValueError(f"{path}: checkpoint must contain a pending list")
    pending = set()
    for value in data["pending"]:
        if not isinstance(value, str) or not value or Path(value).is_absolute():
            raise ValueError(f"{path}: invalid pending output name {value!r}")
        pending.add(value)
    return pending


def _is_complete_output(path: Path) -> bool:
    """A non-empty, parseable JSON array is a completed output checkpoint."""

    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(data, list)


def _relative_output(path: Path, output_dir: Path) -> str:
    return path.relative_to(output_dir).as_posix()
