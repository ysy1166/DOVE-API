#!/usr/bin/env python3
"""Convert complete JSON or JSONL answer files into benchmark JSONL inputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Convert every JSON/JSONL file in a directory to JSONL without "
            "filtering records by identifier."
        )
    )
    parser.add_argument(
        "source_dir",
        nargs="?",
        type=Path,
        default=script_dir,
        help="Directory containing source JSON or JSONL files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Output root; defaults to <source-dir>/../inputs. Each source "
            "file is written to <output-root>/<model>/<model>.jsonl."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing converted files.",
    )
    return parser.parse_args()


def load_records(path: Path) -> list[dict[str, Any]]:
    """Load a JSON array or JSONL stream and preserve every object record."""
    try:
        if path.suffix.lower() == ".jsonl":
            records: list[Any] = []
            with path.open("r", encoding="utf-8") as source:
                for line_number, line in enumerate(source, start=1):
                    if not line.strip():
                        continue
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"invalid JSON at line {line_number}: {exc}"
                        ) from exc
        else:
            with path.open("r", encoding="utf-8") as source:
                value = json.load(source)
            records = value if isinstance(value, list) else [value]
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc

    if not isinstance(records, list):
        raise ValueError(f"{path}: expected an object or array")
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"{path}: record {index} is not a JSON object")
    return records


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")


def output_path(source: Path, output_dir: Path) -> Path:
    model_name = source.stem
    return output_dir / model_name / f"{model_name}.jsonl"


def main() -> int:
    args = parse_args()
    source_dir = args.source_dir.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else source_dir.parent / "inputs"
    )
    if not source_dir.is_dir():
        print(f"Error: source directory does not exist: {source_dir}", file=sys.stderr)
        return 1

    source_files = sorted(
        path for path in source_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".json", ".jsonl"}
    )
    if not source_files:
        print(f"No JSON or JSONL files found in {source_dir}")
        return 0

    created = skipped = failed = 0
    for source in source_files:
        target = output_path(source, output_dir)
        if target.exists() and not args.overwrite:
            skipped += 1
            print(f"Skipped: {target}")
            continue
        try:
            records = load_records(source)
            write_jsonl(records, target)
        except (OSError, ValueError) as exc:
            failed += 1
            print(f"Failed: {source.name}: {exc}", file=sys.stderr)
            continue
        created += 1
        print(f"Created: {target} ({len(records)} records)")

    print(f"Done: created={created}, skipped={skipped}, failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
