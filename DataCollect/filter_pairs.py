#!/usr/bin/env python3
"""Validate and filter collected timing pairs before template construction."""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ["answer_id", "question_id", "ce1", "ce2", "t1", "t2"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean, validate, and deduplicate collected timing pairs."
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--min-speedup", type=float, default=1.0)
    return parser.parse_args()


def filter_records(data: pd.DataFrame, min_speedup: float) -> pd.DataFrame:
    missing = set(REQUIRED_COLUMNS) - set(data.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")

    result = data[REQUIRED_COLUMNS].copy()
    result["ce1"] = result["ce1"].fillna("").astype(str).str.strip()
    result["ce2"] = result["ce2"].fillna("").astype(str).str.strip()
    result["t1"] = pd.to_numeric(result["t1"], errors="coerce")
    result["t2"] = pd.to_numeric(result["t2"], errors="coerce")
    result = result.dropna(subset=REQUIRED_COLUMNS)
    finite = np.isfinite(result["t1"]) & np.isfinite(result["t2"])
    result = result[finite]
    result = result[(result["ce1"] != "") & (result["ce2"] != "")]
    result = result[result["ce1"] != result["ce2"]]
    result = result[(result["t1"] > 0) & (result["t2"] > 0)]
    result = result[result["t1"] <= result["t2"]]
    result = result[(result["t2"] / result["t1"]) >= min_speedup]
    return result.drop_duplicates().reset_index(drop=True)


def write_csv_atomic(data: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        suffix=".csv",
        dir=path.parent,
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
        data.to_csv(temporary, index=False)
    temporary_path.replace(path)


def main() -> int:
    args = parse_args()
    if args.min_speedup < 1:
        raise SystemExit("--min-speedup must be at least 1")
    data = pd.read_csv(args.input)
    result = filter_records(data, args.min_speedup)
    write_csv_atomic(result, args.output)
    print(f"Retained {len(result)}/{len(data)} records in {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
