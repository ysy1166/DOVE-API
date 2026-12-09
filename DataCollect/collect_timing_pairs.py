#!/usr/bin/env python3
"""Collect paired Python timing examples from a SQL post database."""
from __future__ import annotations

import argparse
import ast
import hashlib
import hmac
import os
import re
import shlex
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from sqlalchemy import create_engine, text as sql_text
from tqdm import tqdm


OUTPUT_COLUMNS = ["answer_id", "question_id", "ce1", "ce2", "t1", "t2"]
TIME_UNITS = ("min", "s", "us", "µs", "ms", "ns")
API_KEY_PATTERN = re.compile(
    r"(?<![A-Za-z])(?:sk-[A-Za-z0-9_-]{20,}|AIza[A-Za-z0-9_-]{20,}|"
    r"gh[pousr]_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]{10,})"
)

load_dotenv(Path(__file__).with_name(".env"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract faster/slower code pairs from benchmark posts."
    )
    parser.add_argument("--output", type=Path, default=Path("timing_pairs.csv"))
    parser.add_argument("--batch-size", type=int, default=1_000_000)
    parser.add_argument("--max-id", type=int, required=True)
    parser.add_argument("--start-id", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def is_float(value: object) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def time_to_milliseconds(value: str) -> float | None:
    first_digit = re.search(r"\d", value)
    last_digit = re.search(r"(\d)[^\d]*$", value)
    if first_digit is None or last_digit is None:
        return None

    quantity = value[first_digit.start():last_digit.start() + 1]

    def convert(number: float, unit: str) -> float:
        normalized = unit.lower().strip()
        if normalized == "min":
            return number * 60_000
        if normalized in {"s", "sec"}:
            return number * 1_000
        if normalized in {"us", "µs", "usec"}:
            return number / 1_000
        if normalized == "ns":
            return number / 1_000_000
        return number

    if is_float(quantity):
        unit = value[last_digit.start() + 1:].strip()
        return convert(float(quantity), unit)

    total = 0.0
    found = False
    for token in value.split():
        token_first = re.search(r"\d", token)
        token_last = re.search(r"(\d)[^\d]*$", token)
        if token_first is None or token_last is None:
            continue
        number = token[token_first.start():token_last.start() + 1]
        unit = token[token_last.start() + 1:]
        try:
            total += convert(float(number), unit)
            found = True
        except ValueError:
            continue
    return total if found else None


def option_prefix_end(command: str) -> int:
    end_index = 0
    for pattern in (r"-n\s*[0-9]+", r"-r\s*[0-9]+"):
        match = re.search(pattern, command)
        if match:
            end_index = max(end_index, match.end() + 1)
    return end_index


def first_timeit_argument(source: str) -> str:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        argument = node.args[0]
        if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
            return argument.value
        if isinstance(argument, ast.Str):
            return argument.s
        if isinstance(argument, ast.Name):
            return argument.id
    return ""


def redact_api_keys(source: str) -> str:
    """Mask credentials without changing surrounding string delimiters."""
    return API_KEY_PATTERN.sub("REDACTED_API_KEY", source)


def extract_code_timings(block: str) -> tuple[list[str], list[float | str]]:
    code: list[str] = []
    execution_times: list[float | str] = []

    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "import timeit" in line or "from timeit" in line:
            continue

        out_prompt = re.search(r"Out\[[0-9]+\]", line)
        if out_prompt:
            line = line[out_prompt.end():]

        direct_call = (
            ("timeit(" in line and (line.startswith("$") or line.startswith(">>>")))
            or line.startswith("timeit(")
            or line.startswith("timeit.timeit(")
        )
        if direct_call:
            source = line[line.index("timeit("):]
            code.append(first_timeit_argument(source))
            continue

        if "%timeit(" in line:
            source = line[line.index("timeit("):]
            argument = first_timeit_argument(source)
            if not argument and "(" in source and ")" in source:
                argument = source[source.index("(") + 1:source.rfind(")")]
            code.append(argument)
            continue

        if "%timeit" in line:
            command = line[line.index("timeit") + 7:]
            command = command[option_prefix_end(command):]
            if "#" in command:
                timing_comment = command[command.index("#") + 1:]
                try:
                    if re.search(r"(\d)[^\d]*$", timing_comment) and any(
                        unit in timing_comment for unit in TIME_UNITS
                    ):
                        for separator in ("per loop", "±"):
                            if separator in timing_comment:
                                timing_comment = timing_comment.split(separator, 1)[0]
                        if "best of" in timing_comment and ":" in timing_comment:
                            timing_comment = timing_comment.split(":", 1)[1]
                        parsed = time_to_milliseconds(timing_comment.strip())
                        if parsed is not None:
                            execution_times.append(parsed)
                except (TypeError, ValueError):
                    pass
                command = command[:command.index("#")].strip()
            if command.strip():
                code.append(command.strip())
            continue

        shell_timeit = "timeit" in line and (
            line.startswith("$")
            or line.startswith(">>>")
            or re.search(r"^In \[[0-9]+\]", line)
        )
        if shell_timeit:
            command = line[line.index("timeit") + 7:]
            command = command[option_prefix_end(command):]
            if "-s" in command:
                try:
                    command = shlex.split(command)[-1]
                except ValueError:
                    code.append("")
                    continue
            code.append(command.strip())
            continue

        if line.endswith("per loop") and "best of" in line:
            try:
                timing = line[line.rfind(":") + 2:line.index("per loop")].strip()
                parsed = time_to_milliseconds(timing)
                if parsed is not None:
                    execution_times.append(parsed)
            except (TypeError, ValueError):
                pass
            continue

        if line.endswith("loops each)") or line.endswith("loop each)"):
            first_digit = re.search(r"\d", line)
            if first_digit is None:
                continue
            sign_index = (
                line.index("±") if "±" in line
                else line.index("+") if "+" in line
                else len(line)
            )
            timing = line[first_digit.start():sign_index].strip()
            parsed = time_to_milliseconds(timing) if timing else None
            if parsed is not None:
                execution_times.append(parsed)
            continue

        if is_float(line):
            execution_times.append(float(line) * 1_000)
            continue

        if re.search(r"^[.]{2,}", line) and len(code) == len(execution_times) + 1:
            continuation = line[re.search(r"^[.]{2,}", line).end() + 1:].strip()
            if code:
                separator = "\n    " if code[-1].endswith(":") else "\n"
                code[-1] += separator + continuation
            else:
                code.append(continuation)
            continue

        if len(code) == len(execution_times) + 1 and code[-1].endswith("\\"):
            code[-1] = code[-1][:-1] + line
            continue

        if (
            not line.startswith("#")
            and code
            and code[-1] != "interrupt"
            and len(code) == len(execution_times)
        ):
            code.append("interrupt")
            execution_times.append("interrupt")

    return code, execution_times


def split_groups(
    code: list[str], execution_times: list[float | str]
) -> list[tuple[list[str], list[float]]]:
    if len(code) != len(execution_times):
        return []
    groups: list[tuple[list[str], list[float]]] = []
    current_code: list[str] = []
    current_times: list[float] = []
    for expression, timing in zip(code, execution_times):
        if expression == "interrupt":
            if current_code:
                groups.append((current_code, current_times))
            current_code, current_times = [], []
            continue
        if isinstance(timing, (int, float)):
            current_code.append(redact_api_keys(expression))
            current_times.append(float(timing))
    if current_code:
        groups.append((current_code, current_times))
    return groups


def pseudonymize_identifier(value: object, salt: str) -> str:
    digest = hmac.new(
        salt.encode("utf-8"), str(value).encode("utf-8"), hashlib.sha256
    ).hexdigest()
    return f"post_{digest[:20]}"


def extract_pairs(answer_body: str) -> list[tuple[str, str, float, float]]:
    pairs = []
    soup = BeautifulSoup(answer_body or "", features="html.parser")
    for preformatted in soup.find_all("pre"):
        code, timings = extract_code_timings(preformatted.get_text())
        for expressions, values in split_groups(code, timings):
            for left in range(len(expressions) - 1):
                if not expressions[left]:
                    continue
                for right in range(left + 1, len(expressions)):
                    if not expressions[right]:
                        continue
                    if values[left] <= values[right]:
                        pairs.append((
                            expressions[left], expressions[right],
                            values[left], values[right],
                        ))
                    else:
                        pairs.append((
                            expressions[right], expressions[left],
                            values[right], values[left],
                        ))
    return pairs


def process_batch(engine, start_id: int, end_id: int, salt: str) -> list[dict]:
    query = sql_text(
        """
        SELECT
            a.Body AS answer_body,
            a.Id AS answer_id,
            a.ParentId AS question_id
        FROM dbo.Posts a
        WHERE a.PostTypeId = 2
          AND a.ParentId != 0
          AND a.Id >= :start_id
          AND a.Id < :end_id
        """
    )
    try:
        frame = pd.read_sql(
            query, engine, params={"start_id": start_id, "end_id": end_id}
        )
    except Exception as error:
        print(
            f"Query failed for ID range [{start_id}, {end_id}): "
            f"{type(error).__name__}"
        )
        return []

    results = []
    rows = frame.itertuples(index=False)
    for row in tqdm(rows, total=len(frame), desc=f"IDs {start_id}-{end_id}"):
        for faster, slower, faster_time, slower_time in extract_pairs(row.answer_body):
            if faster == slower:
                continue
            results.append({
                "answer_id": pseudonymize_identifier(row.answer_id, salt),
                "question_id": pseudonymize_identifier(row.question_id, salt),
                "ce1": faster,
                "ce2": slower,
                "t1": faster_time,
                "t2": slower_time,
            })
    return results


def main() -> int:
    args = parse_args()
    if args.batch_size < 1 or args.max_id <= args.start_id:
        raise SystemExit("invalid ID range or batch size")
    database_url = os.getenv("DATA_DB_URL")
    salt = os.getenv("DATA_ID_SALT")
    if not database_url:
        raise SystemExit("DATA_DB_URL is required")
    if not salt or len(salt) < 16:
        raise SystemExit("DATA_ID_SALT must contain at least 16 characters")

    output_path = args.output.expanduser().resolve()
    if output_path.exists() and not args.overwrite:
        raise SystemExit(f"output already exists: {output_path}; use --overwrite")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=OUTPUT_COLUMNS).to_csv(output_path, index=False)

    engine = create_engine(database_url)
    try:
        for start_id in range(args.start_id, args.max_id, args.batch_size):
            end_id = min(start_id + args.batch_size, args.max_id)
            records = process_batch(engine, start_id, end_id, salt)
            if not records:
                continue
            batch = pd.DataFrame(records).drop_duplicates()
            batch = batch[batch["ce1"] != batch["ce2"]]
            batch = batch.dropna(subset=["t1", "t2"])
            batch[OUTPUT_COLUMNS].to_csv(
                output_path,
                mode="a",
                header=False,
                index=False,
                float_format="%g",
            )
            print(f"Wrote {len(batch)} records for [{start_id}, {end_id})")
    finally:
        engine.dispose()

    print(f"Collection complete: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
