#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
SCRIPT="${SCRIPT_DIR}/benchmark_runner.py"
INPUT="${1:-${PROJECT_DIR}/inputs}"
OUTPUT="${2:-${PROJECT_DIR}/outputs}"
EXTRA_ARGS=("${@:3}")
PYTHON_BIN="${PYTHON_BIN:-python}"
exec "${PYTHON_BIN}" "${SCRIPT}" "${INPUT}" "${OUTPUT}" "${EXTRA_ARGS[@]}"
