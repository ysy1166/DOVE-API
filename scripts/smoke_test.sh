#!/usr/bin/env bash
set -euo pipefail

python -m DOVE_API.cli_online \
  --model-name "${DOVE_API_MODEL_NAME:?Set DOVE_API_MODEL_NAME}" \
  --input-dir "${DOVE_API_INPUT_DIR:-input}" \
  --config "${DOVE_API_CONFIG:?Set DOVE_API_CONFIG}" \
  --initial-skill "${DOVE_API_INITIAL_SKILL:?Set DOVE_API_INITIAL_SKILL}" \
  --out-dir "${DOVE_API_OUTPUT_DIR:-outputs/smoke_test}" \
  --limit 2 \
  --mock-llm
