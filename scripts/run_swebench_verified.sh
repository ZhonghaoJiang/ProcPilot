#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKERS="40"
MODEL_TAG="${MODEL_TAG:-qwen3.6-27b}"
MODEL_NAME="${MODEL_NAME:-openai/${MODEL_TAG}}"

export MSWEA_COST_TRACKING="ignore_errors"
export MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT=3

mini-extra procpilot-swebench \
  --config "${ROOT_DIR}/configs/local_traj.yaml" \
  --config model.model_name="${MODEL_NAME}" \
  --config agent.subagent_model.model_name="${MODEL_NAME}" \
  --output "${ROOT_DIR}/swebench_verified/${MODEL_TAG}/procpilot" \
  --subset verified \
  --split test \
  --shuffle \
  --max-retries 3 \
  --no-fallback-default-agent \
  --workers "${WORKERS}"

mini-extra swebench \
  --config "${ROOT_DIR}/configs/swebench.yaml" \
  --config model.model_name="${MODEL_NAME}" \
  --output "${ROOT_DIR}/swebench_verified/${MODEL_TAG}/ori" \
  --subset verified \
  --split test \
  --shuffle \
  --max-retries 3 \
  --workers "${WORKERS}"
