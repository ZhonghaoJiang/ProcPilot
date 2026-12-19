#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKERS="40"
MODEL_TAG="${MODEL_TAG:-devstral-small-24b}"
MODEL_NAME="${MODEL_NAME:-openai/${MODEL_TAG}}"

export MSWEA_COST_TRACKING="ignore_errors"
export MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT=3

# RQ3 teacher rollouts on the same 6k SWE-smith instances (see swe_smith_6000_instance_ids.txt).
mini-extra procpilot-swebench \
  --config "${ROOT_DIR}/configs/local_traj_smith.yaml" \
  --config model.model_name="${MODEL_NAME}" \
  --config agent.subagent_model.model_name="${MODEL_NAME}" \
  --output "${ROOT_DIR}/sample_smith/${MODEL_TAG}/procpilot" \
  --subset smith \
  --split train \
  --slice 0:6000 \
  --shuffle \
  --max-retries 3 \
  --no-fallback-default-agent \
  --workers "${WORKERS}"

mini-extra swebench \
  --config "${ROOT_DIR}/configs/smith.yaml" \
  --config model.model_name="${MODEL_NAME}" \
  --output "${ROOT_DIR}/sample_smith/${MODEL_TAG}/ori" \
  --subset smith \
  --split train \
  --slice 0:6000 \
  --shuffle \
  --max-retries 3 \
  --workers "${WORKERS}"
