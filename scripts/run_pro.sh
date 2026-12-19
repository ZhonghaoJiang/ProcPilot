#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKERS="20"
MODEL_TAG="${MODEL_TAG:-qwen3.6-27b}"
MODEL_NAME="${MODEL_NAME:-openai/${MODEL_TAG}}"
SWEBENCHPRO_DATASET="${ROOT_DIR}/swebenchpro_100.jsonl"

export MSWEA_COST_TRACKING="ignore_errors"
export MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT="3"


mini-extra procpilot-swebench \
 --config "${ROOT_DIR}/configs/local_traj_pro.yaml" \
 --config model.model_name="${MODEL_NAME}" \
 --config agent.subagent_model.model_name="${MODEL_NAME}" \
 --output "${ROOT_DIR}/swepro/${MODEL_TAG}/procpilot" \
 --subset "${SWEBENCHPRO_DATASET}" \
 --split test \
 --shuffle \
 --max-retries 3 \
 --no-fallback-default-agent \
 --workers "${WORKERS}"

mini-extra swebench \
 --config "${ROOT_DIR}/configs/swebenchpro.yaml" \
 --config model.model_name="${MODEL_NAME}" \
 --output "${ROOT_DIR}/swepro/${MODEL_TAG}/ori" \
 --subset "${SWEBENCHPRO_DATASET}" \
 --split test \
 --shuffle \
 --max-retries 3 \
 --workers "${WORKERS}"

