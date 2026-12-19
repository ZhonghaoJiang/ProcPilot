#!/usr/bin/env bash
set -euo pipefail

export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKERS="40"
MODEL_TAG="devstral-small-24b"
SWEBENCHPRO_DATASET="${ROOT_DIR}/swebenchpro_100.jsonl"

export MSWEA_COST_TRACKING="ignore_errors"
export MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT="3"

mini-extra procpilot-swebench \
  --config "${ROOT_DIR}/configs/local_traj.yaml" \
  --config model.model_name="openai/${MODEL_TAG}" \
  --config agent.subagent_model.model_name="openai/${MODEL_TAG}" \
  --config 'agent.disabled_subagents=["traj_reducer"]' \
  --output "${ROOT_DIR}/ablation/${MODEL_TAG}/verified/wo_traj_reducer" \
  --subset verified \
  --split test \
  --shuffle \
  --max-retries 3 \
  --no-fallback-default-agent \
  --workers "${WORKERS}"

mini-extra procpilot-swebench \
  --config "${ROOT_DIR}/configs/local_traj.yaml" \
  --config model.model_name="openai/${MODEL_TAG}" \
  --config agent.subagent_model.model_name="openai/${MODEL_TAG}" \
  --config 'agent.disabled_subagents=["patch_reviewer"]' \
  --output "${ROOT_DIR}/ablation/${MODEL_TAG}/verified/wo_patch_reviewer" \
  --subset verified \
  --split test \
  --shuffle \
  --max-retries 3 \
  --no-fallback-default-agent \
  --workers "${WORKERS}"

mini-extra procpilot-swebench \
  --config "${ROOT_DIR}/configs/local_traj.yaml" \
  --config model.model_name="openai/${MODEL_TAG}" \
  --config agent.subagent_model.model_name="openai/${MODEL_TAG}" \
  --config 'agent.disabled_subagents=["goal_maintainer"]' \
  --output "${ROOT_DIR}/ablation/${MODEL_TAG}/verified/wo_goal_maintainer" \
  --subset verified \
  --split test \
  --shuffle \
  --max-retries 3 \
  --no-fallback-default-agent \
  --workers "${WORKERS}"

# --- w/o Remediation Generation and w/o State Transition ---

mini-extra procpilot-swebench-text-guidance \
  --config "${ROOT_DIR}/configs/local_traj.yaml" \
  --config model.model_name="openai/${MODEL_TAG}" \
  --config agent.subagent_model.model_name="openai/${MODEL_TAG}" \
  --output "${ROOT_DIR}/ablation/${MODEL_TAG}/verified/wo_remediation_generation" \
  --subset verified \
  --split test \
  --shuffle \
  --max-retries 3 \
  --no-fallback-default-agent \
  --workers "${WORKERS}"

mini-extra procpilot-swebench-no-restore \
  --config "${ROOT_DIR}/configs/local_traj.yaml" \
  --config model.model_name="openai/${MODEL_TAG}" \
  --config agent.subagent_model.model_name="openai/${MODEL_TAG}" \
  --output "${ROOT_DIR}/ablation/${MODEL_TAG}/verified/wo_state_transition" \
  --subset verified \
  --split test \
  --shuffle \
  --max-retries 3 \
  --no-fallback-default-agent \
  --workers "${WORKERS}"

mini-extra procpilot-swebench \
  --config "${ROOT_DIR}/configs/local_traj_pro.yaml" \
  --config model.model_name="openai/${MODEL_TAG}" \
  --config agent.subagent_model.model_name="openai/${MODEL_TAG}" \
  --config 'agent.disabled_subagents=["traj_reducer"]' \
  --output "${ROOT_DIR}/ablation/${MODEL_TAG}/pro/wo_traj_reducer" \
  --subset "${SWEBENCHPRO_DATASET}" \
  --split test \
  --shuffle \
  --max-retries 3 \
  --no-fallback-default-agent \
  --workers "${WORKERS}"

mini-extra procpilot-swebench \
  --config "${ROOT_DIR}/configs/local_traj_pro.yaml" \
  --config model.model_name="openai/${MODEL_TAG}" \
  --config agent.subagent_model.model_name="openai/${MODEL_TAG}" \
  --config 'agent.disabled_subagents=["patch_reviewer"]' \
  --output "${ROOT_DIR}/ablation/${MODEL_TAG}/pro/wo_patch_reviewer" \
  --subset "${SWEBENCHPRO_DATASET}" \
  --split test \
  --shuffle \
  --max-retries 3 \
  --no-fallback-default-agent \
  --workers "${WORKERS}"

mini-extra procpilot-swebench \
  --config "${ROOT_DIR}/configs/local_traj_pro.yaml" \
  --config model.model_name="openai/${MODEL_TAG}" \
  --config agent.subagent_model.model_name="openai/${MODEL_TAG}" \
  --config 'agent.disabled_subagents=["goal_maintainer"]' \
  --output "${ROOT_DIR}/ablation/${MODEL_TAG}/pro/wo_goal_maintainer" \
  --subset "${SWEBENCHPRO_DATASET}" \
  --split test \
  --shuffle \
  --max-retries 3 \
  --no-fallback-default-agent \
  --workers "${WORKERS}"

mini-extra procpilot-swebench-text-guidance \
  --config "${ROOT_DIR}/configs/local_traj_pro.yaml" \
  --config model.model_name="openai/${MODEL_TAG}" \
  --config agent.subagent_model.model_name="openai/${MODEL_TAG}" \
  --output "${ROOT_DIR}/ablation/${MODEL_TAG}/pro/wo_remediation_generation" \
  --subset "${SWEBENCHPRO_DATASET}" \
  --split test \
  --shuffle \
  --max-retries 3 \
  --no-fallback-default-agent \
  --workers "${WORKERS}"

mini-extra procpilot-swebench-no-restore \
  --config "${ROOT_DIR}/configs/local_traj_pro.yaml" \
  --config model.model_name="openai/${MODEL_TAG}" \
  --config agent.subagent_model.model_name="openai/${MODEL_TAG}" \
  --output "${ROOT_DIR}/ablation/${MODEL_TAG}/pro/wo_state_transition" \
  --subset "${SWEBENCHPRO_DATASET}" \
  --split test \
  --shuffle \
  --max-retries 3 \
  --no-fallback-default-agent \
  --workers "${WORKERS}"
