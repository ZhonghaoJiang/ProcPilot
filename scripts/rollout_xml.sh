#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="0,1,2,3"
export VLLM_LOGGING_LEVEL="INFO"
export MSWEA_COST_TRACKING="ignore_errors"
export MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT="3"
export VLLM_USE_V1=0
export OMP_NUM_THREADS=8
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKERS="20"
PORT="45678"
MODEL_BASE_DIR="${ROOT_DIR}/models"
OUTPUT_BASE_DIR="${ROOT_DIR}/ori_model_result"
MODEL_TAGS=(
  "swe_procpilot_qwen3_14b"
)
TENSOR_PARALLEL_SIZE="4"
GPU_MEMORY_UTILIZATION="0.95"
TOOL_CALL_PARSER="qwen3_coder"

VLLM_PID=""

cleanup_current_server() {
  if [[ -n "${VLLM_PID:-}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "[cleanup] stopping vLLM server pid=${VLLM_PID}"
    kill "${VLLM_PID}" 2>/dev/null || true

    for _ in {1..15}; do
      if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
        break
      fi
      sleep 1
    done

    if kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "[cleanup] force killing vLLM server pid=${VLLM_PID}"
      kill -9 "${VLLM_PID}" 2>/dev/null || true
    fi
  fi

  VLLM_PID=""
}

cleanup_all() {
  cleanup_current_server
}
trap cleanup_all EXIT INT TERM

wait_for_vllm() {
  local port="$1"
  local pid="$2"

  echo "[wait] waiting for vLLM on port ${port} ..."

  for _ in {1..180}; do
    if ! kill -0 "${pid}" 2>/dev/null; then
      echo "[error] vLLM exited unexpectedly"
      return 1
    fi

    if curl -s "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1; then
      echo "[wait] vLLM is ready"
      return 0
    fi

    sleep 2
  done

  echo "[error] timeout waiting for vLLM"
  return 1
}

run_one_model() {
  local model_tag="$1"
  local model_path="${MODEL_BASE_DIR}/${model_tag}"
  local output_dir="${OUTPUT_BASE_DIR}/${model_tag}"

  mkdir -p "${OUTPUT_BASE_DIR}"

  echo "=================================================="
  echo "[model] ${model_tag}"
  echo "[path ] ${model_path}"
  echo "[out  ] ${output_dir}"
  echo "=================================================="

  if [[ ! -d "${model_path}" ]]; then
    echo "[error] model path not found: ${model_path}"
    return 1
  fi

  echo "[step 1] starting vLLM server..."
  python -m vllm.entrypoints.openai.api_server \
    --model "${model_path}" \
    --served-model-name "${model_tag}" \
    --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
    --port "${PORT}" \
    --tool-call-parser "${TOOL_CALL_PARSER}" \
    --enable-auto-tool-choice \
    > /dev/null 2>&1 &

  VLLM_PID=$!
  echo "[info] vLLM pid=${VLLM_PID}"

  wait_for_vllm "${PORT}" "${VLLM_PID}"

  echo "[step 2] running mini-extra swebench..."
  mini-extra swebench \
    --config "${ROOT_DIR}/configs/eval_train_xml.yaml" \
    --config model.model_name="openai/${model_tag}" \
    --config "model.model_kwargs.api_base=http://127.0.0.1:${PORT}/v1" \
    --output "${output_dir}" \
    --max-retries 3 \
    --subset verified \
    --split test \
    --shuffle \
    --workers "${WORKERS}"

  echo "[step 3] finished eval for ${model_tag}, stopping vLLM..."
  cleanup_current_server

  # Give the port and GPU memory time to be released.
  sleep 30
}

main() {
  for model_tag in "${MODEL_TAGS[@]}"; do
    run_one_model "${model_tag}"
  done
  echo "[done] all models finished"
}

main
