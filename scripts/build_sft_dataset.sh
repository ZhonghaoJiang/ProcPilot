#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODEL_TAG="devstral-small-24b"
TRAJ_VARIANT=""
EVAL_VARIANT=""
TRAJ_DIR="${ROOT_DIR}/sample_smith/${MODEL_TAG}/${TRAJ_VARIANT}"
EVAL_DIR="${ROOT_DIR}/logs/run_evaluation/${EVAL_VARIANT}"
OUT_DIR="${ROOT_DIR}/gen_dataset"
STYLE="xml"
WORKERS="100"

mkdir -p "$OUT_DIR"

python "${ROOT_DIR}/src/trajs_transform/generate_mini_trajs.py" \
  --traj_dir "$TRAJ_DIR" \
  --eval_dir "$EVAL_DIR" \
  --style "$STYLE" \
  --out_dir "$OUT_DIR" \
  --workers "$WORKERS"

echo "Dataset generated at: $OUT_DIR/$(basename "$EVAL_DIR").$STYLE.jsonl"
