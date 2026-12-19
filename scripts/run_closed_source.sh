#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Claude Sonnet 4.6: RQ1 on SWE-bench Verified and SWE-bench Pro
MODEL_TAG="claude-sonnet-4-6"
MODEL_NAME="anthropic/claude-sonnet-4-6"
export MODEL_TAG MODEL_NAME
bash "${SCRIPT_DIR}/run_swebench_verified.sh"
bash "${SCRIPT_DIR}/run_pro.sh"

# GPT-5.4: RQ1 on SWE-bench Verified and SWE-bench Pro
MODEL_TAG="gpt-5.4"
MODEL_NAME="openai/gpt-5.4"
export MODEL_TAG MODEL_NAME
bash "${SCRIPT_DIR}/run_swebench_verified.sh"
bash "${SCRIPT_DIR}/run_pro.sh"
