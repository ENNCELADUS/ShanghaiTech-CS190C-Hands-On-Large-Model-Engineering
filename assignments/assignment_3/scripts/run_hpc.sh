#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${CONFIG_PATH:-configs/start.yaml}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-outputs/qwen25_7b_lora_gsm8k/best}"
RESULTS_PATH="${RESULTS_PATH:-results.jsonl}"
export HF_HOME="${HF_HOME:-${PWD}/.hf-cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${PWD}/.uv-cache}"

if [[ -n "${VIRTUAL_ENV:-}" ]]; then
  echo "Using active virtual environment: ${VIRTUAL_ENV}"
elif [[ -d ".venv" ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

if command -v deepspeed >/dev/null 2>&1; then
  deepspeed src/train.py --config "${CONFIG_PATH}" "$@"
else
  python src/train.py --config "${CONFIG_PATH}" "$@"
fi

python src/evaluate.py --config "${CONFIG_PATH}" --checkpoint "${CHECKPOINT_DIR}" --output "${RESULTS_PATH}" "$@"
