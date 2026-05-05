#!/bin/bash
#SBATCH -J cs190c-hw3-start
#SBATCH -p critical
#SBATCH -A hexm-critical
#SBATCH -N 1
#SBATCH -t 1-12:00:00
#SBATCH --mem=128G
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:NVIDIATITANRTX:4
#SBATCH --exclude=ai_gpu26
#SBATCH --output=slurm_start_%j.out
#SBATCH --error=slurm_start_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=2162352828@qq.com

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${REPO_ROOT}"

if [[ ! -f ".venv/bin/activate" ]]; then
  echo "Expected .venv/bin/activate under ${REPO_ROOT}, but it was not found." >&2
  exit 1
fi

# shellcheck disable=SC1091
source .venv/bin/activate
# The remote .venv may be copied from Assignment 2, so force this repo's bin path
# to the front even if the activation script has an older VIRTUAL_ENV path.
export VIRTUAL_ENV="${REPO_ROOT}/.venv"
export PATH="${VIRTUAL_ENV}/bin:${PATH}"

configure_cuda_toolkit() {
  if command -v module >/dev/null 2>&1; then
    module load cuda/12.1 || true
  fi

  if [[ -z "${CUDA_HOME:-}" && -x /public/software/CUDA/cuda-12.1/bin/nvcc ]]; then
    export CUDA_HOME="/public/software/CUDA/cuda-12.1"
  fi

  if [[ -n "${CUDA_HOME:-}" ]]; then
    export PATH="${CUDA_HOME}/bin:${PATH}"
    export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
  fi

  if ! command -v nvcc >/dev/null 2>&1; then
    echo "DeepSpeed requires a CUDA toolkit with nvcc, but nvcc was not found." >&2
    echo "Tried CUDA_HOME=${CUDA_HOME:-unset}. Load cuda/12.1 or set CUDA_HOME before running." >&2
    exit 1
  fi
}

configure_cuda_toolkit

PYTHON_BIN="${PYTHON_BIN:-${PWD}/.venv/bin/python}"
CONFIG_PATH="${CONFIG_PATH:-configs/start.yaml}"
export HF_HOME="${HF_HOME:-${PWD}/.hf-cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${PWD}/.uv-cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/${USER}/assignment3-triton-cache}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

USER_CHECKPOINT_DIR="${CHECKPOINT_DIR:-}"
USER_RESULTS_PATH="${RESULTS_PATH:-}"
USER_RUN_TRAIN="${RUN_TRAIN:-}"

refresh_config_outputs() {
  local config_path="$1"
  mapfile -t CONFIG_OUTPUTS < <(
    PYTHONPATH="${PWD}/src" "${PYTHON_BIN}" -c '
from config import best_checkpoint_dir, load_config, results_path
import sys

cfg = load_config(sys.argv[1])
print(best_checkpoint_dir(cfg))
print(results_path(cfg))
print(1 if cfg.get("run", {}).get("train", True) else 0)
' "${config_path}"
  )

  CHECKPOINT_DIR="${USER_CHECKPOINT_DIR:-${CONFIG_OUTPUTS[0]}}"
  RESULTS_PATH="${USER_RESULTS_PATH:-${CONFIG_OUTPUTS[1]}}"
  RUN_TRAIN="${USER_RUN_TRAIN:-${CONFIG_OUTPUTS[2]}}"
}

refresh_config_outputs "${CONFIG_PATH}"

detect_cuda_device_count() {
  local count
  count="$("${PYTHON_BIN}" - <<'PY' 2>/dev/null || true
import torch

print(torch.cuda.device_count())
PY
)"

  if [[ "${count}" =~ ^[0-9]+$ && "${count}" -gt 0 ]]; then
    echo "${count}"
    return
  fi

  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    awk -F',' '{ print NF }' <<<"${CUDA_VISIBLE_DEVICES}"
    return
  fi

  echo 0
}

make_deepspeed_slot_list() {
  local count="$1"
  local slots="0"
  local slot

  for ((slot = 1; slot < count; slot++)); do
    slots+=",${slot}"
  done

  echo "${slots}"
}

DEEPSPEED_LAUNCH_ARGS=()
if [[ -n "${DEEPSPEED_INCLUDE:-}" ]]; then
  DEEPSPEED_LAUNCH_ARGS+=(--include "${DEEPSPEED_INCLUDE}")
  echo "Launching DeepSpeed with --include ${DEEPSPEED_INCLUDE}"
elif [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  DEEPSPEED_NUM_GPUS="${DEEPSPEED_NUM_GPUS:-$(detect_cuda_device_count)}"
  if [[ "${DEEPSPEED_NUM_GPUS}" -le 0 ]]; then
    echo "DeepSpeed requires at least one visible CUDA device." >&2
    exit 1
  fi
  DEEPSPEED_VISIBLE_SLOTS="$(make_deepspeed_slot_list "${DEEPSPEED_NUM_GPUS}")"
  DEEPSPEED_LAUNCH_ARGS+=(--include "localhost:${DEEPSPEED_VISIBLE_SLOTS}")
  echo "Detected CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}; DeepSpeed sees ${DEEPSPEED_NUM_GPUS} slot(s), setting --include=localhost:${DEEPSPEED_VISIBLE_SLOTS}"
else
  DEEPSPEED_NUM_GPUS="${DEEPSPEED_NUM_GPUS:-$(detect_cuda_device_count)}"
  if [[ "${DEEPSPEED_NUM_GPUS}" -le 0 ]]; then
    echo "DeepSpeed requires at least one visible CUDA device." >&2
    exit 1
  fi
  DEEPSPEED_LAUNCH_ARGS+=(--num_gpus "${DEEPSPEED_NUM_GPUS}")
  echo "Launching DeepSpeed with --num_gpus ${DEEPSPEED_NUM_GPUS}"
fi

if [[ "${RUN_TRAIN}" == "1" || "${RUN_TRAIN}" == "true" || "${RUN_TRAIN}" == "True" ]]; then
  "${PYTHON_BIN}" -m deepspeed.launcher.runner "${DEEPSPEED_LAUNCH_ARGS[@]}" src/train.py --config "${CONFIG_PATH}" "$@"
else
  echo "Skipping training because RUN_TRAIN=${RUN_TRAIN}; evaluating ${CHECKPOINT_DIR}"
fi

refresh_config_outputs "${CONFIG_PATH}"
if [[ ! -f "${CHECKPOINT_DIR}/adapter.pt" ]]; then
  echo "Expected checkpoint adapter was not found: ${CHECKPOINT_DIR}/adapter.pt" >&2
  echo "Training did not produce the configured best checkpoint; check the training log before evaluation." >&2
  exit 1
fi

"${PYTHON_BIN}" src/evaluate.py --config "${CONFIG_PATH}" --checkpoint "${CHECKPOINT_DIR}" --output "${RESULTS_PATH}" "$@"
