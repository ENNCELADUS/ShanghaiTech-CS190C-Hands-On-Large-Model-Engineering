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

ACCELERATE_LAUNCH=(python -m accelerate.commands.launch)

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

CONFIG_PATH="${CONFIG_PATH:-configs/start.yaml}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-outputs/qwen25_7b_lora_gsm8k/best}"
RESULTS_PATH="${RESULTS_PATH:-results.jsonl}"
export HF_HOME="${HF_HOME:-${PWD}/.hf-cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${PWD}/.uv-cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/${USER}/assignment3-triton-cache}"

PYTHON_BIN="${PYTHON_BIN:-${PWD}/.venv/bin/python}"
DEEPSPEED_BIN="${DEEPSPEED_BIN:-${PWD}/.venv/bin/deepspeed}"

if [[ -x "${DEEPSPEED_BIN}" ]]; then
  "${DEEPSPEED_BIN}" src/train.py --config "${CONFIG_PATH}" "$@"
else
  "${PYTHON_BIN}" src/train.py --config "${CONFIG_PATH}" "$@"
fi

"${PYTHON_BIN}" src/evaluate.py --config "${CONFIG_PATH}" --checkpoint "${CHECKPOINT_DIR}" --output "${RESULTS_PATH}" "$@"
