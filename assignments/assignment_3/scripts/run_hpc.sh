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

PYTHON_BIN="${PYTHON_BIN:-${PWD}/.venv/bin/python}"
DEEPSPEED_BIN="${DEEPSPEED_BIN:-${PWD}/.venv/bin/deepspeed}"
CONFIG_PATH="${CONFIG_PATH:-configs/start.yaml}"
export HF_HOME="${HF_HOME:-${PWD}/.hf-cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${PWD}/.uv-cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/${USER}/assignment3-triton-cache}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mapfile -t CONFIG_OUTPUTS < <(
  PYTHONPATH="${PWD}/src" "${PYTHON_BIN}" -c '
from config import best_checkpoint_dir, load_config, results_path
import sys

cfg = load_config(sys.argv[1])
print(best_checkpoint_dir(cfg))
print(results_path(cfg))
' "${CONFIG_PATH}"
)

CHECKPOINT_DIR="${CHECKPOINT_DIR:-${CONFIG_OUTPUTS[0]}}"
RESULTS_PATH="${RESULTS_PATH:-${CONFIG_OUTPUTS[1]}}"

if [[ -x "${DEEPSPEED_BIN}" ]]; then
  "${DEEPSPEED_BIN}" src/train.py --config "${CONFIG_PATH}" "$@"
else
  "${PYTHON_BIN}" src/train.py --config "${CONFIG_PATH}" "$@"
fi

"${PYTHON_BIN}" src/evaluate.py --config "${CONFIG_PATH}" --checkpoint "${CHECKPOINT_DIR}" --output "${RESULTS_PATH}" "$@"
