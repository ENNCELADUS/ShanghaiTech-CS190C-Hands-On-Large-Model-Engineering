#!/bin/bash
# Run matched 2-GPU backend comparisons for Part D:
#   sbatch scripts/run_bonus_backends.sh ddp s
#   sbatch scripts/run_bonus_backends.sh fsdp s
#   sbatch scripts/run_bonus_backends.sh deepspeed s
#
# The experiment config is the same final_scaleup config used by
# scripts/run_final_scaleup.sh. Only the accelerate backend and output
# directory change.

#SBATCH -J cs190c-hw2-bonus
#SBATCH -p critical
#SBATCH -A hexm-critical
#SBATCH -N 1
#SBATCH -t 1-12:00:00
#SBATCH --mem=128G
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:NVIDIATITANRTX:2
#SBATCH --output=slurm_bonus_%x_%j.out
#SBATCH --error=slurm_bonus_%x_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=2162352828@qq.com

set -euo pipefail

BACKEND="${1:-fsdp}"
MODEL_SIZE="${2:-s}"

case "${MODEL_SIZE}" in
    s)
        EXPERIMENT_CONFIG="configs/experiments/final_s.yaml"
        MODEL_CONFIG="configs/models/s.json"
        OUTPUT_DIR="outputs/final_s_${BACKEND}"
        CHECKPOINT_STEP="6000"
        ;;
    m)
        EXPERIMENT_CONFIG="configs/experiments/final_m.yaml"
        MODEL_CONFIG="configs/models/m.json"
        OUTPUT_DIR="outputs/final_m_${BACKEND}"
        CHECKPOINT_STEP="6000"
        ;;
    *)
        echo "Usage: sbatch scripts/run_bonus_backends.sh {ddp|fsdp|deepspeed} {s|m}" >&2
        exit 2
        ;;
esac

case "${BACKEND}" in
    ddp)
        ACCELERATE_CONFIG="accelerate_configs/two_gpu_ddp.yaml"
        ;;
    fsdp)
        ACCELERATE_CONFIG="accelerate_configs/two_gpu_fsdp.yaml"
        ;;
    deepspeed)
        ACCELERATE_CONFIG="accelerate_configs/two_gpu_deepspeed.yaml"
        ;;
    *)
        echo "Usage: sbatch scripts/run_bonus_backends.sh {ddp|fsdp|deepspeed} {s|m}" >&2
        exit 2
        ;;
esac

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${REPO_ROOT}"

source .venv/bin/activate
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

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export HF_HOME="${REPO_ROOT}/.cache/huggingface"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HF_HUB_CACHE="${HF_HOME}"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}"
export TRANSFORMERS_CACHE="${HF_HOME}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="${TMPDIR:-/tmp}/triton_${USER:-user}_${SLURM_JOB_ID:-local}"
export TORCH_EXTENSIONS_DIR="${TMPDIR:-/tmp}/torch_extensions_${USER:-user}_${SLURM_JOB_ID:-local}"
mkdir -p "${HF_DATASETS_CACHE}" "${TRITON_CACHE_DIR}" "${TORCH_EXTENSIONS_DIR}" outputs

if [[ "${BACKEND}" == "deepspeed" ]]; then
    python - <<'PY' || {
import os
import deepspeed

print(f"[deepspeed_env] version={deepspeed.__version__} | CUDA_HOME={os.environ.get('CUDA_HOME')}")
PY
        echo "DeepSpeed import failed. If CUDA_HOME is unset, load cuda/12.1; if the error mentions torch.library.custom_op, install deepspeed==0.14.4." >&2
        exit 1
    }
fi

echo "[bonus_config] backend=${BACKEND} | model_size=${MODEL_SIZE} | output_dir=${OUTPUT_DIR} | experiment_config=${EXPERIMENT_CONFIG} | accelerate_config=${ACCELERATE_CONFIG}"

"${ACCELERATE_LAUNCH[@]}" --config_file "${ACCELERATE_CONFIG}" scripts/train.py \
    --experiment-config "${EXPERIMENT_CONFIG}" \
    --model-config "${MODEL_CONFIG}" \
    --output-dir-override "${OUTPUT_DIR}"

"${ACCELERATE_LAUNCH[@]}" --config_file accelerate_configs/single_gpu.yaml scripts/evaluate.py \
    --experiment-config "${EXPERIMENT_CONFIG}" \
    --model-config "${MODEL_CONFIG}" \
    --checkpoint-path "${OUTPUT_DIR}/checkpoint-${CHECKPOINT_STEP}" \
    --output-dir-override "${OUTPUT_DIR}"
