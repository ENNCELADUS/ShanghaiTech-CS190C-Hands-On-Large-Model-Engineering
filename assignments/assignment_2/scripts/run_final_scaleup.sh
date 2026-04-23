#!/bin/bash
# Run one final 2-GPU scale-up experiment at a time:
#   sbatch scripts/run_final_scaleup.sh s
#   sbatch scripts/run_final_scaleup.sh m
#
# The S and M final configs intentionally keep all training settings equal;
# model size is the only experimental variable.

#SBATCH -J cs190c-hw2-final
#SBATCH -p critical
#SBATCH -A hexm-critical
#SBATCH -N 1
#SBATCH -t 1-12:00:00
#SBATCH --mem=128G
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:NVIDIATITANRTX:2
#SBATCH --exclude=ai_gpu26
#SBATCH --output=slurm_final_%j.out
#SBATCH --error=slurm_final_%j.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=2162352828@qq.com

set -euo pipefail

MODEL_SIZE="${1:-s}"

case "${MODEL_SIZE}" in
    s)
        EXPERIMENT_CONFIG="configs/experiments/final_s.yaml"
        MODEL_CONFIG="configs/models/s.json"
        CHECKPOINT_PATH="outputs/final_s/checkpoint-6000"
        ;;
    m)
        EXPERIMENT_CONFIG="configs/experiments/final_m.yaml"
        MODEL_CONFIG="configs/models/m.json"
        CHECKPOINT_PATH="outputs/final_m/checkpoint-6000"
        ;;
    *)
        echo "Usage: sbatch scripts/run_final_scaleup.sh {s|m}" >&2
        exit 2
        ;;
esac

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${REPO_ROOT}"

source .venv/bin/activate
ACCELERATE_LAUNCH=(python -m accelerate.commands.launch)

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
mkdir -p "${HF_DATASETS_CACHE}" outputs

"${ACCELERATE_LAUNCH[@]}" --config_file accelerate_configs/two_gpu_ddp.yaml scripts/train.py \
    --experiment-config "${EXPERIMENT_CONFIG}" \
    --model-config "${MODEL_CONFIG}"

"${ACCELERATE_LAUNCH[@]}" --config_file accelerate_configs/single_gpu.yaml scripts/evaluate.py \
    --experiment-config "${EXPERIMENT_CONFIG}" \
    --model-config "${MODEL_CONFIG}" \
    --checkpoint-path "${CHECKPOINT_PATH}"
