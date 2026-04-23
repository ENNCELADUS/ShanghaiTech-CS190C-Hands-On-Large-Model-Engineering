#!/bin/bash
#SBATCH -J cs190c-hw2-size-sweep
#SBATCH -p critical
#SBATCH -A hexm-critical
#SBATCH -N 1
#SBATCH -t 1-12:00:00
#SBATCH --mem=128G
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:NVIDIATITANRTX:1
#SBATCH --output=slurm_size_sweep_%j.out
#SBATCH --error=slurm_size_sweep_%j.err
#SBATCH --mail-type=ALL

set -euo pipefail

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

"${ACCELERATE_LAUNCH[@]}" --config_file accelerate_configs/single_gpu.yaml scripts/train.py \
    --experiment-config configs/experiments/pilot_xs.yaml \
    --model-config configs/models/xs.json

"${ACCELERATE_LAUNCH[@]}" --config_file accelerate_configs/single_gpu.yaml scripts/train.py \
    --experiment-config configs/experiments/pilot_s.yaml \
    --model-config configs/models/s.json

"${ACCELERATE_LAUNCH[@]}" --config_file accelerate_configs/single_gpu.yaml scripts/train.py \
    --experiment-config configs/experiments/pilot_m.yaml \
    --model-config configs/models/m.json

# Optional extra point beyond the README-required 3-run size sweep.
# Uncomment only if single-GPU memory and runtime still look safe.
# "${ACCELERATE_LAUNCH[@]}" --config_file accelerate_configs/single_gpu.yaml scripts/train.py \
#     --experiment-config configs/experiments/pilot_l.yaml \
#     --model-config configs/models/l.json
