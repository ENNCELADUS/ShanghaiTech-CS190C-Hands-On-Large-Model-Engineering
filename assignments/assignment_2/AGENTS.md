# Repository Guidelines

## Project Structure & Module Organization

Core training code lives in `src/hw2/`, with shared utilities in `common.py` and dataset logic in `data.py`. Entry-point scripts are in `scripts/`: use `train.py` for pilot and scale-up runs and `evaluate.py` for checkpoint evaluation. Experiment YAMLs are under `configs/experiments/`, model JSON configs are under `configs/models/`, and `accelerate_configs/` contains launcher configs for single-GPU, DDP, and FSDP workflows. The assignment handout is in `README.md`; implementation notes are in `Guide.md`.

## Build, Test, and Development Commands

Create the environment with `uv`:

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Run a single-GPU pilot:

```bash
accelerate launch --config_file accelerate_configs/single_gpu.yaml scripts/train.py \
  --experiment-config configs/experiments/pilot_s.yaml \
  --model-config configs/models/s.json
```

Run evaluation:

```bash
accelerate launch --config_file accelerate_configs/single_gpu.yaml scripts/evaluate.py \
  --experiment-config configs/experiments/pilot_s.yaml \
  --model-config configs/models/s.json \
  --checkpoint-path path/to/checkpoint
```

## Coding Style & Naming Conventions

Use Python 3.11 with 4-space indentation and PEP 8 defaults. Prefer explicit, small helper functions over long inline blocks in training loops. Use `snake_case` for functions, variables, and YAML keys; keep config filenames descriptive and lowercase, for example `pilot_s.yaml`. Follow the starter naming already present in `src/hw2/` and keep `TODO(student)` markers intact until the implementation is complete.

## Testing Guidelines

This starter does not include a formal `tests/` suite yet, so validation is command-driven. Before submitting changes, run at least:

- a smoke training run with a small config,
- one evaluation pass on a saved checkpoint,
- a quick import check such as `python -c "import torch, transformers, accelerate"`.

If you add tests, place them in `tests/` and name files `test_*.py`.

## Commit & Pull Request Guidelines

The current history is minimal (`init`), so use short, imperative commit messages such as `finish validation loop` or `add tensorboard logging`. Keep each commit focused on one logical change. For pull requests, include:

- a short summary of what changed,
- the exact command(s) run for verification,
- any relevant loss curves, TensorBoard screenshots, or checkpoint notes for training-related changes.

## Security & Configuration Tips

Do not hardcode paths, tokens, or cluster-specific secrets. Keep large checkpoints and dataset caches out of Git. Prefer config-driven changes through `configs/` and `accelerate_configs/` instead of editing launcher logic inline.
