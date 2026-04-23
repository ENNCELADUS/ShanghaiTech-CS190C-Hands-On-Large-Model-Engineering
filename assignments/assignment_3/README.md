# Assignment 3: Manual LoRA Fine-Tuning for Qwen2.5-7B on GSM8K

This repository implements a minimal PyTorch/DeepSpeed scaffold for Assignment 3. It manually injects LoRA adapters into `Qwen/Qwen2.5-7B`, trains only on the `openai/gsm8k` train split, and evaluates on the provided `gsm8k_val.jsonl`.

## Run

```bash
uv sync --python 3.11
bash scripts/run_hpc.sh
```

For local tests:

```bash
uv run pytest
```

The full pipeline trains adapters, validates during training, evaluates the best adapter, and writes `results.jsonl` at the repository root.

## Configuration

All default parameters live in `configs/start.yaml`.

- Base model: `Qwen/Qwen2.5-7B`
- Local model path, if downloaded: `models/Qwen2.5-7B`
- Local GSM8K path, if downloaded: `data/gsm8k`
- LoRA: `r=16`, `alpha=32`, `dropout=0.05`
- LoRA targets: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
- Training: `epochs=3`, `micro_batch_size=1`, `gradient_accumulation_steps=64`, `learning_rate=2e-4`, `max_length=1024`
- Backend: Microsoft DeepSpeed, ZeRO stage 3
- Generation: deterministic decoding with `do_sample=false`

Temporary parameter changes can be passed through the single script:

```bash
bash scripts/run_hpc.sh --set training.learning_rate=1e-4 --set lora.r=32
```

## Results

Final accuracy: `TBD after full HPC run`

Hardware used: `TBD after full HPC run`

The final submission must include this README updated with the real accuracy and hardware, plus root-level `results.jsonl`.
