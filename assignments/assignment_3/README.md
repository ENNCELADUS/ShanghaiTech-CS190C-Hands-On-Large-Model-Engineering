# Assignment 3: Manual LoRA Fine-Tuning for Qwen2.5-7B on GSM8K

This repository implements LoRA manually for `Qwen/Qwen2.5-7B` and fine-tunes it on the `openai/gsm8k` training split. Evaluation is performed only on the provided `gsm8k_val.jsonl` file.

## Final Result

The submitted speedup run achieves **0.7700 accuracy** on `gsm8k_val.jsonl`.

The final prediction file required by the assignment is:

- `results.jsonl`

Each line contains `question`, `ground_truth`, `model_output`, `parsed_answer`, and `is_correct`.

## Speedup Experiment

The final run used `configs/speedup.yaml` and `scripts/run_hpc_speedup.sh`.

| Item | Value |
| --- | --- |
| Base model | `Qwen/Qwen2.5-7B` |
| Local model path | `models/Qwen2.5-7B` |
| Dataset | `openai/gsm8k`, train split only |
| Validation file | `gsm8k_val.jsonl` |
| Hardware | 1 HPC node, 4 x NVIDIA A40 GPUs, 48 GB per GPU |
| Distributed backend | DeepSpeed ZeRO stage 3 |
| Precision | bfloat16 |
| Epochs | 3 |
| Learning rate | `2.0e-4` |
| Weight decay | `0.0` |
| Max sequence length | 1024 |
| Micro batch size per GPU | 4 |
| Gradient accumulation steps | 16 |
| World size | 4 |
| Effective train batch size | 256 |
| Generation | greedy decoding, `max_new_tokens=256` |

LoRA hyperparameters:

| Parameter | Value |
| --- | --- |
| Rank `r` | 16 |
| Alpha | 32 |
| Dropout | 0.05 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |

The speedup configuration keeps the same effective batch size as the starting run, but increases per-GPU micro batch size from 1 to 4 and reduces gradient accumulation from 64 to 16. 

## Comparison

| Run | Config | Accuracy | Throughput observed in Slurm log |
| --- | --- | ---: | ---: |
| Start | `configs/start.yaml` | 0.7100 | about 0.917 samples/sec |
| Speedup | `configs/speedup.yaml` | 0.7700 | about 4.78 samples/sec |

## Running

Install dependencies:

```bash
uv sync --python 3.11
```

Run the speedup experiment on the HPC cluster:

```bash
bash scripts/run_hpc_speedup.sh
```