# CS190C HW2 Experiment Summary

This document summarizes the current experiment set for Assignment 2 and aligns it with `README.md` and `Guide.md`.

## Assignment Requirements

| Requirement | Source | Current status |
| --- | --- | --- |
| Run 3 learning-rate sweep pilots on model `S` | `README.md`, Part B | Done |
| Run 3 model-size sweep pilots using the best LR | `README.md`, Part B; `Guide.md` | Done |
| Keep tokenizer, sequence length, token budget, optimizer family, and LR schedule fixed during size sweep | `README.md`, Part B | Done |
| Choose one final configuration based on the pilot study and train it on 2 GPUs | `README.md`, Part C | Done for `final_s` |
| Final run must increase at least two of: GPU count, model size, total tokens, effective batch size | `README.md`, Part C | Done |
| Submit TensorBoard logs for Part C and report final validation results | `README.md`, Submission | Done for `final_s` |
| Optional FSDP/DeepSpeed comparison | `README.md`, Part D | Done |

## Evidence Used

| Source | Purpose |
| --- | --- |
| `README.md` | Assignment requirements and report questions |
| `Guide.md` | Required pilot workflow and config guidance |
| `configs/experiments/pilot_s_lr1e4.yaml` | Low-LR `S` pilot config |
| `configs/experiments/pilot_s_lr8e4.yaml` | Best-LR `S` pilot config |
| `configs/experiments/pilot_s_lr2e3.yaml` | Too-high-LR `S` pilot config |
| `configs/experiments/pilot_xs.yaml` | `XS` size-sweep config using best LR |
| `configs/experiments/pilot_s.yaml` | `S` size-sweep config using best LR |
| `configs/experiments/pilot_m.yaml` | `M` size-sweep config using best LR |
| `configs/experiments/final_s.yaml` | Final 2-GPU `S` config |
| `configs/experiments/final_m.yaml` | Final 2-GPU `M` config |
| `scripts/run_final_scaleup.sh` | Final 2-GPU launcher |
| `slurm_pilot_886532.out` | Current LR sweep validation results |
| `slurm_size_sweep_891875.out` | Current size sweep validation results |
| `slurm_bonus_cs190c-hw2-bonus_895014.out` | Final `S` run with default 2-GPU DDP |
| `slurm_bonus_cs190c-hw2-bonus_894969.out` | Bonus DeepSpeed comparison |
| `slurm_bonus_cs190c-hw2-bonus_895012.out` | Bonus FSDP comparison |
| `/public/home/wangar2023/CS190C-2026Spring-Assignment2/outputs/final_s_ddp` | Detailed TensorBoard logs on HPC |
| `/public/home/wangar2023/CS190C-2026Spring-Assignment2/outputs/final_s_deepspeed` | Detailed TensorBoard logs on HPC |
| `/public/home/wangar2023/CS190C-2026Spring-Assignment2/outputs/final_s_fsdp` | Detailed TensorBoard logs on HPC |

## Common Setup

| Setting | Pilot runs | Final `S` run and bonus backends |
| --- | --- | --- |
| Dataset | `roneneldan/TinyStories` | `roneneldan/TinyStories` |
| Tokenizer | `roneneldan/TinyStories-33M` | `roneneldan/TinyStories-33M` |
| Sequence length | 512 | 512 |
| Weight decay | 0.1 | 0.1 |
| Warmup ratio | 0.02 | 0.02 |
| LR schedule | Cosine with warmup | Cosine with warmup |
| Seed | 42 | 42 |
| Hardware | 1 x TITAN RTX | 2 x TITAN RTX |
| Model used in completed final run | N/A | `S` |

## Token Budgets

| Run type | GPUs | Per-device batch | Grad accumulation | Effective global batch | Steps | Tokens per step | Total training tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pilot | 1 | 8 | 4 | 32 sequences | 1200 | 16,384 | 19,660,800 |
| Final scale-up | 2 | 8 | 4 | 64 sequences | 6000 | 32,768 | 196,608,000 |

The final configuration increases GPU count, effective batch size, and total training tokens relative to the pilot runs.

## Part B. Pilot Results

### 1. Learning-rate sweep on model `S`

Run order follows `scripts/run.sh`: `1e-4`, `8e-4`, `2e-3`.

| Rank | Run | Model | Params | LR | Final val loss | Final val perplexity | Interpretation |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | `pilot_s_lr8e4` | `S` | 66.64M | `8e-4` | 2.2061 | 9.0806 | Best LR in this sweep |
| 2 | `pilot_s_lr2e3` | `S` | 66.64M | `2e-3` | 2.6279 | 13.8450 | Too large; still learns but generalizes worse |
| 3 | `pilot_s_lr1e4` | `S` | 66.64M | `1e-4` | 2.8597 | 17.4563 | Too small; optimization is slow |

Takeaways:

- `8e-4` is the selected learning rate for the model-size sweep.
- The wider LR range brackets the useful region: `1e-4` under-trains, while `2e-3` is harmful.
- This is stronger evidence than a monotonic sweep because it shows both sides of the LR tradeoff.

### 2. Model-size sweep using best LR

Run order follows `scripts/run_size_sweep.sh`: `XS`, `S`, `M`. All three use `8e-4`, sequence length 512, the same token budget, AdamW, and the same LR schedule.

| Rank | Run | Model | Params | LR | Final val loss | Final val perplexity | Interpretation |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | `size_sweep_s` | `S` | 66.64M | `8e-4` | 2.2061 | 9.0806 | Best controlled size-sweep result |
| 2 | `size_sweep_m` | `M` | 117.38M | `8e-4` | 2.2332 | 9.3298 | Slightly worse than `S` at the shared LR |
| 3 | `size_sweep_xs` | `XS` | 34.64M | `8e-4` | 2.3652 | 10.6461 | Under-capacity relative to `S` |

Takeaways:

- `S @ 8e-4` is the best result under the strictly controlled size-sweep setup.
- `M` is close to `S`, but not better at the shared `8e-4` learning rate.
- This result suggests that larger model size alone did not improve validation performance under the pilot token budget and LR chosen from the `S` sweep.

## Part C. Final 2-GPU Scale-Up

Two comparable final configs are prepared so the final comparison changes model size only while keeping all training settings equal:

| Config | Model | Params | GPUs | LR | Steps | Effective batch | Total tokens | Output dir |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `final_s.yaml` | `S` | 66.64M | 2 x TITAN RTX | `8e-4` | 6000 | 64 sequences | 196.61M | `outputs/final_s` |
| `final_m.yaml` | `M` | 117.38M | 2 x TITAN RTX | `8e-4` | 6000 | 64 sequences | 196.61M | `outputs/final_m` |

The completed final run uses the pilot winner `final_s` under the default 2-GPU DDP backend.

### Completed Part C Result: `final_s` with default DDP

| Run | Backend | Model | Final val loss | Final val perplexity | Runtime | Tokens/sec | Max alloc / GPU | Max reserved / GPU |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `final_s_ddp` | DDP | `S` | 1.5751 | 4.8315 | 11,291.69 s | 17,411.74 | 6.45 GiB | 6.99 GiB |

Compared with the main pilot baseline `S @ 8e-4`:

| Factor | Pilot `S @ 8e-4` | Final `S @ 8e-4` |
| --- | --- | --- |
| Number of GPUs | 1 | 2 |
| Model size | `S` | `S` |
| Total training tokens | 19.66M | 196.61M |
| Effective batch size | 32 sequences | 64 sequences |

This final run satisfies the README requirement to increase at least two factors relative to the main pilot run.

## Part D. Bonus Backend Comparison

The bonus experiment compares the default multi-GPU setup (DDP) against DeepSpeed and FSDP using the same `final_s.yaml` configuration.

| Backend | Slurm log | Final val loss | Final val perplexity | Runtime | Tokens/sec | Max alloc / GPU | Max reserved / GPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DDP | `895014` | 1.5751 | 4.8315 | 11,291.69 s | 17,411.74 | 6.45 GiB | 6.99 GiB |
| DeepSpeed | `894969` | 1.5743 | 4.8276 | 10,458.79 s | 18,798.34 | 5.76 GiB | 7.00 GiB |
| FSDP | `895012` | 1.5801 | 4.8553 | 17,597.49 s | 11,172.51 | 5.22 GiB | 6.62 GiB |

Comparison summary:

- Best validation result: DeepSpeed (`val_loss=1.5743`, `val_perplexity=4.8276`)
- Fastest throughput: DeepSpeed (`18,798.34` tokens/sec), about `8.0%` faster than DDP
- Lowest allocated memory: FSDP (`5.22 GiB` per GPU)
- Lowest reserved memory: FSDP (`6.62 GiB` per GPU)
- Slowest backend: FSDP, about `35.8%` lower throughput than DDP

Interpretation:

- DeepSpeed gives the best overall balance in this completed bonus comparison: slightly better validation, faster training, and lower allocated memory than DDP.
- FSDP provides the most memory headroom but pays for it with much lower throughput and slightly worse validation.
- The current bonus run keeps the model and batch fixed across all three backends, so it does not directly prove a larger model or larger batch was enabled. However, the lower memory footprint of FSDP suggests it would be the most promising backend to try first if pushing to a larger model or batch in a follow-up run. This last point is an inference from the memory measurements.

## Report-Ready Answers

| README report question | Current answer |
| --- | --- |
| What pilot experiments did you run? | A 3-run LR sweep on `S`, followed by a 3-run model-size sweep over `XS/S/M` using the best LR from the LR sweep |
| What trends did you observe? | `8e-4` was best for `S`; `1e-4` under-trained and `2e-3` hurt validation performance. In the size sweep, `S` beat `XS` and slightly beat `M` under the shared `8e-4` LR |
| How did those trends affect your final scale-up decision? | The final Part C run uses the pilot winner `S`, scales to 2 GPUs, increases total tokens 10x, and doubles effective batch size |
| What were your final validation results? | For the completed default DDP final run: `val_loss=1.5751`, `val_perplexity=4.8315` |
| Did the large run behave as expected? | Yes. Validation improved substantially over the pilot run, then flattened late in training without instability |
| If you tried FSDP or DeepSpeed, how much memory did they save? | DeepSpeed reduced allocated memory by about `0.69 GiB` per GPU vs DDP, while FSDP reduced allocated memory by about `1.23 GiB` per GPU and reserved memory by about `0.37 GiB` per GPU |

## Current Conclusion

The current experiment set satisfies the README and Guide requirements:

- The LR sweep identifies `8e-4` as the best LR for `S`.
- The size sweep uses that LR and keeps the required controls fixed.
- The best controlled pilot result is `S @ 8e-4` with `val_loss=2.2061` and `val_perplexity=9.0806`.
- The completed final scale-up run uses `S @ 8e-4` on 2 x TITAN RTX GPUs and reaches `val_loss=1.5751`, `val_perplexity=4.8315`.
- The bonus backend comparison shows that DeepSpeed is the best overall backend in the completed comparison, while FSDP provides the most memory headroom.

