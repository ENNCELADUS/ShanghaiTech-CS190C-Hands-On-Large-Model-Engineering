from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import (
    AutoTokenizer,
    LlamaConfig,
    LlamaForCausalLM,
    default_data_collator,
    get_cosine_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hw2.common import count_trainable_parameters, ensure_dir, format_metrics, load_json, load_yaml, set_seed
from hw2.data import build_language_modeling_splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CS190C HW2 training script")
    parser.add_argument("--experiment-config", type=str, required=True)
    parser.add_argument("--model-config", type=str, required=True)
    parser.add_argument(
        "--output-dir-override",
        type=str,
        default=None,
        help="Optional output directory for matched backend comparisons.",
    )
    return parser.parse_args()


def create_accelerator(exp_config: dict) -> "Accelerator":
    return Accelerator(
        gradient_accumulation_steps=exp_config["gradient_accumulation_steps"],
        log_with="tensorboard",
        project_dir=exp_config["output_dir"],
    )


def build_dataloaders(exp_config: dict, tokenizer) -> tuple[DataLoader, DataLoader]:
    splits = build_language_modeling_splits(
        dataset_name=exp_config["dataset_name"],
        dataset_config_name=exp_config["dataset_config_name"],
        tokenizer=tokenizer,
        block_size=exp_config["block_size"],
        num_preprocessing_workers=exp_config["num_preprocessing_workers"],
    )
    train_dataloader = DataLoader(
        splits["train"],
        batch_size=exp_config["per_device_train_batch_size"],
        shuffle=True,
        collate_fn=default_data_collator,
    )
    val_dataloader = DataLoader(
        splits["validation"],
        batch_size=exp_config["per_device_eval_batch_size"],
        shuffle=False,
        collate_fn=default_data_collator,
    )
    return train_dataloader, val_dataloader


def prepare_training_components(accelerator, model, optimizer, train_dataloader, val_dataloader, lr_scheduler):
    return accelerator.prepare(model, optimizer, train_dataloader, val_dataloader, lr_scheduler)


def reset_cuda_peak_memory_stats() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def collect_cuda_memory_metrics(accelerator) -> tuple[dict[str, float], list[dict[str, float]]]:
    if torch.cuda.is_available():
        local_memory = torch.tensor(
            [
                torch.cuda.max_memory_allocated() / (1024**3),
                torch.cuda.max_memory_reserved() / (1024**3),
            ],
            device=accelerator.device,
            dtype=torch.float32,
        )
    else:
        local_memory = torch.zeros(2, device=accelerator.device, dtype=torch.float32)

    gathered_memory = accelerator.gather(local_memory).detach().cpu().view(-1, 2)
    per_gpu_memory = [
        {
            "rank": float(rank),
            "cuda_max_memory_allocated_gib": row[0].item(),
            "cuda_max_memory_reserved_gib": row[1].item(),
        }
        for rank, row in enumerate(gathered_memory)
    ]
    metrics = {
        "cuda_max_memory_allocated_gib": gathered_memory[:, 0].max().item(),
        "cuda_mean_memory_allocated_gib": gathered_memory[:, 0].mean().item(),
        "cuda_max_memory_reserved_gib": gathered_memory[:, 1].max().item(),
        "cuda_mean_memory_reserved_gib": gathered_memory[:, 1].mean().item(),
    }
    return metrics, per_gpu_memory


def format_per_gpu_memory(per_gpu_memory: list[dict[str, float]]) -> str:
    return " | ".join(
        "rank{rank:.0f}: allocated={cuda_max_memory_allocated_gib:.2f}GiB, "
        "reserved={cuda_max_memory_reserved_gib:.2f}GiB".format(**row)
        for row in per_gpu_memory
    )


@torch.no_grad()
def run_validation(accelerator, model, dataloader) -> dict[str, float]:
    model.eval()

    losses = []
    for batch in dataloader:
        outputs = model(**batch)
        batch_loss = outputs.loss.detach()
        batch_size = batch["input_ids"].shape[0]
        losses.append(accelerator.gather_for_metrics(batch_loss.repeat(batch_size)))

    if not losses:
        return {"val_loss": float("nan"), "val_perplexity": float("nan")}

    gathered_losses = torch.cat(losses)
    val_loss = gathered_losses.mean().item()
    try:
        val_perplexity = math.exp(val_loss)
    except OverflowError:
        val_perplexity = float("inf")

    return {
        "val_loss": val_loss,
        "val_perplexity": val_perplexity,
    }


def save_checkpoint(accelerator, model, tokenizer, output_dir: str, step: int) -> None:
    save_dir = Path(output_dir) / f"checkpoint-{step}"
    accelerator.wait_for_everyone()
    accelerator.save_state(str(save_dir))

    unwrapped_model = accelerator.unwrap_model(model)
    unwrapped_model.save_pretrained(
        save_dir / "hf_model",
        is_main_process=accelerator.is_main_process,
        save_function=accelerator.save,
        state_dict=accelerator.get_state_dict(model),
        safe_serialization=True,
    )
    if accelerator.is_main_process:
        tokenizer.save_pretrained(save_dir / "hf_model")

    accelerator.wait_for_everyone()


def main() -> None:
    args = parse_args()
    exp_config = load_yaml(args.experiment_config)
    if args.output_dir_override is not None:
        exp_config["output_dir"] = args.output_dir_override
    model_config_dict = load_json(args.model_config)

    ensure_dir(exp_config["output_dir"])
    set_seed(exp_config["seed"])

    accelerator = create_accelerator(exp_config)

    tokenizer = AutoTokenizer.from_pretrained(
        exp_config["tokenizer_name_or_path"],
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_config_dict["vocab_size"] = len(tokenizer)
    if tokenizer.bos_token_id is not None:
        model_config_dict["bos_token_id"] = tokenizer.bos_token_id
    if tokenizer.eos_token_id is not None:
        model_config_dict["eos_token_id"] = tokenizer.eos_token_id
    if tokenizer.pad_token_id is not None:
        model_config_dict["pad_token_id"] = tokenizer.pad_token_id

    train_dataloader, val_dataloader = build_dataloaders(exp_config, tokenizer)

    model_config = LlamaConfig(**model_config_dict)
    model = LlamaForCausalLM(model_config)
    model_parameter_count = count_trainable_parameters(model)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=exp_config["learning_rate"],
        weight_decay=exp_config["weight_decay"],
    )

    total_warmup_steps = int(exp_config["warmup_ratio"] * exp_config["max_train_steps"])
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=total_warmup_steps,
        num_training_steps=exp_config["max_train_steps"],
    )

    model, optimizer, train_dataloader, val_dataloader, lr_scheduler = prepare_training_components(
        accelerator,
        model,
        optimizer,
        train_dataloader,
        val_dataloader,
        lr_scheduler,
    )
    reset_cuda_peak_memory_stats()

    accelerator.init_trackers(
        project_name="cs190c-hw2",
        config={
            **exp_config,
            "model_parameters": model_parameter_count,
        },
    )

    progress_bar = tqdm(
        range(exp_config["max_train_steps"]),
        disable=not accelerator.is_local_main_process,
        desc="Training",
    )

    completed_steps = 0
    model.train()
    optimizer.zero_grad(set_to_none=True)
    training_start_time = time.perf_counter()

    while completed_steps < exp_config["max_train_steps"]:
        for batch in train_dataloader:
            with accelerator.accumulate(model):
                outputs = model(**batch)
                loss = outputs.loss
                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), exp_config["max_grad_norm"])

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if not accelerator.sync_gradients:
                continue

            completed_steps += 1
            progress_bar.update(1)

            if completed_steps % exp_config["logging_every_steps"] == 0:
                current_lr = lr_scheduler.get_last_lr()[0]
                accelerator.log(
                    {
                        "train_loss": accelerator.reduce(loss.detach(), reduction="mean").item(),
                        "learning_rate": current_lr,
                    },
                    step=completed_steps,
                )

            if completed_steps % exp_config["eval_every_steps"] == 0:
                metrics = run_validation(accelerator, model, val_dataloader)
                accelerator.log(metrics, step=completed_steps)
                if accelerator.is_main_process:
                    print(f"[step {completed_steps}] {format_metrics(metrics)}")
                model.train()

            if completed_steps % exp_config["save_every_steps"] == 0:
                save_checkpoint(accelerator, model, tokenizer, exp_config["output_dir"], completed_steps)

            if completed_steps >= exp_config["max_train_steps"]:
                break

    training_runtime_seconds = time.perf_counter() - training_start_time
    training_tokens = (
        completed_steps
        * exp_config["block_size"]
        * exp_config["per_device_train_batch_size"]
        * exp_config["gradient_accumulation_steps"]
        * accelerator.num_processes
    )
    benchmark_metrics, per_gpu_memory = collect_cuda_memory_metrics(accelerator)
    benchmark_metrics.update(
        {
            "train_runtime_seconds": training_runtime_seconds,
            "train_tokens": float(training_tokens),
            "train_tokens_per_second": training_tokens / training_runtime_seconds
            if training_runtime_seconds > 0
            else float("nan"),
        }
    )
    accelerator.log(benchmark_metrics, step=completed_steps)
    if accelerator.is_main_process:
        print(f"[benchmark] {format_metrics(benchmark_metrics)}")
        print(f"[benchmark_per_gpu] {format_per_gpu_memory(per_gpu_memory)}")

    final_metrics = run_validation(accelerator, model, val_dataloader)
    accelerator.log(final_metrics, step=completed_steps)
    if completed_steps % exp_config["save_every_steps"] != 0:
        save_checkpoint(accelerator, model, tokenizer, exp_config["output_dir"], completed_steps)
    if accelerator.is_main_process:
        print(f"[final] {format_metrics(final_metrics)}")

    accelerator.wait_for_everyone()
    accelerator.end_training()


if __name__ == "__main__":
    main()
