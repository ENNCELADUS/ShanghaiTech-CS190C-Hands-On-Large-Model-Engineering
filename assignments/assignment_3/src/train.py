from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import apply_overrides, deepspeed_config, load_config, run_dir, save_resolved_config
from data import SFTDataset, collate_batch, load_train_records, load_validation_records
from model import build_model_and_tokenizer, save_lora_checkpoint, trainable_parameter_summary
from utils import ensure_dir, is_main_process, move_batch_to_device, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train manual LoRA adapters for Qwen2.5-7B on GSM8K.")
    parser.add_argument("--config", default="configs/start.yaml")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    # DeepSpeed injects this argument for each worker process.
    parser.add_argument("--local_rank", "--local-rank", dest="local_rank", type=int, default=-1)
    return parser.parse_args()


def make_loader(records: list[dict[str, str]], tokenizer: Any, cfg: dict[str, Any], shuffle: bool) -> DataLoader:
    dataset = SFTDataset(
        records=records,
        tokenizer=tokenizer,
        prompt_template=cfg["data"]["prompt_template"],
        max_length=int(cfg["training"]["max_length"]),
    )
    return DataLoader(
        dataset,
        batch_size=int(cfg["training"]["micro_batch_size"]),
        shuffle=shuffle,
        collate_fn=lambda batch: collate_batch(batch, tokenizer.pad_token_id),
    )


def distributed_is_initialized() -> bool:
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def barrier_if_distributed() -> None:
    if distributed_is_initialized():
        torch.distributed.barrier()


def should_run_interval(global_step: int, interval: int) -> bool:
    return interval > 0 and global_step > 0 and global_step % interval == 0


def reduce_mean_across_ranks(value: float, device: torch.device) -> float:
    if not distributed_is_initialized():
        return value
    tensor = torch.tensor(value, dtype=torch.float32, device=device)
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
    tensor /= torch.distributed.get_world_size()
    return float(tensor.cpu())


@torch.no_grad()
def validation_loss(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    losses: list[float] = []
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        output = model(**batch)
        losses.append(float(output.loss.detach().cpu()))
    model.train()
    local_loss = sum(losses) / len(losses) if losses else 0.0
    return reduce_mean_across_ranks(local_loss, device)


def save_checkpoint_on_main(model: torch.nn.Module, path: Path, metadata: dict[str, Any]) -> None:
    barrier_if_distributed()
    if is_main_process():
        save_lora_checkpoint(model, path, metadata)
    barrier_if_distributed()


def train(cfg: dict[str, Any]) -> Path:
    set_seed(int(cfg["training"]["seed"]))
    save_resolved_config(cfg)
    output_dir = ensure_dir(run_dir(cfg))
    model, tokenizer = build_model_and_tokenizer(cfg)

    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )

    if cfg["distributed"]["backend"] == "deepspeed":
        import deepspeed

        model_engine, optimizer, train_loader, _ = deepspeed.initialize(
            model=model,
            optimizer=optimizer,
            training_data=SFTDataset(
                records=load_train_records(cfg),
                tokenizer=tokenizer,
                prompt_template=cfg["data"]["prompt_template"],
                max_length=int(cfg["training"]["max_length"]),
            ),
            collate_fn=lambda batch: collate_batch(batch, tokenizer.pad_token_id),
            config=deepspeed_config(cfg),
        )
        model = model_engine
        device = model_engine.device
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        train_loader = make_loader(load_train_records(cfg), tokenizer, cfg, shuffle=True)

    val_loader = make_loader(load_validation_records(cfg), tokenizer, cfg, shuffle=False)
    best_loss = float("inf")
    global_step = 0
    epochs = int(cfg["training"]["epochs"])

    if is_main_process():
        print(f"trainable_parameters={trainable_parameter_summary(model)}")

    for epoch in range(epochs):
        model.train()
        iterator = tqdm(train_loader, desc=f"epoch {epoch + 1}/{epochs}", disable=not is_main_process())
        for batch in iterator:
            batch = move_batch_to_device(batch, device)
            output = model(**batch)
            loss = output.loss
            if hasattr(model, "backward"):
                model.backward(loss)
                model.step()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["training"]["max_grad_norm"]))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if should_run_interval(global_step, int(cfg["training"]["validation_interval_steps"])):
                # With ZeRO/DDP all ranks must enter eval forwards together; rank-only
                # validation desynchronizes collectives and triggers NCCL timeouts.
                current_loss = validation_loss(model, val_loader, device)
                if current_loss < best_loss:
                    best_loss = current_loss
                    save_checkpoint_on_main(model, output_dir / "best", {"step": global_step, "val_loss": best_loss})

            if should_run_interval(global_step, int(cfg["training"]["save_interval_steps"])):
                save_checkpoint_on_main(model, output_dir / f"step_{global_step}", {"step": global_step})

    save_checkpoint_on_main(model, output_dir / "last", {"step": global_step})
    if best_loss == float("inf"):
        save_checkpoint_on_main(model, output_dir / "best", {"step": global_step, "val_loss": None})
    return output_dir / "best"


def main() -> None:
    args = parse_args()
    cfg = apply_overrides(load_config(args.config), args.overrides)
    best_path = train(cfg)
    if is_main_process():
        print(f"best_checkpoint={best_path}")


if __name__ == "__main__":
    main()
