from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM, default_data_collator

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hw2.common import ensure_dir, format_metrics, load_json, load_yaml
from hw2.data import build_language_modeling_splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CS190C HW2 evaluation script")
    parser.add_argument("--experiment-config", type=str, required=True)
    parser.add_argument("--model-config", type=str, required=True)
    parser.add_argument("--checkpoint-path", type=str, required=True)
    parser.add_argument(
        "--output-dir-override",
        type=str,
        default=None,
        help="Optional output directory for matched backend comparisons.",
    )
    return parser.parse_args()


def create_accelerator() -> "Accelerator":
    return Accelerator()


def build_eval_dataloader(exp_config: dict, tokenizer) -> DataLoader:
    splits = build_language_modeling_splits(
        dataset_name=exp_config["dataset_name"],
        dataset_config_name=exp_config["dataset_config_name"],
        tokenizer=tokenizer,
        block_size=exp_config["block_size"],
        num_preprocessing_workers=exp_config["num_preprocessing_workers"],
    )
    return DataLoader(
        splits["validation"],
        batch_size=exp_config["per_device_eval_batch_size"],
        shuffle=False,
        collate_fn=default_data_collator,
    )


@torch.no_grad()
def evaluate(accelerator, model, dataloader) -> dict[str, float]:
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


def main() -> None:
    args = parse_args()
    exp_config = load_yaml(args.experiment_config)
    if args.output_dir_override is not None:
        exp_config["output_dir"] = args.output_dir_override
    model_config_dict = load_json(args.model_config)

    ensure_dir(Path(exp_config["output_dir"]) / "eval")

    accelerator = create_accelerator()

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

    model_config = LlamaConfig(**model_config_dict)
    checkpoint_path = Path(args.checkpoint_path)
    hf_model_dir = checkpoint_path / "hf_model"
    if hf_model_dir.is_dir():
        model = LlamaForCausalLM.from_pretrained(hf_model_dir, config=model_config)
    else:
        model = LlamaForCausalLM(model_config)

    eval_dataloader = build_eval_dataloader(exp_config, tokenizer)

    model, eval_dataloader = accelerator.prepare(model, eval_dataloader)
    if not hf_model_dir.is_dir():
        accelerator.load_state(str(checkpoint_path))

    metrics = evaluate(accelerator, model, eval_dataloader)

    if accelerator.is_main_process:
        print(format_metrics(metrics))


if __name__ == "__main__":
    main()
