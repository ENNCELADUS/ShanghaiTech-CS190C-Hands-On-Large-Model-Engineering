from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from config import apply_overrides, load_config
from data import format_prompt, load_validation_records
from model import build_model_and_tokenizer, load_lora_checkpoint
from utils import answers_match, extract_ground_truth, move_batch_to_device, parse_final_answer, set_seed, write_jsonl


@torch.no_grad()
def evaluate_records(
    model: torch.nn.Module,
    tokenizer: Any,
    records: list[dict[str, str]],
    output_path: str | Path,
    generation_config: dict[str, Any],
    device: torch.device,
    prompt_template: str = "Question: {question}\nAnswer:",
) -> float:
    model.eval()
    rows: list[dict[str, Any]] = []
    correct = 0
    for record in tqdm(records, desc="evaluate", disable=len(records) < 2):
        prompt = format_prompt(record["question"], prompt_template)
        encoded = tokenizer(prompt, return_tensors="pt")
        encoded = move_batch_to_device(encoded, device)
        generated = model.generate(
            **encoded,
            max_new_tokens=int(generation_config.get("max_new_tokens", 256)),
            do_sample=bool(generation_config.get("do_sample", False)),
            temperature=float(generation_config.get("temperature", 1.0)),
            top_p=float(generation_config.get("top_p", 1.0)),
            pad_token_id=getattr(tokenizer, "pad_token_id", None),
            eos_token_id=getattr(tokenizer, "eos_token_id", None),
        )
        model_output = tokenizer.decode(generated[0], skip_special_tokens=True)
        parsed_answer = parse_final_answer(model_output)
        ground_truth = extract_ground_truth(record["answer"])
        is_correct = answers_match(parsed_answer, ground_truth)
        correct += int(is_correct)
        rows.append(
            {
                "question": record["question"],
                "ground_truth": ground_truth,
                "model_output": model_output,
                "parsed_answer": parsed_answer,
                "is_correct": is_correct,
            }
        )
    write_jsonl(output_path, rows)
    return correct / len(records) if records else 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate manual LoRA Qwen on GSM8K validation JSONL.")
    parser.add_argument("--config", default="configs/start.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = apply_overrides(load_config(args.config), args.overrides)
    set_seed(int(cfg["training"]["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = build_model_and_tokenizer(cfg)
    load_lora_checkpoint(model, args.checkpoint)
    model.to(device)
    output_path = args.output or cfg["output"]["results_path"]
    accuracy = evaluate_records(
        model=model,
        tokenizer=tokenizer,
        records=load_validation_records(cfg),
        output_path=output_path,
        generation_config=cfg["generation"],
        device=device,
        prompt_template=cfg["data"]["prompt_template"],
    )
    print(f"accuracy={accuracy:.4f}")


if __name__ == "__main__":
    main()
