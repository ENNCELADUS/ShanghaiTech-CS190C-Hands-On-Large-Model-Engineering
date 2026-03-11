from __future__ import annotations

import argparse
import json

import torch

from cs336_basics.assignment1 import load_checkpoint
from cs336_basics.training_pipeline import ModelConfig, TrainConfig, TransformerLM, detect_device, generate_text, load_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text from a trained checkpoint.")
    parser.add_argument("--run-dir", required=True, help="Training run directory containing run_config.json and checkpoints.")
    parser.add_argument("--data-dir", required=True, help="Prepared dataset directory containing tokenizer.pt.")
    parser.add_argument("--checkpoint", default="best_checkpoint.pt", help="Checkpoint filename relative to --run-dir.")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_config = json.loads(open(f"{args.run_dir}/run_config.json", encoding="utf-8").read())
    model_config = ModelConfig(**run_config["model_config"])
    train_config = TrainConfig(**run_config["train_config"])
    device = detect_device(args.device or train_config.device)

    model = TransformerLM(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    load_checkpoint(f"{args.run_dir}/{args.checkpoint}", model=model, optimizer=optimizer)
    tokenizer = load_tokenizer(f"{args.data_dir}/tokenizer.pt")

    output = generate_text(
        model,
        tokenizer,
        prompt=args.prompt,
        device=device,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    print(output)


if __name__ == "__main__":
    main()
