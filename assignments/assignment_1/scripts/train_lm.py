from __future__ import annotations

import argparse
import json

from cs336_basics.training_pipeline import ModelConfig, TrainConfig, train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a small Transformer LM on memmapped token arrays.")
    parser.add_argument("--data-dir", required=True, help="Directory produced by prepare_dataset.py.")
    parser.add_argument("--output-dir", required=True, help="Directory for checkpoints and run metadata.")

    parser.add_argument("--context-length", type=int, default=64)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=512)
    parser.add_argument("--rope-theta", type=float, default=10000.0)

    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--train-steps", type=int, default=100)
    parser.add_argument("--eval-interval", type=int, default=20)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--log-interval", type=int, default=5)
    parser.add_argument("--max-learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=3e-5)
    parser.add_argument("--warmup-iters", type=int, default=10)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None, help="Override device selection. Examples: cpu, cuda, mps.")

    parser.add_argument("--sample-prompt", default="Once upon a time")
    parser.add_argument("--sample-every", type=int, default=0, help="Generate a sample every N eval steps. 0 disables.")
    parser.add_argument("--sample-max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--vocab-size", type=int, default=None, help="Override vocab size from dataset metadata.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = json.loads(open(f"{args.data_dir}/dataset_metadata.json", encoding="utf-8").read())

    model_config = ModelConfig(
        vocab_size=args.vocab_size or metadata["vocab_size"],
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
    )
    train_config = TrainConfig(
        batch_size=args.batch_size,
        train_steps=args.train_steps,
        eval_interval=args.eval_interval,
        eval_batches=args.eval_batches,
        log_interval=args.log_interval,
        max_learning_rate=args.max_learning_rate,
        min_learning_rate=args.min_learning_rate,
        warmup_iters=args.warmup_iters,
        weight_decay=args.weight_decay,
        beta1=args.beta1,
        beta2=args.beta2,
        eps=args.eps,
        max_grad_norm=args.max_grad_norm,
        seed=args.seed,
        sample_prompt=args.sample_prompt,
        sample_every=args.sample_every,
        sample_max_new_tokens=args.sample_max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        device=args.device,
    )
    result = train_model(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_config=model_config,
        train_config=train_config,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
