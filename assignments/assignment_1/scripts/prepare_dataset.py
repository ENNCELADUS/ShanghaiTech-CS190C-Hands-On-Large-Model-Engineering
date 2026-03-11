from __future__ import annotations

import argparse
import json

from cs336_basics.training_pipeline import DEFAULT_SPECIAL_TOKENS, prepare_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a BPE tokenizer and encode a text corpus into memmapped arrays.")
    parser.add_argument("--train-text", required=True, help="Path to the training text file.")
    parser.add_argument("--output-dir", required=True, help="Directory where tokenizer and token arrays will be written.")
    parser.add_argument("--valid-text", default=None, help="Optional validation text file. If omitted, split train text.")
    parser.add_argument("--valid-fraction", type=float, default=0.1, help="Validation split fraction when --valid-text is absent.")
    parser.add_argument("--vocab-size", type=int, default=2048, help="Tokenizer vocabulary size including special tokens.")
    parser.add_argument(
        "--special-token",
        action="append",
        dest="special_tokens",
        default=None,
        help="Special token to preserve during training and encoding. Repeat for multiple tokens.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = prepare_dataset(
        train_text_path=args.train_text,
        output_dir=args.output_dir,
        valid_text_path=args.valid_text,
        valid_fraction=args.valid_fraction,
        vocab_size=args.vocab_size,
        special_tokens=args.special_tokens or DEFAULT_SPECIAL_TOKENS,
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
