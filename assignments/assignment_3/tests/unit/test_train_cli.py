import sys

import train


def test_train_parser_accepts_deepspeed_local_rank_equals(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["train.py", "--config", "configs/start.yaml", "--local_rank=3"],
    )

    args = train.parse_args()

    assert args.config == "configs/start.yaml"
    assert args.local_rank == 3


def test_train_parser_accepts_deepspeed_local_rank_space(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["train.py", "--local_rank", "0", "--set", "training.epochs=1"],
    )

    args = train.parse_args()

    assert args.local_rank == 0
    assert args.overrides == ["training.epochs=1"]
