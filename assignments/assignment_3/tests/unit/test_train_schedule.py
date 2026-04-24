import torch

import train
from train import reduce_mean_across_ranks, should_run_interval


def test_should_run_interval_is_rank_independent() -> None:
    assert should_run_interval(global_step=100, interval=100)
    assert not should_run_interval(global_step=99, interval=100)
    assert not should_run_interval(global_step=100, interval=0)


def test_reduce_mean_across_ranks_noops_without_initialized_distributed() -> None:
    value = reduce_mean_across_ranks(2.5, torch.device("cpu"))

    assert value == 2.5


def test_save_checkpoint_on_main_enters_save_helper_on_non_main_rank(monkeypatch, tmp_path) -> None:
    calls = []

    monkeypatch.setattr(train, "barrier_if_distributed", lambda: None)
    monkeypatch.setattr(train, "is_main_process", lambda: False)

    def fake_save_lora_checkpoint(model, path, metadata, save=True):
        calls.append((model, path, metadata, save))
        return path / "adapter.pt"

    monkeypatch.setattr(train, "save_lora_checkpoint", fake_save_lora_checkpoint)

    model = torch.nn.Linear(1, 1)
    train.save_checkpoint_on_main(model, tmp_path / "best", {"step": 1})

    assert calls == [(model, tmp_path / "best", {"step": 1}, False)]
