import torch

from train import reduce_mean_across_ranks, should_run_interval


def test_should_run_interval_is_rank_independent() -> None:
    assert should_run_interval(global_step=100, interval=100)
    assert not should_run_interval(global_step=99, interval=100)
    assert not should_run_interval(global_step=100, interval=0)


def test_reduce_mean_across_ranks_noops_without_initialized_distributed() -> None:
    value = reduce_mean_across_ranks(2.5, torch.device("cpu"))

    assert value == 2.5
