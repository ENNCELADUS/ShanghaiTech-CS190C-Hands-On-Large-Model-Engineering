from pathlib import Path

import pytest

from config import (
    apply_overrides,
    best_checkpoint_dir,
    deepspeed_config,
    load_config,
    results_path,
    save_resolved_config,
    validate_config,
)


def test_start_config_has_required_assignment_contract() -> None:
    cfg = load_config("configs/start.yaml")

    validate_config(cfg)
    assert cfg["model"]["name"] == "Qwen/Qwen2.5-7B"
    assert cfg["model"]["local_path"] == "models/Qwen2.5-7B"
    assert cfg["data"]["train_dataset"] == "openai/gsm8k"
    assert cfg["data"]["local_dataset_path"] == "data/gsm8k"
    assert cfg["data"]["train_split"] == "train"
    assert cfg["data"]["validation_path"] == "gsm8k_val.jsonl"
    assert cfg["distributed"]["backend"] == "deepspeed"
    assert cfg["deepspeed"]["zero_stage"] == 3
    assert cfg["generation"]["do_sample"] is False


def test_speedup_config_is_controlled_against_completed_start_baseline() -> None:
    start_cfg = load_config("configs/start.yaml")
    speedup_cfg = load_config("configs/speedup.yaml")

    validate_config(speedup_cfg)
    assert speedup_cfg["data"] == start_cfg["data"]
    assert speedup_cfg["lora"] == start_cfg["lora"]
    assert speedup_cfg["distributed"] == start_cfg["distributed"]
    assert speedup_cfg["deepspeed"] == start_cfg["deepspeed"]

    assert speedup_cfg["model"] | {"gradient_checkpointing": True} == start_cfg["model"]

    controlled_training_changes = {
        "micro_batch_size",
        "gradient_accumulation_steps",
        "validation_interval_steps",
        "save_interval_steps",
    }
    for key, value in start_cfg["training"].items():
        if key not in controlled_training_changes:
            assert speedup_cfg["training"][key] == value

    assert (
        speedup_cfg["training"]["micro_batch_size"]
        * speedup_cfg["training"]["gradient_accumulation_steps"]
        == start_cfg["training"]["micro_batch_size"]
        * start_cfg["training"]["gradient_accumulation_steps"]
    )


def test_speedup_config_uses_throughput_oriented_settings() -> None:
    cfg = load_config("configs/speedup.yaml")

    validate_config(cfg)
    assert cfg["deepspeed"]["zero_stage"] == 3
    assert cfg["model"]["gradient_checkpointing"] is False
    assert cfg["training"]["micro_batch_size"] == 4
    assert cfg["training"]["gradient_accumulation_steps"] == 16
    assert cfg["training"]["validation_interval_steps"] == 500
    assert cfg["training"]["save_interval_steps"] == 500
    assert cfg["generation"]["max_new_tokens"] == 256
    assert cfg["run"]["train"] is False


def test_speedup_config_writes_to_distinct_output_locations() -> None:
    start_cfg = load_config("configs/start.yaml")
    speedup_cfg = load_config("configs/speedup.yaml")

    assert best_checkpoint_dir(speedup_cfg) != best_checkpoint_dir(start_cfg)
    assert results_path(speedup_cfg) != results_path(start_cfg)
    assert results_path(speedup_cfg) == Path("outputs/qwen25_7b_lora_gsm8k_speedup/results.jsonl")


def test_apply_overrides_parses_nested_values() -> None:
    cfg = load_config("configs/start.yaml")

    updated = apply_overrides(
        cfg,
        [
            "lora.r=32",
            "training.learning_rate=1e-4",
            "generation.do_sample=true",
            "output.run_name=test_run",
        ],
    )

    assert updated["lora"]["r"] == 32
    assert updated["training"]["learning_rate"] == pytest.approx(1e-4)
    assert updated["generation"]["do_sample"] is True
    assert updated["output"]["run_name"] == "test_run"


def test_save_resolved_config_writes_run_specific_yaml(tmp_path: Path) -> None:
    cfg = load_config("configs/start.yaml")
    cfg["output"]["output_dir"] = str(tmp_path)
    cfg["output"]["run_name"] = "unit"

    path = save_resolved_config(cfg)

    assert path == tmp_path / "unit" / "resolved_config.yaml"
    assert path.exists()


def test_deepspeed_config_omits_disabled_offload_blocks() -> None:
    cfg = load_config("configs/start.yaml")

    ds_cfg = deepspeed_config(cfg)

    assert ds_cfg["zero_optimization"] == {"stage": 3}
