from pathlib import Path

import pytest

from config import apply_overrides, deepspeed_config, load_config, save_resolved_config, validate_config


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
