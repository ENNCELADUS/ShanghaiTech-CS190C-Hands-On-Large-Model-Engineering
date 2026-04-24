from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from utils import ensure_dir

REQUIRED_SECTIONS = (
    "model",
    "data",
    "lora",
    "training",
    "distributed",
    "deepspeed",
    "generation",
    "output",
)


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict[str, Any]) -> None:
    missing = [section for section in REQUIRED_SECTIONS if section not in cfg]
    if missing:
        raise ValueError(f"Missing config sections: {', '.join(missing)}")

    if cfg["model"].get("name") != "Qwen/Qwen2.5-7B":
        raise ValueError("Assignment requires model.name to be Qwen/Qwen2.5-7B")
    if cfg["data"].get("train_dataset") != "openai/gsm8k":
        raise ValueError("Assignment requires training data from openai/gsm8k")
    if cfg["data"].get("train_split") != "train":
        raise ValueError("Assignment requires data.train_split=train")
    if cfg["data"].get("validation_path") != "gsm8k_val.jsonl":
        raise ValueError("Assignment requires validation_path=gsm8k_val.jsonl")
    if cfg["distributed"].get("backend") != "deepspeed":
        raise ValueError("Default distributed backend must be deepspeed")
    zero_stage = int(cfg["deepspeed"].get("zero_stage"))
    if zero_stage not in {2, 3}:
        raise ValueError("deepspeed.zero_stage must be 2 or 3")


def parse_override_value(raw: str) -> Any:
    lowered = raw.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"none", "null"}:
        return None
    try:
        if any(marker in raw for marker in (".", "e", "E")):
            return float(raw)
        return int(raw)
    except ValueError:
        return raw


def set_nested(cfg: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    if not parts:
        raise ValueError("Override key cannot be empty")
    current = cfg
    for part in parts[:-1]:
        if part not in current or not isinstance(current[part], dict):
            current[part] = {}
        current = current[part]
    current[parts[-1]] = value


def apply_overrides(cfg: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    updated = copy.deepcopy(cfg)
    for override in overrides or []:
        if "=" not in override:
            raise ValueError(f"Override must be key=value: {override}")
        key, raw_value = override.split("=", 1)
        set_nested(updated, key, parse_override_value(raw_value))
    validate_config(updated)
    return updated


def run_dir(cfg: dict[str, Any]) -> Path:
    return Path(cfg["output"]["output_dir"]) / cfg["output"]["run_name"]


def best_checkpoint_dir(cfg: dict[str, Any]) -> Path:
    return run_dir(cfg) / "best"


def results_path(cfg: dict[str, Any]) -> Path:
    return Path(cfg["output"]["results_path"])


def save_resolved_config(cfg: dict[str, Any]) -> Path:
    output_path = ensure_dir(run_dir(cfg)) / "resolved_config.yaml"
    with output_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)
    return output_path


def deepspeed_config(cfg: dict[str, Any]) -> dict[str, Any]:
    train = cfg["training"]
    ds = cfg["deepspeed"]
    zero_optimization: dict[str, Any] = {"stage": int(ds["zero_stage"])}
    if ds.get("offload_optimizer"):
        zero_optimization["offload_optimizer"] = {"device": "cpu"}
    if ds.get("offload_param"):
        zero_optimization["offload_param"] = {"device": "cpu"}
    return {
        "train_micro_batch_size_per_gpu": train["micro_batch_size"],
        "gradient_accumulation_steps": train["gradient_accumulation_steps"],
        "gradient_clipping": train["max_grad_norm"],
        "bf16": {"enabled": bool(ds.get("bf16", False))},
        "zero_optimization": zero_optimization,
    }
