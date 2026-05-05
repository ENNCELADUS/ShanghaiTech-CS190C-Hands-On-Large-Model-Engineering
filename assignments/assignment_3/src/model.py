from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from torch import nn

from utils import ensure_dir


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: int, dropout: float) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError("LoRA rank r must be positive")
        self.base = base
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.dropout = nn.Dropout(dropout)
        self.lora_a = nn.Linear(
            base.in_features,
            r,
            bias=False,
            device=base.weight.device,
            dtype=base.weight.dtype,
        )
        self.lora_b = nn.Linear(
            r,
            base.out_features,
            bias=False,
            device=base.weight.device,
            dtype=base.weight.dtype,
        )

        for parameter in self.base.parameters():
            parameter.requires_grad = False
        nn.init.kaiming_uniform_(self.lora_a.weight, a=5**0.5)
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_b(self.lora_a(self.dropout(x))) * self.scaling


def freeze_parameters(module: nn.Module) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = False


def _get_parent(root: nn.Module, module_name: str) -> tuple[nn.Module, str]:
    parts = module_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") and isinstance(model.module, nn.Module) else model


def _is_lora_name(name: str) -> bool:
    return ".lora_a." in name or ".lora_b." in name


def _lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    model = unwrap_model(model)
    return [parameter for name, parameter in model.named_parameters() if _is_lora_name(name)]


def _is_deepspeed_partitioned_parameter(parameter: nn.Parameter) -> bool:
    return hasattr(parameter, "ds_id") or hasattr(parameter, "ds_status")


@contextmanager
def gathered_lora_parameters(model: nn.Module) -> Iterator[None]:
    parameters = _lora_parameters(model)
    if not parameters or not any(
        _is_deepspeed_partitioned_parameter(parameter) for parameter in parameters
    ):
        yield
        return

    try:
        import deepspeed
    except ImportError:
        yield
        return

    gathered_parameters = getattr(
        getattr(deepspeed, "zero", None),
        "GatheredParameters",
        None,
    )
    if gathered_parameters is None:
        yield
        return

    with gathered_parameters(parameters, modifier_rank=None):
        yield


def inject_lora(
    model: nn.Module,
    target_modules: list[str],
    r: int,
    alpha: int,
    dropout: float,
) -> list[str]:
    freeze_parameters(model)
    replaced: list[str] = []
    for module_name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        leaf_name = module_name.rsplit(".", 1)[-1]
        if leaf_name not in target_modules:
            continue
        parent, child_name = _get_parent(model, module_name)
        setattr(parent, child_name, LoRALinear(module, r=r, alpha=alpha, dropout=dropout))
        replaced.append(module_name)
    if not replaced:
        raise ValueError(f"No LoRA target modules matched: {target_modules}")
    return replaced


def extract_lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    model = unwrap_model(model)
    with gathered_lora_parameters(model):
        return {
            name: tensor.detach().cpu()
            for name, tensor in model.state_dict().items()
            if _is_lora_name(name)
        }


def load_lora_state_dict(model: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    model = unwrap_model(model)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    non_lora_unexpected = [name for name in unexpected if "lora_" not in name]
    if non_lora_unexpected:
        raise RuntimeError(f"Unexpected non-LoRA keys: {non_lora_unexpected}")
    missing_lora = [name for name in missing if ".lora_a." in name or ".lora_b." in name]
    if missing_lora:
        raise RuntimeError(f"Missing LoRA keys: {missing_lora}")


def trainable_parameter_summary(model: nn.Module) -> dict[str, int | float]:
    model = unwrap_model(model)
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "percent_trainable": 100.0 * trainable / total if total else 0.0,
    }


def save_lora_checkpoint(
    model: nn.Module,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
    save: bool = True,
) -> Path:
    output_path = Path(path) / "adapter.pt"
    with gathered_lora_parameters(model):
        if save:
            output_path = ensure_dir(path) / "adapter.pt"
            model = unwrap_model(model)
            lora_state_dict = {
                name: tensor.detach().cpu()
                for name, tensor in model.state_dict().items()
                if _is_lora_name(name)
            }
            torch.save({"lora_state_dict": lora_state_dict, "metadata": metadata or {}}, output_path)
    return output_path


def load_lora_checkpoint(model: nn.Module, path: str | Path) -> dict[str, Any]:
    checkpoint_path = Path(path)
    if checkpoint_path.is_dir():
        checkpoint_path = checkpoint_path / "adapter.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    load_lora_state_dict(model, checkpoint["lora_state_dict"])
    return checkpoint.get("metadata", {})


def resolve_torch_dtype(dtype_name: str) -> torch.dtype:
    if dtype_name == "bf16":
        return torch.bfloat16
    if dtype_name == "fp16":
        return torch.float16
    if dtype_name == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype_name}")


def model_source(cfg: dict[str, Any]) -> str:
    local_path = cfg["model"].get("local_path")
    if local_path and Path(local_path).exists():
        return str(local_path)
    return str(cfg["model"]["name"])


def build_model_and_tokenizer(cfg: dict[str, Any]) -> tuple[nn.Module, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_cfg = cfg["model"]
    source = model_source(cfg)
    tokenizer = AutoTokenizer.from_pretrained(
        source,
        trust_remote_code=bool(model_cfg.get("trust_remote_code", True)),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        source,
        dtype=resolve_torch_dtype(model_cfg.get("dtype", "bf16")),
        trust_remote_code=bool(model_cfg.get("trust_remote_code", True)),
    )
    if model_cfg.get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if hasattr(model, "config"):
            model.config.use_cache = False

    lora_cfg = cfg["lora"]
    inject_lora(
        model,
        target_modules=list(lora_cfg["target_modules"]),
        r=int(lora_cfg["r"]),
        alpha=int(lora_cfg["alpha"]),
        dropout=float(lora_cfg["dropout"]),
    )
    return model, tokenizer
