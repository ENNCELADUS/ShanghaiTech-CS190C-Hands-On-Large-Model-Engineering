import sys
from types import SimpleNamespace

import torch
from torch import nn

from model import LoRALinear, build_model_and_tokenizer, extract_lora_state_dict, inject_lora, load_lora_state_dict


class TinyBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(4, 3, bias=False)
        self.other = nn.Linear(3, 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.other(self.q_proj(x))


def test_lora_linear_preserves_output_shape_and_freezes_base() -> None:
    base = nn.Linear(4, 3, bias=False)
    wrapped = LoRALinear(base, r=2, alpha=4, dropout=0.0)
    x = torch.randn(5, 4)

    output = wrapped(x)

    assert output.shape == (5, 3)
    assert wrapped.base.weight.requires_grad is False
    assert wrapped.lora_a.weight.requires_grad is True
    assert wrapped.lora_b.weight.requires_grad is True


def test_inject_lora_replaces_only_target_modules() -> None:
    model = TinyBlock()

    replaced = inject_lora(model, target_modules=["q_proj"], r=2, alpha=4, dropout=0.0)

    assert replaced == ["q_proj"]
    assert isinstance(model.q_proj, LoRALinear)
    assert isinstance(model.other, nn.Linear)
    assert all(not parameter.requires_grad for parameter in model.other.parameters())
    assert model.q_proj.lora_a.weight.requires_grad


def test_lora_state_dict_round_trip() -> None:
    source = TinyBlock()
    inject_lora(source, target_modules=["q_proj"], r=2, alpha=4, dropout=0.0)
    with torch.no_grad():
        source.q_proj.lora_a.weight.fill_(0.25)
        source.q_proj.lora_b.weight.fill_(0.5)

    state = extract_lora_state_dict(source)
    target = TinyBlock()
    inject_lora(target, target_modules=["q_proj"], r=2, alpha=4, dropout=0.0)
    load_lora_state_dict(target, state)

    assert torch.equal(target.q_proj.lora_a.weight, source.q_proj.lora_a.weight)
    assert torch.equal(target.q_proj.lora_b.weight, source.q_proj.lora_b.weight)


def test_extract_lora_state_dict_unwraps_deepspeed_like_engine() -> None:
    source = TinyBlock()
    inject_lora(source, target_modules=["q_proj"], r=2, alpha=4, dropout=0.0)

    class Engine(nn.Module):
        def __init__(self, module: nn.Module) -> None:
            super().__init__()
            self.module = module

    state = extract_lora_state_dict(Engine(source))

    assert sorted(state) == ["q_proj.lora_a.weight", "q_proj.lora_b.weight"]


def test_build_model_uses_dtype_kwarg_and_enables_input_grads(monkeypatch, tmp_path) -> None:
    calls = {}

    class FakeTokenizer:
        pad_token = None
        eos_token = "<eos>"

        @classmethod
        def from_pretrained(cls, source: str, **kwargs):
            calls["tokenizer_source"] = source
            calls["tokenizer_kwargs"] = kwargs
            return cls()

    class FakeModel(TinyBlock):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(use_cache=True)
            self.gradient_checkpointing_enabled = False
            self.input_grads_enabled = False

        @classmethod
        def from_pretrained(cls, source: str, **kwargs):
            calls["model_source"] = source
            calls["model_kwargs"] = kwargs
            return cls()

        def gradient_checkpointing_enable(self) -> None:
            self.gradient_checkpointing_enabled = True

        def enable_input_require_grads(self) -> None:
            self.input_grads_enabled = True

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoModelForCausalLM=FakeModel, AutoTokenizer=FakeTokenizer),
    )
    cfg = {
        "model": {
            "name": "Qwen/Qwen2.5-7B",
            "local_path": str(tmp_path / "missing"),
            "trust_remote_code": True,
            "dtype": "bf16",
            "gradient_checkpointing": True,
        },
        "lora": {"target_modules": ["q_proj"], "r": 2, "alpha": 4, "dropout": 0.0},
    }

    model, tokenizer = build_model_and_tokenizer(cfg)

    assert tokenizer.pad_token == "<eos>"
    assert calls["model_source"] == "Qwen/Qwen2.5-7B"
    assert calls["model_kwargs"]["dtype"] is torch.bfloat16
    assert "torch_dtype" not in calls["model_kwargs"]
    assert model.gradient_checkpointing_enabled is True
    assert model.input_grads_enabled is True
    assert model.config.use_cache is False
    assert isinstance(model.q_proj, LoRALinear)
