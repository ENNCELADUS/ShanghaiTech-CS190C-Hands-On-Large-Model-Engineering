import sys
from types import SimpleNamespace

import torch
from torch import nn

from model import (
    LoRALinear,
    build_model_and_tokenizer,
    extract_lora_state_dict,
    inject_lora,
    load_lora_state_dict,
    save_lora_checkpoint,
)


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


def test_lora_linear_matches_base_dtype_for_bf16_generation() -> None:
    base = nn.Linear(4, 3, bias=False, dtype=torch.bfloat16)
    wrapped = LoRALinear(base, r=2, alpha=4, dropout=0.0)
    x = torch.randn(5, 4, dtype=torch.bfloat16)

    output = wrapped(x)

    assert output.dtype is torch.bfloat16
    assert wrapped.lora_a.weight.dtype is torch.bfloat16
    assert wrapped.lora_b.weight.dtype is torch.bfloat16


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


def test_save_lora_checkpoint_gathers_deepspeed_zero3_partitioned_lora(monkeypatch, tmp_path) -> None:
    source = TinyBlock()
    inject_lora(source, target_modules=["q_proj"], r=2, alpha=4, dropout=0.0)
    with torch.no_grad():
        source.q_proj.lora_a.weight.fill_(0.25)
        source.q_proj.lora_b.weight.fill_(0.5)

    expected_state = {
        name: tensor.detach().clone()
        for name, tensor in source.state_dict().items()
        if ".lora_" in name
    }
    gathered = {"active": False}

    for name, parameter in source.named_parameters():
        if ".lora_" in name:
            parameter.ds_id = 0

    original_state_dict = source.state_dict

    def partitioned_state_dict(*args, **kwargs):
        state = original_state_dict(*args, **kwargs)
        if gathered["active"]:
            return state
        return {name: torch.empty(0) if ".lora_" in name else tensor for name, tensor in state.items()}

    class FakeGatheredParameters:
        def __init__(self, parameters, modifier_rank=None) -> None:
            self.parameters = list(parameters)
            self.modifier_rank = modifier_rank

        def __enter__(self):
            assert self.modifier_rank is None
            assert self.parameters
            gathered["active"] = True

        def __exit__(self, exc_type, exc, tb):
            gathered["active"] = False

    monkeypatch.setattr(source, "state_dict", partitioned_state_dict)
    monkeypatch.setitem(
        sys.modules,
        "deepspeed",
        SimpleNamespace(zero=SimpleNamespace(GatheredParameters=FakeGatheredParameters)),
    )

    save_lora_checkpoint(source, tmp_path / "checkpoint", {"step": 1})

    checkpoint = torch.load(tmp_path / "checkpoint" / "adapter.pt", map_location="cpu", weights_only=True)
    assert checkpoint["metadata"] == {"step": 1}
    for name, expected_tensor in expected_state.items():
        assert torch.equal(checkpoint["lora_state_dict"][name], expected_tensor)


def test_save_lora_checkpoint_gathers_read_only_without_modifier_rank(monkeypatch, tmp_path) -> None:
    source = TinyBlock()
    inject_lora(source, target_modules=["q_proj"], r=2, alpha=4, dropout=0.0)
    for name, parameter in source.named_parameters():
        if ".lora_" in name:
            parameter.ds_id = 0

    class FakeGatheredParameters:
        def __init__(self, parameters, modifier_rank=None) -> None:
            self.parameters = list(parameters)
            self.modifier_rank = modifier_rank

        def __enter__(self):
            assert self.parameters
            return None

        def __exit__(self, exc_type, exc, tb):
            if self.modifier_rank is not None:
                raise AssertionError("read-only checkpoint save must not repartition as updated")
            return None

    monkeypatch.setitem(
        sys.modules,
        "deepspeed",
        SimpleNamespace(zero=SimpleNamespace(GatheredParameters=FakeGatheredParameters)),
    )

    save_lora_checkpoint(source, tmp_path / "checkpoint", {"step": 1})

    assert (tmp_path / "checkpoint" / "adapter.pt").exists()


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
