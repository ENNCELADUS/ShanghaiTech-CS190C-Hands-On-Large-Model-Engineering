import torch
from torch import nn

from model import LoRALinear, extract_lora_state_dict, inject_lora, load_lora_state_dict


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
