import json
from pathlib import Path

import torch
from torch import nn

from evaluate import evaluate_records


class DummyTokenizer:
    eos_token_id = 0
    pad_token_id = 0

    def __call__(self, text: str, return_tensors: str = "pt", **_: object) -> dict[str, torch.Tensor]:
        assert return_tensors == "pt"
        return {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.tensor([[1, 1, 1]])}

    def decode(self, _: torch.Tensor, skip_special_tokens: bool = True) -> str:
        assert skip_special_tokens is True
        return "Reasoning here.\n#### 12"


class DummyModel(nn.Module):
    def generate(self, **_: object) -> torch.Tensor:
        return torch.tensor([[1, 2, 3, 4]])


def test_evaluate_records_writes_assignment_schema(tmp_path: Path) -> None:
    records = [
        {
            "question": "What is 6 + 6?",
            "answer": "6 + 6 = 12\n#### 12",
        }
    ]
    output_path = tmp_path / "results.jsonl"

    accuracy = evaluate_records(
        model=DummyModel(),
        tokenizer=DummyTokenizer(),
        records=records,
        output_path=output_path,
        generation_config={"max_new_tokens": 8, "do_sample": False},
        device=torch.device("cpu"),
    )

    assert accuracy == 1.0
    rows = [json.loads(line) for line in output_path.read_text().splitlines()]
    assert rows == [
        {
            "question": "What is 6 + 6?",
            "ground_truth": "12",
            "model_output": "Reasoning here.\n#### 12",
            "parsed_answer": "12",
            "is_correct": True,
        }
    ]
