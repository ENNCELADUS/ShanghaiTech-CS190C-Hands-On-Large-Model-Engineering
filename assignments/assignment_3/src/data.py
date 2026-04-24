from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from utils import read_jsonl


def format_prompt(question: str, template: str) -> str:
    return template.format(question=question)


class SFTDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        records: list[dict[str, str]],
        tokenizer: Any,
        prompt_template: str,
        max_length: int,
    ) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.prompt_template = prompt_template
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        record = self.records[index]
        prompt = format_prompt(record["question"], self.prompt_template)
        full_text = f"{prompt} {record['answer']}"

        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        encoded = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_length,
            add_special_tokens=True,
        )
        input_ids = torch.tensor(encoded["input_ids"], dtype=torch.long)
        attention_mask = torch.tensor(encoded["attention_mask"], dtype=torch.long)
        labels = input_ids.clone()
        labels[: min(len(prompt_ids), labels.numel())] = -100
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def collate_batch(batch: list[dict[str, torch.Tensor]], pad_token_id: int) -> dict[str, torch.Tensor]:
    max_len = max(item["input_ids"].numel() for item in batch)
    output: dict[str, list[torch.Tensor]] = {"input_ids": [], "attention_mask": [], "labels": []}
    for item in batch:
        pad_len = max_len - item["input_ids"].numel()
        output["input_ids"].append(torch.nn.functional.pad(item["input_ids"], (0, pad_len), value=pad_token_id))
        output["attention_mask"].append(torch.nn.functional.pad(item["attention_mask"], (0, pad_len), value=0))
        output["labels"].append(torch.nn.functional.pad(item["labels"], (0, pad_len), value=-100))
    return {key: torch.stack(values) for key, values in output.items()}


def load_local_parquet_records(path: Path) -> list[dict[str, str]]:
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["question", "answer"])
    return [{"question": str(row["question"]), "answer": str(row["answer"])} for row in table.to_pylist()]


def load_train_records(cfg: dict[str, Any]) -> list[dict[str, str]]:
    data_cfg = cfg["data"]
    local_dataset_path = data_cfg.get("local_dataset_path")
    local_train_file = (
        Path(local_dataset_path) / data_cfg.get("train_config", "main") / "train-00000-of-00001.parquet"
        if local_dataset_path
        else None
    )
    if local_train_file and local_train_file.exists():
        records = load_local_parquet_records(local_train_file)
    else:
        from datasets import load_dataset

        dataset = load_dataset(
            data_cfg["train_dataset"],
            data_cfg.get("train_config", "main"),
            split=data_cfg["train_split"],
            cache_dir=data_cfg.get("cache_dir"),
        )
        records = [{"question": row["question"], "answer": row["answer"]} for row in dataset]
    limit = data_cfg.get("max_train_samples")
    return records[: int(limit)] if limit else records


def load_validation_records(cfg: dict[str, Any]) -> list[dict[str, str]]:
    records = read_jsonl(cfg["data"]["validation_path"])
    limit = cfg["data"].get("max_eval_samples")
    return records[: int(limit)] if limit else records
