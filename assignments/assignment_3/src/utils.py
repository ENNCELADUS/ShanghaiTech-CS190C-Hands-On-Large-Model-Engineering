from __future__ import annotations

import json
import os
import random
import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable

import torch

NUMBER_PATTERN = re.compile(r"[-+]?\$?\d[\d,]*(?:\.\d+)?")
HASH_ANSWER_PATTERN = re.compile(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def get_rank() -> int:
    return int(os.environ.get("RANK", "0"))


def is_main_process() -> bool:
    return get_rank() == 0


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    output_path = Path(path)
    if output_path.parent != Path("."):
        ensure_dir(output_path.parent)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def clean_numeric_text(value: str) -> str:
    return value.strip().replace("$", "").replace(",", "")


def _repair_truncated_hash_answer(text: str, hash_match: re.Match[str]) -> str:
    candidate = clean_numeric_text(hash_match.group(1))
    previous_numbers = list(NUMBER_PATTERN.finditer(text[: hash_match.start()]))
    if not previous_numbers:
        return candidate

    previous = clean_numeric_text(previous_numbers[-1].group(0))
    comparable_candidate = candidate.lstrip("+")
    comparable_previous = previous.lstrip("+")
    if comparable_previous.startswith(comparable_candidate) and len(comparable_previous) > len(comparable_candidate):
        return previous
    return candidate


def parse_final_answer(text: str) -> str | None:
    hash_matches = list(HASH_ANSWER_PATTERN.finditer(text))
    if hash_matches:
        repaired_answers = [_repair_truncated_hash_answer(text, match) for match in hash_matches]
        counts = Counter(repaired_answers)
        max_count = max(counts.values())
        for answer in reversed(repaired_answers):
            if counts[answer] == max_count:
                return answer

    matches = NUMBER_PATTERN.findall(text)
    if not matches:
        return None
    return clean_numeric_text(matches[-1])


def normalize_numeric_answer(value: str | None) -> Decimal | None:
    if value is None:
        return None
    cleaned = clean_numeric_text(value)
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def answers_match(predicted: str | None, ground_truth: str | None) -> bool:
    return normalize_numeric_answer(predicted) == normalize_numeric_answer(ground_truth)


def extract_ground_truth(answer_text: str) -> str | None:
    return parse_final_answer(answer_text)


def move_batch_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}
