from __future__ import annotations

import argparse
import math
import re
from pathlib import Path


BENCHMARK_PREFIX = "[benchmark]"
CONFIG_PREFIX = "[bonus_config]"
METRIC_PATTERN = re.compile(r"([a-zA-Z0-9_]+)=([^|]+)")


def parse_key_values(line: str) -> dict[str, str]:
    return {
        match.group(1): match.group(2).strip()
        for match in METRIC_PATTERN.finditer(line)
    }


def parse_float(value: str | None) -> float:
    if value is None:
        return float("nan")
    try:
        return float(value)
    except ValueError:
        return float("nan")


def parse_log(path: Path) -> dict[str, str | float]:
    parsed: dict[str, str | float] = {
        "log": str(path),
        "backend": "unknown",
        "model_size": "unknown",
    }
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(CONFIG_PREFIX):
            parsed.update(parse_key_values(line))
        elif line.startswith(BENCHMARK_PREFIX):
            metrics = parse_key_values(line)
            parsed["cuda_max_memory_allocated_gib"] = parse_float(
                metrics.get("cuda_max_memory_allocated_gib")
            )
            parsed["train_tokens_per_second"] = parse_float(
                metrics.get("train_tokens_per_second")
            )
    return parsed


def format_number(value: float, precision: int = 2) -> str:
    if math.isnan(value):
        return "N/A"
    return f"{value:.{precision}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize Part D backend benchmark logs.")
    parser.add_argument(
        "logs",
        nargs="+",
        type=Path,
        help="Slurm logs from scripts/run_bonus_backends.sh",
    )
    args = parser.parse_args()

    rows = [parse_log(path) for path in args.logs]
    baselines = {
        row["model_size"]: row
        for row in rows
        if row.get("backend") == "ddp" and isinstance(row.get("model_size"), str)
    }

    print(
        "| Model | Backend | Max allocated GiB / GPU | "
        "Saved vs DDP GiB | Saved vs DDP % | Tokens / second |"
    )
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    for row in sorted(
        rows,
        key=lambda item: (str(item.get("model_size")), str(item.get("backend"))),
    ):
        model_size = str(row.get("model_size"))
        backend = str(row.get("backend"))
        memory = parse_float(str(row.get("cuda_max_memory_allocated_gib")))
        tokens_per_second = parse_float(str(row.get("train_tokens_per_second")))

        baseline = baselines.get(model_size)
        baseline_memory = (
            parse_float(str(baseline.get("cuda_max_memory_allocated_gib")))
            if baseline
            else float("nan")
        )
        saved_gib = baseline_memory - memory if not math.isnan(baseline_memory) else float("nan")
        saved_percent = saved_gib / baseline_memory * 100 if baseline_memory > 0 else float("nan")

        print(
            f"| {model_size} | {backend} | {format_number(memory)} | "
            f"{format_number(saved_gib)} | {format_number(saved_percent)} | "
            f"{format_number(tokens_per_second, precision=1)} |"
        )


if __name__ == "__main__":
    main()
