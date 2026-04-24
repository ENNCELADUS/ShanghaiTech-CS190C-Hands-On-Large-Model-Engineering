import sys
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq

from data import load_train_records


def write_train_parquet(path: Path) -> None:
    path.parent.mkdir(parents=True)
    table = pa.Table.from_pylist(
        [
            {"question": "What is 1 + 1?", "answer": "#### 2"},
            {"question": "What is 2 + 3?", "answer": "#### 5"},
        ]
    )
    pq.write_table(table, path)


def test_load_train_records_reads_local_parquet_without_hf_datasets(monkeypatch, tmp_path) -> None:
    local_dataset_path = tmp_path / "gsm8k"
    write_train_parquet(local_dataset_path / "main" / "train-00000-of-00001.parquet")

    def fail_load_dataset(*args, **kwargs):
        raise AssertionError("local parquet loading should not call datasets.load_dataset")

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=fail_load_dataset))

    records = load_train_records(
        {
            "data": {
                "local_dataset_path": str(local_dataset_path),
                "train_config": "main",
                "train_dataset": "openai/gsm8k",
                "train_split": "train",
                "cache_dir": str(tmp_path / "cache"),
                "max_train_samples": 1,
            }
        }
    )

    assert records == [{"question": "What is 1 + 1?", "answer": "#### 2"}]
