"""Export a task's cases as a Hugging Face datasets JSONL file.

Hugging Face datasets (https://github.com/huggingface/datasets,
Apache License 2.0) loads JSON Lines straight from disk or the Hub:

    from datasets import load_dataset
    ds = load_dataset("json", data_files="summarise.jsonl")

so a suite written in that shape can be shared, versioned and
loaded with the tools the ML side of the house already uses, instead
of living only as a file in this repo. Each row is one case: its id,
the task it belongs to, the input, and the checks as plain
kind/value pairs, which is everything Task.load needs to rebuild
the case on the other side.

Nothing here imports datasets; the export is a file format, not a
dependency. Install the ``hf`` extra when you want the datasets
library itself for loading and pushing to the Hub. No upstream code
is copied or vendored here.
"""

from __future__ import annotations

import json
from pathlib import Path

from .tasks import Task


def task_to_rows(task: Task) -> list[dict]:
    """One plain dict per case, in the dataset row shape."""
    return [
        {
            "id": case.id,
            "task_id": task.id,
            "input": case.input,
            "checks": [
                {"kind": check.kind, "value": check.value} for check in case.checks
            ],
        }
        for case in task.cases
    ]


def write_dataset_jsonl(task: Task, path: str | Path) -> int:
    """Write a task's cases as JSONL rows. Returns the row count."""
    rows = task_to_rows(task)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    return len(rows)
