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

from .tasks import Case, Check, Task


def task_to_rows(task: Task, kind: str | None = None, case_ids=None) -> list[dict]:
    """One plain dict per case, in the dataset row shape.

    Pass kind to keep only the cases carrying a check of that kind,
    checks and all, the same cut the cases listing makes: a dataset
    built for one kind of check should not drag the rest of the
    suite along with it.

    Pass case_ids to keep only the cases named there, in task
    order: sharing two reviewed cases should not mean sharing the
    whole suite. Ids that are not in the task simply match nothing.
    """
    cases = task.cases
    if case_ids is not None:
        wanted = set(case_ids)
        cases = [case for case in cases if case.id in wanted]
    if kind is not None:
        cases = [
            case for case in cases
            if any(check.kind == kind for check in case.checks)
        ]
    return [
        {
            "id": case.id,
            "task_id": task.id,
            "input": case.input,
            "checks": [
                {"kind": check.kind, "value": check.value} for check in case.checks
            ],
        }
        for case in cases
    ]


def write_dataset_jsonl(task: Task, path: str | Path, kind: str | None = None, case_ids=None) -> int:
    """Write a task's cases as JSONL rows. Returns the row count."""
    rows = task_to_rows(task, kind=kind, case_ids=case_ids)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    return len(rows)


def rows_to_cases(rows: list[dict]) -> list[Case]:
    """Rebuild cases from dataset rows, the return trip for task_to_rows.

    Rows are plain data, often written by someone else, so check the
    shape as they come in: every row needs an id and an input, check
    values come back as strings (that is how Task.load reads them
    too), and a repeated case id is a broken export, not two cases.
    All rows should belong to one task; mixed task ids raise rather
    than quietly merging two suites.
    """
    cases: list[Case] = []
    seen: set[str] = set()
    task_ids: set[str] = set()
    for row in rows:
        if "id" not in row or "input" not in row:
            raise ValueError(f"dataset row is missing id or input: {row!r}")
        if row["id"] in seen:
            raise ValueError(f"duplicate case id in dataset rows: {row['id']}")
        seen.add(row["id"])
        task_ids.add(row.get("task_id"))
        cases.append(
            Case(
                id=row["id"],
                input=row["input"],
                checks=[
                    Check(kind=k["kind"], value=str(k["value"]))
                    for k in row.get("checks", [])
                ],
            )
        )
    if len(task_ids) > 1:
        raise ValueError(f"dataset rows span more than one task: {sorted(task_ids)}")
    return cases


def load_dataset_jsonl(path: str | Path) -> list[Case]:
    """Read a dataset JSONL file back into cases.

    This is the file write_dataset_jsonl produces, or the same shape
    downloaded from the Hub. Blank lines are skipped; anything else
    malformed raises instead of coming back as a half suite.
    """
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return rows_to_cases(rows)
