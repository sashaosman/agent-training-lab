"""Merge a reviewed draft back into its task file.

generate writes drafts and stops there on purpose: a human reads
the proposed cases first. This is the step after the reading. It
takes the task file and the draft file, checks the draft really
belongs to that task and that none of its case ids are already in
the suite, then appends the new cases and writes the task file
back in the same shape Task.load reads.

A clash is an error, not a silent skip. If a draft case id is
already in the suite, either the draft was merged before or the
reviewer renamed nothing after copying a case by hand, and both of
those are worth stopping for rather than doubling a case.
"""

from __future__ import annotations

import json
from pathlib import Path

from .generate import case_to_json
from .tasks import Task


def merge_draft(task: Task, draft: Task) -> list[str]:
    """Append the draft's cases to the task, in draft order.

    Returns the ids that were added. Raises ValueError when the
    draft belongs to a different task or reuses a case id the task
    already has; on an error the task is left unchanged.
    """
    if draft.id != task.id:
        raise ValueError(
            f"draft is for task {draft.id!r}, not {task.id!r}; refusing to merge"
        )
    existing = {c.id for c in task.cases}
    for case in draft.cases:
        if case.id in existing:
            raise ValueError(
                f"draft case {case.id!r} is already in task {task.id!r}; "
                "rename it in the draft or drop it before merging"
            )
        existing.add(case.id)
    task.cases.extend(draft.cases)
    return [c.id for c in draft.cases]


def save_task(task: Task, path: str | Path) -> Path:
    """Write a task back out as a task file Task.load can read."""
    out = Path(path)
    payload = {
        "id": task.id,
        "title": task.title,
        "instructions": task.instructions,
        "cases": [case_to_json(c) for c in task.cases],
    }
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def merge_draft_file(task_path: str | Path, draft_path: str | Path) -> list[str]:
    """Load both files, merge, and write the task file back.

    Returns the ids that were added.
    """
    task = Task.load(task_path)
    draft = Task.load(draft_path)
    added = merge_draft(task, draft)
    save_task(task, task_path)
    return added


def merge_dataset_cases(task: Task, cases, kind: str | None = None, case_ids=None) -> list[str]:
    """Append dataset cases to a task, with the same clash rules as drafts.

    A dataset export is just cases from somewhere else, so it gets
    the same treatment as a reviewed draft: a case id already in
    the suite stops the merge and leaves the task unchanged,
    rather than doubling a case or quietly skipping it.

    Pass kind to merge only the cases carrying a check of that
    kind, checks and all, the same cut export-dataset --kind
    makes: pulling in just the rubric cases from a shared dataset
    should not drag the rest of that suite along with them.

    Pass case_ids to merge only the cases named there, in dataset
    order: after a review picks two cases out of a shared dataset,
    those two are the merge, not the whole file. Ids that are not
    in the dataset simply match nothing.
    """
    if case_ids is not None:
        wanted = set(case_ids)
        cases = [case for case in cases if case.id in wanted]
    if kind is not None:
        cases = [
            case for case in cases
            if any(check.kind == kind for check in case.checks)
        ]
    existing = {c.id for c in task.cases}
    for case in cases:
        if case.id in existing:
            raise ValueError(
                f"dataset case {case.id!r} is already in task {task.id!r}; "
                "rename it in the dataset or drop it before merging"
            )
        existing.add(case.id)
    task.cases.extend(cases)
    return [c.id for c in cases]


def merge_dataset_file(task_path: str | Path, dataset_path: str | Path, kind: str | None = None, case_ids=None) -> list[str]:
    """Load a task and a dataset JSONL file, merge, write the task back.

    Rows that belong to a different task are refused: rows_to_cases
    already rejects a file that mixes task ids, and here the one
    task id in the file has to match the task file being merged
    into. Returns the ids that were added.
    """
    import json as _json

    rows = [
        _json.loads(line)
        for line in Path(dataset_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    task_ids = {row.get("task_id") for row in rows}
    task = Task.load(task_path)
    if task_ids and task_ids != {task.id}:
        raise ValueError(
            f"dataset rows are for task(s) {sorted(str(x) for x in task_ids)}, "
            f"not {task.id!r}; refusing to merge"
        )
    from .hf_export import rows_to_cases

    added = merge_dataset_cases(task, rows_to_cases(rows), kind=kind, case_ids=case_ids)
    save_task(task, task_path)
    return added
