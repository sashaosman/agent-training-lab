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
