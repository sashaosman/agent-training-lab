from pathlib import Path

import pytest

from agent_training_lab.hf_export import (
    load_dataset_jsonl,
    rows_to_cases,
    write_dataset_jsonl,
)
from agent_training_lab.tasks import Task

TASK = Path(__file__).parent.parent / "examples" / "tasks" / "summarise.json"


def test_round_trip_rebuilds_the_cases(tmp_path):
    task = Task.load(TASK)
    out = tmp_path / "summarise.jsonl"
    write_dataset_jsonl(task, out)

    cases = load_dataset_jsonl(out)
    assert [c.id for c in cases] == [c.id for c in task.cases]
    first = next(c for c in cases if c.id == "deploy-note")
    original = next(c for c in task.cases if c.id == "deploy-note")
    assert first.input == original.input
    assert [(k.kind, k.value) for k in first.checks] == [
        (k.kind, k.value) for k in original.checks
    ]


def test_rows_to_cases_rejects_a_duplicate_id():
    rows = [
        {"id": "a", "task_id": "t", "input": "x", "checks": []},
        {"id": "a", "task_id": "t", "input": "y", "checks": []},
    ]
    with pytest.raises(ValueError, match="duplicate case id"):
        rows_to_cases(rows)


def test_rows_to_cases_rejects_mixed_tasks_and_missing_fields():
    with pytest.raises(ValueError, match="more than one task"):
        rows_to_cases(
            [
                {"id": "a", "task_id": "t1", "input": "x", "checks": []},
                {"id": "b", "task_id": "t2", "input": "y", "checks": []},
            ]
        )
    with pytest.raises(ValueError, match="missing id or input"):
        rows_to_cases([{"id": "a", "task_id": "t", "checks": []}])


def test_load_skips_blank_lines(tmp_path):
    out = tmp_path / "rows.jsonl"
    out.write_text('{"id": "a", "task_id": "t", "input": "x", "checks": []}\n\n')
    assert [c.id for c in load_dataset_jsonl(out)] == ["a"]
