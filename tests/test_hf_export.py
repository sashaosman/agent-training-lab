import json
from pathlib import Path

from agent_training_lab.hf_export import task_to_rows, write_dataset_jsonl
from agent_training_lab.tasks import Task

TASK = Path(__file__).parent.parent / "examples" / "tasks" / "summarise.json"


def test_rows_carry_everything_a_case_needs():
    rows = task_to_rows(Task.load(TASK))
    assert rows  # the example task has cases
    row = next(r for r in rows if r["id"] == "deploy-note")
    assert row["task_id"] == "summarise"
    assert row["input"]
    assert {"kind": "contains", "value": "14:05"} in row["checks"]


def test_write_dataset_jsonl_round_trips_as_jsonl(tmp_path):
    task = Task.load(TASK)
    out = tmp_path / "summarise.jsonl"

    assert write_dataset_jsonl(task, out) == len(task.cases)

    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["id"] for r in rows] == [c.id for c in task.cases]
