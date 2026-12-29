import json
from pathlib import Path

from agent_training_lab.cli import main
from agent_training_lab.hf_export import task_to_rows, write_dataset_jsonl
from agent_training_lab.tasks import Task

TASK = Path(__file__).parent.parent / "examples" / "tasks" / "summarise.json"


def test_rows_filtered_by_kind_keep_only_matching_cases():
    task = Task.load(TASK)
    all_rows = task_to_rows(task)
    contains = task_to_rows(task, kind="contains")
    assert 0 < len(contains) <= len(all_rows)
    for row in contains:
        assert any(c["kind"] == "contains" for c in row["checks"])


def test_write_filtered_dataset_round_trips(tmp_path):
    task = Task.load(TASK)
    out = tmp_path / "filtered.jsonl"
    n = write_dataset_jsonl(task, out, kind="contains")
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == n
    assert [r["id"] for r in rows] == [r["id"] for r in task_to_rows(task, kind="contains")]


def test_export_dataset_cli_kind(tmp_path):
    out = tmp_path / "cli.jsonl"
    rc = main(["export-dataset", "--task", str(TASK), "--out", str(out), "--kind", "contains"])
    assert rc == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows
    assert all(any(c["kind"] == "contains" for c in r["checks"]) for r in rows)


def test_unknown_kind_exports_nothing(tmp_path):
    task = Task.load(TASK)
    out = tmp_path / "empty.jsonl"
    assert write_dataset_jsonl(task, out, kind="no-such-kind") == 0
    assert out.read_text() == ""
