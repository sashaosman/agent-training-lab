import json
from pathlib import Path

from agent_training_lab.cli import main
from agent_training_lab.hf_export import task_to_rows, write_dataset_jsonl
from agent_training_lab.tasks import Task

TASK = Path(__file__).parent.parent / "examples" / "tasks" / "summarise.json"


def test_task_to_rows_case_ids_keeps_only_named_cases():
    task = Task.load(TASK)
    rows = task_to_rows(task, case_ids=["incident-note"])
    assert [r["id"] for r in rows] == ["incident-note"]


def test_task_to_rows_case_ids_keep_task_order_not_listing_order():
    task = Task.load(TASK)
    rows = task_to_rows(task, case_ids=["incident-note", "deploy-note"])
    assert [r["id"] for r in rows] == ["deploy-note", "incident-note"]


def test_export_dataset_case_ids_compose_with_kind(tmp_path):
    task = Task.load(TASK)
    out = tmp_path / "picked.jsonl"
    # deploy-note has no regex check, incident-note does
    count = write_dataset_jsonl(
        task, out, kind="regex", case_ids=["deploy-note", "incident-note"]
    )
    assert count == 1
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["id"] for r in rows] == ["incident-note"]


def test_export_dataset_case_id_cli(tmp_path, capsys):
    out = tmp_path / "one.jsonl"
    rc = main([
        "export-dataset", "--task", str(TASK), "--out", str(out),
        "--case-id", "deploy-note",
    ])
    assert rc == 0
    assert "Wrote 1 case(s)" in capsys.readouterr().out
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["id"] for r in rows] == ["deploy-note"]
