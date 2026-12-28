import json
from pathlib import Path

from agent_training_lab.cli import main
from agent_training_lab.hf_export import load_dataset_jsonl
from agent_training_lab.tasks import Task

TASK = Path(__file__).parent.parent / "examples" / "tasks" / "summarise.json"


def test_export_dataset_cli_writes_jsonl(tmp_path, capsys):
    out = tmp_path / "summarise.jsonl"
    assert main(["export-dataset", "--task", str(TASK), "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    task = Task.load(TASK)
    assert [r["id"] for r in rows] == [c.id for c in task.cases]
    assert "Wrote" in capsys.readouterr().out


def test_export_dataset_output_loads_back(tmp_path):
    out = tmp_path / "round.jsonl"
    assert main(["export-dataset", "--task", str(TASK), "--out", str(out)]) == 0
    assert [c.id for c in load_dataset_jsonl(out)] == [c.id for c in Task.load(TASK).cases]
