import json
from pathlib import Path

import pytest

from agent_training_lab.cli import main
from agent_training_lab.hf_export import write_dataset_jsonl
from agent_training_lab.merge import merge_dataset_file
from agent_training_lab.tasks import Case, Task

TASK = Path(__file__).parent.parent / "examples" / "tasks" / "summarise.json"


def _dataset(tmp_path, task, name="extra.jsonl"):
    out = tmp_path / name
    write_dataset_jsonl(task, out)
    return out


def test_merge_dataset_adds_new_cases(tmp_path):
    task = Task.load(TASK)
    extra = Task(id=task.id, title=task.title, instructions=task.instructions,
                 cases=[Case(id="brand-new", input="hi", checks=[])])
    ds = _dataset(tmp_path, extra)
    target = tmp_path / "task.json"
    target.write_text(TASK.read_text())
    added = merge_dataset_file(target, ds)
    assert added == ["brand-new"]
    assert "brand-new" in [c.id for c in Task.load(target).cases]


def test_merge_dataset_refuses_a_clash_and_writes_nothing(tmp_path):
    task = Task.load(TASK)
    ds = _dataset(tmp_path, task)
    target = tmp_path / "task.json"
    before = TASK.read_text()
    target.write_text(before)
    with pytest.raises(ValueError):
        merge_dataset_file(target, ds)
    assert target.read_text() == before


def test_merge_dataset_refuses_rows_for_another_task(tmp_path):
    other = Task(id="other-task", title="x", instructions="y",
                 cases=[Case(id="zz", input="hi", checks=[])])
    ds = _dataset(tmp_path, other)
    target = tmp_path / "task.json"
    target.write_text(TASK.read_text())
    with pytest.raises(ValueError):
        merge_dataset_file(target, ds)


def test_merge_dataset_cli(tmp_path, capsys):
    task = Task.load(TASK)
    extra = Task(id=task.id, title=task.title, instructions=task.instructions,
                 cases=[Case(id="via-cli", input="hi", checks=[])])
    ds = _dataset(tmp_path, extra)
    target = tmp_path / "task.json"
    target.write_text(TASK.read_text())
    assert main(["merge-dataset", "--task", str(target), "--dataset", str(ds)]) == 0
    assert "via-cli" in capsys.readouterr().out
