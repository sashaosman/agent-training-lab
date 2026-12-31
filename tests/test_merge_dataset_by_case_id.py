from pathlib import Path

from agent_training_lab.cli import main
from agent_training_lab.hf_export import write_dataset_jsonl
from agent_training_lab.merge import merge_dataset_file
from agent_training_lab.tasks import Case, Check, Task

TASK = Path(__file__).parent.parent / "examples" / "tasks" / "summarise.json"


def _mixed_dataset(tmp_path):
    base = Task.load(TASK)
    extra = Task(
        id=base.id, title=base.title, instructions=base.instructions,
        cases=[
            Case(id="picked-one", input="hi", checks=[Check(kind="contains", value="hi")]),
            Case(id="left-behind", input="yo", checks=[Check(kind="contains", value="yo")]),
            Case(id="picked-two", input="hey", checks=[Check(kind="max_chars", value="10")]),
        ],
    )
    out = tmp_path / "extra.jsonl"
    write_dataset_jsonl(extra, out)
    return out


def _target(tmp_path):
    target = tmp_path / "task.json"
    target.write_text(TASK.read_text())
    return target


def test_merge_dataset_case_ids_keeps_only_named_cases(tmp_path):
    ds = _mixed_dataset(tmp_path)
    target = _target(tmp_path)
    added = merge_dataset_file(target, ds, case_ids=["picked-two", "picked-one"])
    # dataset order, not the order the ids were listed in
    assert added == ["picked-one", "picked-two"]
    ids = [c.id for c in Task.load(target).cases]
    assert "left-behind" not in ids


def test_merge_dataset_case_ids_compose_with_kind(tmp_path):
    ds = _mixed_dataset(tmp_path)
    target = _target(tmp_path)
    added = merge_dataset_file(
        target, ds, kind="contains", case_ids=["picked-one", "picked-two"]
    )
    assert added == ["picked-one"]


def test_merge_dataset_case_id_cli(tmp_path, capsys):
    ds = _mixed_dataset(tmp_path)
    target = _target(tmp_path)
    rc = main([
        "merge-dataset", "--task", str(target), "--dataset", str(ds),
        "--case-id", "picked-two",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "picked-two" in out and "picked-one" not in out
