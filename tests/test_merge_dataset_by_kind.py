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
            Case(id="has-contains", input="hi", checks=[Check(kind="contains", value="hi")]),
            Case(id="only-length", input="yo", checks=[Check(kind="max_chars", value="10")]),
        ],
    )
    out = tmp_path / "extra.jsonl"
    write_dataset_jsonl(extra, out)
    return out


def _target(tmp_path):
    target = tmp_path / "task.json"
    target.write_text(TASK.read_text())
    return target


def test_merge_dataset_kind_keeps_only_matching_cases(tmp_path):
    ds = _mixed_dataset(tmp_path)
    target = _target(tmp_path)
    added = merge_dataset_file(target, ds, kind="contains")
    assert added == ["has-contains"]
    ids = [c.id for c in Task.load(target).cases]
    assert "has-contains" in ids and "only-length" not in ids


def test_merge_dataset_without_kind_still_merges_everything(tmp_path):
    ds = _mixed_dataset(tmp_path)
    target = _target(tmp_path)
    assert merge_dataset_file(target, ds) == ["has-contains", "only-length"]


def test_merge_dataset_kind_cli(tmp_path, capsys):
    ds = _mixed_dataset(tmp_path)
    target = _target(tmp_path)
    assert main(["merge-dataset", "--task", str(target), "--dataset", str(ds), "--kind", "max_chars"]) == 0
    out = capsys.readouterr().out
    assert "only-length" in out and "has-contains" not in out
