from agent_training_lab.tasks import Check, Task, load_tasks


def test_check_kinds():
    assert Check("contains", "502").evaluate("got 502 errors") is True
    assert Check("contains", "502").evaluate("all fine") is False
    assert Check("not_contains", "harbor").evaluate("north only") is True
    assert Check("regex", r"rolled back|rollback").evaluate("was rolled back") is True
    assert Check("max_chars", "10").evaluate("short") is True
    assert Check("max_chars", "10").evaluate("a much longer output") is False
    assert Check("min_chars", "3").evaluate("abc") is True


def test_task_load(tmp_path):
    path = tmp_path / "t.json"
    path.write_text(
        '{"id": "t", "title": "T", "instructions": "Do it", "cases": '
        '[{"id": "c1", "input": "hi", "checks": [{"kind": "contains", "value": "hi"}]}]}',
        encoding="utf-8",
    )
    task = Task.load(path)
    assert task.id == "t"
    assert task.cases[0].checks[0].value == "hi"


def test_load_tasks_reads_directory(tmp_path):
    (tmp_path / "a.json").write_text('{"id": "a", "title": "A", "instructions": "x", "cases": []}', encoding="utf-8")
    (tmp_path / "b.json").write_text('{"id": "b", "title": "B", "instructions": "y", "cases": []}', encoding="utf-8")
    tasks = load_tasks(tmp_path)
    assert [t.id for t in tasks] == ["a", "b"]
