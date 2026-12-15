import json

import pytest

from agent_training_lab.generate import write_draft
from agent_training_lab.merge import merge_draft, merge_draft_file
from agent_training_lab.tasks import Case, Check, Task


def make_task():
    return Task(
        id="summarise",
        title="Summarise",
        instructions="Summarise briefly.",
        cases=[
            Case(id="deploy-note", input="deploy at 14:05 went fine", checks=[Check("contains", "14:05")]),
            Case(id="incident-note", input="the harbor API returned 502", checks=[Check("contains", "502")]),
        ],
    )


def draft_task(*ids):
    return Task(
        id="summarise",
        title="Summarise",
        instructions="Summarise briefly.",
        cases=[Case(id=i, input=f"input for {i}", checks=[Check("contains", "x")]) for i in ids],
    )


def test_merge_appends_in_draft_order():
    task = make_task()
    added = merge_draft(task, draft_task("rollback-note", "traffic-note"))
    assert added == ["rollback-note", "traffic-note"]
    assert [c.id for c in task.cases] == [
        "deploy-note",
        "incident-note",
        "rollback-note",
        "traffic-note",
    ]


def test_merge_rejects_a_draft_for_another_task():
    task = make_task()
    other = draft_task("new-one")
    other.id = "translate"
    with pytest.raises(ValueError, match="refusing to merge"):
        merge_draft(task, other)
    assert len(task.cases) == 2


def test_merge_rejects_a_reused_case_id_and_changes_nothing():
    task = make_task()
    with pytest.raises(ValueError, match="already in task"):
        merge_draft(task, draft_task("fresh-one", "deploy-note"))
    # the good case in front of the clash must not sneak in either
    assert [c.id for c in task.cases] == ["deploy-note", "incident-note"]


def test_merge_draft_file_round_trips_through_task_load(tmp_path):
    task = make_task()
    task_path = tmp_path / "summarise.json"
    task_path.write_text(
        json.dumps(
            {
                "id": task.id,
                "title": task.title,
                "instructions": task.instructions,
                "cases": [
                    {"id": c.id, "input": c.input, "checks": [{"kind": k.kind, "value": k.value} for k in c.checks]}
                    for c in task.cases
                ],
            }
        ),
        encoding="utf-8",
    )
    draft_path = write_draft(task, draft_task("rollback-note").cases, tmp_path / "drafts")

    added = merge_draft_file(task_path, draft_path)
    assert added == ["rollback-note"]
    reloaded = Task.load(task_path)
    assert [c.id for c in reloaded.cases] == ["deploy-note", "incident-note", "rollback-note"]
    assert reloaded.cases[-1].checks == [Check("contains", "x")]
