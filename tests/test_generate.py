import json

import pytest

from agent_training_lab.generate import RunnerGenerator, ScriptedGenerator, write_draft
from agent_training_lab.runners import ScriptedRunner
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


GENERATED = json.dumps([
    {
        "id": "rollback-note",
        "input": "The rollback finished at 18:20 and errors cleared within 4 minutes.",
        "checks": [
            {"kind": "contains", "value": "18:20"},
            {"kind": "max_chars", "value": "320"},
        ],
    },
    {
        "id": "traffic-note",
        "input": "Traffic doubled to 900 requests per second at noon.",
        "checks": [{"kind": "contains", "value": "900"}],
    },
])


def test_runner_generator_parses_cases():
    runner = ScriptedRunner({"new cases": GENERATED})
    cases = RunnerGenerator(runner).generate(make_task(), make_task().cases[:2])
    assert [c.id for c in cases] == ["rollback-note", "traffic-note"]
    assert cases[0].checks[0] == Check("contains", "18:20")
    # check values come back as strings, same as Task.load does with them
    assert cases[0].checks[1].value == "320"


def test_runner_generator_trims_to_the_asked_count():
    runner = ScriptedRunner({"new cases": GENERATED})
    cases = RunnerGenerator(runner).generate(make_task(), make_task().cases[:2], count=1)
    assert [c.id for c in cases] == ["rollback-note"]


def test_runner_generator_rejects_non_json():
    runner = ScriptedRunner({"new cases": "Here are some cases I made up..."})
    with pytest.raises(ValueError, match="JSON"):
        RunnerGenerator(runner).generate(make_task(), make_task().cases[:2])


def test_runner_generator_rejects_a_reused_id():
    dupe = json.dumps([{"id": "deploy-note", "input": "again", "checks": []}])
    runner = ScriptedRunner({"new cases": dupe})
    with pytest.raises(ValueError, match="reused case id"):
        RunnerGenerator(runner).generate(make_task(), make_task().cases[:2])


def test_runner_generator_rejects_an_unknown_check_kind():
    bad = json.dumps([{"id": "x", "input": "y", "checks": [{"kind": "vibes", "value": "good"}]}])
    runner = ScriptedRunner({"new cases": bad})
    with pytest.raises(ValueError, match="unknown check kind"):
        RunnerGenerator(runner).generate(make_task(), make_task().cases[:2])


def test_scripted_generator_replays_canned_cases():
    canned = [Case(id="a", input="one"), Case(id="b", input="two")]
    generator = ScriptedGenerator({"summar": canned})
    assert generator.generate(make_task(), [], count=1) == canned[:1]
    assert generator.generate(Task(id="other", title="t", instructions="i"), []) == []


def test_write_draft_round_trips_through_task_load(tmp_path):
    task = make_task()
    cases = [Case(id="rollback-note", input="rolled back at 18:20", checks=[Check("contains", "18:20")])]
    path = write_draft(task, cases, tmp_path)
    assert path.name == "summarise.draft.json"
    loaded = Task.load(path)
    assert loaded.id == "summarise"
    assert [c.id for c in loaded.cases] == ["rollback-note"]
