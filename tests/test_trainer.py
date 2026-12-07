import json

from agent_training_lab.identity import AgentIdentity
from agent_training_lab.runners import ScriptedRunner
from agent_training_lab.tasks import Case, Check, Task
from agent_training_lab.trainer import apply_lessons, run_suite, summary_markdown, write_report


def make_task():
    return Task(
        id="summarise",
        title="Summarise",
        instructions="Summarise briefly.",
        cases=[
            Case(id="ok", input="deploy at 14:05 went fine", checks=[Check("contains", "14:05")]),
            Case(id="bad", input="errors everywhere", checks=[Check("contains", "502")]),
        ],
    )


def make_identity():
    return AgentIdentity(name="Scout", role="Research assistant")


def test_run_suite_scores_cases():
    runner = ScriptedRunner({"deploy": "Done at 14:05.", "errors": "It broke."})
    report = run_suite(make_identity(), [make_task()], runner)
    assert report.total == 2
    assert report.passed == 1
    failed = [r for r in report.results if not r.passed]
    assert failed[0].case_id == "bad"
    assert "contains('502')" in failed[0].failed_checks[0]


def test_lessons_come_from_failures():
    runner = ScriptedRunner({"deploy": "Done at 14:05.", "errors": "It broke."})
    report = run_suite(make_identity(), [make_task()], runner)
    lessons = report.lessons()
    assert len(lessons) == 1
    assert "summarise" in lessons[0] and "bad" in lessons[0]


def test_apply_lessons_updates_identity_once():
    runner = ScriptedRunner({"deploy": "Done at 14:05.", "errors": "It broke."})
    report = run_suite(make_identity(), [make_task()], runner)
    identity = make_identity()
    assert apply_lessons(identity, report) == 1
    assert apply_lessons(identity, report) == 0
    assert len(identity.lessons) == 1


def test_write_report(tmp_path):
    runner = ScriptedRunner({"deploy": "Done at 14:05.", "errors": "It broke."})
    report = run_suite(make_identity(), [make_task()], runner)
    path = write_report(report, tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["passed"] == 1
    assert payload["total"] == 2
    assert payload["runner"] == "scripted"


def test_summary_markdown_reports_score_and_failures():
    runner = ScriptedRunner({"deploy": "Done at 14:05.", "errors": "It broke."})
    report = run_suite(make_identity(), [make_task()], runner)
    text = summary_markdown(report)
    assert "1/2 cases passed." in text
    assert "## Failures" in text
    assert "summarise/bad" in text
    assert "## Lessons" in text
