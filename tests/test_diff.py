from agent_training_lab.diff import diff_markdown, diff_reports, load_report
from agent_training_lab.identity import AgentIdentity
from agent_training_lab.runners import ScriptedRunner
from agent_training_lab.tasks import Case, Check, Task
from agent_training_lab.trainer import run_suite, write_report


def payload(rows):
    # rows: (case_id, passed) pairs under the one task, in write_report's shape
    return {
        "runner": "scripted",
        "started_at": "2026-12-14T00:00:00+00:00",
        "passed": sum(1 for _, p in rows if p),
        "total": len(rows),
        "results": [
            {"task_id": "summarise", "case_id": case_id, "passed": p, "failed_checks": [], "output": ""}
            for case_id, p in rows
        ],
        "lessons": [],
    }


def test_diff_sorts_cases_into_fixed_broken_and_still_failing():
    before = payload([("ok", True), ("flaky", True), ("bad", False), ("worse", False)])
    after = payload([("ok", True), ("flaky", False), ("bad", True), ("worse", False)])
    diff = diff_reports(before, after)
    assert diff.fixed == ["summarise/bad"]
    assert diff.broken == ["summarise/flaky"]
    assert diff.still_failing == ["summarise/worse"]
    assert diff.before_passed == 2 and diff.after_passed == 2
    assert diff.score_change == 0


def test_diff_reports_added_and_removed_cases():
    before = payload([("ok", True), ("old", False)])
    after = payload([("ok", True), ("new", True)])
    diff = diff_reports(before, after)
    assert diff.added == ["summarise/new"]
    assert diff.removed == ["summarise/old"]
    assert diff.fixed == [] and diff.broken == []


def test_diff_markdown_is_short_and_names_the_flips():
    before = payload([("bad", False), ("flaky", True)])
    after = payload([("bad", True), ("flaky", False)])
    text = diff_markdown(diff_reports(before, after))
    assert "# Diff 1/2 -> 1/2 (0)" in text
    assert "## Fixed" in text and "summarise/bad" in text
    assert "## Broken" in text and "summarise/flaky" in text


def test_diff_markdown_says_when_nothing_changed():
    same = payload([("ok", True)])
    text = diff_markdown(diff_reports(same, same))
    assert "No case changed state." in text


def test_load_report_reads_a_written_report(tmp_path):
    task = Task(
        id="summarise",
        title="Summarise",
        instructions="Summarise briefly.",
        cases=[Case(id="ok", input="deploy at 14:05 went fine", checks=[Check("contains", "14:05")])],
    )
    identity = AgentIdentity(name="Scout", role="Research assistant")
    report = run_suite(identity, [task], ScriptedRunner({"deploy": "Done at 14:05."}))
    path = write_report(report, tmp_path)
    loaded = load_report(path)
    assert loaded["passed"] == 1
    diff = diff_reports(loaded, loaded)
    assert diff.fixed == [] and diff.broken == []
