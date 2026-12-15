import pytest

from agent_training_lab.identity import AgentIdentity
from agent_training_lab.judge import RunnerJudge, ScriptedJudge
from agent_training_lab.runners import ScriptedRunner
from agent_training_lab.tasks import Case, Check, Task
from agent_training_lab.trainer import run_suite


def make_task():
    return Task(
        id="summarise",
        title="Summarise",
        instructions="Summarise briefly.",
        cases=[
            Case(
                id="tone",
                input="deploy at 14:05 went fine",
                checks=[Check("rubric", "states the time plainly and stays brief")],
            )
        ],
    )


def make_identity():
    return AgentIdentity(name="Scout", role="Research assistant")


def test_rubric_check_passes_when_judge_says_so():
    runner = ScriptedRunner({"deploy": "Done at 14:05."})
    judge = ScriptedJudge({"states the time": True})
    report = run_suite(make_identity(), [make_task()], runner, judge=judge)
    assert report.passed == 1


def test_rubric_check_failure_becomes_a_lesson():
    runner = ScriptedRunner({"deploy": "Done at 14:05."})
    judge = ScriptedJudge({"states the time": False})
    report = run_suite(make_identity(), [make_task()], runner, judge=judge)
    assert report.passed == 0
    assert "rubric(" in report.results[0].failed_checks[0]
    assert len(report.lessons()) == 1


def test_rubric_check_without_a_judge_is_an_error():
    runner = ScriptedRunner({"deploy": "Done at 14:05."})
    with pytest.raises(ValueError, match="no judge"):
        run_suite(make_identity(), [make_task()], runner)


def test_runner_judge_reads_the_verdict_line():
    runner = ScriptedRunner({"Rubric": "PASS\nClear and brief."})
    assert RunnerJudge(runner).judge("be brief", "short answer") is True
    runner = ScriptedRunner({"Rubric": "FAIL\nIt rambles."})
    assert RunnerJudge(runner).judge("be brief", "a very long answer") is False


def test_runner_judge_rejects_a_non_verdict():
    runner = ScriptedRunner({"Rubric": "Hard to say, honestly."})
    with pytest.raises(ValueError, match="PASS or FAIL"):
        RunnerJudge(runner).judge("be brief", "short answer")
