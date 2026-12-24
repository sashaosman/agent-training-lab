from pathlib import Path

from agent_training_lab.cli import main

TASK = Path(__file__).parent.parent / "examples" / "tasks" / "summarise.json"


def test_cases_lists_each_case_and_its_checks(capsys):
    code = main(["cases", "--task", str(TASK)])

    assert code == 0
    out = capsys.readouterr().out
    assert "summarise" in out
    assert "deploy-note (4 check(s))" in out
    assert "incident-note (4 check(s))" in out
    assert "contains('14:05')" in out


def test_cases_counts_match_the_task_file(capsys):
    code = main(["cases", "--task", str(TASK)])

    assert code == 0
    out = capsys.readouterr().out
    assert "(2 case(s))" in out
