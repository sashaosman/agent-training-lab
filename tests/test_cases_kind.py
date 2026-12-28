from pathlib import Path

from agent_training_lab.cli import main

TASK = Path(__file__).parent.parent / "examples" / "tasks" / "summarise.json"


def test_cases_kind_keeps_only_cases_with_that_check(capsys):
    code = main(["cases", "--task", str(TASK), "--kind", "contains"])

    assert code == 0
    out = capsys.readouterr().out
    assert "deploy-note" in out
    assert "incident-note" in out


def test_cases_kind_with_no_match_lists_the_task_only(capsys):
    code = main(["cases", "--task", str(TASK), "--kind", "rubric"])

    assert code == 0
    out = capsys.readouterr().out
    assert "summarise" in out
    assert "deploy-note" not in out


def test_cases_kind_composes_with_json(capsys):
    code = main(["cases", "--task", str(TASK), "--kind", "max_chars", "--json"])

    assert code == 0
    out = capsys.readouterr().out
    assert '"id": "deploy-note"' in out or '"id": "incident-note"' in out
