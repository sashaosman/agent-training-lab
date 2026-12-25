from pathlib import Path

from agent_training_lab.cli import main

TASK = Path(__file__).parent.parent / "examples" / "tasks" / "summarise.json"


def test_cases_out_writes_the_listing_to_a_file(tmp_path, capsys):
    out = tmp_path / "cases.txt"

    code = main(["cases", "--task", str(TASK), "--out", str(out)])

    assert code == 0
    text = out.read_text()
    assert "summarise" in text
    assert "deploy-note (4 check(s))" in text
    assert "contains('14:05')" in text
    assert str(out) in capsys.readouterr().out


def test_cases_without_out_still_prints(capsys):
    code = main(["cases", "--task", str(TASK)])

    assert code == 0
    out = capsys.readouterr().out
    assert "incident-note (4 check(s))" in out
