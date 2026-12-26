import json
from pathlib import Path

from agent_training_lab.cli import main

TASK = Path(__file__).parent.parent / "examples" / "tasks" / "summarise.json"


def test_cases_json_prints_the_listing_as_data(capsys):
    code = main(["cases", "--task", str(TASK), "--json"])

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["task"] == "summarise"
    case = next(c for c in payload["cases"] if c["id"] == "deploy-note")
    assert len(case["checks"]) == 4
    assert {"kind": "contains", "value": "14:05"} in case["checks"]


def test_cases_json_writes_to_out_file(tmp_path, capsys):
    out = tmp_path / "cases.json"

    code = main(["cases", "--task", str(TASK), "--json", "--out", str(out)])

    assert code == 0
    payload = json.loads(out.read_text())
    assert payload["task"] == "summarise"
    assert str(out) in capsys.readouterr().out


def test_cases_without_json_still_prints_text(capsys):
    code = main(["cases", "--task", str(TASK)])

    assert code == 0
    assert "incident-note (4 check(s))" in capsys.readouterr().out
