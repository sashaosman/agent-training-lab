import json

from agent_training_lab.cli import main

from test_summary_export import PAYLOAD


def write_report(tmp_path):
    path = tmp_path / "run.json"
    path.write_text(json.dumps(PAYLOAD), encoding="utf-8")
    return path


def test_summary_out_writes_the_markdown_to_a_file(tmp_path, capsys):
    report = write_report(tmp_path)
    out = tmp_path / "summary.md"

    code = main(["summary", str(report), "--out", str(out)])

    assert code == 0
    text = out.read_text()
    assert "1/2 cases passed" in text
    assert str(out) in capsys.readouterr().out


def test_summary_without_out_still_prints(tmp_path, capsys):
    report = write_report(tmp_path)

    code = main(["summary", str(report)])

    assert code == 0
    assert "1/2 cases passed" in capsys.readouterr().out
