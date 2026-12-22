import json

from agent_training_lab.cli import main

from test_diff import payload


def write(tmp_path, name, rows):
    path = tmp_path / name
    path.write_text(json.dumps(payload(rows)), encoding="utf-8")
    return path


def test_diff_out_writes_the_markdown_to_a_file(tmp_path, capsys):
    before = write(tmp_path, "before.json", [("ok", True), ("flaky", True)])
    after = write(tmp_path, "after.json", [("ok", True), ("flaky", False)])
    out = tmp_path / "diff.md"

    code = main(["diff", str(before), str(after), "--out", str(out)])

    # a case broke, so the exit code still says so even with --out
    assert code == 1
    text = out.read_text()
    assert "flaky" in text
    assert str(out) in capsys.readouterr().out


def test_diff_without_out_still_prints(tmp_path, capsys):
    before = write(tmp_path, "before.json", [("ok", True)])
    after = write(tmp_path, "after.json", [("ok", True)])

    code = main(["diff", str(before), str(after)])

    assert code == 0
    assert capsys.readouterr().out.strip() != ""
