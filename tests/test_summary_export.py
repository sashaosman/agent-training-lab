import json

from agent_training_lab.cli import main
from agent_training_lab.trainer import report_markdown

PAYLOAD = {
    "runner": "echo",
    "started_at": "2026-12-16T10:00:00+00:00",
    "passed": 1,
    "total": 2,
    "results": [
        {"task_id": "summarise", "case_id": "short", "passed": True, "failed_checks": [], "output": "ok"},
        {"task_id": "summarise", "case_id": "long", "passed": False, "failed_checks": ["contains 'x'"], "output": "nope"},
    ],
    "lessons": ["On task 'summarise', tighten the brief."],
}


def test_report_markdown_renders_a_saved_payload():
    text = report_markdown(PAYLOAD)
    assert "1/2 cases passed" in text
    assert "- summarise/long: contains 'x'" in text
    assert "tighten the brief" in text


def test_report_markdown_clean_run_has_no_failures_section():
    payload = dict(PAYLOAD, passed=2, results=PAYLOAD["results"][:1] * 2, lessons=[])
    payload["results"] = [dict(r, passed=True, failed_checks=[]) for r in payload["results"]]
    assert "## Failures" not in report_markdown(payload)


def test_summary_cli_prints_markdown_for_a_report_file(tmp_path, capsys):
    path = tmp_path / "run.json"
    path.write_text(json.dumps(PAYLOAD), encoding="utf-8")
    assert main(["summary", str(path)]) == 0
    out = capsys.readouterr().out
    assert "1/2 cases passed" in out
