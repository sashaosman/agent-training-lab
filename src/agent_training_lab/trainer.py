"""The training loop: run every case, score it, turn failures into lessons."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .identity import AgentIdentity
from .judge import Judge
from .runners import Runner
from .tasks import Task


@dataclass
class CaseResult:
    task_id: str
    case_id: str
    passed: bool
    output: str
    failed_checks: list[str] = field(default_factory=list)


@dataclass
class RunReport:
    runner: str
    started_at: str
    results: list[CaseResult] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    def lessons(self) -> list[str]:
        """One lesson per (task, check) failure pattern, deduped."""
        seen: list[str] = []
        for r in self.results:
            for check in r.failed_checks:
                lesson = f"On task '{r.task_id}', case '{r.case_id}' failed check {check}. Review the instructions and your principles before answering similar inputs."
                if lesson not in seen:
                    seen.append(lesson)
        return seen


def run_suite(identity: AgentIdentity, tasks: list[Task], runner: Runner, context: dict[str, str] | None = None, judge: Judge | None = None) -> RunReport:
    system_prompt = identity.system_prompt(context)
    report = RunReport(runner=runner.name, started_at=datetime.now(timezone.utc).isoformat())
    for task in tasks:
        for case in task.cases:
            prompt = f"Task: {task.title}\n\n{task.instructions}\n\nInput:\n{case.input}"
            output = runner.run(system_prompt, prompt)
            failed = []
            for check in case.checks:
                if check.needs_judge:
                    if judge is None:
                        raise ValueError(
                            f"case '{case.id}' has a rubric check but no judge was given; "
                            "pass a judge to run_suite (the CLI does this with --judge)"
                        )
                    ok = judge.judge(check.value, output)
                else:
                    ok = check.evaluate(output)
                if not ok:
                    failed.append(check.describe())
            report.results.append(
                CaseResult(task_id=task.id, case_id=case.id, passed=not failed, output=output, failed_checks=failed)
            )
    return report


def write_report(report: RunReport, out_dir: str | Path) -> Path:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    stamp = report.started_at.replace(":", "").replace("-", "")[:15]
    path = root / f"run-{stamp}.json"
    payload = {
        "runner": report.runner,
        "started_at": report.started_at,
        "passed": report.passed,
        "total": report.total,
        "results": [
            {
                "task_id": r.task_id,
                "case_id": r.case_id,
                "passed": r.passed,
                "failed_checks": r.failed_checks,
                "output": r.output,
            }
            for r in report.results
        ],
        "lessons": report.lessons(),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def summary_markdown(report: RunReport) -> str:
    """A short human readable summary of a run, for pasting into notes."""
    lines = [
        f"# Run {report.started_at} ({report.runner})",
        "",
        f"{report.passed}/{report.total} cases passed.",
        "",
    ]
    failures = [r for r in report.results if not r.passed]
    if failures:
        lines.append("## Failures")
        for r in failures:
            lines.append(f"- {r.task_id}/{r.case_id}: {', '.join(r.failed_checks)}")
        lines.append("")
    lessons = report.lessons()
    if lessons:
        lines.append("## Lessons")
        lines.extend(f"- {lesson}" for lesson in lessons)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def report_markdown(payload: dict) -> str:
    """Markdown summary for a saved report payload, not a live run.

    summary_markdown works on the RunReport in memory, which is
    gone once the run ends. Reports on disk are plain JSON, and the
    review doc still wants the same short summary a week later, so
    this renders it from the payload write_report saved. Lessons
    ride along because the payload already carries them.
    """
    lines = [
        f"# Run {payload.get('started_at', 'unknown')} ({payload.get('runner', 'unknown')})",
        "",
        f"{payload.get('passed', 0)}/{payload.get('total', 0)} cases passed.",
        "",
    ]
    failures = [r for r in payload.get("results", []) if not r.get("passed")]
    if failures:
        lines.append("## Failures")
        for r in failures:
            checks = ", ".join(r.get("failed_checks", []))
            lines.append(f"- {r['task_id']}/{r['case_id']}: {checks}")
        lines.append("")
    lessons = payload.get("lessons", [])
    if lessons:
        lines.append("## Lessons")
        lines.extend(f"- {lesson}" for lesson in lessons)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def apply_lessons(identity: AgentIdentity, report: RunReport) -> int:
    """Fold a run's lessons back into the identity. Returns how many were new."""
    added = 0
    for lesson in report.lessons():
        if identity.add_lesson(lesson):
            added += 1
    return added
