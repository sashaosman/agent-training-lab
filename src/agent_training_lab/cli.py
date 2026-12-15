"""Command line: run a suite, print the score, optionally fold lessons back.

    python -m agent_training_lab run \
        --identity examples/identity.json \
        --tasks examples/tasks \
        --context examples/context \
        --runner claude \
        --learn
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .identity import AgentIdentity, load_context
from .judge import RunnerJudge
from .runners import ClaudeCliRunner, EchoRunner
from .tasks import load_tasks
from .trainer import apply_lessons, run_suite, write_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent-training-lab")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run every case in a task suite")
    run.add_argument("--identity", required=True)
    run.add_argument("--tasks", required=True)
    run.add_argument("--context", default=None)
    run.add_argument("--runner", choices=["claude", "echo"], default="claude")
    run.add_argument("--model", default=None)
    run.add_argument("--out", default="runs")
    run.add_argument("--learn", action="store_true", help="append this run's lessons to the identity file")
    run.add_argument("--judge", action="store_true", help="grade rubric checks with the selected runner")
    args = parser.parse_args(argv)

    identity = AgentIdentity.load(args.identity)
    tasks = load_tasks(args.tasks)
    context = load_context(args.context) if args.context else {}
    runner = ClaudeCliRunner(model=args.model) if args.runner == "claude" else EchoRunner()
    judge = RunnerJudge(runner) if args.judge else None

    report = run_suite(identity, tasks, runner, context, judge=judge)
    path = write_report(report, Path(args.out))
    for r in report.results:
        status = "PASS" if r.passed else "FAIL"
        print(f"[{status}] {r.task_id}/{r.case_id}")
        for check in r.failed_checks:
            print(f"       failed: {check}")
    print(f"\n{report.passed}/{report.total} cases passed. Report: {path}")
    if args.learn:
        added = apply_lessons(identity, report)
        identity.save(args.identity)
        print(f"Lessons added to identity: {added}")
    return 0 if report.passed == report.total else 1


if __name__ == "__main__":
    sys.exit(main())
