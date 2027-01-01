"""Command line: run a suite, diff two reports, list cases, or draft new cases.

    python -m agent_training_lab run \
        --identity examples/identity.json \
        --tasks examples/tasks \
        --context examples/context \
        --runner claude \
        --learn

    python -m agent_training_lab diff runs/run-old.json runs/run-new.json

    python -m agent_training_lab generate \
        --task examples/tasks/summarise.json --runner claude
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .diff import diff_markdown, diff_reports, load_report
from .generate import RunnerGenerator, write_draft
from .identity import AgentIdentity, load_context
from .judge import RunnerJudge
from .hf_export import write_dataset_jsonl
from .merge import merge_dataset_file, merge_draft_file
from .runners import ClaudeCliRunner, EchoRunner, OpenAICompatibleRunner
from .tasks import Task, load_tasks
from .trainer import apply_lessons, report_markdown, run_suite, write_report


def _runner(args):
    if args.runner == "claude":
        return ClaudeCliRunner(model=args.model, timeout=args.timeout)
    if args.runner == "openai-compatible":
        return OpenAICompatibleRunner(model=args.model, base_url=args.base_url, timeout=args.timeout)
    return EchoRunner()


def _runner_args(parser):
    parser.add_argument("--runner", choices=["claude", "echo", "openai-compatible"], default="claude")
    parser.add_argument("--model", default=None, help="model name (required for openai-compatible, or AGENT_LAB_MODEL)")
    parser.add_argument("--base-url", default=None,
                        help="OpenAI-compatible server, e.g. http://127.0.0.1:11434/v1 (Ollama), "
                             ":8000/v1 (vLLM), :8080/v1 (llama.cpp); or AGENT_LAB_BASE_URL")
    parser.add_argument("--timeout", type=float, default=300)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent-training-lab")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run every case in a task suite")
    run.add_argument("--identity", required=True)
    run.add_argument("--tasks", required=True)
    run.add_argument("--context", default=None)
    _runner_args(run)
    run.add_argument("--out", default="runs")
    run.add_argument("--learn", action="store_true", help="append this run's lessons to the identity file")
    run.add_argument("--judge", action="store_true", help="grade rubric checks with the selected runner")

    summary = sub.add_parser("summary", help="print a saved run report as markdown")
    summary.add_argument("report", help="the report JSON to summarise")
    summary.add_argument("--out", default=None, help="write the markdown to this file instead of stdout")

    diff = sub.add_parser("diff", help="compare two run reports, case by case")
    diff.add_argument("before", help="the earlier report JSON")
    diff.add_argument("after", help="the later report JSON")
    diff.add_argument("--out", default=None, help="write the markdown to this file instead of stdout")

    cases = sub.add_parser("cases", help="list the cases in a task file")
    cases.add_argument("--task", required=True, help="the task JSON file to list cases for")
    cases.add_argument("--out", default=None, help="write the listing to this file instead of stdout")
    cases.add_argument("--json", action="store_true", help="write the listing as JSON instead of text")
    cases.add_argument("--kind", default=None, help="only list cases carrying a check of this kind")

    merge = sub.add_parser("merge", help="merge a reviewed draft into its task file")
    merge.add_argument("--task", required=True, help="the task JSON file to add cases to")
    merge.add_argument("--draft", required=True, help="the reviewed draft JSON file")

    export_ds = sub.add_parser("export-dataset", help="export a task file's cases as a dataset JSONL file")
    export_ds.add_argument("--task", required=True, help="the task JSON file to export")
    export_ds.add_argument("--out", default=None, help="where the JSONL lands (default: <task id>.jsonl)")
    export_ds.add_argument("--kind", default=None, help="only export cases carrying a check of this kind")
    export_ds.add_argument("--case-id", action="append", default=None, help="only export this case id (repeat for more)")

    merge_ds = sub.add_parser("merge-dataset", help="merge cases from a dataset JSONL export into a task file")
    merge_ds.add_argument("--task", required=True, help="the task JSON file to add cases to")
    merge_ds.add_argument("--dataset", required=True, help="the dataset JSONL file to merge in")
    merge_ds.add_argument("--kind", default=None, help="only merge cases carrying a check of this kind")
    merge_ds.add_argument("--case-id", action="append", default=None, help="only merge this case id (repeat for more)")

    gen = sub.add_parser("generate", help="draft new cases for a task, for review")
    gen.add_argument("--task", required=True, help="the task JSON file to draft cases for")
    _runner_args(gen)
    gen.add_argument("--count", type=int, default=5, help="how many cases to draft")
    gen.add_argument("--out", default="drafts", help="where the draft file lands")

    args = parser.parse_args(argv)

    if args.command == "summary":
        markdown = report_markdown(load_report(args.report))
        if args.out:
            Path(args.out).write_text(markdown)
            print(f"Wrote summary to '{args.out}'")
        else:
            print(markdown, end="")
        return 0

    if args.command == "diff":
        result = diff_reports(load_report(args.before), load_report(args.after))
        markdown = diff_markdown(result)
        if args.out:
            Path(args.out).write_text(markdown)
            print(f"Wrote diff to '{args.out}'")
        else:
            print(markdown, end="")
        return 1 if result.broken else 0

    if args.command == "cases":
        task = Task.load(args.task)
        if args.kind:
            # keep the cases that carry at least one check of this
            # kind, checks and all, so the listing still shows why
            # each case matched
            task.cases = [
                case for case in task.cases
                if any(check.kind == args.kind for check in case.checks)
            ]
        if args.json:
            # the same listing as data: scripts and dataset tools
            # should not have to parse the text form to get at a
            # suite's cases and checks
            import json

            payload = {
                "task": task.id,
                "title": task.title,
                "cases": [
                    {
                        "id": case.id,
                        "input": case.input,
                        "checks": [
                            {"kind": check.kind, "value": check.value}
                            for check in case.checks
                        ],
                    }
                    for case in task.cases
                ],
            }
            listing = json.dumps(payload, indent=2) + "\n"
            if args.out:
                Path(args.out).write_text(listing, encoding="utf-8")
                print(f"Wrote cases to '{args.out}'")
            else:
                print(listing, end="")
            return 0
        lines = [f"{task.id}: {task.title} ({len(task.cases)} case(s))"]
        for case in task.cases:
            lines.append(f"  - {case.id} ({len(case.checks)} check(s))")
            for check in case.checks:
                lines.append(f"      {check.describe()}")
        listing = "\n".join(lines) + "\n"
        if args.out:
            Path(args.out).write_text(listing, encoding="utf-8")
            print(f"Wrote cases to '{args.out}'")
        else:
            print(listing, end="")
        return 0

    if args.command == "merge":
        try:
            added = merge_draft_file(args.task, args.draft)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(f"Merged {len(added)} case(s) into '{args.task}':")
        for case_id in added:
            print(f"  - {case_id}")
        return 0

    if args.command == "export-dataset":
        task = Task.load(args.task)
        out = args.out or f"{task.id}.jsonl"
        count = write_dataset_jsonl(task, out, kind=args.kind, case_ids=args.case_id)
        print(f"Wrote {count} case(s) from '{task.id}' to '{out}'")
        return 0

    if args.command == "merge-dataset":
        try:
            added = merge_dataset_file(args.task, args.dataset, kind=args.kind, case_ids=args.case_id)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(f"Merged {len(added)} case(s) into '{args.task}':")
        for case_id in added:
            print(f"  - {case_id}")
        return 0

    if args.command == "generate":
        task = Task.load(args.task)
        if len(task.cases) < 2:
            print(
                f"task '{task.id}' has {len(task.cases)} case(s); "
                "generation needs two sample cases to imitate",
                file=sys.stderr,
            )
            return 2
        cases = RunnerGenerator(_runner(args)).generate(task, task.cases[:2], count=args.count)
        path = write_draft(task, cases, Path(args.out))
        print(f"Drafted {len(cases)} case(s) for '{task.id}': {path}")
        for case in cases:
            print(f"  - {case.id}")
        print("Review the draft before merging its cases into the task file.")
        return 0

    identity = AgentIdentity.load(args.identity)
    tasks = load_tasks(args.tasks)
    context = load_context(args.context) if args.context else {}
    runner = _runner(args)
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
