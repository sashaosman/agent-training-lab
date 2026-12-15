"""Case generation: let a model draft new cases for a task.

Writing cases by hand is the slow part of growing a suite. The
generator gets the task instructions and two sample cases and drafts
more in the same shape, checks included. The drafts land in a draft
file, never in the suite itself: a human reads them, fixes the weak
ones, and only then do they join the real task file. Generated cases
nobody reviewed are just untested tests.

- RunnerGenerator drafts through any Runner, so the same Claude
  session that runs the cases can write new ones.
- ScriptedGenerator replays canned cases, for tests and offline work.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from .runners import Runner
from .tasks import Case, Check, Task

GENERATOR_SYSTEM_PROMPT = (
    "You write test cases for an agent task. "
    "Reply with only a JSON array of cases, no commentary."
)

KNOWN_KINDS = {"contains", "not_contains", "regex", "max_chars", "min_chars", "rubric"}

DEFAULT_COUNT = 5


class CaseGenerator(Protocol):
    name: str

    def generate(self, task: Task, samples: list[Case], count: int = DEFAULT_COUNT) -> list[Case]: ...


def case_to_json(case: Case) -> dict:
    return {
        "id": case.id,
        "input": case.input,
        "checks": [{"kind": c.kind, "value": c.value} for c in case.checks],
    }


def _parse_cases(text: str, task: Task, count: int) -> list[Case]:
    # models wrap JSON in a code fence even when told not to; that one
    # habit is cheap to forgive, anything else malformed is an error
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        stripped = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    try:
        raw = json.loads(stripped)
    except json.JSONDecodeError:
        raise ValueError(f"generator did not answer with JSON: {text[:120]!r}")
    if not isinstance(raw, list) or not raw:
        raise ValueError("generator answered with no cases")
    seen = {c.id for c in task.cases}
    cases: list[Case] = []
    for item in raw:
        if not isinstance(item, dict) or not item.get("id") or not item.get("input"):
            raise ValueError(f"generated case is missing an id or input: {item!r}")
        if item["id"] in seen:
            raise ValueError(f"generator reused case id {item['id']!r}")
        seen.add(item["id"])
        checks = []
        for k in item.get("checks", []):
            if k.get("kind") not in KNOWN_KINDS:
                raise ValueError(f"generated case {item['id']!r} uses unknown check kind {k.get('kind')!r}")
            checks.append(Check(kind=k["kind"], value=str(k["value"])))
        cases.append(Case(id=item["id"], input=item["input"], checks=checks))
    return cases[:count]


class RunnerGenerator:
    """Draft cases through a runner, usually the user's Claude."""

    name = "runner"

    def __init__(self, runner: Runner):
        self.runner = runner

    def generate(self, task: Task, samples: list[Case], count: int = DEFAULT_COUNT) -> list[Case]:
        sample_json = json.dumps([case_to_json(c) for c in samples], indent=2)
        prompt = (
            f"Task: {task.title}\n\nInstructions:\n{task.instructions}\n\n"
            f"Sample cases:\n{sample_json}\n\n"
            f"Write {count} new cases for this task, with inputs different from the samples, "
            "in the same JSON shape: a list of objects with id, input, and checks. "
            f"Check kinds must be one of: {', '.join(sorted(KNOWN_KINDS))}. "
            "Give each case an id the samples do not use."
        )
        text = self.runner.run(GENERATOR_SYSTEM_PROMPT, prompt)
        return _parse_cases(text, task, count)


class ScriptedGenerator:
    """Canned cases keyed by a substring of the task id."""

    name = "scripted"

    def __init__(self, cases_by_task: dict[str, list[Case]]):
        self.cases_by_task = cases_by_task

    def generate(self, task: Task, samples: list[Case], count: int = DEFAULT_COUNT) -> list[Case]:
        for key, cases in self.cases_by_task.items():
            if key in task.id:
                return list(cases[:count])
        return []


def write_draft(task: Task, cases: list[Case], out_dir: str | Path) -> Path:
    """Write generated cases as a draft task file, for review.

    The draft carries the task's id, title, and instructions with only
    the new cases in it, so it reads as what it is: a proposal. It is
    named <task id>.draft.json and deliberately does not land in the
    tasks folder; joining the suite is a human decision, made by
    merging the reviewed cases into the real task file.
    """
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{task.id}.draft.json"
    payload = {
        "id": task.id,
        "title": task.title,
        "instructions": task.instructions,
        "cases": [case_to_json(c) for c in cases],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
