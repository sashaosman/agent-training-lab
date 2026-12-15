"""Tasks and their end to end cases.

A task is a JSON file: instructions for the agent plus cases. Each case
has an input and checks the output must pass. Most checks are
deliberately mechanical (contains, regex, length) so a run is fast and
repeatable. A rubric check is the exception: it states in words what
good looks like and a judge model grades the output against it, for
the qualities a pattern cannot count.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Check:
    kind: str  # contains | not_contains | regex | max_chars | min_chars | rubric
    value: str

    @property
    def needs_judge(self) -> bool:
        # a rubric is a judgement call, not a pattern; the trainer hands
        # these to a Judge instead of evaluate()
        return self.kind == "rubric"

    def evaluate(self, output: str) -> bool:
        if self.kind == "contains":
            return self.value in output
        if self.kind == "not_contains":
            return self.value not in output
        if self.kind == "regex":
            return re.search(self.value, output) is not None
        if self.kind == "max_chars":
            return len(output) <= int(self.value)
        if self.kind == "min_chars":
            return len(output) >= int(self.value)
        raise ValueError(f"unknown check kind: {self.kind}")

    def describe(self) -> str:
        return f"{self.kind}({self.value!r})"


@dataclass
class Case:
    id: str
    input: str
    checks: list[Check] = field(default_factory=list)


@dataclass
class Task:
    id: str
    title: str
    instructions: str
    cases: list[Case] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> "Task":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        cases = [
            Case(
                id=c["id"],
                input=c["input"],
                checks=[Check(kind=k["kind"], value=str(k["value"])) for k in c.get("checks", [])],
            )
            for c in data.get("cases", [])
        ]
        return cls(id=data["id"], title=data["title"], instructions=data["instructions"], cases=cases)


def load_tasks(tasks_dir: str | Path) -> list[Task]:
    root = Path(tasks_dir)
    return [Task.load(p) for p in sorted(root.glob("*.json"))]
