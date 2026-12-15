"""Judges: what grades a rubric check.

Mechanical checks (contains, regex, length) cover what can be counted.
Some things cannot: whether a summary actually reads clearly, whether
a refusal is polite. A rubric check hands that call to a model instead.
The judge gets the rubric text and the agent's output and answers pass
or fail; nothing fancier, so a judged run stays as repeatable as the
judge is.

- RunnerJudge grades through any Runner, so the same Claude session
  that runs the cases can judge them.
- ScriptedJudge replays canned verdicts, for tests and offline work.
"""

from __future__ import annotations

from typing import Protocol

from .runners import Runner

JUDGE_SYSTEM_PROMPT = (
    "You grade an agent's answer against a rubric. "
    "Reply with PASS or FAIL on the first line, then one short reason."
)


class Judge(Protocol):
    name: str

    def judge(self, rubric: str, output: str) -> bool: ...


class RunnerJudge:
    """Grade rubric checks through a runner, usually the user's Claude."""

    name = "runner"

    def __init__(self, runner: Runner):
        self.runner = runner

    def judge(self, rubric: str, output: str) -> bool:
        prompt = f"Rubric:\n{rubric}\n\nAnswer to grade:\n{output}"
        verdict = self.runner.run(JUDGE_SYSTEM_PROMPT, prompt).strip()
        first = verdict.splitlines()[0].strip().upper() if verdict else ""
        if first.startswith("PASS"):
            return True
        if first.startswith("FAIL"):
            return False
        raise ValueError(f"judge did not answer PASS or FAIL: {verdict[:120]!r}")


class ScriptedJudge:
    """Canned verdicts keyed by a substring of the rubric text."""

    name = "scripted"

    def __init__(self, verdicts: dict[str, bool], default: bool = False):
        self.verdicts = verdicts
        self.default = default

    def judge(self, rubric: str, output: str) -> bool:
        for key, verdict in self.verdicts.items():
            if key in rubric:
                return verdict
        return self.default
