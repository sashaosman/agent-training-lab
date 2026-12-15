"""Diffing two run reports: what a change actually did to the score.

Reports land as JSON under runs/ and pile up. After a lesson lands, or
the identity or a task changes, the question is narrow: which cases
flipped. diff_reports lines two report payloads up by task and case
and sorts each case into fixed, broken, still failing, added, or
removed. Cases that passed both times are not listed; the output stays
short enough to paste into notes, which is where run comparisons end
up anyway.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ReportDiff:
    before_passed: int
    before_total: int
    after_passed: int
    after_total: int
    fixed: list[str] = field(default_factory=list)
    broken: list[str] = field(default_factory=list)
    still_failing: list[str] = field(default_factory=list)
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)

    @property
    def score_change(self) -> int:
        return self.after_passed - self.before_passed


def load_report(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _outcomes(payload: dict) -> dict[str, bool]:
    return {
        f"{r['task_id']}/{r['case_id']}": bool(r["passed"])
        for r in payload.get("results", [])
    }


def diff_reports(before: dict, after: dict) -> ReportDiff:
    b = _outcomes(before)
    a = _outcomes(after)
    diff = ReportDiff(
        before_passed=before.get("passed", sum(b.values())),
        before_total=before.get("total", len(b)),
        after_passed=after.get("passed", sum(a.values())),
        after_total=after.get("total", len(a)),
    )
    for key in sorted(b.keys() | a.keys()):
        if key not in b:
            diff.added.append(key)
        elif key not in a:
            diff.removed.append(key)
        elif not b[key] and a[key]:
            diff.fixed.append(key)
        elif b[key] and not a[key]:
            diff.broken.append(key)
        elif not a[key]:
            diff.still_failing.append(key)
    return diff


def diff_markdown(diff: ReportDiff) -> str:
    """A short human readable diff, for pasting into notes."""
    change = diff.score_change
    sign = f"+{change}" if change > 0 else str(change)
    lines = [
        f"# Diff {diff.before_passed}/{diff.before_total} -> {diff.after_passed}/{diff.after_total} ({sign})",
        "",
    ]
    sections = [
        ("Fixed", diff.fixed),
        ("Broken", diff.broken),
        ("Still failing", diff.still_failing),
        ("Added", diff.added),
        ("Removed", diff.removed),
    ]
    if not any(keys for _, keys in sections):
        lines.append("No case changed state.")
        lines.append("")
    for title, keys in sections:
        if keys:
            lines.append(f"## {title}")
            lines.extend(f"- {key}" for key in keys)
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"
