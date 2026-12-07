"""An agent identity: who the agent is, how it works, what it has learned.

The identity is the training surface. A Claude session loads the identity
plus its context files as the system prompt, runs the agent against task
cases, and the failures come back here as lessons that the next run
carries with it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class AgentIdentity:
    name: str
    role: str
    principles: list[str] = field(default_factory=list)
    style: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    lessons: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> "AgentIdentity":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            name=data["name"],
            role=data["role"],
            principles=list(data.get("principles", [])),
            style=list(data.get("style", [])),
            tools=list(data.get("tools", [])),
            lessons=list(data.get("lessons", [])),
        )

    def save(self, path: str | Path) -> None:
        data = {
            "name": self.name,
            "role": self.role,
            "principles": self.principles,
            "style": self.style,
            "tools": self.tools,
            "lessons": self.lessons,
        }
        Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    def add_lesson(self, lesson: str) -> bool:
        """Record a lesson from a failed case. Returns False if already known."""
        if lesson in self.lessons:
            return False
        self.lessons.append(lesson)
        return True

    def system_prompt(self, context: dict[str, str] | None = None) -> str:
        lines = [f"You are {self.name}.", f"Role: {self.role}", ""]
        if self.principles:
            lines.append("Principles:")
            lines.extend(f"- {p}" for p in self.principles)
            lines.append("")
        if self.style:
            lines.append("Style:")
            lines.extend(f"- {s}" for s in self.style)
            lines.append("")
        if self.tools:
            lines.append("Tools you can use:")
            lines.extend(f"- {t}" for t in self.tools)
            lines.append("")
        if self.lessons:
            lines.append("Lessons from earlier runs (apply these):")
            lines.extend(f"- {lesson}" for lesson in self.lessons)
            lines.append("")
        for title, body in (context or {}).items():
            lines.append(f"## Context: {title}")
            lines.append(body.rstrip())
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"


def load_context(context_dir: str | Path) -> dict[str, str]:
    """Read every .md/.txt file in a directory as named context."""
    root = Path(context_dir)
    out: dict[str, str] = {}
    if not root.is_dir():
        return out
    for path in sorted(root.iterdir()):
        if path.suffix in {".md", ".txt"} and path.is_file():
            out[path.stem] = path.read_text(encoding="utf-8")
    return out
