"""Runners: what actually answers a case.

- ClaudeCliRunner drives the user's own Claude session through the
  `claude` CLI in headless mode, with the identity as the system prompt.
  This is the point of the lab: your Claude trains and tests the agent.
- EchoRunner is a deterministic stub for offline development.
- ScriptedRunner replays canned answers, for tests.
"""

from __future__ import annotations

import subprocess
from typing import Protocol


class Runner(Protocol):
    name: str

    def run(self, system_prompt: str, prompt: str) -> str: ...


class EchoRunner:
    name = "echo"

    def run(self, system_prompt: str, prompt: str) -> str:
        return prompt


class ScriptedRunner:
    name = "scripted"

    def __init__(self, answers: dict[str, str]):
        self.answers = answers

    def run(self, system_prompt: str, prompt: str) -> str:
        for key, answer in self.answers.items():
            if key in prompt:
                return answer
        return ""


class ClaudeCliRunner:
    """Run cases through the user's own Claude CLI session."""

    name = "claude"

    def __init__(self, model: str | None = None, timeout: int = 300, extra_args: list[str] | None = None):
        self.model = model
        self.timeout = timeout
        self.extra_args = extra_args or []

    def run(self, system_prompt: str, prompt: str) -> str:
        cmd = ["claude", "-p", prompt, "--system-prompt", system_prompt, "--output-format", "text"]
        if self.model:
            cmd += ["--model", self.model]
        cmd += self.extra_args
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout)
        if proc.returncode != 0:
            raise RuntimeError(f"claude CLI failed ({proc.returncode}): {proc.stderr.strip()[:400]}")
        return proc.stdout.strip()
