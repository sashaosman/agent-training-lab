"""Runners: what actually answers a case.

- ClaudeCliRunner drives the user's own Claude session through the
  `claude` CLI in headless mode, with the identity as the system prompt.
  This is the point of the lab: your Claude trains and tests the agent.
- OpenAICompatibleRunner talks to a local/open model server (Ollama,
  vLLM, llama.cpp) over its OpenAI-compatible chat endpoint, stdlib only.
- EchoRunner is a deterministic stub for offline development.
- ScriptedRunner replays canned answers, for tests.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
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
        if shutil.which("claude") is None:
            raise RuntimeError("claude CLI not found on PATH; install Claude Code or use --runner echo")
        # --tools "" makes this pure text in/out: cases cannot edit files,
        # run shell commands, or hang on a permission prompt in headless mode.
        # The prompt goes over stdin, so long cases do not hit argv limits.
        # --system-prompt replaces Claude Code's own prompt (and CLAUDE.md),
        # which is what we want: the identity under test is the whole prompt.
        cmd = ["claude", "-p", "--system-prompt", system_prompt,
               "--output-format", "text", "--tools", ""]
        if self.model:
            cmd += ["--model", self.model]
        cmd += self.extra_args
        proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=self.timeout)
        if proc.returncode != 0:
            raise RuntimeError(f"claude CLI failed ({proc.returncode}): {proc.stderr.strip()[:400]}")
        return proc.stdout.strip()


class OpenAICompatibleRunner:
    """Run cases through Ollama, vLLM, llama.cpp, or any server exposing
    POST /v1/chat/completions. No SDK: one urllib request is the whole API.

    base_url defaults to Ollama (http://127.0.0.1:11434/v1); vLLM is usually
    http://127.0.0.1:8000/v1 and llama.cpp http://127.0.0.1:8080/v1. Model
    has no sensible default, so it must be named. An API key is optional
    (most local servers ignore it) and only read from the environment,
    never a CLI flag, so it cannot land in shell history.
    """

    name = "openai-compatible"
    DEFAULT_BASE_URL = "http://127.0.0.1:11434/v1"

    def __init__(self, model: str | None = None, base_url: str | None = None,
                 timeout: float = 300, temperature: float = 0.0):
        self.model = model or os.environ.get("AGENT_LAB_MODEL") or os.environ.get("OPENAI_MODEL")
        self.base_url = (base_url or os.environ.get("AGENT_LAB_BASE_URL")
                         or os.environ.get("OPENAI_BASE_URL") or self.DEFAULT_BASE_URL).rstrip("/")
        self.timeout = timeout
        self.temperature = temperature
        self.api_key = os.environ.get("AGENT_LAB_API_KEY") or os.environ.get("OPENAI_API_KEY")

    @property
    def endpoint(self) -> str:
        return self.base_url if self.base_url.endswith("/chat/completions") else self.base_url + "/chat/completions"

    def run(self, system_prompt: str, prompt: str) -> str:
        if not self.model:
            raise RuntimeError("no model named: pass --model <name> or set AGENT_LAB_MODEL "
                               "(e.g. the model you pulled in Ollama or served in vLLM)")
        body = json.dumps({
            "model": self.model, "temperature": self.temperature, "stream": False,
            "messages": [{"role": "system", "content": system_prompt},
                         {"role": "user", "content": prompt}],
        }).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.endpoint, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace").strip()[:400]
            raise RuntimeError(f"model server returned {exc.code} from {self.endpoint}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"could not reach model server at {self.endpoint} ({exc}); "
                               "is Ollama/vLLM/llama.cpp running, and is --base-url right?") from exc
        except (ValueError, UnicodeDecodeError) as exc:
            raise RuntimeError(f"model server at {self.endpoint} did not return JSON") from exc
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"unexpected response shape from {self.endpoint}: {str(payload)[:400]}") from exc
        if isinstance(content, list):  # some servers return content parts
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        return str(content).strip()
