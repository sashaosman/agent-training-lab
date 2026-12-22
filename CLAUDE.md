# agent-training-lab

Train and test an agent that has its own identity, driven by your own Claude Code session.

## Commands (verified)
```bash
pip install -e ".[dev]"     # Python >=3.11, no runtime dependencies
python -m pytest -q         # offline, never calls claude

# offline smoke run, no Claude needed
python -m agent_training_lab run --identity examples/identity.json \
  --tasks examples/tasks --context examples/context --runner echo

# real run through your Claude Code login
python -m agent_training_lab run --identity examples/identity.json \
  --tasks examples/tasks --context examples/context --runner claude --learn
python -m agent_training_lab diff runs/<old>.json runs/<new>.json
python -m agent_training_lab summary runs/<run>.json
python -m agent_training_lab generate --task examples/tasks/summarise.json --runner claude
python -m agent_training_lab merge --task examples/tasks/summarise.json --draft drafts/summarise.draft.json
```
Pytest is configured in `pyproject.toml` (`pythonpath = ["src"]`). Running the module without installing needs `PYTHONPATH=src`.

## How the Claude runner works
`runners.ClaudeCliRunner` shells out to headless Claude Code:
`claude -p --system-prompt <identity> --output-format text --tools ""`, prompt on stdin.
- `--tools ""` is deliberate. Cases are text in, text out. They cannot edit files, run shell commands, or hang waiting on a permission prompt.
- `--system-prompt` replaces Claude Code's own prompt, so this file and your user settings do not leak into the agent under test. Do not switch it to `--append-system-prompt`.
- Needs `claude` on PATH and already logged in. No API key handling in this repo, on purpose.
- `EchoRunner` and `ScriptedRunner` are for tests. Tests must never invoke the real CLI.
- `OpenAICompatibleRunner` (`--runner openai-compatible`) posts to
  `<base-url>/chat/completions` with urllib, no SDK. Default base is Ollama
  `http://127.0.0.1:11434/v1`, vLLM `:8000/v1`, llama.cpp `:8080/v1`.
  Model is required (`--model` or `AGENT_LAB_MODEL`), temperature 0, key
  only from `AGENT_LAB_API_KEY`/`OPENAI_API_KEY`. Tests mock urlopen,
  never a real server.

## Layout
- `identity.py` AgentIdentity, context loading, lessons. The identity is the training surface.
- `tasks.py` task JSON, cases, mechanical checks plus rubric checks
- `trainer.py` run loop, scoring, lessons, reports. `judge.py` rubric grading by a runner.
- `diff.py` case flips between reports. `generate.py` drafts cases, `merge.py` merges only reviewed drafts.
- `cli.py` run / summary / diff / generate / merge. `examples/` identity, context, one task.
- Generated `runs/` and `drafts/` are output, not source.

## Conventions
- Python, src layout, `from __future__ import annotations`, dataclasses over dicts at boundaries.
- No new runtime dependency without a reason in the PR/commit text. Tests are plain pytest functions, no fixtures framework, no network.
- Module docstrings explain why, not what. Keep that voice. Short, concrete, no marketing.
- Every behaviour change gets a test in `tests/`, named for the behaviour.
- Do not edit `*.egg-info/`, `__pycache__/`, `.pytest_cache/`. They are build output.

## Watch out
- Nothing generated joins a suite unreviewed. Keep generate and merge as separate steps.
- `--learn` writes lessons back into the identity file. Do not run it against `examples/identity.json` in tests.
