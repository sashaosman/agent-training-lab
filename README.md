# agent-training-lab

A small lab for training an agent that has its own identity, using the
Claude session you already run yourself.

The idea is simple. Most agent setups are a prompt and a prayer. Here the
agent gets a durable identity (who it is, its principles, how it writes,
what it has learned), a set of tasks with real end to end cases, and a
training loop: your Claude runs the cases, the checks score them, and the
failures come back as lessons written into the identity. The next run
carries those lessons in its system prompt, so the agent actually gets
better at your tasks instead of starting from zero every time.

## How it fits together

- `identity.json` — the agent. Name, role, principles, style, tools, and
  a `lessons` list that grows as runs fail.
- `context/` — markdown files the agent should know: your team, your
  product, your house rules. Loaded into the system prompt by name.
- `tasks/*.json` — a task is instructions plus cases. Each case has an
  input and mechanical checks (contains, not_contains, regex, min/max
  length), so scoring is fast and repeatable. A case can also carry a
  `rubric` check: the quality stated in words, graded by a judge model
  when you run with `--judge`, for the things a pattern cannot count.
- Runners — `ClaudeCliRunner` drives your own `claude` CLI headless with
  the identity as the system prompt. `EchoRunner` and `ScriptedRunner`
  exist for offline development and tests. `OpenAICompatibleRunner`
  runs the same cases against a local open model server, Ollama, vLLM,
  or llama.cpp, over `/v1/chat/completions`, stdlib only.
- Reports — every run writes a JSON report under `runs/` with per-case
  results and the lessons it produced. `diff` lines two reports up and
  shows which cases flipped, so a lesson's effect is a fact, not a vibe.
- Drafts — `generate` has the runner draft new cases for a task from its
  instructions and two sample cases. They land in a draft file for a
  human to review; nothing generated joins a suite unreviewed.

## Quick start

```bash
pip install -e .
python -m agent_training_lab run \
  --identity examples/identity.json \
  --tasks examples/tasks \
  --context examples/context \
  --runner echo
```

Swap `--runner echo` for `--runner claude` to run the cases through your
real Claude session. Add `--learn` to fold the run's lessons back into
the identity file so the next run starts smarter.

Compare two runs, and draft new cases for a task:

```bash
python -m agent_training_lab summary runs/run-20261214T090000.json
python -m agent_training_lab diff runs/run-20261214T090000.json runs/run-20261214T120000.json
python -m agent_training_lab cases --task examples/tasks/summarise.json
python -m agent_training_lab cases --task examples/tasks/summarise.json --out cases.txt
python -m agent_training_lab cases --task examples/tasks/summarise.json --json
python -m agent_training_lab generate --task examples/tasks/summarise.json --runner claude
python -m agent_training_lab merge --task examples/tasks/summarise.json --draft drafts/summarise.draft.json
```

The merge step is the reviewed end of generate: it appends the
draft's cases to the task file, and refuses drafts that belong to
another task or reuse a case id already in the suite.

## Open source models

Start the server you already use, then name the model. Defaults point at
Ollama; vLLM is usually port 8000, llama.cpp 8080.

```bash
# Ollama
python -m agent_training_lab run --identity examples/identity.json \
  --tasks examples/tasks --runner openai-compatible --model qwen3

# vLLM / llama.cpp, or set AGENT_LAB_BASE_URL and AGENT_LAB_MODEL
python -m agent_training_lab run --identity examples/identity.json \
  --tasks examples/tasks --runner openai-compatible \
  --base-url http://127.0.0.1:8000/v1 --model <served-model>
```

Temperature is 0, no streaming, `--timeout` in seconds. An API key, if
your server wants one, comes from `AGENT_LAB_API_KEY`, never a flag.
Running the same suite through Claude and a local model and diffing the
reports is the point: same cases, same checks, honest comparison.

## Writing a task

```json
{
  "id": "summarise",
  "title": "Summarise an update for the team",
  "instructions": "Summarise the input in at most three short sentences. Keep every number exactly as written.",
  "cases": [
    {
      "id": "deploy-note",
      "input": "The north deploy finished at 14:05. 3 services were restarted.",
      "checks": [
        {"kind": "contains", "value": "14:05"},
        {"kind": "max_chars", "value": "320"}
      ]
    }
  ]
}
```

## Integrations

**Hugging Face datasets** (https://github.com/huggingface/datasets,
Apache License 2.0). `agent_training_lab.hf_export` writes a task's
cases as JSON Lines in the row shape `datasets.load_dataset("json",
...)` reads straight from disk or the Hub, one row per case with its
input and checks, so a suite can be shared and versioned with the
tools the ML side already uses. The export is a file format, not a
dependency, and nothing here imports datasets; install the `hf`
extra (`pip install agent-training-lab[hf]`) when you want the
library itself. No upstream code is copied or vendored here. The
`cases --json` listing above is the same idea for scripts: the
listing as data instead of text to parse.

## Tests

```bash
pip install -e .[dev]
pytest
```

Cases also come back: `load_dataset_jsonl` reads a dataset file
into cases again, rejecting duplicate ids and rows mixed from more
than one task, so an exported suite can be run or merged back
instead of staying a one way trip. The CLI now does the export
too: `agent-training-lab export-dataset --task <file> --out <file>`.
Add `--kind <kind>` to export only the cases carrying a check of that
kind, the same cut the cases listing makes. Add `--case-id <id>`
(repeatable) to export only named cases, in task order.

## Roadmap

- Nothing queued right now. New items get filed as issues first.
