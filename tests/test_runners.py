import subprocess

import pytest

from agent_training_lab import runners
from agent_training_lab.runners import ClaudeCliRunner


def test_claude_runner_is_tool_free_and_uses_stdin(monkeypatch):
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["kwargs"] = kwargs
        return subprocess.CompletedProcess(cmd, 0, stdout=" answer\n", stderr="")

    monkeypatch.setattr(runners.shutil, "which", lambda _: "/usr/local/bin/claude")
    monkeypatch.setattr(runners.subprocess, "run", fake_run)

    assert ClaudeCliRunner(model="sonnet").run("you are Scout", "summarise this") == "answer"
    cmd = seen["cmd"]
    assert cmd[:2] == ["claude", "-p"]
    assert cmd[cmd.index("--tools") + 1] == ""
    assert cmd[cmd.index("--system-prompt") + 1] == "you are Scout"
    assert cmd[cmd.index("--model") + 1] == "sonnet"
    assert "summarise this" not in cmd
    assert seen["kwargs"]["input"] == "summarise this"


def test_claude_runner_missing_binary_is_clear(monkeypatch):
    monkeypatch.setattr(runners.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="not found on PATH"):
        ClaudeCliRunner().run("s", "p")


import io
import json
import urllib.error

from agent_training_lab.runners import OpenAICompatibleRunner


def _fake_server(monkeypatch, payload, seen=None):
    def fake_urlopen(req, timeout=None):
        if seen is not None:
            seen.update(url=req.full_url, timeout=timeout,
                        body=json.loads(req.data), headers=dict(req.header_items()))
        return io.BytesIO(json.dumps(payload).encode())
    monkeypatch.setattr(runners.urllib.request, "urlopen", fake_urlopen)


def test_local_runner_posts_chat_and_reads_content(monkeypatch):
    seen = {}
    _fake_server(monkeypatch, {"choices": [{"message": {"content": " hi\n"}}]}, seen)
    r = OpenAICompatibleRunner(model="qwen3", base_url="http://127.0.0.1:8000/v1/", timeout=12)
    assert r.run("sys", "prompt") == "hi"
    assert seen["url"] == "http://127.0.0.1:8000/v1/chat/completions"
    assert seen["timeout"] == 12
    assert seen["body"]["model"] == "qwen3" and seen["body"]["stream"] is False
    assert seen["body"]["messages"] == [{"role": "system", "content": "sys"},
                                        {"role": "user", "content": "prompt"}]


def test_local_runner_env_and_content_parts(monkeypatch):
    monkeypatch.setenv("AGENT_LAB_BASE_URL", "http://127.0.0.1:8080/v1")
    monkeypatch.setenv("AGENT_LAB_MODEL", "llama")
    _fake_server(monkeypatch, {"choices": [{"message": {"content": [{"text": "a"}, {"text": "b"}]}}]})
    assert OpenAICompatibleRunner().run("s", "p") == "ab"


def test_local_runner_requires_a_model(monkeypatch):
    for k in ("AGENT_LAB_MODEL", "OPENAI_MODEL"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(RuntimeError, match="no model named"):
        OpenAICompatibleRunner().run("s", "p")


def test_local_runner_unreachable_server_is_clear(monkeypatch):
    def boom(req, timeout=None):
        raise urllib.error.URLError("connection refused")
    monkeypatch.setattr(runners.urllib.request, "urlopen", boom)
    with pytest.raises(RuntimeError, match="is Ollama/vLLM/llama"):
        OpenAICompatibleRunner(model="m").run("s", "p")


def test_local_runner_http_error_keeps_server_detail(monkeypatch):
    def boom(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 404, "not found", None, io.BytesIO(b"model not found"))
    monkeypatch.setattr(runners.urllib.request, "urlopen", boom)
    with pytest.raises(RuntimeError, match="404.*model not found"):
        OpenAICompatibleRunner(model="nope").run("s", "p")
