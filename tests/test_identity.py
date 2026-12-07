from agent_training_lab.identity import AgentIdentity, load_context


def make_identity():
    return AgentIdentity(name="Scout", role="Research assistant", principles=["Be accurate"], style=["Be brief"])


def test_system_prompt_includes_identity_parts():
    prompt = make_identity().system_prompt()
    assert "You are Scout." in prompt
    assert "Role: Research assistant" in prompt
    assert "- Be accurate" in prompt
    assert "- Be brief" in prompt


def test_system_prompt_includes_context_and_lessons():
    identity = make_identity()
    identity.add_lesson("Check the wiki first.")
    prompt = identity.system_prompt({"team": "Releases ship on Thursdays."})
    assert "## Context: team" in prompt
    assert "Releases ship on Thursdays." in prompt
    assert "Lessons from earlier runs" in prompt
    assert "- Check the wiki first." in prompt


def test_add_lesson_dedupes():
    identity = make_identity()
    assert identity.add_lesson("Cite sources.") is True
    assert identity.add_lesson("Cite sources.") is False
    assert identity.lessons == ["Cite sources."]


def test_identity_round_trip(tmp_path):
    identity = make_identity()
    identity.add_lesson("Keep it short.")
    path = tmp_path / "identity.json"
    identity.save(path)
    loaded = AgentIdentity.load(path)
    assert loaded.name == "Scout"
    assert loaded.lessons == ["Keep it short."]


def test_load_context_reads_markdown(tmp_path):
    (tmp_path / "a.md").write_text("alpha", encoding="utf-8")
    (tmp_path / "b.txt").write_text("beta", encoding="utf-8")
    (tmp_path / "c.json").write_text("{}", encoding="utf-8")
    context = load_context(tmp_path)
    assert context == {"a": "alpha", "b": "beta"}
