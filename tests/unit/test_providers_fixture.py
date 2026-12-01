"""Fixture provider determinism and the production guard in get_provider."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from storyforge.agents.drafts import CriticOutput, EditorVerdict, WriterOutput
from storyforge.agents.storyteller import run_story_editor, run_storyteller, story_checks
from storyforge.agents.writer import build_writer_prompts
from storyforge.config import StoryForgeConfig
from storyforge.models.specs import count_words, word_target_range
from storyforge.providers import get_provider
from storyforge.providers.base import ProviderError, ProviderSetupError
from storyforge.providers.fixture import FixtureProvider

PROMPT = "In this town, every lie appears as a number above your head"


def _writer_output(seed: int, duration: float = 120) -> WriterOutput:
    draft, _ = run_storyteller(FixtureProvider(), prompt=PROMPT, duration_s=duration, seed=seed)
    system_prompt, user_prompt = build_writer_prompts(prompt=PROMPT, duration_s=duration, mood=None, draft=draft)
    return (
        FixtureProvider()
        .generate_structured(
            stage="writer",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            output_model=WriterOutput,
            seed=seed,
        )
        .value
    )


def test_fixture_refused_in_production(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STORYFORGE_TESTING", raising=False)
    with pytest.raises(ProviderSetupError, match="tests and offline demos only"):
        get_provider(StoryForgeConfig(llm_provider="fixture"))


def test_fixture_allowed_in_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STORYFORGE_TESTING", "1")
    provider = get_provider(StoryForgeConfig(llm_provider="fixture"))
    assert isinstance(provider, FixtureProvider)
    assert provider.production is False


def test_fixture_allowed_explicitly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STORYFORGE_TESTING", raising=False)
    assert isinstance(get_provider(StoryForgeConfig(llm_provider="fixture"), allow_fixture=True), FixtureProvider)


def test_unknown_provider_rejected() -> None:
    with pytest.raises(ProviderSetupError, match="Unknown"):
        get_provider(StoryForgeConfig(llm_provider="mystery"))


def test_fixture_is_deterministic_per_seed() -> None:
    assert _writer_output(3).model_dump() == _writer_output(3).model_dump()
    assert _writer_output(3).model_dump() != _writer_output(4).model_dump()


@pytest.mark.parametrize("duration", [90, 105, 120, 135, 150])
def test_fixture_story_is_complete(duration: float) -> None:
    output = _writer_output(11, duration)
    low, high = word_target_range(duration)
    assert low <= count_words(output.narration) <= high
    assert 2 <= len(output.characters) <= 5
    assert output.protagonist_id in {character.id for character in output.characters}
    assert len(output.beats.escalation) >= 2


@pytest.mark.parametrize("duration", [90, 120, 150])
@pytest.mark.parametrize("premise", [PROMPT, "A village where children may not learn their parents' names"])
def test_fixture_storyteller_satisfies_the_story_rules(duration: float, premise: str) -> None:
    draft, record = run_storyteller(FixtureProvider(), prompt=premise, duration_s=duration, seed=7)
    assert record.stage == "storyteller"
    assert draft.narration.startswith("In this ")
    low, high = word_target_range(duration)
    assert low <= draft.word_count <= high
    assert len(draft.development.concepts) >= 5
    checks = story_checks(draft.narration, duration_s=duration, mood=draft.mood)
    assert not [issue for issue in checks if issue.severity.value == "error"], checks
    editor, editor_record = run_story_editor(
        FixtureProvider(), prompt=premise, draft=draft, duration_s=duration, checks=checks, seed=7
    )
    assert editor.verdict == EditorVerdict.PASS and editor_record.stage == "story_editor"


def test_fixture_adapter_keeps_the_storyteller_narration() -> None:
    draft, _ = run_storyteller(FixtureProvider(), prompt=PROMPT, duration_s=120, seed=5)
    assert _writer_output(5).narration == draft.narration


class _Unsupported(BaseModel):
    value: int


def test_fixture_rejects_unknown_models() -> None:
    with pytest.raises(ProviderError):
        FixtureProvider().generate_structured(
            stage="x", system_prompt="", user_prompt="", output_model=_Unsupported, seed=1
        )


def test_fixture_supports_every_agent_model() -> None:
    provider = FixtureProvider()
    critic = provider.generate_structured(
        stage="critic",
        system_prompt="",
        user_prompt="<shots>shot_01 shot_02</shots>",
        output_model=CriticOutput,
        seed=1,
    )
    assert critic.value.passed
