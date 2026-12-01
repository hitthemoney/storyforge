"""Writer agent (the adapter): verbatim narration, corrective retry, forced fallback and cast fixes."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel

from storyforge.agents.drafts import WriterOutput
from storyforge.agents.prompts import PROMPT_TEMPLATES, template_hashes
from storyforge.agents.storyteller import StoryDraft, run_storyteller
from storyforge.agents.writer import (
    MIN_NARRATION_FIDELITY,
    MIN_SHIRT_COLOR_DISTANCE,
    adapter_narration_problems,
    build_writer_prompts,
    color_distance,
    ensure_distinct_shirts,
    narration_fidelity,
    run_writer,
)
from storyforge.models.enums import StoryMood
from storyforge.models.reports import ModelCallRecord
from storyforge.models.specs import count_words, word_target_range
from storyforge.providers.base import LLMProvider, ProviderError, StructuredResult
from storyforge.providers.fixture import FixtureProvider

PROMPT = "In this town, every lie appears as a number above your head"


class ScriptedProvider(LLMProvider):
    name = "scripted"

    def __init__(self, outputs: list[Any]) -> None:
        super().__init__("scripted/model")
        self.outputs = list(outputs)
        self.user_prompts: list[str] = []

    def generate_structured(
        self, *, stage, system_prompt, user_prompt, output_model, seed, temperature=0.7, max_tokens=8000
    ):
        self.user_prompts.append(user_prompt)
        item = self.outputs.pop(0)
        data = item.model_dump(mode="json") if isinstance(item, BaseModel) else item
        record = ModelCallRecord(
            stage=stage, provider=self.name, model=self.model, prompt_tokens=6, completion_tokens=4, total_tokens=10
        )
        return StructuredResult(value=output_model.model_validate(data), call=record)

    def ping(self) -> ModelCallRecord:
        return ModelCallRecord(stage="ping", provider=self.name, model=self.model)


def _draft(duration: float = 120, seed: int = 5) -> StoryDraft:
    return run_storyteller(FixtureProvider(), prompt=PROMPT, duration_s=duration, seed=seed)[0]


def _fixture_output(duration: float = 120, seed: int = 5) -> WriterOutput:
    system_prompt, user_prompt = build_writer_prompts(
        prompt=PROMPT, duration_s=duration, mood=None, draft=_draft(duration, seed)
    )
    return (
        FixtureProvider()
        .generate_structured(
            stage="writer", system_prompt=system_prompt, user_prompt=user_prompt, output_model=WriterOutput, seed=seed
        )
        .value
    )


@pytest.mark.parametrize("duration", [90, 120, 150])
def test_writer_respects_duration_word_range(duration: float) -> None:
    story, record = run_writer(FixtureProvider(), prompt=PROMPT, duration_s=duration, seed=42)
    low, high = word_target_range(duration)
    assert low <= count_words(story.narration) <= high
    assert story.narration.startswith("In this ")
    assert story.target_duration_s == duration
    assert story.premise == PROMPT
    assert record.stage == "writer"


def test_writer_applies_requested_mood() -> None:
    story, _ = run_writer(FixtureProvider(), prompt=PROMPT, duration_s=120, seed=1, mood=StoryMood.EERIE)
    assert story.mood == StoryMood.EERIE


def test_writer_story_has_distinct_cast() -> None:
    story, _ = run_writer(FixtureProvider(), prompt=PROMPT, duration_s=120, seed=3)
    shirts = [character.clothing.shirt for character in story.characters]
    for index, shirt in enumerate(shirts):
        for other in shirts[:index]:
            assert color_distance(shirt, other) >= MIN_SHIRT_COLOR_DISTANCE
    assert len({character.appearance_fingerprint() for character in story.characters}) == len(story.characters)


def test_adapter_prompt_carries_the_storyteller_narration() -> None:
    draft = _draft()
    system_prompt, user_prompt = build_writer_prompts(prompt=PROMPT, duration_s=120, mood=None, draft=draft)
    assert f"<narration>\n{draft.narration}\n</narration>" in user_prompt
    assert f"<title>\n{draft.title}\n</title>" in user_prompt
    assert "VERBATIM" in system_prompt
    assert "Do not rewrite it" in user_prompt
    # The adapter no longer writes the story: no mandatory twist, echo or 12-word sentence rule.
    assert "Nolan" not in system_prompt
    assert "LAST LINE ECHOES" not in system_prompt
    assert "12 words or fewer" not in system_prompt
    assert '"none"' in system_prompt


def test_narration_fidelity_ignores_case_punctuation_and_digit_edits() -> None:
    source = _draft().narration
    assert narration_fidelity(source, source) == 1.0
    digits = source.replace("A seven flickered", "A 7 flickered", 1)
    assert digits != source
    assert narration_fidelity(source, digits) >= MIN_NARRATION_FIDELITY
    assert adapter_narration_problems(source, digits) == []
    rewritten = " ".join(source.split()[: len(source.split()) // 2])
    assert narration_fidelity(source, rewritten) < MIN_NARRATION_FIDELITY
    assert any("similarity" in problem for problem in adapter_narration_problems(source, rewritten))
    lost_opening = source.replace("In this town,", "Here,", 1)
    assert any('"In this"' in problem for problem in adapter_narration_problems(source, lost_opening))


def test_writer_keeps_a_digit_edit_without_retrying() -> None:
    draft = _draft()
    good = _fixture_output()
    edited = good.model_copy(update={"narration": draft.narration.replace("A seven flickered", "A 7 flickered", 1)})
    provider = ScriptedProvider([edited])
    story, record = run_writer(provider, prompt=PROMPT, duration_s=120, seed=9, draft=draft)
    assert "A 7 flickered" in story.narration
    assert len(provider.user_prompts) == 1
    assert record.attempts == 1


def test_writer_retries_once_when_the_narration_is_rewritten() -> None:
    draft = _draft()
    good = _fixture_output()
    rewritten = good.model_copy(update={"narration": "Once upon a time a child never lied. The bridge fell. The end."})
    provider = ScriptedProvider([rewritten, good])
    story, record = run_writer(provider, prompt=PROMPT, duration_s=120, seed=9, draft=draft)
    assert story.narration == draft.narration
    assert len(provider.user_prompts) == 2
    assert "<correction>" not in provider.user_prompts[0]
    assert "<correction>" in provider.user_prompts[1]
    assert "verbatim" in provider.user_prompts[1]
    assert record.total_tokens == 20
    assert record.attempts == 2


def test_writer_forces_the_storyteller_narration_after_the_retry() -> None:
    draft = _draft()
    good = _fixture_output()
    rewritten = good.model_copy(update={"narration": "Here, every lie floats. The child rang a bell. It was too late."})
    provider = ScriptedProvider([rewritten, rewritten])
    story, record = run_writer(provider, prompt=PROMPT, duration_s=120, seed=9, draft=draft)
    assert story.narration == draft.narration
    assert story.narration.startswith("In this ")
    assert story.title == draft.title
    assert len(provider.user_prompts) == 2
    assert record.attempts == 2


def test_writer_uses_the_storyteller_title_and_mood() -> None:
    draft = _draft().model_copy(update={"title": "The Quiet Count", "mood": StoryMood.OMINOUS})
    story, _ = run_writer(FixtureProvider(), prompt=PROMPT, duration_s=120, seed=2, draft=draft)
    assert story.title == "The Quiet Count"
    assert story.mood == StoryMood.OMINOUS


def test_writer_fails_when_the_cast_is_unusable() -> None:
    good = _fixture_output()
    broken = good.model_copy(update={"protagonist_id": "nobody_here"})
    with pytest.raises(ProviderError, match="protagonist_id"):
        run_writer(ScriptedProvider([broken, broken]), prompt=PROMPT, duration_s=120, seed=9, draft=_draft())


def test_writer_rejects_invalid_duration() -> None:
    with pytest.raises(ValueError):
        run_writer(FixtureProvider(), prompt=PROMPT, duration_s=30, seed=1)


def test_ensure_distinct_shirts_shifts_duplicates() -> None:
    output = _fixture_output()
    first, second = output.characters[:2]
    clashing = second.model_copy(
        update={"clothing": second.clothing.model_copy(update={"shirt": first.clothing.shirt})}
    )
    fixed = ensure_distinct_shirts([first, clashing])
    assert fixed[0] == first
    assert color_distance(fixed[0].clothing.shirt, fixed[1].clothing.shirt) >= MIN_SHIRT_COLOR_DISTANCE


def test_prompt_templates_are_hashable_and_versioned() -> None:
    hashes = template_hashes()
    assert set(hashes) == set(PROMPT_TEMPLATES)
    assert all(name.endswith(".v1") for name in PROMPT_TEMPLATES)
    for name in ("storyteller.system.v1", "storyteller.user.v1", "story_editor.system.v1", "story_editor.user.v1"):
        assert name in PROMPT_TEMPLATES
    draft = _draft()
    _, user_prompt = build_writer_prompts(prompt=PROMPT, duration_s=120, mood=StoryMood.TENSE, draft=draft)
    assert PROMPT in user_prompt
    assert "Mood: tense:" in user_prompt
    assert "beats.twist" in user_prompt
