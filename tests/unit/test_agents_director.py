"""Storyboard director: full narration coverage, shot counts, references and beats."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel

from storyforge.agents.director import (
    draft_durations,
    fit_shot_count,
    fix_references,
    joined_narration,
    normalize_beats,
    normalize_storyboard,
    reconcile_narration,
    run_director,
    split_narration,
)
from storyforge.agents.drafts import ActionDraft, ShotBeat, StoryboardDraft
from storyforge.agents.writer import run_writer
from storyforge.models.enums import AnimationClip, Expression, OverlayKind
from storyforge.models.reports import ModelCallRecord
from storyforge.models.specs import OverlaySpec, StorySpec, shot_target_range
from storyforge.providers.base import LLMProvider, StructuredResult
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
        record = ModelCallRecord(stage=stage, provider=self.name, model=self.model, total_tokens=10)
        return StructuredResult(value=output_model.model_validate(data), call=record)

    def ping(self) -> ModelCallRecord:
        return ModelCallRecord(stage="ping", provider=self.name, model=self.model)


@pytest.fixture(scope="module")
def story() -> StorySpec:
    return run_writer(FixtureProvider(), prompt=PROMPT, duration_s=120, seed=47)[0]


@pytest.fixture(scope="module")
def draft(story: StorySpec) -> StoryboardDraft:
    return run_director(FixtureProvider(), story=story, duration_s=120, seed=47)[0]


def test_director_covers_entire_narration(story: StorySpec, draft: StoryboardDraft) -> None:
    assert joined_narration(draft.shots) == " ".join(story.narration.split())
    low, high = shot_target_range(120)
    assert low <= len(draft.shots) <= high
    assert all(shot.narration.strip() for shot in draft.shots)


def test_director_beats_are_complete_and_ordered(draft: StoryboardDraft) -> None:
    beats = [shot.beat for shot in draft.shots]
    assert beats[0] == ShotBeat.HOOK
    assert beats[-1] == ShotBeat.ENDING
    for required in (ShotBeat.RULE, ShotBeat.ESCALATION, ShotBeat.TWIST):
        assert required in beats
    durations = draft_durations(draft.shots)
    total = sum(durations)
    first_twist = beats.index(ShotBeat.TWIST)
    assert total - sum(durations[:first_twist]) <= 20.0


def test_split_narration_partitions_exactly() -> None:
    text = "One two three. Four five six, seven eight. Nine ten eleven twelve. Thirteen fourteen."
    for count in (1, 2, 3, 4, 6):
        parts = split_narration(text, count)
        assert len(parts) == count
        assert " ".join(parts) == text
        assert all(parts)
    assert split_narration(text, 3)[0].endswith(".")


def test_reconcile_repairs_reworded_and_skipped_narration(story: StorySpec, draft: StoryboardDraft) -> None:
    shots = list(draft.shots)
    shots[2] = shots[2].model_copy(update={"narration": "Something entirely reworded " + shots[2].narration[10:]})
    shots[4] = shots[4].model_copy(update={"narration": " ".join(shots[4].narration.split()[2:])})
    shots[6] = shots[6].model_copy(update={"narration": shots[6].narration + " " + shots[6].narration})
    reconciled, changed = reconcile_narration(story.narration, shots)
    assert changed
    assert joined_narration(reconciled) == " ".join(story.narration.split())
    assert len(reconciled) == len(shots)
    assert reconciled[0].narration == draft.shots[0].narration
    assert all(shot.narration for shot in reconciled)


def test_reconcile_is_noop_for_exact_slices(story: StorySpec, draft: StoryboardDraft) -> None:
    reconciled, changed = reconcile_narration(story.narration, list(draft.shots))
    assert not changed
    assert reconciled == list(draft.shots)


def test_fit_shot_count_merges_and_splits(story: StorySpec, draft: StoryboardDraft) -> None:
    merged = fit_shot_count(list(draft.shots), 8, 10)
    assert 8 <= len(merged) <= 10
    assert joined_narration(merged) == joined_narration(draft.shots)
    assert merged[-1].beat == ShotBeat.ENDING
    split = fit_shot_count(list(draft.shots), 22, 24)
    assert 22 <= len(split) <= 24
    assert joined_narration(split) == joined_narration(draft.shots)


def test_fix_references_repairs_dangling_ids(story: StorySpec, draft: StoryboardDraft) -> None:
    shot = draft.shots[3]
    other = next(character.id for character in story.characters if character.id not in shot.actor_ids())
    broken = shot.model_copy(
        update={
            "location_id": "moon_base",
            "actions": [
                *shot.actions,
                ActionDraft(actor_id="ghost", clip=AnimationClip.WAVE, expression=Expression.HAPPY),
            ],
            "overlays": [OverlaySpec(kind=OverlayKind.FLOATING_NUMBER, actor_id=other, text="7")],
        }
    )
    fixed, notes = fix_references(story, broken, previous_location=story.locations[-1].id)
    assert fixed.location_id == story.locations[-1].id
    assert "ghost" not in fixed.actor_ids()
    assert other in fixed.actor_ids()
    assert notes


def test_normalize_beats_from_flat_labels(draft: StoryboardDraft) -> None:
    flat = [shot.model_copy(update={"beat": ShotBeat.ESCALATION}) for shot in draft.shots]
    beats = [shot.beat for shot in normalize_beats(flat)]
    assert beats[0] == ShotBeat.HOOK
    assert beats[1] == ShotBeat.RULE
    assert beats[-1] == ShotBeat.ENDING
    assert ShotBeat.TWIST in beats
    assert ShotBeat.ESCALATION in beats


def test_normalize_storyboard_is_deterministic(story: StorySpec, draft: StoryboardDraft) -> None:
    first, _ = normalize_storyboard(story, draft, 120)
    second, _ = normalize_storyboard(story, draft, 120)
    assert first.model_dump() == second.model_dump()


def test_director_retries_when_shot_count_is_wrong(story: StorySpec, draft: StoryboardDraft) -> None:
    too_few = draft.model_copy(update={"shots": fit_shot_count(list(draft.shots), 12, 12)})
    provider = ScriptedProvider([too_few, draft])
    result, record = run_director(provider, story=story, duration_s=120, seed=3)
    assert len(provider.user_prompts) == 2
    assert "<correction>" in provider.user_prompts[1]
    assert "shots" in provider.user_prompts[1]
    assert record.total_tokens == 20
    assert joined_narration(result.shots) == " ".join(story.narration.split())


def test_director_fixes_persistent_drift_deterministically(story: StorySpec, draft: StoryboardDraft) -> None:
    too_few = draft.model_copy(update={"shots": fit_shot_count(list(draft.shots), 12, 12)})
    provider = ScriptedProvider([too_few, too_few])
    result, _ = run_director(provider, story=story, duration_s=120, seed=3)
    low, high = shot_target_range(120)
    assert low <= len(result.shots) <= high
    assert joined_narration(result.shots) == " ".join(story.narration.split())


def test_director_prompt_contains_story_context(story: StorySpec) -> None:
    provider = ScriptedProvider([run_director(FixtureProvider(), story=story, duration_s=120, seed=1)[0]])
    run_director(provider, story=story, duration_s=120, seed=1)
    prompt = provider.user_prompts[0]
    assert "<story_json>" in prompt
    assert story.protagonist_id in prompt
    low, high = shot_target_range(120)
    assert f"between {low} and {high} shots" in prompt
