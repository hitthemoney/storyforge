"""Per-shot narration word cap: no shot may need more spoken audio than one shot can hold."""

from __future__ import annotations

import inspect

import pytest

from storyforge.agents.director import _shot_words, joined_narration, limit_shot_words, run_director
from storyforge.agents.drafts import StoryboardDraft
from storyforge.agents.writer import run_writer
from storyforge.captions import ass
from storyforge.models.specs import StorySpec, count_words, shot_target_range
from storyforge.pipeline import planner, runner
from storyforge.providers.fixture import FixtureProvider
from storyforge.qa import checks
from storyforge.timing import FINAL_HOLD_S, MAX_NARRATION_WORDS_PER_SHOT, NARRATION_LEAD_IN_S, NARRATION_TAIL_S

PROMPT = "In this town, every lie appears as a number above your head"


@pytest.fixture(scope="module")
def story() -> StorySpec:
    return run_writer(FixtureProvider(), prompt=PROMPT, duration_s=120, seed=5)[0]


@pytest.fixture(scope="module")
def draft(story: StorySpec) -> StoryboardDraft:
    return run_director(FixtureProvider(), story=story, duration_s=120, seed=5)[0]


def _overloaded(draft: StoryboardDraft) -> list:
    shots = list(draft.shots)
    merged = shots[0].model_copy(
        update={"narration": f"{shots[0].narration} {shots[1].narration} {shots[2].narration}"}
    )
    return [merged, *shots[3:]]


def test_director_output_respects_word_cap(draft: StoryboardDraft) -> None:
    assert all(_shot_words(shot) <= MAX_NARRATION_WORDS_PER_SHOT for shot in draft.shots)


def test_limit_splits_overloaded_shot_and_preserves_text(draft: StoryboardDraft) -> None:
    shots = _overloaded(draft)
    assert _shot_words(shots[0]) > MAX_NARRATION_WORDS_PER_SHOT
    _, high = shot_target_range(120)
    limited, notes = limit_shot_words(shots, high)
    assert notes
    assert joined_narration(limited) == joined_narration(shots)
    assert all(_shot_words(shot) <= MAX_NARRATION_WORDS_PER_SHOT for shot in limited)
    assert len(limited) <= high


def test_limit_at_max_shot_count_merges_or_rebalances(draft: StoryboardDraft) -> None:
    shots = _overloaded(draft)
    limited, _ = limit_shot_words(shots, high=len(shots))
    assert len(limited) <= len(shots)
    assert joined_narration(limited) == joined_narration(shots)
    assert max(count_words(shot.narration) for shot in limited) <= MAX_NARRATION_WORDS_PER_SHOT


def test_limit_is_deterministic(draft: StoryboardDraft) -> None:
    shots = _overloaded(draft)
    first, _ = limit_shot_words(shots, 24)
    second, _ = limit_shot_words(shots, 24)
    assert [shot.model_dump() for shot in first] == [shot.model_dump() for shot in second]


def test_timing_constants_are_shared() -> None:
    retime = inspect.signature(planner.retime_scene).parameters
    assert retime["lead_in_s"].default == NARRATION_LEAD_IN_S
    assert retime["tail_s"].default == NARRATION_TAIL_S
    assert retime["final_hold_s"].default == FINAL_HOLD_S
    assert inspect.signature(ass.build_caption_segments).parameters["lead_in_s"].default == NARRATION_LEAD_IN_S
    assert inspect.signature(ass.write_ass).parameters["lead_in_s"].default == NARRATION_LEAD_IN_S
    assert checks.DEFAULT_LEAD_IN_S == NARRATION_LEAD_IN_S
    assert runner.NARRATION_LEAD_IN_S == NARRATION_LEAD_IN_S
