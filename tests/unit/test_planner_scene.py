"""Deterministic planner: same-seed reproducibility, blocking, captions and retiming."""

from __future__ import annotations

import itertools
import math

import pytest

from storyforge.agents.director import run_director
from storyforge.agents.drafts import ActionDraft, CameraDraft, StoryboardDraft
from storyforge.agents.writer import run_writer
from storyforge.models.blocking import STAGE_HALF_WIDTH, STAGE_MAX_Y, STAGE_MIN_Y, STAGE_POSITIONS
from storyforge.models.enums import AnimationClip, CameraPreset, Expression, Facing, StagePosition
from storyforge.models.specs import (
    MAX_CAPTION_CHARS,
    MAX_FINAL_SHOT_DURATION_S,
    MAX_SHOT_DURATION_S,
    MIN_SHOT_DURATION_S,
    SceneSpec,
    StorySpec,
    count_words,
)
from storyforge.pipeline.planner import (
    BOUNDARY_TAIL_FACTOR,
    DEFAULT_FPS,
    MIN_ACTOR_SEPARATION,
    build_scene,
    chunk_caption_text,
    draft_from_shot,
    narration_boundary,
    plan_blocking,
    plan_shot,
    retime_scene,
)
from storyforge.providers.fixture import FixtureProvider
from storyforge.timing import FINAL_HOLD_S, NARRATION_LEAD_IN_S, NARRATION_TAIL_S

GAPS_S = NARRATION_LEAD_IN_S + NARRATION_TAIL_S

PROMPT = "In this town, every lie appears as a number above your head"


@pytest.fixture(scope="module")
def inputs() -> tuple[StorySpec, StoryboardDraft]:
    provider = FixtureProvider()
    story, _ = run_writer(provider, prompt=PROMPT, duration_s=120, seed=42)
    draft, _ = run_director(provider, story=story, duration_s=120, seed=42)
    return story, draft


@pytest.fixture(scope="module")
def scene(inputs: tuple[StorySpec, StoryboardDraft]) -> SceneSpec:
    story, draft = inputs
    return build_scene(story, draft, duration_s=120, seed=42)


def test_same_seed_is_reproducible(inputs: tuple[StorySpec, StoryboardDraft]) -> None:
    story, draft = inputs
    first = build_scene(story, draft, duration_s=120, seed=42)
    second = build_scene(story, draft, duration_s=120, seed=42)
    assert first.stable_hash() == second.stable_hash()
    assert first.model_dump_json() == second.model_dump_json()


def test_full_agent_chain_is_reproducible() -> None:
    hashes = []
    for _ in range(2):
        provider = FixtureProvider()
        story, _ = run_writer(provider, prompt=PROMPT, duration_s=120, seed=99)
        draft, _ = run_director(provider, story=story, duration_s=120, seed=99)
        hashes.append(build_scene(story, draft, duration_s=120, seed=99).stable_hash())
    assert hashes[0] == hashes[1]


def test_different_seed_changes_jitter_only(inputs: tuple[StorySpec, StoryboardDraft], scene: SceneSpec) -> None:
    story, draft = inputs
    other = build_scene(story, draft, duration_s=120, seed=43)
    assert other.stable_hash() != scene.stable_hash()
    assert [shot.narration for shot in other.shots] == [shot.narration for shot in scene.shots]
    for first, second in zip(scene.shots, other.shots, strict=True):
        for a, b in zip(first.actions, second.actions, strict=True):
            assert a.start is not None and b.start is not None
            assert abs(a.start.x - b.start.x) < 0.9


def test_ids_sequences_and_durations(scene: SceneSpec) -> None:
    for index, shot in enumerate(scene.shots, start=1):
        assert shot.id == f"shot_{index:02d}"
        assert shot.sequence == index
        assert MIN_SHOT_DURATION_S <= shot.duration_s <= MAX_SHOT_DURATION_S
        frames = shot.duration_s * DEFAULT_FPS
        assert abs(frames - round(frames)) < 1e-3
    assert 100 <= scene.total_duration() <= 144


def test_transforms_inside_stage_and_separated(scene: SceneSpec) -> None:
    for shot in scene.shots:
        starts = []
        for action in shot.actions:
            assert action.start is not None and action.end is not None
            for transform in (action.start, action.end):
                assert abs(transform.x) <= STAGE_HALF_WIDTH
                assert STAGE_MIN_Y <= transform.y <= STAGE_MAX_Y
            starts.append((action.start.x, action.start.y))
        for index, point in enumerate(starts):
            for other in starts[:index]:
                assert math.dist(point, other) >= MIN_ACTOR_SEPARATION - 1e-6
        assert shot.camera.start is not None and shot.camera.end is not None


def test_captions_are_valid_and_cover_spoken_text(scene: SceneSpec) -> None:
    for shot in scene.shots:
        segments = shot.captions.segments
        assert segments
        assert " ".join(segment.text for segment in segments).split() == shot.spoken_text().split()
        for segment in segments:
            assert 1 <= count_words(segment.text) <= 8
            assert len(segment.text) <= MAX_CAPTION_CHARS
            assert 0 <= segment.start_s < segment.end_s <= shot.duration_s + 1e-6
        for previous, current in itertools.pairwise(segments):
            assert current.start_s >= previous.end_s - 1e-6


def test_chunk_caption_text_limits() -> None:
    text = (
        "Supercalifragilistic extraordinarily magnificent unbelievably wonderful marvelous tremendous, "
        "and then — quietly — it was over."
    )
    chunks = chunk_caption_text(text)
    assert " ".join(chunks).split() == text.split()
    for chunk in chunks:
        assert len(chunk) <= MAX_CAPTION_CHARS
        assert 1 <= count_words(chunk) <= 8


def test_blocking_facings_locomotion_and_nudging() -> None:
    actions = [
        ActionDraft(
            actor_id="hero",
            clip=AnimationClip.WALK,
            expression=Expression.HAPPY,
            position=StagePosition.LEFT,
            end_position=StagePosition.RIGHT,
        ),
        ActionDraft(
            actor_id="friend",
            clip=AnimationClip.IDLE,
            expression=Expression.NEUTRAL,
            position=StagePosition.LEFT,
            facing=Facing.TOWARD_SUBJECT,
            look_at_actor_id="hero",
        ),
        ActionDraft(
            actor_id="elder",
            clip=AnimationClip.SAD,
            expression=Expression.SAD,
            position=StagePosition.CENTER,
            facing=Facing.RIGHT,
        ),
    ]
    camera = CameraDraft(preset=CameraPreset.STATIC_MEDIUM, subject_actor_id="hero")
    transforms = plan_blocking("shot_01", actions, camera, seed=1)
    hero_start, hero_end = transforms["hero"]
    left_x, _ = STAGE_POSITIONS[StagePosition.LEFT]
    right_x, _ = STAGE_POSITIONS[StagePosition.RIGHT]
    assert abs(hero_start.x - left_x) <= 0.08 + 1e-9
    assert abs(hero_end.x - right_x) <= 0.08 + 1e-9
    assert 60 <= hero_start.rotation_deg <= 120
    friend_start, friend_end = transforms["friend"]
    assert math.dist((friend_start.x, friend_start.y), (hero_start.x, hero_start.y)) >= MIN_ACTOR_SEPARATION
    assert friend_start == friend_end
    elder_start, _ = transforms["elder"]
    assert elder_start.rotation_deg == 90.0
    assert transforms == plan_blocking("shot_01", actions, camera, seed=1)


def test_plan_shot_round_trips_through_draft(inputs: tuple[StorySpec, StoryboardDraft], scene: SceneSpec) -> None:
    story, _ = inputs
    for shot in scene.shots[:5]:
        rebuilt = plan_shot(
            story,
            draft_from_shot(shot),
            index=shot.sequence,
            duration_s=shot.duration_s,
            seed=42,
            captions=shot.captions,
        )
        assert rebuilt.actions == shot.actions
        assert rebuilt.camera == shot.camera


def test_retime_fits_spoken_audio(scene: SceneSpec) -> None:
    spoken = {shot.id: round(1.0 + 0.2 * (index % 5), 3) for index, shot in enumerate(scene.shots)}
    retimed = retime_scene(scene, spoken, target_duration_s=120)
    for shot in retimed.shots:
        tail = NARRATION_TAIL_S * (
            1.0 if shot is retimed.shots[-1] else BOUNDARY_TAIL_FACTOR[narration_boundary(shot.narration)]
        )
        assert shot.duration_s >= spoken[shot.id] + NARRATION_LEAD_IN_S + tail - 1 / DEFAULT_FPS
        limit = MAX_FINAL_SHOT_DURATION_S if shot is retimed.shots[-1] else MAX_SHOT_DURATION_S
        assert MIN_SHOT_DURATION_S <= shot.duration_s <= limit
        for cue in shot.sound_cues:
            assert cue.offset_s < shot.duration_s
        for segment in shot.captions.segments:
            assert segment.end_s <= shot.duration_s + 1e-6
    last = retimed.shots[-1]
    assert last.duration_s >= spoken[last.id] + GAPS_S + 1.6 - 1 / DEFAULT_FPS
    assert retimed.total_duration() <= 120 + 1.0
    assert retimed == retime_scene(scene, spoken, target_duration_s=120)


def test_retime_does_not_shrink_long_narration(scene: SceneSpec) -> None:
    spoken = {shot.id: 4.5 for shot in scene.shots}
    retimed = retime_scene(scene, spoken, target_duration_s=90)
    # Speech is never cut or rushed: every shot keeps spoken + lead-in + the full tail.
    assert all(shot.duration_s >= 4.5 + NARRATION_LEAD_IN_S - 1e-6 for shot in retimed.shots)
    assert retimed.shots[-1].duration_s >= 4.5 + GAPS_S + FINAL_HOLD_S - 1e-6
    assert retimed.total_duration() > 90


def test_retime_never_compresses_to_hit_the_target(scene: SceneSpec) -> None:
    count = len(scene.shots)
    spoken = {shot.id: 3.0 for shot in scene.shots}
    roomy = retime_scene(scene, spoken, target_duration_s=count * 4.5)
    tight = retime_scene(scene, spoken, target_duration_s=count * 3.0)
    assert all(shot.duration_s >= 3.0 + NARRATION_LEAD_IN_S - 1e-6 for shot in roomy.shots[:-1])
    assert all(shot.duration_s >= 3.0 + NARRATION_LEAD_IN_S - 1e-6 for shot in tight.shots[:-1])
    # The ending keeps its full hold even when the story overruns its target.
    assert tight.shots[-1].duration_s >= 3.0 + GAPS_S + FINAL_HOLD_S - 1e-6
    assert tight.total_duration() > count * 3.0
    assert roomy.total_duration() >= tight.total_duration()
    assert retime_scene(scene, spoken, target_duration_s=count * 3.0) == tight


def test_retime_clamps_overlong_audio(scene: SceneSpec) -> None:
    spoken = {shot.id: 2.0 for shot in scene.shots}
    spoken[scene.shots[3].id] = 9.0
    retimed = retime_scene(scene, spoken, target_duration_s=120)
    assert retimed.shots[3].duration_s == MAX_FINAL_SHOT_DURATION_S


def test_retime_stretches_rather_than_cuts_long_speech(scene: SceneSpec) -> None:
    spoken = {shot.id: 2.0 for shot in scene.shots}
    spoken[scene.shots[3].id] = 6.4
    retimed = retime_scene(scene, spoken, target_duration_s=200)
    # Over the ~6 s cut target, but speech is never cut: the shot stretches to fit it.
    assert retimed.shots[3].duration_s >= 6.4 + GAPS_S - 1e-6
    assert retimed.shots[3].duration_s <= MAX_FINAL_SHOT_DURATION_S
    # Padding toward a generous target never pushes other non-final shots past the 6 s cap.
    others = [shot for index, shot in enumerate(retimed.shots[:-1]) if index != 3]
    assert all(shot.duration_s <= MAX_SHOT_DURATION_S + 1e-6 for shot in others)


def test_retime_final_shot_may_exceed_the_cut_cap(scene: SceneSpec) -> None:
    spoken = {shot.id: 2.0 for shot in scene.shots}
    spoken[scene.shots[-1].id] = 4.8
    retimed = retime_scene(scene, spoken, target_duration_s=60)
    last = retimed.shots[-1]
    assert last.duration_s >= 4.8 + GAPS_S + FINAL_HOLD_S - 1e-6
    assert last.duration_s > MAX_SHOT_DURATION_S


def test_retime_scales_sound_cues(scene: SceneSpec) -> None:
    shot = next(item for item in scene.shots if item.sound_cues)
    spoken = {item.id: 1.0 for item in scene.shots}
    spoken[shot.id] = 5.5
    retimed = retime_scene(scene, spoken, target_duration_s=90).shot(shot.id)
    ratio = retimed.duration_s / shot.duration_s
    assert retimed.sound_cues[0].offset_s == pytest.approx(
        min(shot.sound_cues[0].offset_s * ratio, retimed.duration_s - 0.05), abs=1e-3
    )


def test_retime_adds_no_silence_inside_a_sentence(scene: SceneSpec) -> None:
    shots = list(scene.shots)
    shots[0] = shots[0].model_copy(update={"narration": "In this town the number above a person has left"})
    shots[1] = shots[1].model_copy(update={"narration": "to take before they die."})
    spoken = {shot.id: 2.0 for shot in shots}
    retimed = retime_scene(scene.model_copy(update={"shots": shots}), spoken, target_duration_s=200)
    # Padding toward a long target only lands on sentence ends: the mid-sentence shot keeps its speech length.
    assert retimed.shots[0].duration_s <= 2.0 + NARRATION_LEAD_IN_S + 1 / DEFAULT_FPS + 1e-6
    assert retimed.shots[1].duration_s > retimed.shots[0].duration_s


def test_narration_boundary_kinds() -> None:
    assert narration_boundary("She stopped.") == "sentence"
    assert narration_boundary('"Run!"') == "sentence"
    assert narration_boundary("and then,") == "clause"
    assert narration_boundary("watching it fall —") == "clause"
    assert narration_boundary("a person has left") == "mid"
