"""The shadow_double overlay: spec validation, LLM-facing schema and prompt, thinning, planning and framing."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from storyforge.agents.drafts import ActionDraft, CameraDraft, ShotBeat, ShotDraft, StoryboardDraft
from storyforge.agents.prompts import DIRECTOR_SYSTEM_V1, shot_vocabulary
from storyforge.agents.writer import run_writer
from storyforge.models.enums import AnimationClip, CameraPreset, Expression, OverlayKind
from storyforge.models.specs import (
    ActorActionSpec,
    CameraSpec,
    OverlaySpec,
    ShotSpec,
    StorySpec,
    Transform,
)
from storyforge.pipeline.camera_planner import SENSOR_HEIGHT_MM, plan_camera, project_point
from storyforge.pipeline.overlay_ledger import LedgerShot, thin_overlays
from storyforge.pipeline.planner import plan_shot
from storyforge.providers.fixture import FixtureProvider
from storyforge.providers.hopscotch import hopscotch_json_schema, response_format_for

PROMPT = "Everyone casts two shadows; the second one acts out what you will do ten seconds in the future"


@pytest.fixture(scope="module")
def story() -> StorySpec:
    return run_writer(FixtureProvider(), prompt=PROMPT, duration_s=120, seed=11)[0]


# ---------------------------------------------------------------------------
# Spec validation
# ---------------------------------------------------------------------------


def test_shadow_double_requires_actor_id() -> None:
    with pytest.raises(ValidationError, match="shadow_double overlay requires actor_id"):
        OverlaySpec(kind=OverlayKind.SHADOW_DOUBLE)


def test_shadow_double_clip_is_optional() -> None:
    mirrored = OverlaySpec(kind="shadow_double", actor_id="mira")
    assert mirrored.clip is None
    ahead = OverlaySpec(kind="shadow_double", actor_id="mira", clip="fall", start_fraction=0.1, end_fraction=0.9)
    assert ahead.clip == AnimationClip.FALL
    assert OverlaySpec.model_validate_json(ahead.model_dump_json()) == ahead
    with pytest.raises(ValidationError):
        OverlaySpec(kind="shadow_double", actor_id="mira", clip="moonwalk")


def test_existing_overlays_are_unaffected() -> None:
    # Specs written before the field existed (no "clip" key) still validate and behave the same.
    old = {"kind": "floating_number", "actor_id": "mira", "text": "3", "animation": "count_up", "end_text": "4"}
    number = OverlaySpec.model_validate(old)
    assert number.clip is None
    assert OverlaySpec.model_validate({"kind": "sparkles"}).actor_id is None
    assert OverlaySpec.model_validate({"kind": "rule_glow", "actor_id": "mira"}).clip is None
    with pytest.raises(ValidationError):
        OverlaySpec(kind="floating_number", text="")
    with pytest.raises(ValidationError):
        OverlaySpec(kind="icon")


def test_wire_schema_offers_shadow_double_and_clip() -> None:
    schema = json.dumps(hopscotch_json_schema(StoryboardDraft))
    assert '"shadow_double"' in schema
    wire = response_format_for(StoryboardDraft)["json_schema"]["schema"]
    shot = wire["properties"]["shots"]["items"]
    overlay = shot["properties"]["overlays"]["items"]
    assert "clip" in overlay["properties"]
    assert "fall" in json.dumps(overlay["properties"]["clip"])


# ---------------------------------------------------------------------------
# Director prompt
# ---------------------------------------------------------------------------


def test_director_prompt_documents_shadow_double() -> None:
    assert "shadow_double" in DIRECTOR_SYSTEM_V1
    paragraph = DIRECTOR_SYSTEM_V1[DIRECTOR_SYSTEM_V1.index('"shadow_double"') - 400 :][:1200]
    for phrase in ("shadow", "double", "future", "actor_id", '"clip"', '"fall"'):
        assert phrase in paragraph
    assert "shadow_double" in shot_vocabulary()
    assert "overlay.clip" in shot_vocabulary()


# ---------------------------------------------------------------------------
# Thinning and planning
# ---------------------------------------------------------------------------


def _draft(narration: str, actors: list[str], overlays: list[OverlaySpec], beat: ShotBeat) -> ShotDraft:
    return ShotDraft(
        beat=beat,
        description="A quiet moment in the street.",
        location_id="street",
        narration=narration,
        actions=[
            ActionDraft(actor_id=actor, clip=AnimationClip.IDLE, expression=Expression.NEUTRAL) for actor in actors
        ],
        camera=CameraDraft(preset=CameraPreset.STATIC_MEDIUM, subject_actor_id=actors[0]),
        overlays=overlays,
    )


def test_thinning_never_drops_shadow_doubles(story: StorySpec) -> None:
    actor = story.protagonist_id
    double = OverlaySpec(kind=OverlayKind.SHADOW_DOUBLE, actor_id=actor, clip=AnimationClip.RUN)
    shots = [
        _draft(f"The street was quiet on day {index}.", [actor], [double], ShotBeat.ESCALATION) for index in range(10)
    ]
    views = [
        LedgerShot(
            beat=shot.beat.value,
            narration=shot.narration,
            description=shot.description,
            actor_ids=tuple(shot.actor_ids()),
            overlays=tuple(shot.overlays),
            subject_actor_id=shot.camera.subject_actor_id,
        )
        for shot in shots
    ]
    thinned, _ = thin_overlays(story, views)
    assert all(overlays == [double] for overlays in thinned)


def test_planner_drops_a_shadow_double_whose_actor_is_absent(story: StorySpec) -> None:
    actor = story.protagonist_id
    overlays = [
        OverlaySpec(kind=OverlayKind.SHADOW_DOUBLE, actor_id="nobody"),
        OverlaySpec(kind=OverlayKind.SHADOW_DOUBLE, actor_id=actor, clip=AnimationClip.FALL),
        OverlaySpec(kind=OverlayKind.SPARKLES, actor_id="nobody"),
    ]
    draft = _draft("Her second shadow fell first.", [actor], overlays, ShotBeat.RULE)
    shot = plan_shot(story, draft, index=1, duration_s=3.0, seed=3)
    kinds = [(overlay.kind, overlay.actor_id) for overlay in shot.overlays]
    assert kinds == [(OverlayKind.SHADOW_DOUBLE, actor), (OverlayKind.SPARKLES, None)]
    assert shot.overlays[0].clip == AnimationClip.FALL


# ---------------------------------------------------------------------------
# Camera framing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", [CameraPreset.STATIC_MEDIUM, CameraPreset.CLOSE_UP])
def test_framing_widens_to_fit_the_double(story: StorySpec, preset: CameraPreset) -> None:
    actor = story.protagonist_id
    characters = {character.id: character for character in story.characters}
    transform = Transform(x=0.0, y=0.05, rotation_deg=0.0)
    transforms = {actor: (transform, transform)}

    def visible_width(overlays: list[OverlaySpec]) -> float:
        shot = ShotSpec(
            id="shot_01",
            sequence=1,
            beat="rule",
            description="Test shot.",
            duration_s=3.0,
            location_id="street",
            actor_ids=[actor],
            actions=[
                ActorActionSpec(
                    actor_id=actor,
                    clip=AnimationClip.IDLE,
                    expression=Expression.NEUTRAL,
                    start=transform,
                    end=transform,
                )
            ],
            camera=CameraSpec(preset=preset, subject_actor_id=actor),
            overlays=overlays,
        )
        camera, _ = plan_camera(shot, transforms, characters)
        depth = project_point(camera, (0.0, 0.05, 1.0))[2]
        return depth * SENSOR_HEIGHT_MM / camera.lens_mm * 9.0 / 16.0

    plain = visible_width([])
    doubled = visible_width([OverlaySpec(kind=OverlayKind.SHADOW_DOUBLE, actor_id=actor)])
    assert doubled > plain
    # The double's body (0.8 torso widths aside, ~0.6 m to its far edge for an adult) fits in the frame.
    assert doubled >= 1.1
