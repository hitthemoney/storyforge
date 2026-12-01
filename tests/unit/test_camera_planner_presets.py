"""Framing tests for every camera preset (pinhole projection with vertical sensor fit)."""

from __future__ import annotations

import pytest

from storyforge.models.blocking import STAGE_POSITIONS, character_height, head_center_height
from storyforge.models.enums import (
    Accessory,
    AnimationClip,
    BodyBuild,
    CameraPreset,
    CharacterRole,
    Expression,
    FaceStyle,
    HairStyle,
    OverlayKind,
    StagePosition,
)
from storyforge.models.specs import (
    ActorActionSpec,
    BodyProportions,
    CameraSpec,
    CameraTransform,
    CharacterSpec,
    ClothingPalette,
    HairSpec,
    OverlaySpec,
    ShotSpec,
    Transform,
)
from storyforge.pipeline.camera_planner import (
    CAPTION_UI_TOP,
    OVERLAY_FLOAT_GAP,
    OVERLAY_MIN_SCALE,
    OVERLAY_TEXT_SIZE,
    SUBJECT_SAFE_WIDTH,
    headwear_extent,
    plan_camera,
    project_point,
    subject_head_point,
)


def make_character(actor_id: str, build: BodyBuild = BodyBuild.ADULT, height: float = 1.0) -> CharacterSpec:
    return CharacterSpec(
        id=actor_id,
        name=actor_id.title(),
        role=CharacterRole.PROTAGONIST if actor_id == "mira" else CharacterRole.SUPPORTING,
        description="A test character.",
        proportions=BodyProportions(build=build, height=height),
        skin_color="#c68642",
        clothing=ClothingPalette(shirt="#3366cc", pants="#222244", shoes="#111111"),
        hair=HairSpec(style=HairStyle.SHORT, color="#332211"),
        face_style=FaceStyle.ROUND_EYES,
    )


CHARACTERS = {
    "mira": make_character("mira", BodyBuild.CHILD),
    "owen": make_character("owen", BodyBuild.ADULT),
    "tess": make_character("tess", BodyBuild.TEEN),
}


def transform_at(position: StagePosition, rotation: float = 0.0) -> Transform:
    x, y = STAGE_POSITIONS[position]
    return Transform(x=x, y=y, rotation_deg=rotation)


def make_shot(
    preset: CameraPreset,
    actors: list[tuple[str, StagePosition, StagePosition | None, AnimationClip]],
    *,
    subject: str | None = None,
    secondary: str | None = None,
    overlays: list[OverlaySpec] | None = None,
) -> tuple[ShotSpec, dict[str, tuple[Transform, Transform]]]:
    actions = []
    transforms: dict[str, tuple[Transform, Transform]] = {}
    for actor_id, position, end_position, clip in actors:
        start = transform_at(position)
        end = transform_at(end_position) if end_position else start
        transforms[actor_id] = (start, end)
        actions.append(
            ActorActionSpec(
                actor_id=actor_id,
                clip=clip,
                expression=Expression.NEUTRAL,
                position=position,
                end_position=end_position,
                start=start,
                end=end,
            )
        )
    shot = ShotSpec(
        id="shot_01",
        sequence=1,
        beat="hook",
        description="Test shot.",
        duration_s=3.0,
        location_id="classroom",
        actor_ids=[actor[0] for actor in actors],
        actions=actions,
        camera=CameraSpec(preset=preset, subject_actor_id=subject, secondary_actor_id=secondary),
        overlays=overlays or [],
    )
    return shot, transforms


TWO_ACTORS = [
    ("mira", StagePosition.LEFT, None, AnimationClip.IDLE),
    ("owen", StagePosition.RIGHT, None, AnimationClip.POINT),
]
THREE_ACTORS = [
    *TWO_ACTORS,
    ("tess", StagePosition.BACKGROUND_CENTER, None, AnimationClip.BREATHE),
]
WALKER = [("mira", StagePosition.LEFT, StagePosition.RIGHT, AnimationClip.WALK)]


def assert_valid_camera(camera: CameraTransform) -> None:
    assert 14.0 <= camera.lens_mm <= 135.0
    assert camera.position.z >= 0.29
    distance = (
        (camera.position.x - camera.target.x) ** 2
        + (camera.position.y - camera.target.y) ** 2
        + (camera.position.z - camera.target.z) ** 2
    ) ** 0.5
    assert 0.5 < distance < 20.0


def assert_subject_framed(camera: CameraTransform, head: tuple[float, float, float], max_head_v: float = 0.56) -> None:
    u, v, depth = project_point(camera, head)
    assert depth > 0.3, "subject must be in front of the camera"
    margin = (1.0 - SUBJECT_SAFE_WIDTH) / 2.0
    assert margin - 0.02 <= u <= 1.0 - margin + 0.02, f"subject head u={u:.3f} outside safe width"
    assert 0.18 <= v <= max_head_v, f"subject head v={v:.3f} outside the readable band"
    assert v < CAPTION_UI_TOP


ALL_PRESETS = list(CameraPreset)
WIDE_OR_GROUP = (
    CameraPreset.ESTABLISHING_WIDE,
    CameraPreset.OVERHEAD,
    CameraPreset.PULL_BACK,
    CameraPreset.STATIC_MEDIUM,
)


@pytest.mark.parametrize("preset", ALL_PRESETS)
def test_every_preset_frames_subject_at_start_and_end(preset: CameraPreset) -> None:
    actors = WALKER if preset == CameraPreset.TRACKING else TWO_ACTORS
    shot, transforms = make_shot(preset, actors, subject="mira", secondary="owen" if len(actors) > 1 else None)
    start, end = plan_camera(shot, transforms, CHARACTERS)
    for camera, at_end in ((start, False), (end, True)):
        assert_valid_camera(camera)
        head = subject_head_point(shot, transforms, CHARACTERS, at_end=at_end)
        assert head is not None
        assert_subject_framed(camera, head)


@pytest.mark.parametrize("preset", ALL_PRESETS)
def test_target_near_subject(preset: CameraPreset) -> None:
    shot, transforms = make_shot(preset, TWO_ACTORS, subject="owen", secondary="mira")
    start, end = plan_camera(shot, transforms, CHARACTERS)
    head = subject_head_point(shot, transforms, CHARACTERS, at_end=True)
    assert head is not None
    for camera in (start, end):
        horizontal = ((camera.target.x - head[0]) ** 2 + (camera.target.y - head[1]) ** 2) ** 0.5
        # Wide presets aim at the group center; every preset aims within the acting area around the subject.
        # An orbit (or a push-in opening on a two-shot) with a secondary actor aims between the pair.
        limit = 2.0 if preset in (*WIDE_OR_GROUP, CameraPreset.ORBIT, CameraPreset.SLOW_PUSH_IN) else 0.6
        assert horizontal < limit
        assert abs(camera.target.z - head[2]) < 2.2


def test_plan_is_deterministic() -> None:
    shot, transforms = make_shot(CameraPreset.ORBIT, THREE_ACTORS, subject="tess")
    assert plan_camera(shot, transforms, CHARACTERS) == plan_camera(shot, transforms, CHARACTERS)


def test_close_up_lens_range_and_tighter_than_medium() -> None:
    close_shot, transforms = make_shot(CameraPreset.CLOSE_UP, TWO_ACTORS, subject="owen")
    medium_shot, _ = make_shot(CameraPreset.STATIC_MEDIUM, [TWO_ACTORS[1]], subject="owen")
    close, _ = plan_camera(close_shot, transforms, CHARACTERS)
    medium, _ = plan_camera(medium_shot, {"owen": transforms["owen"]}, CHARACTERS)
    assert 50.0 <= close.lens_mm <= 85.0
    head = subject_head_point(close_shot, transforms, CHARACTERS, at_end=False)
    assert head is not None
    owen = CHARACTERS["owen"]
    feet = (head[0], head[1], 0.0)
    # Close-up: feet far below the frame. Medium: still below the frame (waist-up).
    assert project_point(close, feet)[1] > 1.3
    assert project_point(medium, feet)[1] > 1.0
    # Close-up is tighter: the head-to-feet span covers more of the frame.
    assert project_point(close, feet)[1] > project_point(medium, feet)[1]
    assert character_height(owen) > 1.8


def test_reaction_tighter_than_close_up() -> None:
    close_shot, transforms = make_shot(CameraPreset.CLOSE_UP, TWO_ACTORS, subject="mira")
    reaction_shot, _ = make_shot(CameraPreset.REACTION_CLOSE_UP, TWO_ACTORS, subject="mira")
    close, _ = plan_camera(close_shot, transforms, CHARACTERS)
    reaction, _ = plan_camera(reaction_shot, transforms, CHARACTERS)
    head = subject_head_point(close_shot, transforms, CHARACTERS, at_end=False)
    assert head is not None
    chin = (head[0], head[1], head[2] - 0.3)
    span_close = project_point(close, chin)[1] - project_point(close, head)[1]
    span_reaction = project_point(reaction, chin)[1] - project_point(reaction, head)[1]
    assert span_reaction > span_close


def test_push_in_ends_closer_and_pull_back_ends_farther() -> None:
    for preset, closer_at_end in ((CameraPreset.SLOW_PUSH_IN, True), (CameraPreset.PULL_BACK, False)):
        shot, transforms = make_shot(preset, TWO_ACTORS, subject="mira")
        start, end = plan_camera(shot, transforms, CHARACTERS)
        head = subject_head_point(shot, transforms, CHARACTERS, at_end=False)
        assert head is not None
        start_depth = project_point(start, head)[2]
        end_depth = project_point(end, head)[2]
        assert (end_depth < start_depth) == closer_at_end


def test_orbit_swings_between_40_and_60_degrees() -> None:
    import math

    shot, transforms = make_shot(CameraPreset.ORBIT, TWO_ACTORS, subject="owen")
    start, end = plan_camera(shot, transforms, CHARACTERS)
    head = subject_head_point(shot, transforms, CHARACTERS, at_end=False)
    assert head is not None
    start_angle = math.atan2(start.position.x - head[0], -(start.position.y - head[1]))
    end_angle = math.atan2(end.position.x - head[0], -(end.position.y - head[1]))
    swing = abs(math.degrees(end_angle - start_angle))
    assert 40.0 <= swing <= 60.0


def test_overhead_is_high_and_low_angle_looks_up_and_rises() -> None:
    shot, transforms = make_shot(CameraPreset.OVERHEAD, THREE_ACTORS, subject="mira")
    start, _ = plan_camera(shot, transforms, CHARACTERS)
    assert start.position.z > 4.0
    assert start.position.z - start.target.z > 2.0

    shot, transforms = make_shot(CameraPreset.LOW_ANGLE_REVEAL, TWO_ACTORS, subject="owen")
    low_start, low_end = plan_camera(shot, transforms, CHARACTERS)
    head = subject_head_point(shot, transforms, CHARACTERS, at_end=False)
    assert head is not None
    assert low_start.position.z < head[2]
    assert low_start.target.z > low_start.position.z
    assert low_end.position.z > low_start.position.z


def test_tracking_follows_walker() -> None:
    shot, transforms = make_shot(CameraPreset.TRACKING, WALKER, subject="mira")
    start, end = plan_camera(shot, transforms, CHARACTERS)
    assert end.position.x - start.position.x > 1.5
    assert end.target.x - start.target.x > 1.5


def test_over_the_shoulder_places_camera_behind_secondary() -> None:
    shot, transforms = make_shot(CameraPreset.OVER_THE_SHOULDER, TWO_ACTORS, subject="mira", secondary="owen")
    start, _ = plan_camera(shot, transforms, CHARACTERS)
    owen_x = transforms["owen"][0].x
    mira_x = transforms["mira"][0].x
    # The camera is beyond the secondary actor on the line from the subject.
    assert start.position.x > owen_x > mira_x
    owen_head = subject_head_point(
        make_shot(CameraPreset.CLOSE_UP, TWO_ACTORS, subject="owen")[0], transforms, CHARACTERS, at_end=False
    )
    assert owen_head is not None
    _, _, depth = project_point(start, owen_head)
    # Behind the shoulder; a long lens compresses the pair, so the camera may sit a couple of metres back.
    assert 0.3 < depth < 3.2


def test_fast_reveal_moves_from_wide_to_close() -> None:
    shot, transforms = make_shot(CameraPreset.FAST_DRAMATIC_REVEAL, THREE_ACTORS, subject="tess")
    start, end = plan_camera(shot, transforms, CHARACTERS)
    head = subject_head_point(shot, transforms, CHARACTERS, at_end=True)
    assert head is not None
    assert project_point(end, head)[2] < project_point(start, head)[2] * 0.6


@pytest.mark.parametrize("preset", [CameraPreset.CLOSE_UP, CameraPreset.REACTION_CLOSE_UP, CameraPreset.SLOW_PUSH_IN])
def test_overlay_above_head_fits_in_frame(preset: CameraPreset) -> None:
    overlay = OverlaySpec(kind=OverlayKind.FLOATING_NUMBER, actor_id="owen", text="17")
    shot, transforms = make_shot(preset, TWO_ACTORS, subject="owen", overlays=[overlay])
    _, end = plan_camera(shot, transforms, CHARACTERS)
    head = subject_head_point(shot, transforms, CHARACTERS, at_end=True)
    assert head is not None
    # Rendered geometry (renderer/scripts/sf_blender/overlays.py): the glyph floats FLOAT_GAP + 0.3 * glyph
    # above the hair; at close range the glyph is MIN_SCALE * TEXT_SIZE tall.
    owen = CHARACTERS["owen"]
    head_half = character_height(owen) - head_center_height(owen)
    glyph = OVERLAY_TEXT_SIZE * OVERLAY_MIN_SCALE
    overlay_top = head[2] + head_half + headwear_extent(owen) + OVERLAY_FLOAT_GAP + 0.3 * glyph + glyph
    assert project_point(end, (head[0], head[1], overlay_top))[1] >= 0.1
    assert project_point(end, head)[1] <= 0.56


def test_empty_shot_frames_stage() -> None:
    shot = ShotSpec(
        id="shot_02",
        sequence=2,
        beat="setup",
        description="An empty street.",
        duration_s=2.0,
        location_id="street",
        camera=CameraSpec(preset=CameraPreset.ESTABLISHING_WIDE),
    )
    start, end = plan_camera(shot, {}, CHARACTERS)
    assert_valid_camera(start)
    assert_valid_camera(end)
    assert project_point(start, (0.0, 0.6, 1.0))[2] > 1.0


def test_four_actor_wide_keeps_everyone_in_width() -> None:
    actors = [
        ("mira", StagePosition.FAR_LEFT, None, AnimationClip.IDLE),
        ("owen", StagePosition.LEFT, None, AnimationClip.IDLE),
        ("tess", StagePosition.FAR_RIGHT, None, AnimationClip.IDLE),
    ]
    shot, transforms = make_shot(CameraPreset.ESTABLISHING_WIDE, actors, subject="mira")
    start, _ = plan_camera(shot, transforms, CHARACTERS)
    margin = (1.0 - SUBJECT_SAFE_WIDTH) / 2.0
    for actor_id, (transform, _) in transforms.items():
        head_z = character_height(CHARACTERS[actor_id]) - 0.2
        u, v, _ = project_point(start, (transform.x, transform.y, head_z))
        assert margin - 0.03 <= u <= 1.0 - margin + 0.03
        assert v < CAPTION_UI_TOP


def test_headwear_extent_counts_hats_and_tall_hair() -> None:
    plain = CHARACTERS["owen"]
    hatted = plain.model_copy(update={"accessories": [Accessory.HAT]})
    bun = plain.model_copy(update={"hair": HairSpec(style=HairStyle.BUN, color="#111111")})
    bun_under_cap = bun.model_copy(update={"accessories": [Accessory.CAP]})
    bald = plain.model_copy(update={"hair": HairSpec(style=HairStyle.BALD, color="#111111")})
    assert headwear_extent(bald) == 0.0
    assert headwear_extent(hatted) > headwear_extent(bun) > headwear_extent(bun_under_cap) > headwear_extent(plain)
    assert headwear_extent(plain) > 0.0


def test_overlay_framing_leaves_room_above_a_hat() -> None:
    overlay = OverlaySpec(kind=OverlayKind.FLOATING_NUMBER, actor_id="owen", text="7")
    shot, transforms = make_shot(CameraPreset.CLOSE_UP, TWO_ACTORS, subject="owen", overlays=[overlay])
    plain_start, _ = plan_camera(shot, transforms, CHARACTERS)
    hatted = {**CHARACTERS, "owen": CHARACTERS["owen"].model_copy(update={"accessories": [Accessory.HAT]})}
    hat_start, _ = plan_camera(shot, transforms, hatted)
    head = subject_head_point(shot, transforms, hatted, at_end=False)
    assert head is not None
    hat_top = (head[0], head[1], head[2] + 0.25 + headwear_extent(hatted["owen"]) + 0.5)
    _, hat_top_v, _ = project_point(hat_start, hat_top)
    assert hat_top_v >= 0.08
    plain_distance = abs(plain_start.position.y - plain_start.target.y)
    hat_distance = abs(hat_start.position.y - hat_start.target.y)
    assert hat_distance >= plain_distance - 1e-6


def test_push_in_with_secondary_opens_on_two_shot() -> None:
    shot, transforms = make_shot(CameraPreset.SLOW_PUSH_IN, TWO_ACTORS, subject="mira", secondary="owen")
    start, end = plan_camera(shot, transforms, CHARACTERS)
    for actor_id in ("mira", "owen"):
        transform = transforms[actor_id][0]
        point = (transform.x, transform.y, 1.0)
        u, _, depth = project_point(start, point)
        assert depth > 0.0
        assert 0.0 <= u <= 1.0, f"{actor_id} outside the opening two-shot"
    owen = transforms["owen"][1]
    u_end, _, _ = project_point(end, (owen.x, owen.y, 1.0))
    assert not 0.15 <= u_end <= 0.85, "push-in should end on the subject alone"
