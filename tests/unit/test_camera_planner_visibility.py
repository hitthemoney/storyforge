"""Subject visibility: face-on close-ups, no foreground actor hiding the subject, clear interior confinement."""

from __future__ import annotations

import math

import pytest

from storyforge.models.enums import (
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
    Vector3,
)
from storyforge.pipeline.camera_planner import (
    FACE_ANGLE_LIMIT_DEG,
    FOREGROUND_WIDTH_LIMIT,
    INTERIOR_CAMERA_HALF_WIDTH,
    OVERLAY_TOP_MARGIN,
    _actor_points,
    _inside_interior,
    _line_blocked,
    check_framing,
    confine_to_interior,
    plan_camera,
    plan_shot_camera,
)


def make_character(actor_id: str, build: BodyBuild = BodyBuild.ADULT) -> CharacterSpec:
    return CharacterSpec(
        id=actor_id,
        name=actor_id.title(),
        role=CharacterRole.PROTAGONIST if actor_id == "mira" else CharacterRole.SUPPORTING,
        description="A test character.",
        proportions=BodyProportions(build=build),
        skin_color="#c68642",
        clothing=ClothingPalette(shirt="#3366cc", pants="#222244", shoes="#111111"),
        hair=HairSpec(style=HairStyle.BUN, color="#332211"),
        face_style=FaceStyle.ROUND_EYES,
    )


CHARACTERS = {
    "mira": make_character("mira", BodyBuild.CHILD),
    "owen": make_character("owen", BodyBuild.ADULT),
    "tess": make_character("tess", BodyBuild.ADULT),
}
FACE_PRESETS = [
    CameraPreset.CLOSE_UP,
    CameraPreset.REACTION_CLOSE_UP,
    CameraPreset.SLOW_PUSH_IN,
    CameraPreset.FAST_DRAMATIC_REVEAL,
]


def make_shot(
    preset: CameraPreset,
    actors: list[tuple[str, float, float, float]],
    *,
    subject: str = "mira",
    secondary: str | None = None,
    clip: AnimationClip = AnimationClip.IDLE,
    overlays: list[OverlaySpec] | None = None,
) -> tuple[ShotSpec, dict[str, tuple[Transform, Transform]]]:
    """``actors`` are (id, x, y, rotation_deg); rotation 0 faces -Y (the default camera side)."""
    actions = []
    transforms: dict[str, tuple[Transform, Transform]] = {}
    for actor_id, x, y, rotation in actors:
        transform = Transform(x=x, y=y, rotation_deg=rotation)
        transforms[actor_id] = (transform, transform)
        actions.append(
            ActorActionSpec(
                actor_id=actor_id,
                clip=clip,
                expression=Expression.NEUTRAL,
                position=StagePosition.CENTER,
                start=transform,
                end=transform,
            )
        )
    shot = ShotSpec(
        id="shot_01",
        sequence=1,
        beat="setup",
        description="Test shot.",
        duration_s=3.0,
        location_id="bedroom",
        actor_ids=[actor[0] for actor in actors],
        actions=actions,
        camera=CameraSpec(preset=preset, subject_actor_id=subject, secondary_actor_id=secondary),
        overlays=overlays or [],
    )
    return shot, transforms


@pytest.mark.parametrize("preset", FACE_PRESETS)
def test_subject_facing_away_is_turned_toward_the_camera(preset: CameraPreset) -> None:
    """A close-up / push-in on a subject with ``facing: away`` used to film the back of the head."""
    shot, transforms = make_shot(preset, [("mira", 0.0, 0.0, 180.0)])
    start, end = plan_camera(shot, transforms, CHARACTERS, "bedroom")
    # No camera direction on the dressed side of the set can see her face on its own.
    assert check_framing(shot, transforms, CHARACTERS, start, end).face_angle_deg > FACE_ANGLE_LIMIT_DEG
    turned, start, end = plan_shot_camera(shot, transforms, CHARACTERS, "bedroom")
    assert abs(turned["mira"][0].rotation_deg) < 45.0
    assert (turned["mira"][0].x, turned["mira"][0].y) == (transforms["mira"][0].x, transforms["mira"][0].y)
    check = check_framing(shot, turned, CHARACTERS, start, end)
    assert check.face_angle_deg is not None and check.face_angle_deg <= 30.0


@pytest.mark.parametrize("preset", FACE_PRESETS)
@pytest.mark.parametrize("rotation", [90.0, -90.0])
def test_close_framings_see_a_profile_subject_in_three_quarter_view(preset: CameraPreset, rotation: float) -> None:
    """A subject facing sideways is filmed from the side it faces, not from behind the hair block."""
    shot, transforms = make_shot(preset, [("mira", 0.0, 0.0, rotation)])
    turned, start, end = plan_shot_camera(shot, transforms, CHARACTERS, "bedroom")
    assert turned == transforms  # the camera moves, the actor keeps its blocking
    check = check_framing(shot, transforms, CHARACTERS, start, end)
    assert check.face_angle_deg is not None and check.face_angle_deg <= 40.0
    # The camera sits on the side the subject faces.
    assert math.copysign(1.0, start.position.x) == math.copysign(1.0, rotation)


def test_walking_subject_is_never_turned() -> None:
    walk_start = Transform(x=-1.0, y=0.0, rotation_deg=180.0)
    walk_end = Transform(x=-1.0, y=1.5, rotation_deg=180.0)
    shot, _ = make_shot(CameraPreset.SLOW_PUSH_IN, [("mira", -1.0, 0.0, 180.0)], clip=AnimationClip.WALK)
    transforms = {"mira": (walk_start, walk_end)}
    turned, _start, _end = plan_shot_camera(shot, transforms, CHARACTERS, "bedroom")
    assert turned == transforms


@pytest.mark.parametrize("preset", [*FACE_PRESETS, CameraPreset.STATIC_MEDIUM, CameraPreset.LOW_ANGLE_REVEAL])
def test_foreground_actor_never_hides_the_subject(preset: CameraPreset) -> None:
    """An adult standing between the default camera and a child must not fill the frame or cover her face."""
    shot, transforms = make_shot(preset, [("mira", 0.0, 1.6, 0.0), ("owen", 0.1, -0.2, 180.0)])
    start, end = plan_camera(shot, transforms, CHARACTERS, "bedroom")
    check = check_framing(shot, transforms, CHARACTERS, start, end)
    assert check.face_overlap <= 0.02
    assert check.foreground_width <= FOREGROUND_WIDTH_LIMIT + 1e-6
    for camera in (start, end):
        assert _inside_interior(camera.position.as_tuple())


def test_occlusion_check_flags_an_actor_in_front_of_the_face() -> None:
    shot, transforms = make_shot(CameraPreset.CLOSE_UP, [("mira", 0.0, 1.6, 0.0), ("owen", 0.0, -0.2, 180.0)])
    camera = CameraTransform(position=Vector3(x=0.0, y=-2.4, z=1.0), target=Vector3(x=0.0, y=1.6, z=0.9), lens_mm=55.0)
    check = check_framing(shot, transforms, CHARACTERS, camera, camera)
    assert check.occluded
    assert check.face_overlap > 0.5


def test_over_the_shoulder_keeps_a_soft_foreground_sliver() -> None:
    shot, transforms = make_shot(
        CameraPreset.OVER_THE_SHOULDER,
        [("mira", -1.3, 0.0, 90.0), ("owen", 1.3, 0.0, -90.0)],
        subject="owen",
        secondary="mira",
    )
    start, end = plan_camera(shot, transforms, CHARACTERS, "classroom")
    check = check_framing(shot, transforms, CHARACTERS, start, end)
    assert check.face_overlap <= 0.02
    assert 0.05 < check.foreground_width <= check.foreground_limit


def test_interior_confinement_swings_instead_of_sliding_behind_an_actor() -> None:
    """The slide toward the target would park the camera right behind another actor's head."""
    shot, transforms = make_shot(
        CameraPreset.CLOSE_UP, [("mira", 4.0, 0.0, 0.0), ("owen", 4.9, -0.9, 0.0)], subject="mira"
    )
    points = list(_actor_points(shot, transforms, CHARACTERS, at_end=False).values())
    target = Vector3(x=4.0, y=0.0, z=0.8)
    outside = CameraTransform(position=Vector3(x=7.0, y=-3.0, z=1.0), target=target, lens_mm=60.0)
    slid_naive = confine_to_interior(outside)
    head = (4.0, 0.0, points[0].head_z)
    assert _line_blocked(slid_naive.position.as_tuple(), head, [points[1]])  # the old straight slide
    confined = confine_to_interior(outside, points, "mira")
    assert abs(confined.position.x) <= INTERIOR_CAMERA_HALF_WIDTH
    assert not _line_blocked(confined.position.as_tuple(), head, [points[1]])
    assert confined.target == outside.target
    # A swing keeps distance and lens, so the framing is unchanged.
    old = math.dist(outside.position.as_tuple(), outside.target.as_tuple())
    new = math.dist(confined.position.as_tuple(), confined.target.as_tuple())
    assert confined.lens_mm / new == pytest.approx(outside.lens_mm / old, rel=0.02)


@pytest.mark.parametrize("preset", [*FACE_PRESETS, CameraPreset.PULL_BACK, CameraPreset.ORBIT])
def test_overlay_headroom_and_walls_hold_after_the_visibility_search(preset: CameraPreset) -> None:
    overlays = [OverlaySpec(kind=OverlayKind.FLOATING_NUMBER, actor_id="tess", text="14")]
    shot, transforms = make_shot(
        preset, [("tess", -4.6, 0.4, 90.0), ("mira", -2.0, 0.3, -90.0)], subject="tess", overlays=overlays
    )
    turned, start, end = plan_shot_camera(shot, transforms, CHARACTERS, "bedroom")
    check = check_framing(shot, turned, CHARACTERS, start, end)
    assert check.overlay_clearance is not None and check.overlay_clearance >= OVERLAY_TOP_MARGIN - 0.005
    if preset != CameraPreset.ORBIT:
        assert check.face_angle_deg is not None and check.face_angle_deg <= FACE_ANGLE_LIMIT_DEG
    assert check.face_overlap <= 0.02
    for camera in (start, end):
        assert _inside_interior(camera.position.as_tuple())


def test_look_clip_head_turn_counts_toward_the_face_angle() -> None:
    """A side-facing child whose look_right clip turns her head further away is turned so her face still reads."""
    shot, transforms = make_shot(
        CameraPreset.SLOW_PUSH_IN,
        [("mira", -1.3, 0.1, 90.0), ("owen", 1.4, 0.0, 0.0)],
        clip=AnimationClip.LOOK_RIGHT,
    )
    start, end = plan_camera(shot, transforms, CHARACTERS, "classroom")
    assert check_framing(shot, transforms, CHARACTERS, start, end).face_angle_deg > 45.0
    turned, start, end = plan_shot_camera(shot, transforms, CHARACTERS, "classroom")
    assert turned["mira"][0].rotation_deg != 90.0
    check = check_framing(shot, turned, CHARACTERS, start, end)
    assert check.face_angle_deg is not None and check.face_angle_deg <= 40.0


def _with_clips(shot: ShotSpec, clips: dict[str, AnimationClip]) -> ShotSpec:
    actions = [action.model_copy(update={"clip": clips.get(action.actor_id, action.clip)}) for action in shot.actions]
    return shot.model_copy(update={"actions": actions})


def test_a_neighbours_forward_arms_count_as_covering_the_face() -> None:
    """A teacher rising from a seat holds her arms out toward the child; seen from her side they cross the face."""
    shot, transforms = make_shot(
        CameraPreset.CLOSE_UP, [("mira", 0.07, 0.0, 90.0), ("owen", 1.23, -0.04, -92.0)], subject="mira"
    )
    shot = _with_clips(shot, {"mira": AnimationClip.POINT, "owen": AnimationClip.STAND})
    camera = CameraTransform(
        position=Vector3(x=1.71, y=-1.13, z=0.77), target=Vector3(x=0.07, y=0.0, z=0.63), lens_mm=55.0
    )
    # The body box alone is off frame; the arms held out in front reach across the child's face.
    assert check_framing(shot, transforms, CHARACTERS, camera, camera).face_overlap > 0.2
    turned, start, end = plan_shot_camera(shot, transforms, CHARACTERS, "classroom")
    check = check_framing(shot, turned, CHARACTERS, start, end)
    assert check.face_overlap <= 0.02
    assert check.face_angle_deg is not None and check.face_angle_deg <= 40.0


def test_forward_arms_beside_the_subject_do_not_block_a_wide_shot() -> None:
    """Two adults rising beside a child, all on one line: their arms reach toward her but stay beside her face."""
    shot, transforms = make_shot(
        CameraPreset.ESTABLISHING_WIDE,
        [("mira", -0.05, 0.06, 0.0), ("owen", 1.22, 0.0, -92.0), ("tess", -1.26, -0.03, 94.0)],
        subject="mira",
    )
    shot = _with_clips(shot, {"owen": AnimationClip.STAND, "tess": AnimationClip.STAND})
    camera = CameraTransform(position=Vector3(x=0.0, y=-5.9, z=2.8), target=Vector3(x=0.0, y=0.0, z=0.8), lens_mm=24.0)
    assert check_framing(shot, transforms, CHARACTERS, camera, camera).face_overlap <= 0.02
