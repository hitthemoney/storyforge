"""Overlay-aware framing, the planner/Blender overlay contract and the over-the-shoulder preset."""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any

import pytest

from storyforge.models.blocking import character_height, head_center_height
from storyforge.models.enums import (
    AnimationClip,
    BodyBuild,
    CameraPreset,
    CharacterRole,
    Expression,
    FaceStyle,
    HairStyle,
    OverlayIcon,
    OverlayKind,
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
from storyforge.pipeline import camera_planner
from storyforge.pipeline.camera_planner import (
    FRAME_ASPECT,
    SENSOR_HEIGHT_MM,
    headwear_extent,
    overlay_needs,
    overlay_text_lines,
    plan_camera,
    project_point,
)

OVERLAYS_PY = Path(__file__).resolve().parents[2] / "renderer" / "scripts" / "sf_blender" / "overlays.py"

# camera_planner constant -> renderer/scripts/sf_blender/overlays.py constant
MIRRORED_CONSTANTS = {
    "OVERLAY_TEXT_SIZE": "TEXT_SIZE",
    "OVERLAY_FLOAT_GAP": "FLOAT_GAP",
    "OVERLAY_GAP_GLYPH_RATIO": "GAP_GLYPH_RATIO",
    "OVERLAY_MIN_SCALE": "MIN_SCALE",
    "OVERLAY_MAX_SCALE": "MAX_SCALE",
    "OVERLAY_TARGET_TEXT_FRACTION": "TARGET_TEXT_FRACTION",
    "OVERLAY_LINE_SPACING": "LINE_SPACING",
    "OVERLAY_TEXT_HEAD_RATIO": "TEXT_HEAD_RATIO",
    "OVERLAY_TEXT_SPLIT_LENGTH": "TEXT_SPLIT_LENGTH",
    "OVERLAY_TEXT_WIDTH_FRACTION": "TEXT_WIDTH_FRACTION",
    "OVERLAY_MULTILINE_SCALE": "MULTILINE_SCALE",
    "RULE_GLOW_HALO_RISE": "RULE_GLOW_HALO_RISE",
    "RULE_GLOW_HALO_CLEARANCE": "RULE_GLOW_HALO_CLEARANCE",
    "OVERLAY_RISE_DRIFT": "RISE_DRIFT",
}


def _overlays_module_ast() -> ast.Module:
    return ast.parse(OVERLAYS_PY.read_text(encoding="utf-8"))


def _overlays_constants() -> dict[str, Any]:
    constants: dict[str, Any] = {}
    for node in _overlays_module_ast().body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                constants[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                continue
    return constants


def _overlays_function(name: str) -> Any:
    """Compile one pure function from overlays.py (it imports bpy, so the module itself cannot be imported)."""
    tree = _overlays_module_ast()
    node = next(item for item in tree.body if isinstance(item, ast.FunctionDef) and item.name == name)
    namespace: dict[str, Any] = dict(_overlays_constants())
    module = ast.Module(body=[node], type_ignores=[])
    exec(compile(module, str(OVERLAYS_PY), "exec"), namespace)
    return namespace[name]


def test_overlay_constants_match_blender_module() -> None:
    blender = _overlays_constants()
    for planner_name, blender_name in MIRRORED_CONSTANTS.items():
        assert blender_name in blender, f"overlays.py lost {blender_name}"
        assert getattr(camera_planner, planner_name) == blender[blender_name], planner_name


@pytest.mark.parametrize(
    "text",
    ["GHOST LIAR", "LIAR", "0", "TRUTH TELLER", "A B C D E", "  SPACED   OUT  ", "NOSPACESATALL", "ONE TWO"],
)
def test_text_split_matches_blender_module(text: str) -> None:
    blender_lines = _overlays_function("text_lines")
    assert blender_lines(text) == overlay_text_lines(text)


def test_float_gap_matches_blender_module() -> None:
    blender_gap = _overlays_function("float_gap")
    for line_height in (0.1, 0.153, 0.5):
        assert blender_gap(line_height) == pytest.approx(camera_planner.overlay_float_gap(line_height))


def test_long_text_splits_on_the_middle_space() -> None:
    assert overlay_text_lines("GHOST LIAR") == ["GHOST", "LIAR"]
    assert overlay_text_lines("LIAR") == ["LIAR"]
    assert overlay_text_lines("NOSPACESATALL") == ["NOSPACESATALL"]
    assert len(overlay_text_lines("TRUTH TELLER")) == 2


# ---------------------------------------------------------------------------
# Shot helpers mirroring the acceptance story (a curly-haired child, a broad adult)
# ---------------------------------------------------------------------------


def make_character(actor_id: str, build: BodyBuild, height: float, head_scale: float, hair: HairStyle) -> CharacterSpec:
    return CharacterSpec(
        id=actor_id,
        name=actor_id.title(),
        role=CharacterRole.PROTAGONIST if actor_id == "mira" else CharacterRole.SUPPORTING,
        description="A test character.",
        proportions=BodyProportions(build=build, height=height, width=1.0, head_scale=head_scale),
        skin_color="#e8b98f",
        clothing=ClothingPalette(shirt="#f4a300", pants="#3b3b58", shoes="#704214"),
        hair=HairSpec(style=hair, color="#5b3a29"),
        face_style=FaceStyle.ROUND_EYES,
    )


CHARACTERS = {
    "mira": make_character("mira", BodyBuild.CHILD, 0.8, 1.1, HairStyle.CURLY),
    "rook": make_character("rook", BodyBuild.BROAD, 1.1, 1.0, HairStyle.BUZZ),
    "owen": make_character("owen", BodyBuild.ADULT, 1.0, 1.0, HairStyle.SHORT),
}


def make_shot(
    preset: CameraPreset,
    placements: dict[str, tuple[float, float, float]],
    *,
    subject: str,
    secondary: str | None = None,
    overlays: list[OverlaySpec] | None = None,
    clip: AnimationClip = AnimationClip.IDLE,
) -> tuple[ShotSpec, dict[str, tuple[Transform, Transform]]]:
    transforms: dict[str, tuple[Transform, Transform]] = {}
    actions = []
    for actor_id, (x, y, rotation) in placements.items():
        transform = Transform(x=x, y=y, rotation_deg=rotation)
        transforms[actor_id] = (transform, transform)
        actions.append(
            ActorActionSpec(actor_id=actor_id, clip=clip, expression=Expression.NEUTRAL, start=transform, end=transform)
        )
    shot = ShotSpec(
        id="shot_01",
        sequence=1,
        beat="hook",
        description="Test shot.",
        duration_s=3.0,
        location_id="town_plaza",
        actor_ids=list(placements),
        actions=actions,
        camera=CameraSpec(preset=preset, subject_actor_id=subject, secondary_actor_id=secondary),
        overlays=overlays or [],
    )
    return shot, transforms


def head_geometry(actor_id: str, transform: Transform) -> tuple[tuple[float, float, float], float]:
    """(head center, crown offset) as the Blender rig builds it."""
    character = CHARACTERS[actor_id]
    head_half = character_height(character) - head_center_height(character)
    head = (transform.x, transform.y, head_center_height(character))
    return head, head_half + headwear_extent(character)


def visible_height(camera: CameraTransform, point: tuple[float, float, float]) -> float:
    return project_point(camera, point)[2] * SENSOR_HEIGHT_MM / camera.lens_mm


def blender_glyph_scale(height: float) -> float:
    """Independent copy of overlays._overlay_scale (the constants are asserted equal above)."""
    scale = camera_planner.OVERLAY_TARGET_TEXT_FRACTION * height / (camera_planner.OVERLAY_TEXT_SIZE * 0.75)
    return max(camera_planner.OVERLAY_MIN_SCALE, min(camera_planner.OVERLAY_MAX_SCALE, scale))


def micro_dolly(camera: CameraTransform, amount: float = 0.04) -> CameraTransform:
    """The renderer's static-shot drift: move 4 % of the way toward the target."""
    position = camera.position.as_tuple()
    target = camera.target.as_tuple()
    moved = tuple(p + (t - p) * amount for p, t in zip(position, target, strict=True))
    return camera.model_copy(update={"position": Vector3(x=moved[0], y=moved[1], z=moved[2])})


MIRA_ALONE = {"mira": (0.0, 0.05, 0.0)}


@pytest.mark.parametrize("preset", [CameraPreset.CLOSE_UP, CameraPreset.REACTION_CLOSE_UP, CameraPreset.SLOW_PUSH_IN])
@pytest.mark.parametrize("actor_id", ["mira", "owen"])
def test_floating_number_fits_under_frame_top_and_face_stays_large(preset: CameraPreset, actor_id: str) -> None:
    overlay = OverlaySpec(kind=OverlayKind.FLOATING_NUMBER, actor_id=actor_id, text="1")
    shot, transforms = make_shot(preset, {actor_id: (0.0, 0.05, 0.0)}, subject=actor_id, overlays=[overlay])
    _start, end = plan_camera(shot, transforms, CHARACTERS)
    head, crown = head_geometry(actor_id, transforms[actor_id][1])
    for camera in (end, micro_dolly(end)) if preset != CameraPreset.SLOW_PUSH_IN else (end,):
        height = visible_height(camera, head)
        glyph = camera_planner.OVERLAY_TEXT_SIZE * blender_glyph_scale(height)
        top = head[2] + crown + camera_planner.OVERLAY_FLOAT_GAP + 0.3 * glyph + glyph
        assert project_point(camera, (head[0], head[1], top))[1] >= 0.1, "overlay clipped at the frame top"
        head_v = project_point(camera, head)[1]
        assert 0.4 <= head_v <= 0.56
        head_size = 2.0 * (character_height(CHARACTERS[actor_id]) - head_center_height(CHARACTERS[actor_id]))
        assert head_size / height >= 0.2, "face must stay large in an overlay medium close-up"


WHOLE_MOVE_PRESETS = [
    CameraPreset.CLOSE_UP,
    CameraPreset.REACTION_CLOSE_UP,
    CameraPreset.SLOW_PUSH_IN,
    CameraPreset.PULL_BACK,
    CameraPreset.ORBIT,
    CameraPreset.STATIC_MEDIUM,
    CameraPreset.FAST_DRAMATIC_REVEAL,
    CameraPreset.LOW_ANGLE_REVEAL,
    CameraPreset.TRACKING,
]


@pytest.mark.parametrize("preset", WHOLE_MOVE_PRESETS)
@pytest.mark.parametrize("actor_id", ["mira", "rook"])
def test_rising_overlay_never_clips_at_any_frame_of_the_move(preset: CameraPreset, actor_id: str) -> None:
    """Every sampled frame of the camera move keeps the glyph top (pop overshoot + rise drift) >= the margin."""
    overlay = OverlaySpec(kind=OverlayKind.FLOATING_NUMBER, actor_id=actor_id, text="7", animation="rise")
    shot, transforms = make_shot(preset, {actor_id: (0.0, 0.05, 0.0)}, subject=actor_id, overlays=[overlay])
    start, end = plan_camera(shot, transforms, CHARACTERS)
    head, crown = head_geometry(actor_id, transforms[actor_id][0])
    samples = camera_planner.camera_path_samples(preset, start, end)
    assert len(samples) > 10
    worst = 1.0
    for camera in samples:
        glyph = camera_planner.OVERLAY_TEXT_SIZE * blender_glyph_scale(visible_height(camera, head))
        top = (
            head[2] + crown + camera_planner.overlay_float_gap(glyph) + 1.2 * glyph + camera_planner.OVERLAY_RISE_DRIFT
        )
        worst = min(worst, project_point(camera, (head[0], head[1], top))[1])
    assert worst >= camera_planner.OVERLAY_TOP_MARGIN - 0.005, f"{preset}: overlay top at {worst:.3f}"


def test_overlay_margin_is_generous() -> None:
    # User feedback: text above heads was clipped; the margin is now 17 % of the frame height.
    assert camera_planner.OVERLAY_TOP_MARGIN >= 0.16


def test_close_ups_leave_headroom_without_overlay() -> None:
    shot, transforms = make_shot(CameraPreset.CLOSE_UP, {"owen": (0.0, 0.05, 0.0)}, subject="owen")
    camera, _ = plan_camera(shot, transforms, CHARACTERS)
    head, crown = head_geometry("owen", transforms["owen"][0])
    hair_top_v = project_point(camera, (head[0], head[1], head[2] + crown))[1]
    assert hair_top_v >= 0.2, f"close-up crops too tight (hair top at {hair_top_v:.3f})"


def test_close_up_without_overlay_stays_tighter() -> None:
    overlay = OverlaySpec(kind=OverlayKind.FLOATING_NUMBER, actor_id="mira", text="1")
    plain_shot, transforms = make_shot(CameraPreset.CLOSE_UP, MIRA_ALONE, subject="mira")
    overlay_shot, _ = make_shot(CameraPreset.CLOSE_UP, MIRA_ALONE, subject="mira", overlays=[overlay])
    head, _ = head_geometry("mira", transforms["mira"][0])
    plain = visible_height(plan_camera(plain_shot, transforms, CHARACTERS)[0], head)
    loosened = visible_height(plan_camera(overlay_shot, transforms, CHARACTERS)[0], head)
    assert plain < loosened < plain * 1.7


def test_floating_text_fits_width_and_height() -> None:
    overlay = OverlaySpec(kind=OverlayKind.FLOATING_TEXT, actor_id="mira", text="GHOST LIAR")
    shot, transforms = make_shot(CameraPreset.REACTION_CLOSE_UP, MIRA_ALONE, subject="mira", overlays=[overlay])
    need = overlay_needs(shot)["mira"]
    assert need.lines == 2 and need.text and need.text_chars == 5
    camera, _ = plan_camera(shot, transforms, CHARACTERS)
    head, crown = head_geometry("mira", transforms["mira"][0])
    height = visible_height(camera, head)
    head_size = 2.0 * (character_height(CHARACTERS["mira"]) - head_center_height(CHARACTERS["mira"]))
    # Scale the renderer can use at most: multi-line shrink and the head cap (the width fit only shrinks it).
    scale = blender_glyph_scale(height) * camera_planner.OVERLAY_MULTILINE_SCALE
    scale = min(scale, camera_planner.OVERLAY_TEXT_HEAD_RATIO * head_size / camera_planner.OVERLAY_TEXT_SIZE)
    line = camera_planner.OVERLAY_TEXT_SIZE * scale
    block = line * (1.0 + camera_planner.OVERLAY_LINE_SPACING)
    top = head[2] + crown + camera_planner.overlay_float_gap(line) + block
    assert project_point(camera, (head[0], head[1], top))[1] >= 0.1
    assert line <= camera_planner.OVERLAY_TEXT_HEAD_RATIO * head_size + 1e-9
    # Even the widest capital-letter line (0.68 em per character, measured in Blender) fits 60 % of the width.
    width_scale = camera_planner.OVERLAY_TEXT_WIDTH_FRACTION * height * FRAME_ASPECT / (5 * 0.68 * 0.34)
    assert width_scale > 0.25, "fitted text would be unreadably small"


def test_rule_glow_and_number_leave_room_for_the_halo() -> None:
    number = OverlaySpec(kind=OverlayKind.FLOATING_NUMBER, actor_id="mira", text="0", end_text="1")
    glow = OverlaySpec(kind=OverlayKind.RULE_GLOW, actor_id="mira")
    shot, transforms = make_shot(CameraPreset.REACTION_CLOSE_UP, MIRA_ALONE, subject="mira", overlays=[number, glow])
    need = overlay_needs(shot)["mira"]
    assert need.halo and need.lines == 1
    camera, _ = plan_camera(shot, transforms, CHARACTERS)
    head, crown = head_geometry("mira", transforms["mira"][0])
    glyph = camera_planner.OVERLAY_TEXT_SIZE * blender_glyph_scale(visible_height(camera, head))
    top = head[2] + crown + camera_planner.RULE_GLOW_HALO_CLEARANCE + camera_planner.overlay_float_gap(glyph) + glyph
    assert project_point(camera, (head[0], head[1], top))[1] >= 0.1


def test_icon_overlay_on_a_wide_group_fits() -> None:
    overlay = OverlaySpec(kind=OverlayKind.ICON, actor_id="rook", icon=OverlayIcon.EXCLAMATION)
    placements = {"mira": (-1.3, 0.0, 90.0), "rook": (1.3, 0.0, -90.0)}
    shot, transforms = make_shot(CameraPreset.ESTABLISHING_WIDE, placements, subject="mira", overlays=[overlay])
    camera, _ = plan_camera(shot, transforms, CHARACTERS)
    head, crown = head_geometry("rook", transforms["rook"][0])
    glyph = camera_planner.OVERLAY_TEXT_SIZE * blender_glyph_scale(visible_height(camera, head))
    top = head[2] + crown + camera_planner.overlay_float_gap(glyph) + glyph
    assert project_point(camera, (head[0], head[1], top))[1] >= 0.1


# ---------------------------------------------------------------------------
# Over the shoulder
# ---------------------------------------------------------------------------


def _span(camera: CameraTransform, center: tuple[float, float], z_range: tuple[float, float], half: float):
    """Projected horizontal extent of an axis-aligned box (in-frame samples only)."""
    us = []
    for dx in (-half, half):
        for dy in (-half, half):
            for k in range(9):
                z = z_range[0] + (z_range[1] - z_range[0]) * k / 8
                u, v, depth = project_point(camera, (center[0] + dx, center[1] + dy, z))
                if depth > 0.05 and 0.0 <= v <= 1.0:
                    us.append(u)
    return (max(0.0, min(us)), min(1.0, max(us))) if us else None


@pytest.mark.parametrize(
    ("subject", "secondary", "placements"),
    [
        ("rook", "mira", {"rook": (1.3, -0.07, -90.0), "mira": (-1.28, -0.05, 90.0)}),
        ("mira", "rook", {"mira": (1.3, -0.07, -90.0), "rook": (-1.28, -0.05, 90.0)}),
        ("owen", "rook", {"owen": (-1.2, 0.3, 90.0), "rook": (1.2, -0.1, -90.0)}),
    ],
)
def test_over_the_shoulder_foreground_is_an_edge_band_and_face_is_clear(
    subject: str, secondary: str, placements: dict[str, tuple[float, float, float]]
) -> None:
    shot, transforms = make_shot(CameraPreset.OVER_THE_SHOULDER, placements, subject=subject, secondary=secondary)
    start, end = plan_camera(shot, transforms, CHARACTERS)
    for camera in (start, end):
        head, crown = head_geometry(subject, transforms[subject][0])
        head_half = character_height(CHARACTERS[subject]) - head_center_height(CHARACTERS[subject])
        face = _span(camera, (head[0], head[1]), (head[2] - head_half, head[2] + crown), head_half)
        sec_head, sec_crown = head_geometry(secondary, transforms[secondary][0])
        sec_half = character_height(CHARACTERS[secondary]) - head_center_height(CHARACTERS[secondary])
        fg_head = _span(camera, (sec_head[0], sec_head[1]), (sec_head[2] - sec_half, sec_head[2] + sec_crown), sec_half)
        assert face is not None and fg_head is not None, "both the subject's face and the foreground head must read"
        u, v, _ = project_point(camera, head)
        assert 0.3 <= v <= 0.5
        left = u > 0.5
        inner = fg_head[1] if left else fg_head[0]
        band = inner if left else 1.0 - inner
        assert band <= 0.36, f"foreground head covers {band:.2f} of the width"
        clearance = face[0] - inner if left else inner - face[1]
        assert clearance > 0.0, "foreground occludes the subject's face"
        assert face[0] >= 0.0 and face[1] <= 1.0
        assert (0.55 <= u <= 0.75) if left else (0.25 <= u <= 0.45)


def test_over_the_shoulder_fit_reports_band_on_acceptance_geometry() -> None:
    placements = {"rook": (1.29, -0.07, -90.0), "mira": (-1.28, -0.05, 90.0)}
    shot, transforms = make_shot(CameraPreset.OVER_THE_SHOULDER, placements, subject="rook", secondary="mira")
    points = camera_planner._actor_points(shot, transforms, CHARACTERS, at_end=False)
    fit = camera_planner.over_the_shoulder_camera(points["rook"], points["mira"], {})
    band = fit.foreground_inner if fit.subject_head[0] > 0.5 else 1.0 - fit.foreground_inner
    assert 0.16 <= band <= 0.3
    assert min(fit.foreground_outer, 1.0 - fit.foreground_outer) <= 0.02, "foreground must touch the frame edge"


# ---------------------------------------------------------------------------
# Empty establishing shot
# ---------------------------------------------------------------------------


def test_empty_establishing_is_a_near_level_view_of_the_set() -> None:
    shot = ShotSpec(
        id="shot_01",
        sequence=1,
        beat="hook",
        description="The empty square.",
        duration_s=3.0,
        location_id="town_plaza",
        camera=CameraSpec(preset=CameraPreset.ESTABLISHING_WIDE),
        overlays=[OverlaySpec(kind=OverlayKind.FLOATING_NUMBER, text="0")],
    )
    assert overlay_needs(shot) == {}
    start, end = plan_camera(shot, {}, CHARACTERS)
    for camera in (start, end):
        dz = camera.target.z - camera.position.z
        horizontal = math.hypot(camera.target.x - camera.position.x, camera.target.y - camera.position.y)
        assert -math.radians(8.0) <= math.atan2(dz, horizontal) <= 0.0
        # The back of the stage (where set dressing stands) sits in the middle band of the frame.
        u, v, depth = project_point(camera, (0.0, 2.6, 1.2))
        assert depth > 2.0 and 0.35 <= u <= 0.65 and 0.4 <= v <= 0.65


def test_interior_cameras_stay_inside_the_room_walls() -> None:
    from storyforge.models.specs import CameraTransform, Vector3
    from storyforge.pipeline.camera_planner import (
        INTERIOR_CAMERA_HALF_WIDTH,
        confine_to_interior,
    )

    outside = CameraTransform(
        position=Vector3(x=8.4186, y=-7.7915, z=1.8595), target=Vector3(x=1.3247, y=0.0871, z=1.3039), lens_mm=70.0
    )
    confined = confine_to_interior(outside)
    assert abs(confined.position.x) <= INTERIOR_CAMERA_HALF_WIDTH
    assert confined.target == outside.target
    old_distance = math.dist(outside.position.as_tuple(), outside.target.as_tuple())
    new_distance = math.dist(confined.position.as_tuple(), confined.target.as_tuple())
    # Framing (lens / distance) is preserved while the lens stays above the wide limit.
    assert confined.lens_mm / new_distance == pytest.approx(outside.lens_mm / old_distance, rel=0.02)
    inside = CameraTransform(position=Vector3(x=1.0, y=-6.0, z=1.6), target=Vector3(x=0.0, y=0.0, z=1.2), lens_mm=50.0)
    assert confine_to_interior(inside) == inside
