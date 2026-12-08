"""Deterministic camera framing for every ``CameraPreset`` in a 9:16 vertical frame.

The Blender camera uses ``sensor_fit = VERTICAL`` with a 36 mm sensor, so the
vertical field of view is the wide one and the horizontal field of view is
narrow (``36 * 9 / 16 = 20.25`` mm of sensor width). Framing rules:

* Subject heads sit roughly 30-45 % from the top of the frame (lower, ~54 %,
  when a floating overlay must fit above the head).
* Floating overlays (text, numbers, icons, halos) keep their top -- outline,
  pop-in overshoot and rise drift included -- at least ``OVERLAY_TOP_MARGIN``
  (17 %) below the frame top on EVERY frame of the camera move; after a preset
  is planned, ``ensure_overlay_clearance`` samples the whole move (dolly, orbit
  arc, static micro-dolly) and pulls the camera back until it fits.
* Subjects stay inside the center ~70 % of the frame width.
* Nothing important is framed into the bottom 22 % (captions and social UI).

Every camera is built with the same exact construction: choose a subject point
``P`` (head center), a viewing direction (azimuth, elevation), a lens and the
world-space height ``Vh`` visible at the subject's depth. Then the look-at
target is ``P`` shifted along the camera's up vector so that ``P`` projects at
the requested fraction from the top, and the camera sits ``Vh * lens / 36``
behind the target. The construction is purely geometric and deterministic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from storyforge.models.blocking import character_height, character_width, head_center_height
from storyforge.models.enums import Accessory, AnimationClip, CameraPreset, HairStyle, OverlayAnimation, OverlayKind
from storyforge.models.specs import (
    CAMERA_DISTANCE_LIMIT,
    CameraTransform,
    CharacterSpec,
    ShotSpec,
    Transform,
    Vector3,
)

SENSOR_HEIGHT_MM = 36.0
FRAME_ASPECT = 9.0 / 16.0
SENSOR_WIDTH_MM = SENSOR_HEIGHT_MM * FRAME_ASPECT

# Fraction of the frame width (centered) inside which subject centers must stay.
SUBJECT_SAFE_WIDTH = 0.70
# Fraction of the frame height from the top below which heads must never fall.
CAPTION_UI_TOP = 0.78
MIN_CAMERA_Z = 0.3
DEFAULT_HEAD_FRACTION = 0.38
# Head-center fraction for framings that must also fit a floating overlay above the head: close-ups become
# medium close-ups with the face still large, just below the frame center and well above the caption band.
OVERLAY_HEAD_FRACTION = 0.54
# The top of every overlay stays at least this far below the frame top on every frame of the shot (checked over
# the sampled camera move by ensure_overlay_clearance; static shots also micro-dolly ~4 %).
OVERLAY_TOP_MARGIN = 0.17
# Closer than this, a wide lens visibly distorts blocky heads; tight framings lengthen the lens instead.
MIN_SUBJECT_DISTANCE = 1.5
MAX_FRAMING_LENS_MM = 85.0
# Medium framings put the hip line just above the caption band instead of at the frame edge.
MEDIUM_HIP_FRACTION = 0.8
# How far headwear / hair rises above the head cube, per 0.5 m of head size (measured on the Blender rigs);
# overlays float above it.
HEADWEAR_EXTENT: dict[Accessory, float] = {
    Accessory.HAT: 0.34,
    Accessory.CROWN: 0.23,
    Accessory.CAP: 0.2,
    Accessory.BOW: 0.16,
    Accessory.HEADPHONES: 0.15,
}
HAIR_EXTENT: dict[HairStyle, float] = {
    HairStyle.BUZZ: 0.03,
    HairStyle.SHORT: 0.06,
    HairStyle.BOB: 0.06,
    HairStyle.LONG: 0.06,
    HairStyle.PONYTAIL: 0.06,
    HairStyle.CURLY: 0.14,
    HairStyle.MOHAWK: 0.22,
    HairStyle.SPIKY: 0.24,
    HairStyle.BUN: 0.27,
}

# Floating-overlay geometry. These values are mirrored in renderer/scripts/sf_blender/overlays.py
# (``tests/unit/test_camera_planner_overlays.py`` asserts both sides match).
OVERLAY_TEXT_SIZE = 0.34
OVERLAY_FLOAT_GAP = 0.08
OVERLAY_GAP_GLYPH_RATIO = 0.3
OVERLAY_MIN_SCALE = 0.45
OVERLAY_MAX_SCALE = 2.6
OVERLAY_TARGET_TEXT_FRACTION = 0.075
OVERLAY_LINE_SPACING = 1.1
OVERLAY_TEXT_HEAD_RATIO = 0.6
OVERLAY_TEXT_SPLIT_LENGTH = 9
OVERLAY_TEXT_WIDTH_FRACTION = 0.6
# Two-line floating text uses smaller lines so the block stays about as tall as 1.5 single lines.
OVERLAY_MULTILINE_SCALE = 0.7
RULE_GLOW_HALO_RISE = 0.14
# Floating glyphs over an actor that also wears a rule-glow halo float above the halo instead of through it.
RULE_GLOW_HALO_CLEARANCE = 0.1
# A shadow_double stands ~1.15 torso widths to one side of its actor (sf_blender/overlays.py SHADOW_DOUBLE_*), on
# whichever side faces the frame center. Framing an actor that carries one fits this multiple of the actor's
# width (about 1.2 m for an adult) so the double's body is in frame on either side.
SHADOW_DOUBLE_FRAME_FACTOR = 1.6
# The "rise" animation drifts the glyph this far (world units) above its anchor by the end of its window.
OVERLAY_RISE_DRIFT = 0.08
# Pop-in overshoot (1.2x for a few frames), pulse (1.12x) and the dark outline shell around every glyph.
OVERLAY_SAFETY = 1.2
# Static presets drift 4 % toward the target in the renderer (cameras.py) so frames never freeze.
STATIC_MICRO_DOLLY = 0.04
STATIC_PRESETS = frozenset(
    {CameraPreset.STATIC_MEDIUM, CameraPreset.CLOSE_UP, CameraPreset.REACTION_CLOSE_UP, CameraPreset.OVERHEAD}
)
# Path samples per shot when verifying overlay clearance, and the dolly-back step when it fails.
CLEARANCE_SAMPLES = 16
CLEARANCE_DOLLY_STEP = 1.06
CLEARANCE_MAX_STEPS = 10
FLOATING_OVERLAY_KINDS = frozenset(
    {OverlayKind.FLOATING_NUMBER, OverlayKind.FLOATING_TEXT, OverlayKind.ICON, OverlayKind.SHATTER}
)
# Largest azimuth swing toward the subject's facing direction: flat voxel faces read poorly in profile.
FACE_BIAS_LIMIT_DEG = 42.0
# Over-the-shoulder: width fraction of the (static, unblurred) foreground silhouette on its side edge.
OTS_FOREGROUND_BAND = 0.21

Vec3 = tuple[float, float, float]


# ---------------------------------------------------------------------------
# Small vector helpers (pure Python so the module has no numeric dependencies).
# ---------------------------------------------------------------------------


def _add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _scale(a: Vec3, factor: float) -> Vec3:
    return (a[0] * factor, a[1] * factor, a[2] * factor)


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _length(a: Vec3) -> float:
    return math.sqrt(_dot(a, a))


def _normalize(a: Vec3) -> Vec3:
    length = _length(a)
    if length < 1e-9:
        return (0.0, 1.0, 0.0)
    return _scale(a, 1.0 / length)


def _lerp(a: Vec3, b: Vec3, t: float) -> Vec3:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def camera_basis(position: Vec3, target: Vec3) -> tuple[Vec3, Vec3, Vec3]:
    """Return (forward, right, up) unit vectors for a camera looking from ``position`` at ``target``."""
    forward = _normalize(_sub(target, position))
    right = _cross(forward, (0.0, 0.0, 1.0))
    if _length(right) < 1e-6:
        right = (1.0, 0.0, 0.0)
    right = _normalize(right)
    up = _normalize(_cross(right, forward))
    return forward, right, up


def project_point(camera: CameraTransform, point: Vec3) -> tuple[float, float, float]:
    """Pinhole projection with vertical sensor fit.

    Returns ``(u, v, depth)`` where ``u`` is 0 at the left edge and 1 at the right
    edge, ``v`` is 0 at the top and 1 at the bottom, and ``depth`` is the distance
    along the viewing axis (negative means behind the camera).
    """
    position = camera.position.as_tuple()
    forward, right, up = camera_basis(position, camera.target.as_tuple())
    relative = _sub(point, position)
    depth = _dot(relative, forward)
    if depth <= 1e-6:
        return (0.5, 0.5, depth)
    half_height = depth * (SENSOR_HEIGHT_MM / 2.0) / camera.lens_mm
    half_width = half_height * FRAME_ASPECT
    u = 0.5 + _dot(relative, right) / (2.0 * half_width)
    v = 0.5 - _dot(relative, up) / (2.0 * half_height)
    return (u, v, depth)


# ---------------------------------------------------------------------------
# Subject geometry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ActorPoint:
    actor_id: str
    x: float
    y: float
    head_z: float
    height: float
    width: float
    rotation_deg: float
    crown: float = 0.0
    head_half: float = 0.25
    # Extra head/torso yaw the actor's clip adds on top of ``rotation_deg`` (look_left / look_right turn the face
    # ~55 deg for most of the shot); the face points along ``rotation_deg + face_yaw``.
    face_yaw: float = 0.0
    # How far arms / knees reach in front of the body box along ``rotation_deg`` (seated, rising, pointing,
    # reaching or hugging poses); a nearby actor's forward arm can cross the subject's face.
    reach: float = 0.0
    # Width the framing must fit around this actor (wider than ``width`` when a shadow_double stands beside it).
    frame_width: float = 0.0

    @property
    def framed_width(self) -> float:
        return max(self.width, self.frame_width)

    @property
    def crown_offset(self) -> float:
        """Height from the head center to the top of the hair / headwear (the overlay float base)."""
        return self.head_half + self.crown


def _clip_head_factor(clip: AnimationClip, at_end: bool) -> float:
    """How much of the standing head height remains for posture-changing clips."""
    if clip == AnimationClip.SIT:
        # The sit clip starts standing and descends over the first ~60 % (sf_blender.animation._clip_sit), so a
        # floating overlay must clear the standing head at the start of the shot.
        return 0.68 if at_end else 1.0
    if clip == AnimationClip.STAND:
        return 1.0 if at_end else 0.68
    if clip == AnimationClip.FALL:
        return 0.3 if at_end else 1.0
    if clip in (AnimationClip.CRY, AnimationClip.SAD):
        return 0.97
    return 1.0


# Head + torso + body yaw of the look clips once the turn has landed (sf_blender.animation._clip_look: head ~46 deg,
# torso ~12 deg, body ~5 deg, positive = counter-clockwise, i.e. screen-right for a camera-facing actor).
CLIP_FACE_YAW: dict[AnimationClip, float] = {AnimationClip.LOOK_RIGHT: 55.0, AnimationClip.LOOK_LEFT: -55.0}

# Forward reach (fraction of standing height) of clips whose arms or knees leave the body box: the seated pose
# (sf_blender.animation._seated_pose / _squat_pose) puts thighs and forearms ~0.3 h in front of the torso, and the
# sit / stand clips pass through it; point / reach / hug raise an arm to horizontal along the facing.
CLIP_FORWARD_REACH: dict[AnimationClip, float] = {
    AnimationClip.SIT: 0.3,
    AnimationClip.STAND: 0.3,
    AnimationClip.POINT: 0.3,
    AnimationClip.REACH: 0.3,
    AnimationClip.HUG: 0.25,
}


def _actor_points(
    shot: ShotSpec,
    actor_transforms: dict[str, tuple[Transform, Transform]],
    characters: dict[str, CharacterSpec],
    at_end: bool,
) -> dict[str, _ActorPoint]:
    clips = {action.actor_id: action.clip for action in shot.actions}
    doubled = {overlay.actor_id for overlay in shot.overlays if overlay.kind == OverlayKind.SHADOW_DOUBLE}
    points: dict[str, _ActorPoint] = {}
    for actor_id in shot.actor_ids:
        character = characters.get(actor_id)
        transforms = actor_transforms.get(actor_id)
        if character is None or transforms is None:
            continue
        transform = transforms[1] if at_end else transforms[0]
        clip = clips.get(actor_id, AnimationClip.IDLE)
        factor = _clip_head_factor(clip, at_end)
        height = character_height(character)
        points[actor_id] = _ActorPoint(
            actor_id=actor_id,
            x=transform.x,
            y=transform.y,
            head_z=transform.z + head_center_height(character) * factor,
            height=height * factor,
            width=character_width(character),
            rotation_deg=transform.rotation_deg,
            crown=headwear_extent(character),
            head_half=round(character_height(character) - head_center_height(character), 4),
            face_yaw=CLIP_FACE_YAW.get(clip, 0.0) if at_end else 0.0,
            reach=round(CLIP_FORWARD_REACH.get(clip, 0.0) * height, 4),
            frame_width=round(character_width(character) * SHADOW_DOUBLE_FRAME_FACTOR, 4)
            if actor_id in doubled
            else 0.0,
        )
    return points


def headwear_extent(character: CharacterSpec) -> float:
    """World height that hats, crowns or tall hair add above the top of the head."""
    covered = Accessory.HAT in character.accessories or Accessory.CAP in character.accessories
    extent = max((HEADWEAR_EXTENT.get(accessory, 0.0) for accessory in character.accessories), default=0.0)
    if not covered:
        extent = max(extent, HAIR_EXTENT.get(character.hair.style, 0.0))
    head_size = 2.0 * (character_height(character) - head_center_height(character))
    return round(extent * head_size / 0.5, 4)


# ---------------------------------------------------------------------------
# Floating-overlay geometry (mirrors renderer/scripts/sf_blender/overlays.py)
# ---------------------------------------------------------------------------


def overlay_glyph_scale(visible_height: float) -> float:
    """Layout scale Blender gives a floating glyph when ``visible_height`` metres are visible at its depth."""
    scale = OVERLAY_TARGET_TEXT_FRACTION * visible_height / (OVERLAY_TEXT_SIZE * 0.75)
    return max(OVERLAY_MIN_SCALE, min(OVERLAY_MAX_SCALE, scale))


def overlay_float_gap(line_height: float) -> float:
    """Air between the top of the hair / headwear and the bottom of a floating glyph."""
    return OVERLAY_FLOAT_GAP + OVERLAY_GAP_GLYPH_RATIO * line_height


def overlay_text_lines(text: str) -> list[str]:
    """Split long floating text onto two lines at the space nearest the middle (mirrored in overlays.py)."""
    words = text.split()
    joined = " ".join(words)
    if len(joined) < OVERLAY_TEXT_SPLIT_LENGTH or len(words) < 2:
        return [joined]
    middle = len(joined) / 2.0
    spaces = [index for index, character in enumerate(joined) if character == " "]
    split = min(spaces, key=lambda index: (abs(index - middle), index))
    return [joined[:split], joined[split + 1 :]]


@dataclass(frozen=True)
class OverlayNeed:
    """What floats above one actor's head in a shot."""

    lines: int = 0
    text: bool = False
    halo: bool = False
    # Longest floating-text line (characters); 0 when only numbers / icons float here.
    text_chars: int = 0
    # A glyph uses the "rise" animation (drifts OVERLAY_RISE_DRIFT upward over its window).
    rise: bool = False

    def merge(self, other: OverlayNeed) -> OverlayNeed:
        return OverlayNeed(
            max(self.lines, other.lines),
            self.text or other.text,
            self.halo or other.halo,
            max(self.text_chars, other.text_chars),
            self.rise or other.rise,
        )


def overlay_needs(shot: ShotSpec) -> dict[str, OverlayNeed]:
    """Per actor: the tallest floating glyph block and whether a rule-glow halo hovers over the head."""
    needs: dict[str, OverlayNeed] = {}
    for overlay in shot.overlays:
        if not overlay.actor_id:
            continue
        if overlay.kind in FLOATING_OVERLAY_KINDS:
            lines, chars = 1, 0
            if overlay.kind == OverlayKind.FLOATING_TEXT:
                layouts = [overlay_text_lines(value) for value in (overlay.text, overlay.end_text or "")]
                lines = max(len(layout) for layout in layouts)
                chars = max(len(line) for layout in layouts for line in layout)
            need = OverlayNeed(
                lines=lines,
                text=overlay.kind == OverlayKind.FLOATING_TEXT,
                text_chars=chars,
                rise=overlay.animation == OverlayAnimation.RISE,
            )
        elif overlay.kind == OverlayKind.RULE_GLOW:
            need = OverlayNeed(halo=True)
        else:
            continue
        needs[overlay.actor_id] = needs.get(overlay.actor_id, OverlayNeed()).merge(need)
    return needs


def overlay_extent_above_head(point: _ActorPoint, need: OverlayNeed, visible_height: float) -> float:
    """World height from the head center to the top of everything floating above ``point``."""
    extent = 0.0
    base = point.crown_offset
    if need.halo:
        # The rule-glow halo ring (0.055 m voxels) hovers RULE_GLOW_HALO_RISE above the crown.
        extent = point.crown_offset + RULE_GLOW_HALO_RISE + 0.06
        base += RULE_GLOW_HALO_CLEARANCE
    if need.lines:
        scale = overlay_glyph_scale(visible_height)
        if need.text:
            if need.lines > 1:
                scale *= OVERLAY_MULTILINE_SCALE
            scale = min(scale, OVERLAY_TEXT_HEAD_RATIO * 2.0 * point.head_half / OVERLAY_TEXT_SIZE)
            if need.text_chars:
                # Blender shrinks text to fit OVERLAY_TEXT_WIDTH_FRACTION of the frame width; a narrow per-character
                # estimate keeps this bound conservative (the planner never assumes smaller glyphs than rendered).
                text_width = need.text_chars * OVERLAY_TEXT_SIZE * 0.5
                scale = min(scale, OVERLAY_TEXT_WIDTH_FRACTION * visible_height * FRAME_ASPECT / text_width)
        line_height = OVERLAY_TEXT_SIZE * scale
        block = line_height * (1.0 + OVERLAY_LINE_SPACING * (need.lines - 1))
        rise = OVERLAY_RISE_DRIFT if need.rise else 0.0
        extent = max(extent, base + overlay_float_gap(line_height) + block * OVERLAY_SAFETY + rise)
    return extent


def overlay_fit_height(
    points: list[_ActorPoint],
    needs: dict[str, OverlayNeed],
    head_fraction: float,
    visible_height: float,
    anchor_z: float | None = None,
) -> float:
    """Smallest visible height >= ``visible_height`` that keeps every overlay inside the top margin.

    ``anchor_z`` is the world height framed at ``head_fraction`` from the top (default: the highest head
    among the actors carrying overlays). Glyph size grows with the visible height, so iterate to a fixed point.
    """
    carriers = [point for point in points if point.actor_id in needs]
    if not carriers:
        return visible_height
    usable = max(0.05, head_fraction - OVERLAY_TOP_MARGIN)
    anchor = anchor_z if anchor_z is not None else max(point.head_z for point in carriers)
    height = visible_height
    for _ in range(12):
        required = max(
            (point.head_z - anchor + overlay_extent_above_head(point, needs[point.actor_id], height)) / usable
            for point in carriers
        )
        if required <= height + 1e-4:
            break
        height = required
    return height


def _wrap_degrees(value: float) -> float:
    wrapped = (value + 180.0) % 360.0 - 180.0
    return wrapped


def _azimuth_direction(azimuth_deg: float) -> tuple[float, float]:
    """Horizontal unit vector from the subject toward the camera (0 deg -> -Y)."""
    radians = math.radians(azimuth_deg)
    return (math.sin(radians), -math.cos(radians))


# ---------------------------------------------------------------------------
# Core framing construction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Framing:
    azimuth_deg: float
    elevation_deg: float
    lens_mm: float
    visible_height: float
    head_fraction: float


def _frame(subject: Vec3, framing: _Framing) -> tuple[Vec3, Vec3]:
    """Place the camera so ``subject`` projects at ``framing.head_fraction`` from the top, centered."""
    horizontal = _azimuth_direction(framing.azimuth_deg)
    elevation = math.radians(framing.elevation_deg)
    # Forward points from the camera toward the scene: opposite the azimuth direction, tilted down by elevation.
    forward = _normalize(
        (
            -horizontal[0] * math.cos(elevation),
            -horizontal[1] * math.cos(elevation),
            -math.sin(elevation),
        )
    )
    right = _normalize(_cross(forward, (0.0, 0.0, 1.0)))
    up = _normalize(_cross(right, forward))
    distance = framing.visible_height * framing.lens_mm / SENSOR_HEIGHT_MM
    target = _sub(subject, _scale(up, (0.5 - framing.head_fraction) * framing.visible_height))
    position = _sub(target, _scale(forward, distance))
    return position, target


def _group_center(points: list[_ActorPoint]) -> Vec3:
    # Bounding-box center keeps the outermost actors symmetric inside the safe width.
    xs = [point.x for point in points]
    ys = [point.y for point in points]
    return (
        (min(xs) + max(xs)) / 2.0,
        (min(ys) + max(ys)) / 2.0,
        max(point.head_z for point in points),
    )


def _required_height_for_width(points: list[_ActorPoint], azimuth_deg: float) -> float:
    """Visible height needed so every subject fits in the safe width when viewed from ``azimuth_deg``."""
    if len(points) <= 1:
        width = points[0].framed_width if points else 0.9
        return width / 0.92 / FRAME_ASPECT
    horizontal = _azimuth_direction(azimuth_deg)
    # Camera right vector on the ground plane for a camera looking along -horizontal.
    right = (-horizontal[1], horizontal[0])
    lateral = [point.x * right[0] + point.y * right[1] for point in points]
    center_span = max(lateral) - min(lateral)
    widest = max(point.framed_width for point in points)
    width_needed = max(center_span / SUBJECT_SAFE_WIDTH, (center_span + widest) / 0.94)
    return width_needed / FRAME_ASPECT


def _clamp_lens(lens_mm: float, low: float, high: float) -> float:
    return round(max(low, min(high, lens_mm)), 2)


def _subject_scale(points: list[_ActorPoint]) -> float:
    if not points:
        return 1.0
    return max(point.height for point in points) / 1.9


def _carries_overlay(points: list[_ActorPoint], needs: dict[str, OverlayNeed]) -> bool:
    return any(point.actor_id in needs for point in points)


def _overlay_fraction(points: list[_ActorPoint], needs: dict[str, OverlayNeed], fraction: float) -> float:
    """Lower the head framing to OVERLAY_HEAD_FRACTION when an overlay floats above one of ``points``."""
    return max(fraction, OVERLAY_HEAD_FRACTION) if _carries_overlay(points, needs) else fraction


def _facing_bias(point: _ActorPoint, strength: float, limit: float) -> float:
    """Azimuth that turns the camera slightly toward the direction the subject faces."""
    rotation = _wrap_degrees(point.rotation_deg)
    if abs(rotation) > 100.0:
        return 0.0
    return max(-limit, min(limit, rotation * strength))


def _clamp_vector(values: Vec3) -> Vector3:
    limit = CAMERA_DISTANCE_LIMIT - 0.01
    return Vector3(
        x=round(max(-limit, min(limit, values[0])), 4),
        y=round(max(-limit, min(limit, values[1])), 4),
        z=round(max(-1.99, min(limit, values[2])), 4),
    )


def _camera_transform(position: Vec3, target: Vec3, lens_mm: float) -> CameraTransform:
    if position[2] < MIN_CAMERA_Z:
        # Keep the camera above the floor; shift the target by the same amount so the framing is preserved.
        lift = MIN_CAMERA_Z - position[2]
        position = (position[0], position[1], MIN_CAMERA_Z)
        target = (target[0], target[1], target[2] + lift)
    return CameraTransform(
        position=_clamp_vector(position),
        target=_clamp_vector(target),
        lens_mm=_clamp_lens(lens_mm, 14.0, 135.0),
    )


# ---------------------------------------------------------------------------
# Preset planners
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ShotContext:
    shot: ShotSpec
    start_points: dict[str, _ActorPoint]
    end_points: dict[str, _ActorPoint]
    subject_id: str | None
    secondary_id: str | None
    needs: dict[str, OverlayNeed]
    lens_mm: float

    def subject(self, at_end: bool) -> _ActorPoint | None:
        points = self.end_points if at_end else self.start_points
        if self.subject_id is None:
            return None
        return points.get(self.subject_id)

    def secondary(self, at_end: bool) -> _ActorPoint | None:
        points = self.end_points if at_end else self.start_points
        if self.secondary_id is None:
            return None
        return points.get(self.secondary_id)

    def all_points(self, at_end: bool) -> list[_ActorPoint]:
        points = self.end_points if at_end else self.start_points
        return [points[actor_id] for actor_id in self.shot.actor_ids if actor_id in points]

    def both_ends(self, actor_ids: list[str]) -> list[_ActorPoint]:
        collected: list[_ActorPoint] = []
        for points in (self.start_points, self.end_points):
            collected.extend(points[actor_id] for actor_id in actor_ids if actor_id in points)
        return collected


def _empty_stage_framing(lens_mm: float) -> tuple[Vec3, Vec3, float]:
    # A near-level eye line shows the set (back wall, props) rather than a large expanse of floor, and leaves
    # open air in the upper-middle of the frame where an actor-less overlay floats.
    framing = _Framing(azimuth_deg=0.0, elevation_deg=5.0, lens_mm=lens_mm, visible_height=4.8, head_fraction=0.5)
    position, target = _frame((0.0, 1.6, 1.5), framing)
    return position, target, lens_mm


def _wide(
    context: _ShotContext,
    points: list[_ActorPoint],
    elevation: float,
    lens_mm: float,
    minimum: float,
    breathing_room: float = 1.0,
) -> tuple[Vec3, Vec3, float]:
    if not points:
        return _empty_stage_framing(lens_mm)
    head_fraction = _overlay_fraction(points, context.needs, 0.42)
    azimuth = 0.0
    width_height = _required_height_for_width(points, azimuth) * breathing_room
    scale = _subject_scale(points)
    visible_height = max(minimum * max(scale, 0.8), width_height)
    center = _group_center(points)
    visible_height = overlay_fit_height(points, context.needs, head_fraction, visible_height, center[2])
    framing = _Framing(azimuth, elevation, lens_mm, visible_height, head_fraction)
    position, target = _frame(center, framing)
    return position, target, lens_mm


def _single(
    point: _ActorPoint,
    context: _ShotContext,
    *,
    visible_height: float,
    lens_mm: float,
    azimuth_deg: float,
    elevation_deg: float,
    head_fraction: float | None = None,
) -> tuple[Vec3, Vec3, float]:
    fraction = _overlay_fraction([point], context.needs, head_fraction or DEFAULT_HEAD_FRACTION)
    height = overlay_fit_height([point], context.needs, fraction, visible_height)
    lens_mm = _lens_for_min_distance(height, lens_mm)
    framing = _Framing(azimuth_deg, elevation_deg, lens_mm, height, fraction)
    position, target = _frame((point.x, point.y, point.head_z), framing)
    return position, target, lens_mm


def _lens_for_min_distance(visible_height: float, lens_mm: float) -> float:
    """Lengthen the lens so a framing of ``visible_height`` keeps the camera at least MIN_SUBJECT_DISTANCE away."""
    distance = visible_height * lens_mm / SENSOR_HEIGHT_MM
    if distance >= MIN_SUBJECT_DISTANCE or lens_mm >= MAX_FRAMING_LENS_MM:
        return lens_mm
    return _clamp_lens(MIN_SUBJECT_DISTANCE * SENSOR_HEIGHT_MM / visible_height, lens_mm, MAX_FRAMING_LENS_MM)


def _medium_height(point: _ActorPoint) -> float:
    # Waist-up with room: the hip line (~45 % of height) sits just above the caption band, so the
    # frame reads as a medium shot rather than a chest-up close-up in the narrow 9:16 frame.
    return max(1.4, (point.head_z - 0.45 * point.height) / (MEDIUM_HIP_FRACTION - DEFAULT_HEAD_FRACTION))


def _close_height(point: _ActorPoint) -> float:
    # Head and shoulders with clear headroom (1.4 felt cramped in the 9:16 frame).
    return 1.6 * max(point.height / 1.9, 0.7)


def _reaction_height(point: _ActorPoint) -> float:
    return 1.25 * max(point.height / 1.9, 0.7)


def _plan_static_medium(context: _ShotContext) -> tuple[CameraTransform, CameraTransform]:
    lens = _clamp_lens(context.lens_mm, 32.0, 50.0)
    subject_ids = [actor_id for actor_id in (context.subject_id, context.secondary_id) if actor_id]
    points = context.both_ends(subject_ids)
    if not points:
        position, target, lens = _empty_stage_framing(lens)
        camera = _camera_transform(position, target, lens)
        return camera, camera
    distinct_actors = {point.actor_id for point in points}
    if len(distinct_actors) > 1:
        # Two-shot: frame both actors waist-up at minimum.
        medium = max(_medium_height(point) for point in points)
        position, target, lens = _wide(context, points, 8.0, lens, medium)
    else:
        subject = points[0]
        azimuth = _facing_bias(subject, 0.35, 25.0)
        merged = _merge_points(points)
        position, target, lens = _single(
            merged,
            context,
            visible_height=max(_medium_height(merged), _span_height(points, azimuth)),
            lens_mm=lens,
            azimuth_deg=azimuth,
            elevation_deg=6.0,
        )
    camera = _camera_transform(position, target, lens)
    return camera, camera


def _merge_points(points: list[_ActorPoint]) -> _ActorPoint:
    """Collapse the start/end samples of one actor into a single representative point."""
    first = points[0]
    return _ActorPoint(
        actor_id=first.actor_id,
        x=sum(point.x for point in points) / len(points),
        y=sum(point.y for point in points) / len(points),
        head_z=max(point.head_z for point in points),
        height=max(point.height for point in points),
        width=first.width,
        rotation_deg=first.rotation_deg,
        crown=first.crown,
        frame_width=first.frame_width,
    )


def _span_height(points: list[_ActorPoint], azimuth_deg: float) -> float:
    if len(points) <= 1:
        # A lone actor only constrains the width when a shadow double stands beside it.
        return _required_height_for_width(points, azimuth_deg) if points and points[0].frame_width else 0.0
    return _required_height_for_width(points, azimuth_deg)


def _plan_close(context: _ShotContext, reaction: bool) -> tuple[CameraTransform, CameraTransform]:
    low, high = (65.0, 85.0) if reaction else (50.0, 85.0)
    lens = _clamp_lens(max(context.lens_mm, 70.0 if reaction else 55.0), low, high)
    points = context.both_ends([context.subject_id] if context.subject_id else [])
    if not points:
        position, target, lens = _empty_stage_framing(lens)
        camera = _camera_transform(position, target, lens)
        return camera, camera
    merged = _merge_points(points)
    azimuth = _facing_bias(merged, 0.45, FACE_BIAS_LIMIT_DEG)
    base_height = _reaction_height(merged) if reaction else _close_height(merged)
    visible_height = max(base_height, _span_height(points, azimuth))
    position, target, lens = _single(
        merged,
        context,
        visible_height=visible_height,
        lens_mm=lens,
        azimuth_deg=azimuth,
        elevation_deg=3.0 if reaction else 4.0,
        head_fraction=0.42,
    )
    camera = _camera_transform(position, target, lens)
    return camera, camera


def _plan_establishing(context: _ShotContext) -> tuple[CameraTransform, CameraTransform]:
    lens = _clamp_lens(min(context.lens_mm, 24.0), 18.0, 28.0)
    start_points = context.all_points(False) + context.all_points(True)
    # Establishing shots show the set: give the group extra room beyond the safe-width minimum.
    position, target, lens = _wide(context, start_points, 16.0, lens, 5.4, breathing_room=1.25)
    start = _camera_transform(position, target, lens)
    # A gentle lateral drift keeps establishing shots alive without changing the framing.
    drift = (0.35, 0.12, 0.05)
    end = _camera_transform(_add(position, drift), _add(target, (0.12, 0.0, 0.0)), lens)
    return start, end


def _plan_overhead(context: _ShotContext) -> tuple[CameraTransform, CameraTransform]:
    lens = _clamp_lens(min(context.lens_mm, 28.0), 20.0, 32.0)
    points = context.all_points(False) + context.all_points(True)
    position, target, lens = _wide(context, points, 52.0, lens, 4.2)
    start = _camera_transform(position, target, lens)
    end = _camera_transform(_add(position, (0.0, 0.0, -0.25)), target, lens)
    return start, end


def _plan_push_in(context: _ShotContext) -> tuple[CameraTransform, CameraTransform]:
    lens = _clamp_lens(context.lens_mm, 35.0, 55.0)
    start_subject = context.subject(False)
    end_subject = context.subject(True)
    if start_subject is None or end_subject is None:
        position, target, lens = _empty_stage_framing(lens)
        return _camera_transform(position, target, lens), _camera_transform(_lerp(position, target, 0.3), target, lens)
    azimuth = _facing_bias(end_subject, 0.45, FACE_BIAS_LIMIT_DEG)
    # Ends on a head-and-shoulders close-up; the dolly's short lens exaggerates the head, so leave margin.
    end_fraction = _overlay_fraction([end_subject], context.needs, 0.4)
    end_height = overlay_fit_height([end_subject], context.needs, end_fraction, _close_height(end_subject) * 1.25)
    # The push must read on screen: start at least 1.6x wider than the end framing.
    start_height = max(_medium_height(start_subject) * 1.15, 1.6 * start_subject.height / 1.9, end_height * 1.6)
    secondary = context.secondary(False)
    if secondary is not None:
        # Open on the pair (the subject reacting to someone), then push into the subject alone.
        pair = [start_subject, secondary]
        start_height = max(start_height, _required_height_for_width(pair, azimuth) * 1.05)
        head_fraction = _overlay_fraction(pair, context.needs, 0.4)
        start_height = overlay_fit_height(pair, context.needs, head_fraction, start_height, start_subject.head_z)
        start_lens = _lens_for_min_distance(start_height, lens)
        framing = _Framing(azimuth, 7.0, start_lens, start_height, head_fraction)
        center = _group_center(pair)
        start_pos, start_target = _frame((center[0], center[1], start_subject.head_z), framing)
    else:
        start_pos, start_target, start_lens = _single(
            start_subject, context, visible_height=start_height, lens_mm=lens, azimuth_deg=azimuth, elevation_deg=7.0
        )
    end_pos, end_target, end_lens = _single(
        end_subject,
        context,
        visible_height=end_height,
        lens_mm=lens,
        azimuth_deg=azimuth,
        elevation_deg=4.0,
        head_fraction=0.4,
    )
    return _camera_transform(start_pos, start_target, start_lens), _camera_transform(end_pos, end_target, end_lens)


def _plan_pull_back(context: _ShotContext) -> tuple[CameraTransform, CameraTransform]:
    lens = _clamp_lens(context.lens_mm, 28.0, 45.0)
    start_subject = context.subject(False)
    if start_subject is None:
        position, target, lens = _empty_stage_framing(lens)
        return _camera_transform(_lerp(position, target, 0.35), target, lens), _camera_transform(position, target, lens)
    azimuth = _facing_bias(start_subject, 0.3, 20.0)
    # Start on a loose close-up (head and shoulders), not a face-filling one, then reveal the group.
    start_pos, start_target, start_lens = _single(
        start_subject,
        context,
        visible_height=_close_height(start_subject) * 1.55,
        lens_mm=lens,
        azimuth_deg=azimuth,
        elevation_deg=4.0,
        head_fraction=0.4,
    )
    end_points = context.all_points(True)
    wide_height = max(4.2 * max(_subject_scale(end_points), 0.8), _span_height(end_points, azimuth))
    center = _group_center(end_points)
    end_fraction = _overlay_fraction(end_points, context.needs, 0.42)
    wide_height = overlay_fit_height(end_points, context.needs, end_fraction, wide_height, center[2])
    framing = _Framing(azimuth, 12.0, lens, wide_height, end_fraction)
    end_pos, end_target = _frame(center, framing)
    return _camera_transform(start_pos, start_target, start_lens), _camera_transform(end_pos, end_target, lens)


def _plan_tracking(context: _ShotContext) -> tuple[CameraTransform, CameraTransform]:
    lens = _clamp_lens(context.lens_mm, 28.0, 40.0)
    start_subject = context.subject(False)
    end_subject = context.subject(True)
    if start_subject is None or end_subject is None:
        position, target, lens = _empty_stage_framing(lens)
        return _camera_transform(position, target, lens), _camera_transform(
            _add(position, (1.0, 0.0, 0.0)), _add(target, (1.0, 0.0, 0.0)), lens
        )
    travel = (end_subject.x - start_subject.x, end_subject.y - start_subject.y)
    travel_length = math.hypot(*travel)
    # Look at the walker from the side of the movement, offset toward the default -Y camera side.
    if travel_length > 0.2:
        heading = math.degrees(math.atan2(travel[0], -travel[1]))
        side_a = _wrap_degrees(heading + 90.0)
        side_b = _wrap_degrees(heading - 90.0)
        azimuth = side_a if abs(side_a) <= abs(side_b) else side_b
        # Lead the subject: swing toward the travel direction so the walker's face reads in three-quarter view.
        azimuth = max(-60.0, min(60.0, azimuth * 0.55 + (32.0 if travel[0] > 0 else -32.0)))
    else:
        azimuth = 18.0
    full_body = max(2.9 * max(start_subject.height / 1.9, 0.8), _medium_height(start_subject) * 1.8)
    start_pos, start_target, start_lens = _single(
        start_subject, context, visible_height=full_body, lens_mm=lens, azimuth_deg=azimuth, elevation_deg=8.0
    )
    end_pos, end_target, end_lens = _single(
        end_subject, context, visible_height=full_body, lens_mm=lens, azimuth_deg=azimuth, elevation_deg=8.0
    )
    return _camera_transform(start_pos, start_target, start_lens), _camera_transform(end_pos, end_target, end_lens)


def _plan_orbit(context: _ShotContext) -> tuple[CameraTransform, CameraTransform]:
    lens = _clamp_lens(context.lens_mm, 32.0, 50.0)
    start_subject = context.subject(False)
    end_subject = context.subject(True)
    if start_subject is None or end_subject is None:
        position, target, lens = _empty_stage_framing(lens)
        return _camera_transform(position, target, lens), _camera_transform(position, target, lens)
    swing = 48.0
    center_azimuth = _facing_bias(start_subject, 0.3, 15.0)
    if context.secondary(False) is not None and context.secondary(True) is not None:
        return _plan_pair_orbit(context, lens, swing)
    visible_height = max(_medium_height(start_subject) * 1.3, 1.9 * start_subject.height / 1.9)
    start_pos, start_target, start_lens = _single(
        start_subject,
        context,
        visible_height=visible_height,
        lens_mm=lens,
        azimuth_deg=center_azimuth - swing / 2.0,
        elevation_deg=9.0,
    )
    end_pos, end_target, end_lens = _single(
        end_subject,
        context,
        visible_height=visible_height,
        lens_mm=lens,
        azimuth_deg=center_azimuth + swing / 2.0,
        elevation_deg=9.0,
    )
    return _camera_transform(start_pos, start_target, start_lens), _camera_transform(end_pos, end_target, end_lens)


def _plan_pair_orbit(context: _ShotContext, lens: float, swing: float) -> tuple[CameraTransform, CameraTransform]:
    """Orbit around a subject and secondary actor together so both stay in the frame for the whole arc."""
    actor_ids = [actor_id for actor_id in (context.subject_id, context.secondary_id) if actor_id]
    results: list[CameraTransform] = []
    for at_end, azimuth in ((False, -swing / 2.0), (True, swing / 2.0)):
        points = context.both_ends(actor_ids)
        head_fraction = _overlay_fraction(points, context.needs, 0.4)
        # Width needed over the whole arc (the lateral span changes as the camera swings).
        width_height = max(_required_height_for_width(points, angle) for angle in (-swing / 2.0, 0.0, swing / 2.0))
        medium = max(_medium_height(point) for point in points)
        # Only the pair defines the orbit center; other actors in the shot must not pull it away.
        pair = [point for point in context.all_points(at_end) if point.actor_id in actor_ids]
        visible_height = max(width_height, medium * 1.15)
        anchor_z = max(point.head_z for point in pair) if pair else None
        visible_height = overlay_fit_height(points, context.needs, head_fraction, visible_height, anchor_z)
        frame_lens = _lens_for_min_distance(visible_height, lens)
        framing = _Framing(azimuth, 9.0, frame_lens, visible_height, head_fraction)
        position, target = _frame(_group_center(pair), framing)
        results.append(_camera_transform(position, target, frame_lens))
    return results[0], results[1]


def _plan_low_angle(context: _ShotContext) -> tuple[CameraTransform, CameraTransform]:
    lens = _clamp_lens(min(context.lens_mm, 28.0), 20.0, 32.0)
    start_subject = context.subject(False)
    end_subject = context.subject(True)
    if start_subject is None or end_subject is None:
        position, target, lens = _empty_stage_framing(lens)
        return _camera_transform(position, target, lens), _camera_transform(
            _add(position, (0.0, 0.0, 0.6)), target, lens
        )
    azimuth = _facing_bias(start_subject, 0.25, 15.0)
    visible_height = 2.7 * max(start_subject.height / 1.9, 0.75)
    start_pos, start_target, start_lens = _single(
        start_subject,
        context,
        visible_height=visible_height,
        lens_mm=lens,
        azimuth_deg=azimuth,
        elevation_deg=-24.0,
        head_fraction=0.4,
    )
    end_pos, end_target, end_lens = _single(
        end_subject,
        context,
        visible_height=visible_height * 0.92,
        lens_mm=lens,
        azimuth_deg=azimuth,
        elevation_deg=-9.0,
        head_fraction=0.38,
    )
    return _camera_transform(start_pos, start_target, start_lens), _camera_transform(end_pos, end_target, end_lens)


def _plan_over_the_shoulder(context: _ShotContext) -> tuple[CameraTransform, CameraTransform]:
    # A normal lens compresses the pair: the subject reads as a medium close-up while the out-of-focus
    # foreground shoulder stays a narrow band on one edge of the 9:16 frame.
    lens = _clamp_lens(context.lens_mm, 32.0, 50.0)
    results: list[CameraTransform] = []
    for at_end in (False, True):
        subject = context.subject(at_end)
        secondary = context.secondary(at_end)
        if subject is None:
            position, target, lens = _empty_stage_framing(lens)
            results.append(_camera_transform(position, target, lens))
            continue
        if secondary is None or math.hypot(secondary.x - subject.x, secondary.y - subject.y) < 0.3:
            position, target, single_lens = _single(
                subject,
                context,
                visible_height=_close_height(subject) * 1.25,
                lens_mm=lens,
                azimuth_deg=28.0,
                elevation_deg=5.0,
            )
            results.append(_camera_transform(position, target, single_lens))
            continue
        results.append(over_the_shoulder_camera(subject, secondary, context.needs).camera)
    return results[0], results[1]


@dataclass(frozen=True)
class OverTheShoulderFit:
    """A candidate over-the-shoulder camera and how the two actors project into its frame."""

    camera: CameraTransform
    foreground_inner: float
    foreground_outer: float
    subject_head: tuple[float, float]
    score: float


class _Projector:
    """``project_point`` with the camera basis computed once (the OTS search projects thousands of samples)."""

    def __init__(self, camera: CameraTransform) -> None:
        self.position = camera.position.as_tuple()
        self.forward, self.right, self.up = camera_basis(self.position, camera.target.as_tuple())
        self.tan_half = (SENSOR_HEIGHT_MM / 2.0) / camera.lens_mm

    def __call__(self, point: Vec3) -> tuple[float, float, float]:
        relative = _sub(point, self.position)
        depth = _dot(relative, self.forward)
        if depth <= 1e-6:
            return (0.5, 0.5, depth)
        half_height = depth * self.tan_half
        u = 0.5 + _dot(relative, self.right) / (2.0 * half_height * FRAME_ASPECT)
        v = 0.5 - _dot(relative, self.up) / (2.0 * half_height)
        return (u, v, depth)


def _screen_span(project: _Projector, samples: list[Vec3]) -> tuple[float, float] | None:
    """Horizontal extent (u_min, u_max), clipped to the frame, of the samples that are in front and in frame."""
    us: list[float] = []
    for sample in samples:
        u, v, depth = project(sample)
        if depth > 0.05 and -0.02 <= v <= 1.02:
            us.append(u)
    if not us or max(us) < 0.0 or min(us) > 1.0:
        return None
    return (max(0.0, min(us)), min(1.0, max(us)))


def _box_samples(point: _ActorPoint, right: Vec3, z_low: float, z_high: float, half_width: float) -> list[Vec3]:
    """Edge samples of an actor's box as seen from a camera with horizontal ``right`` vector."""
    forward = (-right[1], right[0], 0.0)
    samples: list[Vec3] = []
    for level in range(9):
        z = z_low + (z_high - z_low) * level / 8.0
        for lateral in (-half_width, half_width):
            for depth in (-0.15, 0.15):
                samples.append(
                    (
                        point.x + right[0] * lateral + forward[0] * depth,
                        point.y + right[1] * lateral + forward[1] * depth,
                        z,
                    )
                )
    return samples


def _ots_candidate(
    subject: _ActorPoint,
    secondary: _ActorPoint,
    *,
    lateral_offset: float,
    behind: float,
    camera_z: float,
    fraction: float,
    visible_height: float,
    subject_u: float,
) -> CameraTransform:
    """Camera behind ``secondary``'s shoulder with ``subject``'s head at (``subject_u``, ``fraction``)."""
    toward = _normalize((subject.x - secondary.x, subject.y - secondary.y, 0.0))
    side = _normalize(_cross(toward, (0.0, 0.0, 1.0)))
    # Prefer the shoulder that keeps the camera on the default -Y side of the scene.
    if side[1] > 0.0:
        side = _scale(side, -1.0)
    position = (
        secondary.x - toward[0] * behind + side[0] * lateral_offset,
        secondary.y - toward[1] * behind + side[1] * lateral_offset,
        camera_z,
    )
    head = (subject.x, subject.y, subject.head_z)
    distance = _length(_sub(head, position))
    lens = _clamp_lens(distance * SENSOR_HEIGHT_MM / visible_height, 24.0, MAX_FRAMING_LENS_MM)
    target = head
    for _ in range(4):
        forward, right, up = camera_basis(position, target)
        depth = max(0.3, _dot(_sub(head, position), forward))
        frame_height = depth * SENSOR_HEIGHT_MM / lens
        target = _sub(head, _scale(up, (0.5 - fraction) * frame_height))
        target = _sub(target, _scale(right, (subject_u - 0.5) * frame_height * FRAME_ASPECT))
    return _camera_transform(position, target, lens)


def _score_over_the_shoulder(
    camera: CameraTransform,
    subject: _ActorPoint,
    secondary: _ActorPoint,
    need: OverlayNeed | None,
    subject_u: float,
) -> OverTheShoulderFit:
    """Project both actors' boxes and score how well the frame reads (lower is better).

    The foreground actor must form a 20-30 % band glued to one side edge with its head in frame, and the
    subject's face (plus anything floating above it) must be fully clear of that band and inside the frame.
    """
    project = _Projector(camera)
    right_h = _normalize((project.right[0], project.right[1], 0.0))
    head_u, head_v, head_depth = project((subject.x, subject.y, subject.head_z))
    frame_height = max(0.3, head_depth) * project.tan_half * 2.0
    head_top = subject.head_z + subject.crown_offset
    if need is not None:
        head_top = subject.head_z + overlay_extent_above_head(subject, need, frame_height)
    head_low = subject.head_z - subject.head_half
    head_span = _screen_span(project, _box_samples(subject, right_h, head_low, head_top, subject.head_half + 0.05))
    if head_span is None:
        return OverTheShoulderFit(camera, 0.0, 0.0, (head_u, head_v), 100.0)
    # Foreground silhouette: the head (plus hair) on top of the wider shoulders / arms, padded for the lean of
    # reaction clips (recoil, afraid) and the spread of the defocus blur.
    neck_z = secondary.head_z - secondary.head_half
    top_z = secondary.head_z + secondary.crown_offset
    low_z = secondary.head_z - secondary.height
    foreground = _screen_span(
        project,
        _box_samples(secondary, right_h, neck_z, top_z, secondary.head_half + 0.08)
        + _box_samples(secondary, right_h, low_z, neck_z - 0.04, secondary.width / 2.0 + 0.04),
    )
    left_side = subject_u > 0.5
    score = 0.0
    if foreground is None:
        inner, outer = (0.0, 0.0) if left_side else (1.0, 1.0)
        score += 4.0
    else:
        inner, outer = (foreground[1], foreground[0]) if left_side else (foreground[0], foreground[1])
        band = inner if left_side else 1.0 - inner
        edge = outer if left_side else 1.0 - outer
        # Aim a little under 25 %: the defocus blur and the clip's lean widen the rendered silhouette.
        score += 4.0 * max(0.0, abs(band - OTS_FOREGROUND_BAND) - 0.03) + 3.0 * max(0.0, edge - 0.02)
        # The foreground head/shoulder must read in the frame, not just a sliver of torso at the bottom.
        fg_v = project((secondary.x, secondary.y, secondary.head_z))[1]
        score += 2.0 * max(0.0, fg_v - 0.88) + 2.0 * max(0.0, 0.3 - fg_v)
    clearance = head_span[0] - inner if left_side else inner - head_span[1]
    score += 12.0 * max(0.0, 0.04 - clearance)
    score += 12.0 * max(0.0, head_span[1] - 0.96) + 12.0 * max(0.0, 0.04 - head_span[0])
    return OverTheShoulderFit(camera, inner, outer, (head_u, head_v), score)


def over_the_shoulder_camera(
    subject: _ActorPoint, secondary: _ActorPoint, needs: dict[str, OverlayNeed]
) -> OverTheShoulderFit:
    """Search the camera offset behind the foreground actor until it forms a clean edge band.

    The foreground actor (out of focus in the render) occupies one side edge, ~20-30 % of the frame width;
    the subject's face sits unobstructed in the other two thirds at a medium close-up size. Searched over the
    lateral offset, the distance behind the shoulder, the eye line and (as a last resort) a looser framing,
    so mixed heights (a child in front of an adult) still produce a clean frame.
    """
    need = needs.get(subject.actor_id)
    fraction = OVERLAY_HEAD_FRACTION if need is not None else 0.42
    base_height = overlay_fit_height([subject], needs, fraction, _close_height(subject) * 1.3)
    # The camera sits on the -Y side of the line of action; the foreground then lands on the left edge when the
    # camera's right vector points to that side, otherwise on the right edge (mirror the subject placement).
    toward = _normalize((subject.x - secondary.x, subject.y - secondary.y, 0.0))
    mirrored = _cross(toward, (0.0, 0.0, 1.0))[1] > 0.0
    low_z = max(MIN_CAMERA_Z + 0.2, secondary.head_z - 0.25)
    high_z = max(low_z, subject.head_z + 0.1)
    eye_lines = (secondary.head_z - 0.25, secondary.head_z - 0.12, secondary.head_z + 0.05, subject.head_z - 0.1)
    heights = sorted({round(min(high_z, max(low_z, z)), 3) for z in eye_lines})
    best: OverTheShoulderFit | None = None
    for loosen in (1.0, 1.25, 1.55):
        visible_height = base_height * loosen
        for placement in (0.62, 0.66):
            subject_u = 1.0 - placement if mirrored else placement
            for camera_z in heights:
                for behind in (1.0, 1.4, 1.9, 2.5, 0.7):
                    for step in range(33):
                        camera = _ots_candidate(
                            subject,
                            secondary,
                            lateral_offset=0.05 * step,
                            behind=behind,
                            camera_z=camera_z,
                            fraction=fraction,
                            visible_height=visible_height,
                            subject_u=subject_u,
                        )
                        fit = _score_over_the_shoulder(camera, subject, secondary, need, subject_u)
                        # Preferences: the tightest framing that works, a moderate distance behind the shoulder,
                        # the eye line near the subject's and the canonical 0.62 placement.
                        score = (
                            fit.score
                            + 0.5 * (loosen - 1.0)
                            + 0.08 * abs(behind - 1.7)
                            + 0.05 * abs(camera_z - subject.head_z)
                            + 0.2 * abs(placement - 0.62)
                        )
                        if best is None or score < best.score - 1e-9:
                            best = OverTheShoulderFit(
                                fit.camera, fit.foreground_inner, fit.foreground_outer, fit.subject_head, score
                            )
        if best is not None and best.score < 0.5 * loosen:
            break
    assert best is not None
    return best


def _plan_fast_reveal(context: _ShotContext) -> tuple[CameraTransform, CameraTransform]:
    lens = _clamp_lens(context.lens_mm, 30.0, 50.0)
    end_subject = context.subject(True)
    start_subject = context.subject(False)
    if start_subject is None or end_subject is None:
        position, target, lens = _empty_stage_framing(lens)
        return _camera_transform(position, target, lens), _camera_transform(_lerp(position, target, 0.5), target, lens)
    azimuth = _facing_bias(end_subject, 0.3, 20.0)
    start_pos, start_target, start_lens = _single(
        start_subject,
        context,
        visible_height=4.4 * max(start_subject.height / 1.9, 0.8),
        lens_mm=lens,
        azimuth_deg=azimuth - 14.0,
        elevation_deg=12.0,
        head_fraction=0.42,
    )
    end_pos, end_target, end_lens = _single(
        end_subject,
        context,
        visible_height=_close_height(end_subject),
        lens_mm=lens,
        azimuth_deg=azimuth,
        elevation_deg=3.0,
        head_fraction=0.4,
    )
    return _camera_transform(start_pos, start_target, start_lens), _camera_transform(end_pos, end_target, end_lens)


_PLANNERS = {
    CameraPreset.ESTABLISHING_WIDE: _plan_establishing,
    CameraPreset.STATIC_MEDIUM: _plan_static_medium,
    CameraPreset.CLOSE_UP: lambda context: _plan_close(context, reaction=False),
    CameraPreset.REACTION_CLOSE_UP: lambda context: _plan_close(context, reaction=True),
    CameraPreset.SLOW_PUSH_IN: _plan_push_in,
    CameraPreset.PULL_BACK: _plan_pull_back,
    CameraPreset.TRACKING: _plan_tracking,
    CameraPreset.ORBIT: _plan_orbit,
    CameraPreset.OVERHEAD: _plan_overhead,
    CameraPreset.LOW_ANGLE_REVEAL: _plan_low_angle,
    CameraPreset.OVER_THE_SHOULDER: _plan_over_the_shoulder,
    CameraPreset.FAST_DRAMATIC_REVEAL: _plan_fast_reveal,
}


def _choose_subject(shot: ShotSpec, available: dict[str, _ActorPoint]) -> str | None:
    for candidate in (shot.camera.subject_actor_id, shot.camera.focus_actor_id):
        if candidate and candidate in available:
            return candidate
    for actor_id in shot.actor_ids:
        if actor_id in available:
            return actor_id
    return None


def _choose_secondary(shot: ShotSpec, subject_id: str | None, available: dict[str, _ActorPoint]) -> str | None:
    secondary = shot.camera.secondary_actor_id
    if secondary and secondary != subject_id and secondary in available:
        return secondary
    if shot.camera.preset == CameraPreset.OVER_THE_SHOULDER:
        for actor_id in shot.actor_ids:
            if actor_id != subject_id and actor_id in available:
                return actor_id
    return None


# Interior sets (mirrors renderer/scripts/sf_blender/environments.py): side walls at x = +-6.2, back wall at
# y = 5.2, and an open front continuing into a wider hall down to y = -21. Keeping the camera within the room's
# width (|x| <= 5.8) for every y means the line of sight to the stage never crosses a side wall.
INTERIOR_LOCATION_KINDS = frozenset({"classroom", "bedroom", "store", "hospital", "custom_room"})
INTERIOR_CAMERA_HALF_WIDTH = 5.8
INTERIOR_CAMERA_MAX_Y = 4.8
INTERIOR_CAMERA_MIN_Y = -20.6
INTERIOR_MIN_LENS_MM = 14.0
# Confinement alternatives, tried before sliding toward the target: swing the camera around the target (keeping
# distance and lens, so the framing is unchanged), optionally raised by a few degrees of elevation.
CONFINE_SWING_STEP_DEG = 10.0
CONFINE_SWING_MAX_DEG = 80.0
CONFINE_RAISE_DEG = (0.0, 12.0, 24.0)
CONFINE_SWING_PER_RAISE_DEG = 1.5

# Subject visibility. Presets that frame a subject's face must see it: the camera stays within
# FACE_ANGLE_LIMIT_DEG of the direction the subject faces (ideally within FACE_ANGLE_COMFORT_DEG, a clear
# three-quarter view of the flat voxel face). A static subject facing away is turned toward the camera.
FACE_PRESETS = frozenset(
    {
        CameraPreset.CLOSE_UP,
        CameraPreset.REACTION_CLOSE_UP,
        CameraPreset.SLOW_PUSH_IN,
        CameraPreset.FAST_DRAMATIC_REVEAL,
        CameraPreset.PULL_BACK,
        CameraPreset.LOW_ANGLE_REVEAL,
    }
)
FACE_ANGLE_LIMIT_DEG = 70.0
FACE_ANGLE_COMFORT_DEG = 25.0
TURNED_SUBJECT_DEG = 25.0
# plan_shot_camera tries turning the subject when the best camera still sees the face from further than this, and
# keeps the turn when it improves the face angle by at least TURN_MIN_GAIN_DEG.
TURN_THRESHOLD_DEG = 45.0
TURN_MIN_GAIN_DEG = 10.0
# A non-subject actor nearer than the subject may cover at most this fraction of the frame width, and never the
# subject's face; the over-the-shoulder foreground (a soft ~21 % band by design) gets a little more room.
FOREGROUND_WIDTH_LIMIT = 0.25
OTS_FOREGROUND_WIDTH_LIMIT = 0.36
FOREGROUND_DEPTH_MARGIN = 0.5
FACE_OCCLUDER_DEPTH_MARGIN = 0.1
# Sets are dressed to be seen from the front (-Y side); camera azimuths beyond these read as side-on sets.
SET_AZIMUTH_SOFT_DEG = 65.0
SET_AZIMUTH_LIMIT_DEG = 85.0
# The camera move is swung around the subject in these steps while searching for a clear, face-on view.
AZIMUTH_SEARCH_STEP_DEG = 7.5
AZIMUTH_SEARCH_MAX_DEG = 90.0
NO_AZIMUTH_SEARCH_PRESETS = frozenset({CameraPreset.OVER_THE_SHOULDER, CameraPreset.TRACKING})
OCCLUSION_SAMPLES = 6


def _inside_interior(point: Vec3) -> bool:
    x, y, _z = point
    return abs(x) <= INTERIOR_CAMERA_HALF_WIDTH and INTERIOR_CAMERA_MIN_Y <= y <= INTERIOR_CAMERA_MAX_Y


def _rotate_xy(vector: Vec3, degrees: float) -> Vec3:
    """Rotate counter-clockwise about +Z (an azimuth increase in the camera-planner convention)."""
    radians = math.radians(degrees)
    cosine, sine = math.cos(radians), math.sin(radians)
    return (vector[0] * cosine - vector[1] * sine, vector[0] * sine + vector[1] * cosine, vector[2])


def _raise(offset: Vec3, degrees: float) -> Vec3:
    """Tilt a camera offset (camera minus target) up by ``degrees`` of elevation, keeping its length."""
    if degrees == 0.0:
        return offset
    horizontal = math.hypot(offset[0], offset[1])
    length = _length(offset)
    if horizontal < 1e-6 or length < 1e-6:
        return offset
    elevation = min(math.radians(80.0), math.atan2(offset[2], horizontal) + math.radians(degrees))
    scale = length * math.cos(elevation) / horizontal
    return (offset[0] * scale, offset[1] * scale, length * math.sin(elevation))


def _line_blocked(camera: Vec3, subject: Vec3, blockers: list[_ActorPoint]) -> bool:
    """True when an actor's body stands between ``camera`` and the subject's head."""
    dx, dy = subject[0] - camera[0], subject[1] - camera[1]
    length_sq = dx * dx + dy * dy
    if length_sq < 1e-9:
        return False
    for point in blockers:
        t = ((point.x - camera[0]) * dx + (point.y - camera[1]) * dy) / length_sq
        if not 0.0 < t < 0.97:
            continue
        closest = (camera[0] + dx * t, camera[1] + dy * t)
        if math.hypot(point.x - closest[0], point.y - closest[1]) > point.width / 2.0 + 0.12:
            continue
        z = camera[2] + (subject[2] - camera[2]) * t
        if z <= point.head_z + point.crown_offset:
            return True
    return False


def confine_to_interior(
    camera: CameraTransform,
    actors: list[_ActorPoint] | None = None,
    subject_id: str | None = None,
) -> CameraTransform:
    """Bring a camera that sits outside an interior set back inside the room without hiding the subject.

    Alternatives, in order of preference: swing the camera around its target (same distance and lens, so the
    framing is unchanged), the same swing raised a little, and only then slide it toward the target while
    widening the lens by the same ratio (framing scales with lens / distance, down to ``INTERIOR_MIN_LENS_MM``).
    Every alternative must keep a clear line of sight: no other actor between the camera and the subject.
    """
    position, target = camera.position.as_tuple(), camera.target.as_tuple()
    if _inside_interior(position) or not _inside_interior(target):
        return camera
    points = actors or []
    subject = next((point for point in points if point.actor_id == subject_id), None)
    look_at = (subject.x, subject.y, subject.head_z) if subject is not None else target
    blockers = [point for point in points if subject is None or point.actor_id != subject.actor_id]
    offset = _sub(position, target)
    candidates: list[tuple[float, Vec3]] = []
    steps = int(CONFINE_SWING_MAX_DEG / CONFINE_SWING_STEP_DEG)
    for raise_deg in CONFINE_RAISE_DEG:
        for step in range(0 if raise_deg else 1, steps + 1):
            for sign in (1.0, -1.0) if step else (1.0,):
                swing = sign * step * CONFINE_SWING_STEP_DEG
                cost = abs(swing) + CONFINE_SWING_PER_RAISE_DEG * raise_deg
                candidates.append((cost, _add(target, _raise(_rotate_xy(offset, swing), raise_deg))))
    candidates.sort(key=lambda item: item[0])
    for _cost, candidate in candidates:
        if _inside_interior(candidate) and not _line_blocked(candidate, look_at, blockers):
            return _camera_transform(candidate, target, camera.lens_mm or 35.0)
    # Fall back to sliding toward the target (wider lens), from the clearest swing direction.
    fallback: CameraTransform | None = None
    for _cost, candidate in [(0.0, position), *candidates]:
        if _cost and abs(candidate[2] - position[2]) > 1e-6:
            continue  # Slides start from un-raised swings only.
        slid = _slide_inside(camera, candidate, target)
        if fallback is None:
            fallback = slid
        if not _line_blocked(slid.position.as_tuple(), look_at, blockers):
            return slid
    assert fallback is not None
    return fallback


def _slide_inside(camera: CameraTransform, position: Vec3, target: Vec3) -> CameraTransform:
    low, high = 0.0, 1.0
    for _ in range(40):
        middle = (low + high) / 2.0
        if _inside_interior(_lerp(target, position, middle)):
            low = middle
        else:
            high = middle
    fraction = max(0.05, low * 0.98)
    confined = _lerp(target, position, fraction)
    lens = max(INTERIOR_MIN_LENS_MM, (camera.lens_mm or 35.0) * fraction)
    return CameraTransform(
        position=_clamp_vector(confined), target=camera.target, lens_mm=_clamp_lens(lens, 14.0, 135.0)
    )


# ---------------------------------------------------------------------------
# Subject visibility: face angle and foreground occlusion
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FramingCheck:
    """How well a planned camera move shows its subject (worst value over the sampled move)."""

    face_angle_deg: float | None
    """Angle between the subject's facing and the direction to the camera (0 = face-on); None without subject."""
    foreground_width: float
    """Widest frame-width fraction covered by a non-subject actor standing nearer than the subject."""
    face_overlap: float
    """Largest fraction of the subject's face covered by a nearer actor."""
    overlay_clearance: float | None
    """Smallest distance from the frame top to an overlay top (None without overlays)."""
    foreground_limit: float = FOREGROUND_WIDTH_LIMIT

    @property
    def occluded(self) -> bool:
        return self.foreground_width > self.foreground_limit + 1e-6 or self.face_overlap > 0.02


def _camera_azimuth(pivot: _ActorPoint | Vec3, camera: CameraTransform) -> float:
    """Azimuth (0 deg -> camera on the -Y side) of the camera seen from ``pivot``."""
    x, y = (pivot.x, pivot.y) if isinstance(pivot, _ActorPoint) else (pivot[0], pivot[1])
    return math.degrees(math.atan2(camera.position.x - x, -(camera.position.y - y)))


def face_angle(point: _ActorPoint, camera: CameraTransform) -> float:
    """Degrees between where ``point`` faces and the direction toward the camera (0 = looking into the lens)."""
    return abs(_wrap_degrees(_camera_azimuth(point, camera) - point.rotation_deg - point.face_yaw))


def _silhouette(project: _Projector, samples: list[Vec3]) -> tuple[float, float, float, float] | None:
    """Screen bounding box (u0, u1, v0, v1), clipped to the frame, of the samples in front of the camera."""
    us: list[float] = []
    vs: list[float] = []
    for sample in samples:
        u, v, depth = project(sample)
        if depth > 0.05:
            us.append(u)
            vs.append(v)
    if not us or max(us) < 0.0 or min(us) > 1.0 or max(vs) < 0.0 or min(vs) > 1.0:
        return None
    return (max(0.0, min(us)), min(1.0, max(us)), max(0.0, min(vs)), min(1.0, max(vs)))


def _occlusion_at(
    camera: CameraTransform, subject: _ActorPoint, others: list[_ActorPoint], exempt_id: str | None
) -> tuple[float, float]:
    """(widest foreground width, face overlap) for one camera; ``exempt_id`` is the OTS foreground actor."""
    project = _Projector(camera)
    right_h = _normalize((project.right[0], project.right[1], 0.0))
    face = _silhouette(
        project,
        _box_samples(subject, right_h, subject.head_z - subject.head_half, subject.head_z + subject.head_half, 0.2),
    )
    subject_depth = project((subject.x, subject.y, subject.head_z))[2]
    widest = 0.0
    overlap = 0.0
    for other in others:
        depth = project((other.x, other.y, other.head_z))[2]
        top = other.head_z + other.crown_offset
        low = other.head_z + other.head_half - other.height
        pieces: list[tuple[tuple[float, float, float, float], float]] = []
        body = _silhouette(project, _box_samples(other, right_h, low, top, other.width / 2.0 + 0.04))
        if body is not None:
            pieces.append((body, depth))
        if other.reach > 0.0:
            # Arms / knees held out in front: a box from mid-body to the shoulders, pushed along the facing. Its
            # depth is measured at the subject's head height so a taller actor beside the subject does not count
            # as "in front" just because its head is nearer a raised camera.
            fx, fy = _azimuth_direction(other.rotation_deg)
            ahead = replace(other, x=other.x + fx * other.reach, y=other.y + fy * other.reach)
            shoulder = other.head_z - other.head_half
            arms = _silhouette(
                project, _box_samples(ahead, right_h, low + 0.35 * (shoulder - low), shoulder, other.width / 2.0)
            )
            if arms is not None:
                pieces.append((arms, project((ahead.x, ahead.y, subject.head_z))[2]))
        if body is not None and depth < subject_depth - FOREGROUND_DEPTH_MARGIN and other.actor_id != exempt_id:
            widest = max(widest, max(piece[1] for piece, _ in pieces) - min(piece[0] for piece, _ in pieces))
        if face is None:
            continue
        for piece, piece_depth in pieces:
            if piece_depth >= subject_depth - FACE_OCCLUDER_DEPTH_MARGIN:
                continue
            vertical = min(piece[3], face[3]) - max(piece[2], face[2])
            horizontal = min(piece[1], face[1]) - max(piece[0], face[0])
            if vertical > 0.0 and horizontal > 0.0:
                overlap = max(overlap, horizontal / max(1e-3, face[1] - face[0]))
    return widest, overlap


def _framing_check(context: _ShotContext, start: CameraTransform, end: CameraTransform) -> FramingCheck:
    preset = context.shot.camera.preset
    exempt = context.secondary_id if preset == CameraPreset.OVER_THE_SHOULDER else None
    limit = OTS_FOREGROUND_WIDTH_LIMIT if exempt else FOREGROUND_WIDTH_LIMIT
    clearance = overlay_top_clearance(context, start, end)
    start_subject, end_subject = context.subject(False), context.subject(True)
    if start_subject is None or end_subject is None:
        return FramingCheck(None, 0.0, 0.0, clearance, limit)
    angle = max(face_angle(start_subject, start), face_angle(end_subject, end))
    widest = 0.0
    overlap = 0.0
    cameras = camera_path_samples(preset, start, end, OCCLUSION_SAMPLES)
    for index, camera in enumerate(cameras):
        at_end = index * 2 > len(cameras) - 1
        subject = end_subject if at_end else start_subject
        others = [point for point in context.all_points(at_end) if point.actor_id != subject.actor_id]
        if exempt is not None:
            # The OTS foreground band is scored by its own search; it may never cover the face, though.
            band_width, _ = _occlusion_at(camera, subject, [p for p in others if p.actor_id == exempt], None)
            widest = max(widest, band_width)
        width, cover = _occlusion_at(camera, subject, others, exempt)
        widest, overlap = max(widest, width), max(overlap, cover)
    return FramingCheck(round(angle, 2), round(widest, 4), round(overlap, 4), clearance, limit)


def _framing_cost(context: _ShotContext, start: CameraTransform, end: CameraTransform, delta: float) -> float:
    """Lower is better: a face-on, unobstructed subject seen from the dressed side of the set, overlays clear."""
    check = _framing_check(context, start, end)
    preset = context.shot.camera.preset
    cost = 0.002 * abs(delta)
    if preset in FACE_PRESETS and check.face_angle_deg is not None:
        cost += 0.06 * max(0.0, check.face_angle_deg - FACE_ANGLE_COMFORT_DEG)
        cost += (
            4.0 + 0.2 * (check.face_angle_deg - FACE_ANGLE_LIMIT_DEG)
            if check.face_angle_deg > FACE_ANGLE_LIMIT_DEG
            else 0.0
        )
    else:
        cost += 0.012 * abs(delta)
    for camera, pivot in ((start, context.subject(False)), (end, context.subject(True))):
        if pivot is None or delta == 0.0:
            continue
        azimuth = abs(_camera_azimuth(pivot, camera))
        cost += 0.05 * max(0.0, azimuth - SET_AZIMUTH_SOFT_DEG) + 4.0 * (azimuth > SET_AZIMUTH_LIMIT_DEG)
    cost += 40.0 * max(0.0, check.foreground_width - check.foreground_limit)
    if check.face_overlap > 0.02:
        cost += 8.0 + 30.0 * check.face_overlap
    if check.overlay_clearance is not None and check.overlay_clearance < OVERLAY_TOP_MARGIN - 0.005:
        cost += 10.0 + 100.0 * (OVERLAY_TOP_MARGIN - check.overlay_clearance)
    for camera in (start, end):
        if camera.lens_mm is not None and camera.lens_mm <= INTERIOR_MIN_LENS_MM + 1e-6:
            cost += 1.5  # Confinement had to slide all the way to the widest lens: distortion.
    return cost


def _rotate_camera(camera: CameraTransform, pivot: _ActorPoint | None, degrees: float) -> CameraTransform:
    """Swing a camera (position and target) around the vertical axis through ``pivot`` by ``degrees``."""
    if pivot is None or degrees == 0.0:
        return camera
    center = (pivot.x, pivot.y, 0.0)
    position = _add(center, _rotate_xy(_sub(camera.position.as_tuple(), center), degrees))
    target = _add(center, _rotate_xy(_sub(camera.target.as_tuple(), center), degrees))
    return _camera_transform(position, target, camera.lens_mm or 35.0)


def _confine_pair(
    context: _ShotContext, start: CameraTransform, end: CameraTransform
) -> tuple[CameraTransform, CameraTransform]:
    return (
        confine_to_interior(start, context.all_points(False), context.subject_id),
        confine_to_interior(end, context.all_points(True), context.subject_id),
    )


def _search_clear_view(
    context: _ShotContext, start: CameraTransform, end: CameraTransform, interior: bool
) -> tuple[CameraTransform, CameraTransform]:
    """Swing the planned move around the subject until the subject's face reads and nothing blocks it.

    Rotating both cameras about the vertical axis through the subject keeps the subject's framing exactly
    (head position, size, headroom); only the viewing direction changes. Each candidate is re-checked for
    overlay clearance and interior walls, and scored on the face angle, foreground occlusion and how far it
    turns away from the planned (set-facing) direction. Deterministic: ties keep the smaller swing.
    """
    preset = context.shot.camera.preset
    start_pivot, end_pivot = context.subject(False), context.subject(True)
    deltas = [0.0]
    if start_pivot is not None and end_pivot is not None and preset not in NO_AZIMUTH_SEARCH_PRESETS:
        steps = int(AZIMUTH_SEARCH_MAX_DEG / AZIMUTH_SEARCH_STEP_DEG)
        for step in range(1, steps + 1):
            deltas.extend((step * AZIMUTH_SEARCH_STEP_DEG, -step * AZIMUTH_SEARCH_STEP_DEG))
    best: tuple[float, CameraTransform, CameraTransform] | None = None
    for delta in deltas:
        candidate_start = _rotate_camera(start, start_pivot, delta)
        candidate_end = _rotate_camera(end, end_pivot, delta)
        candidate_start, candidate_end = ensure_overlay_clearance(context, candidate_start, candidate_end)
        if interior:
            candidate_start, candidate_end = _confine_pair(context, candidate_start, candidate_end)
        cost = _framing_cost(context, candidate_start, candidate_end, delta)
        if best is None or cost < best[0] - 1e-9:
            best = (cost, candidate_start, candidate_end)
        if delta == 0.0 and _already_clear(context, candidate_start, candidate_end):
            break
    assert best is not None
    return best[1], best[2]


def _already_clear(context: _ShotContext, start: CameraTransform, end: CameraTransform) -> bool:
    check = _framing_check(context, start, end)
    if check.occluded:
        return False
    if check.overlay_clearance is not None and check.overlay_clearance < OVERLAY_TOP_MARGIN - 0.005:
        return False
    if context.shot.camera.preset in FACE_PRESETS and check.face_angle_deg is not None:
        return check.face_angle_deg <= FACE_ANGLE_COMFORT_DEG
    return True


def _shot_context(
    shot: ShotSpec,
    actor_transforms: dict[str, tuple[Transform, Transform]],
    characters: dict[str, CharacterSpec],
) -> _ShotContext:
    start_points = _actor_points(shot, actor_transforms, characters, at_end=False)
    end_points = _actor_points(shot, actor_transforms, characters, at_end=True)
    subject_id = _choose_subject(shot, start_points)
    return _ShotContext(
        shot=shot,
        start_points=start_points,
        end_points=end_points,
        subject_id=subject_id,
        secondary_id=_choose_secondary(shot, subject_id, start_points),
        needs=overlay_needs(shot),
        lens_mm=shot.camera.lens_mm,
    )


def plan_camera(
    shot: ShotSpec,
    actor_transforms: dict[str, tuple[Transform, Transform]],
    characters: dict[str, CharacterSpec],
    location_kind: str | None = None,
) -> tuple[CameraTransform, CameraTransform]:
    """Return deterministic (start, end) camera transforms for ``shot.camera.preset``.

    ``actor_transforms`` maps actor id to its (start, end) root transforms and
    ``characters`` maps actor id to its appearance (used for heights). ``location_kind`` (a
    ``LocationKind`` value) keeps cameras inside the walls of interior sets. After the preset's
    construction, the move is swung around the subject when needed so the subject's face reads and no
    other actor covers it (``_search_clear_view``).
    """
    context = _shot_context(shot, actor_transforms, characters)
    start, end = _PLANNERS[shot.camera.preset](context)
    interior = location_kind is not None and str(location_kind) in INTERIOR_LOCATION_KINDS
    return _search_clear_view(context, start, end, interior)


def check_framing(
    shot: ShotSpec,
    actor_transforms: dict[str, tuple[Transform, Transform]],
    characters: dict[str, CharacterSpec],
    start: CameraTransform,
    end: CameraTransform,
) -> FramingCheck:
    """Measure face angle, foreground occlusion and overlay headroom of a camera move (for tests and QA)."""
    return _framing_check(_shot_context(shot, actor_transforms, characters), start, end)


def _turned_toward_camera(rotation_deg: float, face_yaw: float = 0.0) -> float:
    """A three-quarter turn toward the default -Y camera side, keeping the side the actor was turned to.

    ``face_yaw`` (a look clip's head turn) is split around the target so the face reads both before and after
    the head turns.
    """
    wrapped = _wrap_degrees(rotation_deg + face_yaw / 2.0)
    side = 0.0 if abs(wrapped) < 1e-6 else math.copysign(TURNED_SUBJECT_DEG, wrapped)
    return round(_wrap_degrees(side - face_yaw / 2.0), 3)


def plan_shot_camera(
    shot: ShotSpec,
    actor_transforms: dict[str, tuple[Transform, Transform]],
    characters: dict[str, CharacterSpec],
    location_kind: str | None = None,
) -> tuple[dict[str, tuple[Transform, Transform]], CameraTransform, CameraTransform]:
    """Plan the camera and, when a face preset cannot see the subject's face, turn the subject.

    A close-up / reaction / push-in on a subject seen from behind is wrong. When the best camera direction still
    sees a static subject's face from further than ``TURN_THRESHOLD_DEG`` (typically ``facing: away``, or a
    look clip that turns an already side-facing head further away), the subject is turned to a three-quarter view
    toward the camera and the camera is planned again; the turn is kept only if it clearly helps. Returns the
    (possibly updated) actor transforms and the camera pair.
    """
    start, end = plan_camera(shot, actor_transforms, characters, location_kind)
    if shot.camera.preset not in FACE_PRESETS:
        return actor_transforms, start, end
    context = _shot_context(shot, actor_transforms, characters)
    subject_id = context.subject_id
    check = _framing_check(context, start, end)
    if subject_id is None or check.face_angle_deg is None or check.face_angle_deg <= TURN_THRESHOLD_DEG:
        return actor_transforms, start, end
    first, last = actor_transforms[subject_id]
    if math.hypot(last.x - first.x, last.y - first.y) > 1e-3:
        return actor_transforms, start, end  # A walker faces where it walks.
    end_point = context.end_points.get(subject_id)
    face_yaw = end_point.face_yaw if end_point is not None else 0.0
    turned = dict(actor_transforms)
    turned[subject_id] = (
        first.model_copy(update={"rotation_deg": _turned_toward_camera(first.rotation_deg, face_yaw)}),
        last.model_copy(update={"rotation_deg": _turned_toward_camera(last.rotation_deg, face_yaw)}),
    )
    new_start, new_end = plan_camera(shot, turned, characters, location_kind)
    new_check = check_framing(shot, turned, characters, new_start, new_end)
    if new_check.face_angle_deg is not None and new_check.face_angle_deg <= check.face_angle_deg - TURN_MIN_GAIN_DEG:
        return turned, new_start, new_end
    return actor_transforms, start, end


# ---------------------------------------------------------------------------
# Whole-move overlay clearance
# ---------------------------------------------------------------------------


def _orbit_sample(start: CameraTransform, end: CameraTransform, s: float) -> tuple[Vec3, Vec3]:
    """Mirror of cameras._orbit_point: arc around the (moving) target."""
    start_pos, start_target = start.position.as_tuple(), start.target.as_tuple()
    end_pos, end_target = end.position.as_tuple(), end.target.as_tuple()
    target = _lerp(start_target, end_target, s)
    start_offset = _sub(start_pos, start_target)
    end_offset = _sub(end_pos, end_target)
    start_angle = math.atan2(start_offset[1], start_offset[0])
    end_angle = math.atan2(end_offset[1], end_offset[0])
    delta = (end_angle - start_angle + math.pi) % (2.0 * math.pi) - math.pi
    start_radius = math.hypot(start_offset[0], start_offset[1])
    radius = start_radius + (math.hypot(end_offset[0], end_offset[1]) - start_radius) * s
    angle = start_angle + delta * s
    height = start_offset[2] + (end_offset[2] - start_offset[2]) * s
    return _add(target, (math.cos(angle) * radius, math.sin(angle) * radius, height)), target


def camera_path_samples(
    preset: CameraPreset, start: CameraTransform, end: CameraTransform, samples: int = CLEARANCE_SAMPLES
) -> list[CameraTransform]:
    """Cameras along the rendered move (progress 0..1), including the static micro-dolly and the orbit arc."""
    start_pos, start_target = start.position.as_tuple(), start.target.as_tuple()
    end_pos, end_target = end.position.as_tuple(), end.target.as_tuple()
    if preset in STATIC_PRESETS and _length(_sub(start_pos, end_pos)) < 1e-3:
        end_pos = _lerp(start_pos, start_target, STATIC_MICRO_DOLLY)
    cameras: list[CameraTransform] = []
    for index in range(samples + 1):
        s = index / samples
        if preset == CameraPreset.ORBIT:
            position, target = _orbit_sample(start, end, s)
        else:
            position, target = _lerp(start_pos, end_pos, s), _lerp(start_target, end_target, s)
        lens = start.lens_mm + (end.lens_mm - start.lens_mm) * s
        cameras.append(
            CameraTransform(
                position=Vector3(x=position[0], y=position[1], z=position[2]),
                target=Vector3(x=target[0], y=target[1], z=target[2]),
                lens_mm=max(1.0, lens),
            )
        )
    return cameras


def overlay_top_clearance(context: _ShotContext, start: CameraTransform, end: CameraTransform) -> float | None:
    """Smallest distance (fraction of the frame height) from the frame top to any overlay top over the move.

    Every carrier actor is checked at its start and end pose against every sampled camera (the actor's timing
    need not match the camera's), using the glyph size the renderer gives at that camera's distance. ``None``
    when no actor carries an overlay.
    """
    if not context.needs:
        return None
    carriers = [
        point
        for points in (context.start_points, context.end_points)
        for point in points.values()
        if point.actor_id in context.needs
    ]
    if not carriers:
        return None
    worst = 1.0
    for camera in camera_path_samples(context.shot.camera.preset, start, end):
        for point in carriers:
            head = (point.x, point.y, point.head_z)
            u, _v, depth = project_point(camera, head)
            if depth <= 0.2 or not -0.1 <= u <= 1.1:
                continue  # Off screen (e.g. a walker before entering); not framed at this sample.
            visible_height = depth * SENSOR_HEIGHT_MM / camera.lens_mm
            top = point.head_z + overlay_extent_above_head(point, context.needs[point.actor_id], visible_height)
            worst = min(worst, project_point(camera, (point.x, point.y, top))[1])
    return worst


def _dolly_back(camera: CameraTransform, factor: float) -> CameraTransform:
    position, target = camera.position.as_tuple(), camera.target.as_tuple()
    moved = _add(target, _scale(_sub(position, target), factor))
    return _camera_transform(moved, target, camera.lens_mm)


def ensure_overlay_clearance(
    context: _ShotContext, start: CameraTransform, end: CameraTransform
) -> tuple[CameraTransform, CameraTransform]:
    """Pull both cameras back (same factor, so the move keeps its shape) until no overlay clips at any frame."""
    if context.shot.camera.preset == CameraPreset.OVER_THE_SHOULDER:
        return start, end  # The OTS search scores the overlay itself; dollying would break the foreground band.
    for _ in range(CLEARANCE_MAX_STEPS):
        clearance = overlay_top_clearance(context, start, end)
        if clearance is None or clearance >= OVERLAY_TOP_MARGIN - 1e-3:
            break
        start, end = _dolly_back(start, CLEARANCE_DOLLY_STEP), _dolly_back(end, CLEARANCE_DOLLY_STEP)
    return start, end


def subject_head_point(
    shot: ShotSpec,
    actor_transforms: dict[str, tuple[Transform, Transform]],
    characters: dict[str, CharacterSpec],
    *,
    at_end: bool,
) -> Vec3 | None:
    """World-space head center of the shot's camera subject (useful for tests and QA)."""
    points = _actor_points(shot, actor_transforms, characters, at_end=at_end)
    subject_id = _choose_subject(shot, points)
    if subject_id is None:
        return None
    point = points[subject_id]
    return (point.x, point.y, point.head_z)
