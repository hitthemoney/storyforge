"""Keyframed animation clips for StoryForge characters (runs inside Blender).

Every clip is a continuous pose function sampled every couple of frames and keyed with Bezier
interpolation. A pose is a flat ``{"part.channel": value}`` dict (rotations in degrees, body
offsets in Blender units) layered as: rest posture + clip + secondary motion (breathing, sway).
A small ground solver then sets the body height so the lowest shoe/leg/pelvis point touches the
floor, which keeps walks, crouches, sits and falls planted without floor intersections.

Only the standard library, ``bpy`` and ``mathutils`` are used.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .common import CharacterRig, ease_in_out

Pose = dict[str, float]

ROTATION_PARTS = (
    "body",
    "torso",
    "head",
    "arm_l",
    "arm_r",
    "forearm_l",
    "forearm_r",
    "leg_l",
    "leg_r",
    "shin_l",
    "shin_r",
    "foot_l",
    "foot_r",
)

CLIPS = (
    "idle",
    "breathe",
    "walk",
    "run",
    "turn",
    "look_left",
    "look_right",
    "point",
    "wave",
    "surprise",
    "afraid",
    "angry",
    "sad",
    "cry",
    "recoil",
    "fall",
    "sit",
    "stand",
    "hug",
    "reach",
    "celebrate",
)

LOCOMOTION = ("walk", "run")
SAMPLE_STEP_FRAMES = 2
PRE_WALK_THRESHOLD_M = 0.3


# ---------------------------------------------------------------------------
# Small math helpers
# ---------------------------------------------------------------------------


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _ramp(t: float, start: float, end: float) -> float:
    """Smooth 0..1 transition between ``start`` and ``end`` (seconds or fractions)."""
    if end <= start:
        return 1.0 if t >= end else 0.0
    return ease_in_out((t - start) / (end - start))


def _back_out(t: float, start: float, end: float, overshoot: float = 1.6) -> float:
    """Ease-out with overshoot (anticipation/follow-through feel)."""
    if end <= start:
        return 1.0 if t >= end else 0.0
    x = _clamp((t - start) / (end - start)) - 1.0
    return 1.0 + (overshoot + 1.0) * x**3 + overshoot * x**2


def _wrap_degrees(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def _rotation_toward(from_xy: tuple[float, float], to_xy: tuple[float, float]) -> float:
    dx = to_xy[0] - from_xy[0]
    dy = to_xy[1] - from_xy[1]
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return 0.0
    return math.degrees(math.atan2(dx, -dy))


def _add(pose: Pose, key: str, value: float) -> None:
    pose[key] = pose.get(key, 0.0) + value


def _mix(first: Pose, second: Pose, weight: float) -> Pose:
    keys = set(first) | set(second)
    return {key: first.get(key, 0.0) * (1.0 - weight) + second.get(key, 0.0) * weight for key in keys}


def _combine(*poses: Pose) -> Pose:
    result: Pose = {}
    for pose in poses:
        for key, value in pose.items():
            if key == "_plant":
                result[key] = value
            else:
                result[key] = result.get(key, 0.0) + value
    return result


def _scaled(pose: Pose, factor: float) -> Pose:
    return {key: (value if key == "_plant" else value * factor) for key, value in pose.items()}


def _crouch(angle: float) -> Pose:
    """Symmetric knee bend: thighs forward, shins back (feet stay under the hips)."""
    return {
        "leg_l.rx": -angle,
        "leg_r.rx": -angle,
        "shin_l.rx": 2.0 * angle,
        "shin_r.rx": 2.0 * angle,
    }


def _arms(pose: Pose, **channels: float) -> Pose:
    """Mirror helper: ``rx``/``fx`` apply to both arms; ``ry`` raises both outward; ``rz`` turns inward."""
    rx = channels.get("rx", 0.0)
    ry = channels.get("ry", 0.0)
    rz = channels.get("rz", 0.0)
    fx = channels.get("fx", 0.0)
    fy = channels.get("fy", 0.0)
    _add(pose, "arm_l.rx", rx)
    _add(pose, "arm_r.rx", rx)
    _add(pose, "arm_l.ry", ry)
    _add(pose, "arm_r.ry", -ry)
    _add(pose, "arm_l.rz", rz)
    _add(pose, "arm_r.rz", -rz)
    _add(pose, "forearm_l.rx", fx)
    _add(pose, "forearm_r.rx", fx)
    _add(pose, "forearm_l.ry", -fy)
    _add(pose, "forearm_r.ry", fy)
    return pose


# ---------------------------------------------------------------------------
# Clip context
# ---------------------------------------------------------------------------


@dataclass
class ClipContext:
    dims: dict[str, float]
    fps: int
    duration: float
    amp: float
    intensity: float
    phase: float
    seat_height: float | None
    build: str
    back_extent: float = 0.0
    turn_duration: float = 0.0
    turn_degrees: float = 0.0
    glances: list[tuple[float, float]] = field(default_factory=list)
    sample_index: int = 0

    @property
    def tremble_sign(self) -> float:
        return 1.0 if self.sample_index % 2 == 0 else -1.0


def _rest_pose(build: str) -> Pose:
    pose: Pose = {"_plant": 1.0}
    _arms(pose, ry=4.0, fx=-6.0)
    _add(pose, "leg_l.ry", 1.5)
    _add(pose, "leg_r.ry", -1.5)
    if build == "elder":
        _add(pose, "torso.rx", 7.0)
        _add(pose, "head.rx", -5.0)
        pose.update(_combine(pose, _crouch(3.0)))
    elif build == "child":
        _arms(pose, ry=2.0)
    return pose


def _secondary(ctx: ClipContext, t: float, strength: float = 1.0) -> Pose:
    """Breathing, weight sway and micro head motion so no pose ever looks frozen."""
    breath = math.sin(2.0 * math.pi * t / 3.4 + ctx.phase)
    sway = math.sin(2.0 * math.pi * t / 5.3 + ctx.phase * 1.7)
    drift = math.sin(2.0 * math.pi * t / 7.1 + ctx.phase * 0.6)
    pose: Pose = {
        "torso.rx": -0.9 * breath * strength,
        "head.rx": 0.6 * breath * strength + 0.8 * drift * strength,
        "body.ry": 1.0 * sway * strength,
        "torso.ry": -0.7 * sway * strength,
        "head.rz": 2.0 * drift * strength,
        "body.x": 0.008 * sway * strength,
    }
    _arms(pose, ry=1.2 * breath * strength, rx=0.8 * sway * strength)
    return pose


def _glance_yaw(ctx: ClipContext, t: float) -> float:
    """Occasional idle head glances (pre-scheduled per clip from the seeded rng)."""
    yaw = 0.0
    previous = 0.0
    for start, target in ctx.glances:
        if t < start:
            break
        yaw = previous + (target - previous) * _ramp(t, start, start + 0.35)
        previous = target
    return yaw


# ---------------------------------------------------------------------------
# Clip pose functions: (ctx, t seconds since clip start) -> pose offsets
# ---------------------------------------------------------------------------


def _clip_idle(ctx: ClipContext, t: float) -> Pose:
    pose = _secondary(ctx, t, 1.3)
    _add(pose, "head.rz", _glance_yaw(ctx, t))
    shift = math.sin(2.0 * math.pi * t / 6.0 + ctx.phase)
    _add(pose, "body.rz", 2.0 * shift)
    _add(pose, "leg_l.rx", 2.0 * shift)
    _add(pose, "leg_r.rx", -2.0 * shift)
    return pose


def _clip_breathe(ctx: ClipContext, t: float) -> Pose:
    breath = 0.5 - 0.5 * math.cos(2.0 * math.pi * t / 3.0 + ctx.phase)
    pose = _secondary(ctx, t, 0.6)
    _add(pose, "torso.rx", -4.0 * breath * ctx.amp)
    _add(pose, "head.rx", -4.0 * breath * ctx.amp)
    _arms(pose, ry=4.0 * breath * ctx.amp, rx=2.0 * breath)
    _add(pose, "_lift", 0.012 * breath * ctx.amp)
    return pose


def _clip_turn(ctx: ClipContext, t: float) -> Pose:
    pose = _secondary(ctx, t, 0.8)
    if ctx.turn_duration <= 0.0:
        return pose
    progress = _clamp(t / ctx.turn_duration)
    steps = max(2, round(abs(ctx.turn_degrees) / 45.0))
    envelope = math.sin(math.pi * progress)
    step_phase = progress * steps
    lift = abs(math.sin(math.pi * step_phase)) * envelope
    if int(step_phase) % 2 == 0:
        _add(pose, "leg_l.rx", -14.0 * lift)
        _add(pose, "shin_l.rx", 32.0 * lift)
    else:
        _add(pose, "leg_r.rx", -14.0 * lift)
        _add(pose, "shin_r.rx", 32.0 * lift)
    direction = 1.0 if ctx.turn_degrees >= 0 else -1.0
    # The head leads the turn, the torso follows.
    _add(pose, "head.rz", 18.0 * direction * envelope * ctx.amp)
    _add(pose, "torso.rz", 6.0 * direction * envelope)
    _add(pose, "torso.rx", 3.0 * envelope)
    _arms(pose, ry=6.0 * envelope)
    return pose


def _clip_look(direction: float) -> Callable[[ClipContext, float], Pose]:
    def clip(ctx: ClipContext, t: float) -> Pose:
        pose = _secondary(ctx, t, 0.9)
        anticipation = _ramp(t, 0.0, 0.12) * (1.0 - _ramp(t, 0.12, 0.22))
        turn = _back_out(t, 0.12, 0.42)
        settle = math.sin(2.0 * math.pi * t / 2.6 + ctx.phase) * _ramp(t, 0.5, 1.0)
        # Keep the face readable to a camera in front: head ~45 deg plus a little torso twist.
        yaw = (46.0 * ctx.amp * turn - 6.0 * anticipation + 4.0 * settle) * direction
        _add(pose, "head.rz", yaw)
        _add(pose, "torso.rz", 12.0 * ctx.amp * _ramp(t, 0.2, 0.6) * direction)
        _add(pose, "head.ry", -5.0 * turn * direction)
        _add(pose, "head.rx", -3.0 * turn)
        _add(pose, "body.rz", 5.0 * _ramp(t, 0.25, 0.7) * direction)
        _add(pose, "torso.rx", -2.0 * turn)
        return pose

    return clip


def _clip_point(ctx: ClipContext, t: float) -> Pose:
    pose = _secondary(ctx, t, 0.8)
    wind = _ramp(t, 0.0, 0.16) * (1.0 - _ramp(t, 0.16, 0.3))
    reach = _back_out(t, 0.16, 0.44)
    pump_window = _ramp(t, 0.6, 0.8)
    pump = math.sin(2.0 * math.pi * (t - 0.6) / 0.7) * pump_window * math.exp(-max(0.0, t - 0.6) * 0.8)
    _add(pose, "arm_r.rx", 22.0 * wind - (88.0 + 4.0 * ctx.amp) * reach + 6.0 * pump)
    _add(pose, "arm_r.rz", 6.0 * reach)
    _add(pose, "arm_r.ry", 6.0 * reach)
    _add(pose, "forearm_r.rx", 6.0 * reach)
    _add(pose, "arm_l.rx", 10.0 * reach)
    _add(pose, "arm_l.ry", 6.0 * reach)
    _add(pose, "torso.rx", 6.0 * ctx.amp * reach - 3.0 * wind)
    _add(pose, "torso.rz", 8.0 * reach)
    _add(pose, "head.rz", -6.0 * reach)
    _add(pose, "head.rx", -2.0 * reach)
    _add(pose, "leg_r.rx", -8.0 * reach)
    _add(pose, "leg_l.rx", 5.0 * reach)
    return pose


def _clip_wave(ctx: ClipContext, t: float) -> Pose:
    pose = _secondary(ctx, t, 0.8)
    lower_start = ctx.duration * 0.86 if ctx.duration > 2.6 else ctx.duration + 1.0
    raise_amount = _back_out(t, 0.05, 0.38) * (1.0 - _ramp(t, lower_start, lower_start + 0.35))
    waving = _ramp(t, 0.3, 0.45) * raise_amount
    swing = math.sin(2.0 * math.pi * 2.3 * (t - 0.3))
    _add(pose, "arm_r.ry", -(140.0 + 10.0 * ctx.amp) * raise_amount)
    _add(pose, "arm_r.rx", -12.0 * raise_amount)
    _add(pose, "forearm_r.ry", (8.0 + 30.0 * ctx.amp * swing) * waving)
    _add(pose, "forearm_r.rx", -10.0 * raise_amount)
    _add(pose, "torso.ry", -4.0 * raise_amount + 1.5 * swing * waving)
    _add(pose, "head.ry", 7.0 * raise_amount)
    _add(pose, "head.rx", -3.0 * raise_amount)
    _add(pose, "_lift", 0.01 * abs(swing) * waving)
    return pose


def _clip_surprise(ctx: ClipContext, t: float) -> Pose:
    pose = _secondary(ctx, t, 0.7)
    dip = _ramp(t, 0.0, 0.08) * (1.0 - _ramp(t, 0.08, 0.16))
    jolt = _back_out(t, 0.1, 0.32, 2.2)
    settle = _ramp(t, 0.5, 1.0)
    hop = math.sin(math.pi * _clamp((t - 0.1) / 0.28)) if 0.1 <= t <= 0.38 else 0.0
    pose = _combine(pose, _crouch(10.0 * dip + 6.0 * jolt))
    _add(pose, "_lift", 0.07 * ctx.amp * hop)
    _add(pose, "body.y", 0.07 * ctx.amp * jolt)
    _add(pose, "torso.rx", -12.0 * ctx.amp * jolt + 5.0 * settle + 4.0 * dip)
    _add(pose, "head.rx", -10.0 * jolt + 4.0 * settle)
    ry = 62.0 * jolt - 18.0 * settle
    _arms(pose, ry=ry * ctx.amp, rx=-38.0 * jolt + 6.0 * settle, fx=-55.0 * jolt - 10.0 * settle)
    _add(pose, "arm_l.rx", 1.2 * ctx.tremble_sign * settle)
    _add(pose, "arm_r.rx", -1.2 * ctx.tremble_sign * settle)
    return pose


def _clip_afraid(ctx: ClipContext, t: float) -> Pose:
    pose = _secondary(ctx, t, 0.4)
    flinch = _ramp(t, 0.0, 0.15) * (1.0 - _ramp(t, 0.15, 0.4))
    cower = _ramp(t, 0.12, 0.55)
    tremble = ctx.tremble_sign * cower
    pose = _combine(pose, _crouch(24.0 * ctx.amp * cower))
    _add(pose, "torso.rx", 16.0 * cower - 10.0 * flinch + 0.8 * tremble)
    _add(pose, "head.rx", 8.0 * cower - 6.0 * flinch)
    _add(pose, "head.rz", 14.0 * math.sin(2.0 * math.pi * t / 2.8 + ctx.phase) * _ramp(t, 0.8, 1.4))
    _add(pose, "body.y", 0.05 * (cower + flinch))
    _arms(pose, rx=-100.0 * cower, rz=26.0 * cower, ry=10.0 * cower + 30.0 * flinch, fx=-70.0 * cower)
    _add(pose, "arm_l.rx", 1.5 * tremble)
    _add(pose, "arm_r.rx", -1.5 * tremble)
    _add(pose, "torso.rz", 1.0 * tremble)
    return pose


def _clip_angry(ctx: ClipContext, t: float) -> Pose:
    pose = _secondary(ctx, t, 0.6)
    tense = _back_out(t, 0.0, 0.3)
    stomp_up = _ramp(t, 0.2, 0.42) * (1.0 - _ramp(t, 0.42, 0.52))
    stomp_hit = _ramp(t, 0.44, 0.5) * (1.0 - _ramp(t, 0.5, 0.75))
    shake = math.sin(2.0 * math.pi * 3.2 * t) * _ramp(t, 0.55, 0.8)
    huff = math.sin(2.0 * math.pi * 1.1 * t + ctx.phase)
    _add(pose, "torso.rx", 9.0 * tense * ctx.amp + 2.0 * huff + 5.0 * stomp_hit)
    _add(pose, "head.rx", 7.0 * tense - 2.0 * huff)
    _add(pose, "leg_r.rx", -32.0 * stomp_up)
    _add(pose, "shin_r.rx", 50.0 * stomp_up)
    pose = _combine(pose, _crouch(9.0 * stomp_hit))
    _arms(pose, ry=20.0 * tense, rx=-22.0 * tense + 8.0 * shake, fx=-72.0 * tense + 10.0 * shake)
    _add(pose, "arm_l.rx", 3.0 * shake)
    _add(pose, "arm_r.rx", -3.0 * shake)
    return pose


def _clip_sad(ctx: ClipContext, t: float) -> Pose:
    pose = _secondary(ctx, t, 0.5)
    slump = _ramp(t, 0.0, 0.9)
    sigh_time = min(1.2, ctx.duration * 0.4)
    sigh = math.sin(math.pi * _clamp((t - sigh_time) / 0.9)) if t >= sigh_time else 0.0
    sway = math.sin(2.0 * math.pi * t / 4.2 + ctx.phase)
    _add(pose, "torso.rx", 14.0 * slump * ctx.amp - 5.0 * sigh)
    _add(pose, "head.rx", 22.0 * slump * ctx.amp - 4.0 * sigh)
    _add(pose, "body.ry", 1.5 * sway * slump)
    _add(pose, "head.ry", 4.0 * slump)
    _arms(pose, ry=-3.0 * slump, rx=5.0 * slump, fx=-4.0 * slump)
    pose = _combine(pose, _crouch(5.0 * slump))
    return pose


def _clip_cry(ctx: ClipContext, t: float) -> Pose:
    pose = _secondary(ctx, t, 0.4)
    hands = _ramp(t, 0.05, 0.55)
    sob = abs(math.sin(2.0 * math.pi * 1.7 * t)) * _ramp(t, 0.4, 0.7)
    wobble = math.sin(2.0 * math.pi * 1.7 * t)
    # A light forward lean only: a deep bow hides the tearful face behind the hair in close-ups.
    _add(pose, "head.rx", 8.0 * hands + 2.5 * sob)
    _add(pose, "head.ry", 2.0 * wobble * hands)
    _add(pose, "torso.rx", 6.0 * hands * ctx.amp + 2.0 * sob)
    _arms(pose, rx=-58.0 * hands - 3.0 * sob, rz=12.0 * hands, ry=8.0 * hands, fx=-100.0 * hands)
    _add(pose, "_lift", 0.012 * sob)
    pose = _combine(pose, _crouch(6.0 * hands))
    return pose


def _clip_recoil(ctx: ClipContext, t: float) -> Pose:
    pose = _secondary(ctx, t, 0.6)
    jerk = _back_out(t, 0.02, 0.22, 2.0)
    recover = _ramp(t, 0.55, 1.3)
    hit = jerk * (1.0 - 0.55 * recover)
    _add(pose, "torso.rx", -22.0 * ctx.amp * hit)
    _add(pose, "head.rx", -12.0 * hit + 2.0 * recover)
    _add(pose, "body.y", 0.13 * ctx.amp * jerk)
    _add(pose, "leg_r.rx", 16.0 * hit)
    _add(pose, "leg_l.rx", -6.0 * hit)
    _arms(pose, rx=-58.0 * hit, ry=22.0 * hit, fx=-48.0 * hit)
    pose = _combine(pose, _crouch(8.0 * hit))
    return pose


def _fallen_pose(ctx: ClipContext) -> Pose:
    pose: Pose = {
        "body.rx": -62.0,
        "leg_l.rx": -24.0,
        "leg_r.rx": -20.0,
        "shin_l.rx": 8.0,
        "shin_r.rx": 4.0,
        "head.rx": 32.0,
        "_plant": 0.0,
    }
    _arms(pose, rx=128.0, ry=30.0, fx=-6.0)
    return pose


def _clip_fall(ctx: ClipContext, t: float) -> Pose:
    stumble = _ramp(t, 0.0, 0.2) * (1.0 - _ramp(t, 0.2, 0.45))
    fall = _ramp(t, 0.18, 0.72)
    bounce = math.sin(math.pi * _clamp((t - 0.72) / 0.22)) if 0.72 <= t <= 0.94 else 0.0
    rest = _secondary(ctx, t, 0.6 * (1.0 - fall))
    pose = _combine(rest, _scaled(_fallen_pose(ctx), fall))
    pose["_plant"] = 1.0 - fall
    _add(pose, "torso.rx", 12.0 * stumble)
    _arms(pose, ry=60.0 * stumble * ctx.amp, rx=-30.0 * stumble, fx=-30.0 * stumble)
    _add(pose, "body.y", -0.04 * stumble + 0.12 * fall)
    _add(pose, "_lift", 0.03 * bounce + 0.42 * ctx.back_extent * fall)
    breath = math.sin(2.0 * math.pi * t / 1.6) * _ramp(t, 0.9, 1.3)
    _add(pose, "torso.rx", 2.5 * breath)
    _add(pose, "head.rx", 2.0 * breath)
    return pose


def _seated_pose(ctx: ClipContext) -> Pose:
    if ctx.seat_height is not None and ctx.seat_height > 0.15:
        pose: Pose = {"leg_l.rx": -86.0, "leg_r.rx": -86.0, "shin_l.rx": 86.0, "shin_r.rx": 86.0, "torso.rx": -3.0}
        _arms(pose, rx=-32.0, rz=8.0, fx=-30.0)
        return pose
    pose = {
        "leg_l.rx": -106.0,
        "leg_r.rx": -106.0,
        "shin_l.rx": 64.0,
        "shin_r.rx": 64.0,
        "leg_l.ry": 4.0,
        "leg_r.ry": -4.0,
        "torso.rx": 4.0,
    }
    _arms(pose, rx=-52.0, rz=10.0, ry=4.0, fx=-34.0)
    return pose


def _squat_pose() -> Pose:
    pose = _crouch(58.0)
    _add(pose, "torso.rx", 26.0)
    _add(pose, "head.rx", -10.0)
    _arms(pose, rx=-42.0, fx=-20.0)
    return pose


def _clip_sit(ctx: ClipContext, t: float) -> Pose:
    look_down = _ramp(t, 0.0, 0.25) * (1.0 - _ramp(t, 0.6, 1.0))
    descend = _ramp(t, 0.2, 0.6)
    settle = _ramp(t, 0.55, 1.05)
    seated_breath = _secondary(ctx, t, 0.7 * settle + 0.3)
    pose = _mix(_scaled(_squat_pose(), descend), _seated_pose(ctx), settle)
    pose = _combine(pose, seated_breath)
    _add(pose, "head.rx", 10.0 * look_down)
    _add(pose, "body.y", 0.08 * descend)
    pose["_plant"] = 1.0
    return pose


def _clip_stand(ctx: ClipContext, t: float) -> Pose:
    lean = _ramp(t, 0.0, 0.3)
    rise = _ramp(t, 0.25, 0.9)
    seated = _seated_pose(ctx)
    squat = _squat_pose()
    if rise <= 0.0:
        pose = _mix(seated, squat, 0.35 * lean)
    else:
        pose = _mix(_mix(seated, squat, 0.35), _scaled(squat, 1.0 - rise), rise)
    pose = _combine(pose, _secondary(ctx, t, 0.6 + 0.4 * rise))
    overshoot = math.sin(math.pi * _clamp((t - 0.85) / 0.3)) if 0.85 <= t <= 1.15 else 0.0
    _add(pose, "torso.rx", -3.0 * overshoot)
    _add(pose, "body.y", 0.08 * (1.0 - rise))
    pose["_plant"] = 1.0
    return pose


def _clip_hug(ctx: ClipContext, t: float) -> Pose:
    pose = _secondary(ctx, t, 0.6)
    open_arms = _ramp(t, 0.0, 0.22) * (1.0 - _ramp(t, 0.22, 0.55))
    wrap = _back_out(t, 0.22, 0.6, 1.2)
    squeeze = math.sin(2.0 * math.pi * t / 1.8 + ctx.phase) * _ramp(t, 0.6, 0.9)
    _arms(
        pose,
        rx=-45.0 * open_arms - 80.0 * wrap,
        ry=55.0 * open_arms,
        rz=30.0 * wrap + 2.0 * squeeze,
        fy=-55.0 * wrap - 4.0 * squeeze,
    )
    _add(pose, "torso.rx", 8.0 * wrap + 1.5 * squeeze)
    _add(pose, "head.ry", 10.0 * wrap)
    _add(pose, "head.rz", 14.0 * wrap)
    _add(pose, "head.rx", 4.0 * wrap)
    _add(pose, "body.rz", 3.0 * squeeze)
    _add(pose, "body.y", -0.05 * wrap)
    return pose


def _clip_reach(ctx: ClipContext, t: float) -> Pose:
    pose = _secondary(ctx, t, 0.5)
    wind = _ramp(t, 0.0, 0.22) * (1.0 - _ramp(t, 0.22, 0.42))
    reach = _back_out(t, 0.22, 0.6, 1.0)
    strain = math.sin(2.0 * math.pi * 4.0 * t) * _ramp(t, 0.6, 0.9)
    pose = _combine(pose, _crouch(10.0 * wind))
    _add(pose, "arm_r.rx", 18.0 * wind - (92.0 + 14.0 * ctx.amp) * reach + 2.5 * strain)
    _add(pose, "arm_r.rz", 10.0 * reach)
    _add(pose, "forearm_r.rx", -5.0 * reach)
    _add(pose, "arm_l.rx", 20.0 * reach)
    _add(pose, "arm_l.ry", 12.0 * reach)
    _add(pose, "torso.rx", -6.0 * reach + 4.0 * wind)
    _add(pose, "torso.ry", -4.0 * reach)
    _add(pose, "head.rx", -8.0 * reach)
    _add(pose, "head.rz", -8.0 * reach)
    _add(pose, "foot_l.rx", 22.0 * reach)
    _add(pose, "foot_r.rx", 22.0 * reach)
    return pose


def _clip_celebrate(ctx: ClipContext, t: float) -> Pose:
    pose = _secondary(ctx, t, 0.4)
    period = 0.62
    jumps = 3 if ctx.duration > 2.4 else 2
    cycle = t / period
    raise_arms = _back_out(t, 0.0, 0.3)
    pump = math.sin(2.0 * math.pi * t / (period / 2.0))
    if cycle < jumps:
        local = cycle - math.floor(cycle)
        crouch = math.sin(math.pi * _clamp(local / 0.22)) if local < 0.22 else 0.0
        landing = math.sin(math.pi * _clamp((local - 0.78) / 0.22)) if local > 0.78 else 0.0
        air = math.sin(math.pi * _clamp((local - 0.22) / 0.56)) if 0.22 <= local <= 0.78 else 0.0
        pose = _combine(pose, _crouch(26.0 * (crouch + landing) * ctx.amp))
        _add(pose, "_lift", 0.17 * ctx.amp * air * (ctx.dims["height"] / 1.9))
        _add(pose, "shin_l.rx", 24.0 * air)
        _add(pose, "shin_r.rx", 24.0 * air)
        _add(pose, "leg_l.rx", -10.0 * air)
        _add(pose, "leg_r.rx", -10.0 * air)
    else:
        bounce = abs(math.sin(2.0 * math.pi * t / period))
        pose = _combine(pose, _crouch(8.0 * bounce))
    _arms(pose, ry=150.0 * raise_arms + 8.0 * pump, rx=-8.0 * raise_arms, fy=-12.0 * pump * raise_arms)
    _add(pose, "head.rx", -10.0 * raise_arms)
    _add(pose, "torso.rx", -4.0 * raise_arms)
    return pose


CLIP_FUNCTIONS: dict[str, Callable[[ClipContext, float], Pose]] = {
    "idle": _clip_idle,
    "breathe": _clip_breathe,
    "turn": _clip_turn,
    "look_left": _clip_look(-1.0),
    "look_right": _clip_look(1.0),
    "point": _clip_point,
    "wave": _clip_wave,
    "surprise": _clip_surprise,
    "afraid": _clip_afraid,
    "angry": _clip_angry,
    "sad": _clip_sad,
    "cry": _clip_cry,
    "recoil": _clip_recoil,
    "fall": _clip_fall,
    "sit": _clip_sit,
    "stand": _clip_stand,
    "hug": _clip_hug,
    "reach": _clip_reach,
    "celebrate": _clip_celebrate,
}


# ---------------------------------------------------------------------------
# Locomotion
# ---------------------------------------------------------------------------


@dataclass
class WalkPlan:
    kind: str
    frame_start: int
    frame_end: int
    start_xy: tuple[float, float]
    end_xy: tuple[float, float]
    start_z: float
    end_z: float
    start_rot: float
    heading: float
    end_rot: float
    distance: float
    step_length: float
    amplitude: float
    turn_in_frames: int
    turn_out_frames: int


def _travel_fraction(u: float, accel: float = 0.14) -> float:
    """Trapezoidal velocity profile: ease in over ``accel``, cruise, ease out over ``accel``."""
    u = _clamp(u)
    cruise = 1.0 - 2.0 * accel
    total = cruise + accel
    if u < accel:
        return (u * u / (2.0 * accel)) / total
    if u > 1.0 - accel:
        remaining = 1.0 - u
        return 1.0 - (remaining * remaining / (2.0 * accel)) / total
    return (accel / 2.0 + (u - accel)) / total


def _plan_walk(
    kind: str,
    frame_start: int,
    frame_limit: int,
    start: tuple[float, float, float, float],
    end: tuple[float, float, float, float],
    dims: dict[str, float],
    intensity: float,
    fps: int,
    max_fraction: float = 1.0,
) -> WalkPlan:
    leg = dims["leg_length"]
    scale = dims["height"] / 1.9
    distance = math.hypot(end[0] - start[0], end[1] - start[1])
    nominal_amplitude = 24.0 if kind == "walk" else 36.0
    nominal_step = 2.0 * leg * math.sin(math.radians(nominal_amplitude))
    cadence = (1.9 if kind == "walk" else 3.0) * (0.85 + 0.3 * intensity) / max(0.75, scale**0.5)
    if kind == "run":
        nominal_step *= 1.35
    half_cycles = max(2, round(distance / max(nominal_step, 0.05)))
    step_length = distance / half_cycles if distance > 0.05 else nominal_step * 0.25
    stride_for_amplitude = step_length / (1.35 if kind == "run" else 1.0)
    amplitude = math.degrees(math.asin(_clamp(stride_for_amplitude / (2.0 * leg), 0.0, 0.62)))
    amplitude = max(amplitude, 10.0 if distance > 0.05 else 7.0)
    if distance <= 0.05:
        half_cycles = max(2, round(1.8 * (frame_limit - frame_start) / fps))
    heading = _rotation_toward((start[0], start[1]), (end[0], end[1])) if distance > 0.05 else end[3]
    heading = start[3] + _wrap_degrees(heading - start[3])
    end_rot = heading + _wrap_degrees(end[3] - heading)
    turn_in = round(fps * (0.18 + 0.25 * abs(heading - start[3]) / 180.0))
    turn_out = round(fps * (0.2 + 0.25 * abs(end_rot - heading) / 180.0)) if abs(end_rot - heading) > 1.0 else 0
    natural_frames = round(half_cycles / cadence * fps) + 2
    available = max(4, int((frame_limit - frame_start) * max_fraction) - turn_out)
    travel_frames = min(natural_frames, available) if distance > 0.05 else max(4, frame_limit - frame_start - turn_out)
    walk_end = frame_start + travel_frames
    return WalkPlan(
        kind=kind,
        frame_start=frame_start,
        frame_end=walk_end,
        start_xy=(start[0], start[1]),
        end_xy=(end[0], end[1]),
        start_z=start[2],
        end_z=end[2],
        start_rot=start[3],
        heading=heading,
        end_rot=end_rot,
        distance=distance,
        step_length=max(step_length, 1e-4),
        amplitude=amplitude,
        turn_in_frames=max(1, turn_in),
        turn_out_frames=turn_out,
    )


def _walk_root(plan: WalkPlan, frame: float) -> tuple[float, float, float, float]:
    span = max(1, plan.frame_end - plan.frame_start)
    u = _clamp((frame - plan.frame_start) / span)
    travel = _travel_fraction(u) if plan.distance > 0.05 else 0.0
    x = plan.start_xy[0] + (plan.end_xy[0] - plan.start_xy[0]) * travel
    y = plan.start_xy[1] + (plan.end_xy[1] - plan.start_xy[1]) * travel
    z = plan.start_z + (plan.end_z - plan.start_z) * travel
    if plan.distance <= 0.05:
        rotation = plan.start_rot + (plan.end_rot - plan.start_rot) * _ramp(frame, plan.frame_start, plan.frame_end)
    elif frame <= plan.frame_end:
        rotation = plan.start_rot + (plan.heading - plan.start_rot) * _ramp(
            frame, plan.frame_start, plan.frame_start + plan.turn_in_frames
        )
    else:
        rotation = plan.heading + (plan.end_rot - plan.heading) * _ramp(
            frame, plan.frame_end, plan.frame_end + plan.turn_out_frames
        )
    return (x, y, z, rotation)


def _walk_pose(plan: WalkPlan, ctx: ClipContext, frame: float) -> Pose:
    span = max(1, plan.frame_end - plan.frame_start)
    u = _clamp((frame - plan.frame_start) / span)
    if plan.distance > 0.05:
        traveled = _travel_fraction(u) * plan.distance
        half_cycles = traveled / plan.step_length
        envelope = min(1.0, _ramp(u, 0.0, 0.16) * 1.15) * (1.0 - _ramp(u, 0.86, 1.0))
    else:
        half_cycles = u * max(2, round(1.8 * span / ctx.fps))
        envelope = math.sin(math.pi * u) ** 0.5
    phase = 2.0 * math.pi * half_cycles / 2.0
    running = plan.kind == "run"
    amplitude = plan.amplitude * envelope
    knee = (88.0 if running else 38.0) * envelope
    swing = math.sin(phase)
    pose: Pose = {"_plant": 0.0}
    _add(pose, "leg_l.rx", -amplitude * swing)
    _add(pose, "leg_r.rx", amplitude * swing)
    _add(pose, "shin_l.rx", knee * max(0.0, math.cos(phase)) ** 1.4)
    _add(pose, "shin_r.rx", knee * max(0.0, -math.cos(phase)) ** 1.4)
    if running:
        _add(pose, "shin_l.rx", 18.0 * envelope)
        _add(pose, "shin_r.rx", 18.0 * envelope)
        _add(pose, "_lift", 0.035 * envelope * abs(math.sin(2.0 * phase)) * ctx.dims["height"] / 1.9)
    arm_amplitude = amplitude * (1.6 if running else 1.15)
    _add(pose, "arm_l.rx", arm_amplitude * swing)
    _add(pose, "arm_r.rx", -arm_amplitude * swing)
    _arms(pose, fx=(-75.0 if running else -14.0) * envelope, ry=2.0 * envelope)
    _add(pose, "torso.rx", (13.0 if running else 3.5) * envelope)
    _add(pose, "torso.rz", -4.0 * swing * envelope)
    _add(pose, "head.rz", 3.0 * swing * envelope)
    _add(pose, "head.rx", (-8.0 if running else -1.5) * envelope)
    _add(pose, "body.ry", 2.0 * math.cos(phase) * envelope * (0.0 if running else 1.0))
    pose["_walk_plant"] = 1.0
    return pose


# ---------------------------------------------------------------------------
# Ground solver and keying
# ---------------------------------------------------------------------------


def _lowest_point(pose: Pose, dims: dict[str, float]) -> float:
    """Lowest z of legs, shoes and pelvis relative to the hip joint (sagittal-plane approximation)."""
    body_rx = math.radians(pose.get("body.rx", 0.0))
    thigh = dims["thigh"]
    shin = dims["shin"]
    foot_h = dims["foot_height"]
    toe = dims["toe"]
    depth = dims["leg_depth"]
    lowest = 0.0

    def rotate(y: float, z: float, angle: float) -> tuple[float, float]:
        return (y * math.cos(angle) - z * math.sin(angle), y * math.sin(angle) + z * math.cos(angle))

    for corner_y, corner_z in ((-depth / 2, -0.14), (depth / 2, -0.14), (-depth / 2, 0.02), (depth / 2, 0.02)):
        lowest = min(lowest, rotate(corner_y, corner_z, body_rx)[1])
    for side in ("l", "r"):
        spread = math.cos(math.radians(pose.get(f"leg_{side}.ry", 0.0)))
        theta1 = body_rx + math.radians(pose.get(f"leg_{side}.rx", 0.0))
        theta2 = theta1 + math.radians(pose.get(f"shin_{side}.rx", 0.0))
        theta3 = theta2 + math.radians(pose.get(f"foot_{side}.rx", 0.0))
        knee = (thigh * math.sin(theta1), -thigh * math.cos(theta1) * spread)
        ankle = (knee[0] + shin * math.sin(theta2), knee[1] - shin * math.cos(theta2) * spread)
        for angle, origin, length in ((theta1, (0.0, 0.0), thigh), (theta2, knee, shin)):
            end_z = origin[1] - length * math.cos(angle) * spread
            for z_point in (origin[1], end_z):
                lowest = min(lowest, z_point - abs(math.sin(angle)) * depth / 2.0 * 0.95)
        for corner_y in (-(depth / 2.0 + toe), depth / 2.0):
            for corner_z in (0.0, -foot_h):
                lowest = min(lowest, ankle[1] + rotate(corner_y, corner_z, theta3)[1])
    return lowest


def _finalize_pose(pose: Pose, dims: dict[str, float]) -> Pose:
    plant = pose.get("_plant", 1.0)
    walk_plant = pose.get("_walk_plant", 0.0)
    for side in ("l", "r"):
        world = pose.get("body.rx", 0.0) + pose.get(f"leg_{side}.rx", 0.0) + pose.get(f"shin_{side}.rx", 0.0)
        weight = max(plant, 0.85 * walk_plant)
        _add(pose, f"foot_{side}.rx", -world * weight)
    lowest = _lowest_point(pose, dims)
    pose["body.z"] = pose.get("body.z", 0.0) - dims["hip_z"] - lowest + pose.get("_lift", 0.0)
    return pose


def _rig_parts(rig: CharacterRig) -> dict[str, Any]:
    return {
        "body": rig.body,
        "torso": rig.torso,
        "head": rig.head,
        "arm_l": rig.arm_l,
        "arm_r": rig.arm_r,
        "forearm_l": rig.extras.get("forearm_l"),
        "forearm_r": rig.extras.get("forearm_r"),
        "leg_l": rig.leg_l,
        "leg_r": rig.leg_r,
        "shin_l": rig.extras.get("shin_l"),
        "shin_r": rig.extras.get("shin_r"),
        "foot_l": rig.extras.get("foot_l"),
        "foot_r": rig.extras.get("foot_r"),
    }


def _key_pose(rig: CharacterRig, parts: dict[str, Any], pose: Pose, frame: int) -> None:
    for part in ROTATION_PARTS:
        obj = parts.get(part)
        if obj is None:
            continue
        obj.rotation_euler = (
            math.radians(pose.get(f"{part}.rx", 0.0)),
            math.radians(pose.get(f"{part}.ry", 0.0)),
            math.radians(pose.get(f"{part}.rz", 0.0)),
        )
        obj.keyframe_insert("rotation_euler", frame=frame)
    rig.body.location = (pose.get("body.x", 0.0), pose.get("body.y", 0.0), rig.hip_z + pose.get("body.z", 0.0))
    rig.body.keyframe_insert("location", frame=frame)


def _key_root(rig: CharacterRig, root: tuple[float, float, float, float], frame: int) -> None:
    rig.root.location = (root[0], root[1], root[2])
    rig.root.rotation_euler = (0.0, 0.0, math.radians(root[3]))
    rig.root.keyframe_insert("location", frame=frame)
    rig.root.keyframe_insert("rotation_euler", frame=frame)
    rig.extras.setdefault("root_track", {})[frame] = root


def _transform_tuple(
    transform: dict[str, Any] | None, fallback: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    if not transform:
        return fallback
    return (
        float(transform.get("x", fallback[0])),
        float(transform.get("y", fallback[1])),
        float(transform.get("z", fallback[2])),
        float(transform.get("rotation_deg", fallback[3])),
    )


def _sample_frames(frame_start: int, frame_end: int, step: int = SAMPLE_STEP_FRAMES) -> list[int]:
    frames = list(range(frame_start, frame_end + 1, step))
    if not frames or frames[-1] != frame_end:
        frames.append(frame_end)
    return frames


def _make_glances(rng: Any, duration: float, amp: float) -> list[tuple[float, float]]:
    glances: list[tuple[float, float]] = []
    t = rng.uniform(0.8, 2.0)
    while t < duration - 0.4:
        target = rng.choice((-1.0, 1.0)) * rng.uniform(8.0, 18.0) * amp
        glances.append((t, target))
        hold = rng.uniform(0.8, 1.6)
        if t + hold < duration - 0.4:
            glances.append((t + hold, 0.0))
        t += hold + rng.uniform(1.2, 2.6)
    return glances


def apply_clip(
    rig: CharacterRig,
    clip: str,
    frame_start: int,
    frame_end: int,
    start: dict[str, Any],
    end: dict[str, Any],
    intensity: float,
    fps: int,
    rng: Any,
) -> None:
    """Keyframe ``clip`` on ``rig`` between ``frame_start`` and ``frame_end`` (inclusive).

    ``start``/``end`` are Transform dicts ``{x, y, z, rotation_deg}``. Walk/run move the root from start
    to end (turning toward the travel direction, then to the end rotation). Other clips keep the root at
    the start; if the end position is far away the actor first walks there, small offsets ease, and a
    rotation change turns in place. Unknown clip names play as ``idle``.
    """
    frame_start = int(frame_start)
    frame_end = max(int(frame_end), frame_start + 1)
    fps = max(1, int(fps))
    intensity = _clamp(float(intensity))
    clip_name = clip if clip in CLIP_FUNCTIONS or clip in LOCOMOTION else "idle"
    dims = rig.extras["dims"]
    origin = (float(rig.root.location.x), float(rig.root.location.y), float(rig.root.location.z), 0.0)
    start_t = _transform_tuple(start, origin)
    end_t = _transform_tuple(end, start_t)
    end_t = (end_t[0], end_t[1], end_t[2], start_t[3] + _wrap_degrees(end_t[3] - start_t[3]))
    duration = (frame_end - frame_start) / fps
    amp = 0.55 + 0.6 * intensity
    ctx = ClipContext(
        dims=dims,
        fps=fps,
        duration=duration,
        amp=amp,
        intensity=intensity,
        phase=rng.uniform(0.0, 2.0 * math.pi),
        seat_height=rig.extras.get("seat_height"),
        build=str(rig.extras.get("build", "adult")),
        back_extent=float(rig.extras.get("back_extent", 0.0)),
    )
    rest = _rest_pose(ctx.build)
    parts = _rig_parts(rig)
    distance = math.hypot(end_t[0] - start_t[0], end_t[1] - start_t[1])

    walk_plan: WalkPlan | None = None
    clip_start = frame_start
    if clip_name in LOCOMOTION:
        walk_plan = _plan_walk(clip_name, frame_start + 1, frame_end, start_t, end_t, dims, intensity, fps)
        clip_fn = _clip_idle
        clip_start = walk_plan.frame_end
    else:
        clip_fn = CLIP_FUNCTIONS[clip_name]
        if distance > PRE_WALK_THRESHOLD_M:
            walk_plan = _plan_walk("walk", frame_start + 1, frame_end, start_t, end_t, dims, intensity, fps, 0.55)
            clip_start = walk_plan.frame_end + walk_plan.turn_out_frames
    ctx.duration = max(0.1, (frame_end - clip_start) / fps)
    ctx.glances = _make_glances(rng, ctx.duration, amp)

    turn_from = start_t[3] if walk_plan is None else walk_plan.end_rot
    turn_to = end_t[3] if walk_plan is None else walk_plan.end_rot
    if clip_name == "turn":
        if abs(end_t[3] - start_t[3]) < 1.0:
            turn_to = turn_from + 180.0
        else:
            turn_to = turn_from + _wrap_degrees(end_t[3] - turn_from)
            if abs(turn_to - turn_from) < 1.0:
                turn_to = turn_from + 180.0
    turn_degrees = turn_to - turn_from
    if abs(turn_degrees) > 0.5:
        ctx.turn_duration = min(ctx.duration * 0.7, 0.35 + 0.55 * abs(turn_degrees) / 180.0)
        ctx.turn_degrees = turn_degrees
    turn_anticipation = 0.08 if clip_name == "turn" else 0.0

    def root_at(frame: int) -> tuple[float, float, float, float]:
        if walk_plan is not None and frame < clip_start:
            return _walk_root(walk_plan, frame)
        base = _walk_root(walk_plan, frame) if walk_plan is not None else start_t
        t = (frame - clip_start) / fps
        x, y, z = base[0], base[1], base[2]
        if walk_plan is None and 0.01 < distance <= PRE_WALK_THRESHOLD_M:
            shift = _ramp(t, 0.0, min(0.8, ctx.duration * 0.4))
            x = start_t[0] + (end_t[0] - start_t[0]) * shift
            y = start_t[1] + (end_t[1] - start_t[1]) * shift
            z = start_t[2] + (end_t[2] - start_t[2]) * shift
        rotation = turn_from
        if ctx.turn_duration > 0.0:
            rotation = turn_from + turn_degrees * _ramp(t, turn_anticipation, ctx.turn_duration)
        return (x, y, z, rotation)

    for index, frame in enumerate(_sample_frames(frame_start, frame_end)):
        ctx.sample_index = index
        if walk_plan is not None and frame < clip_start:
            t_walk = (frame - frame_start) / fps
            if frame <= walk_plan.frame_end:
                pose = _combine(rest, _walk_pose(walk_plan, ctx, frame), _secondary(ctx, t_walk, 0.3))
            else:
                pose = _combine(rest, _secondary(ctx, t_walk, 0.8))
        else:
            t = (frame - clip_start) / fps
            pose = _combine(rest, clip_fn(ctx, t))
            if clip_name != "turn" and ctx.turn_duration > 0.0:
                pose = _combine(pose, _turn_steps(ctx, t))
        pose = _finalize_pose(pose, dims)
        _key_pose(rig, parts, pose, frame)
        _key_root(rig, root_at(frame), frame)


def _turn_steps(ctx: ClipContext, t: float) -> Pose:
    """Small stepping-in-place used when any clip also has to rotate the actor."""
    pose: Pose = {}
    progress = _clamp(t / max(ctx.turn_duration, 1e-3))
    if progress >= 1.0:
        return pose
    steps = max(2, round(abs(ctx.turn_degrees) / 45.0))
    envelope = math.sin(math.pi * progress)
    step_phase = progress * steps
    lift = abs(math.sin(math.pi * step_phase)) * envelope
    side = "l" if int(step_phase) % 2 == 0 else "r"
    _add(pose, f"leg_{side}.rx", -12.0 * lift)
    _add(pose, f"shin_{side}.rx", 26.0 * lift)
    return pose


def apply_look_at(
    rig: CharacterRig,
    target_xy: tuple[float, float] | None,
    frame_start: int,
    frame_end: int,
) -> None:
    """Turn the head (via the neck pivot) toward a world-space point, clamped to a natural range.

    Uses the root path recorded by ``apply_clip`` so the head keeps tracking while the actor walks.
    ``None`` keys a neutral (forward) neck over the range.
    """
    neck = rig.extras.get("neck_look")
    if neck is None:
        return
    frame_start = int(frame_start)
    frame_end = max(int(frame_end), frame_start + 1)
    if target_xy is None:
        for frame in (frame_start, frame_end):
            neck.rotation_euler = (0.0, 0.0, 0.0)
            neck.keyframe_insert("rotation_euler", frame=frame)
        return
    track: dict[int, tuple[float, float, float, float]] = rig.extras.get("root_track", {})
    tracked_frames = sorted(track)
    default_root = (
        float(rig.root.location.x),
        float(rig.root.location.y),
        float(rig.root.location.z),
        math.degrees(float(rig.root.rotation_euler.z)),
    )

    def root_at(frame: int) -> tuple[float, float, float, float]:
        if not tracked_frames:
            return default_root
        best = tracked_frames[0]
        for candidate in tracked_frames:
            if candidate <= frame:
                best = candidate
            else:
                break
        return track[best]

    blend_frames = 8
    smoothed: float | None = None
    for frame in _sample_frames(frame_start, frame_end, 3):
        x, y, _z, rotation = root_at(frame)
        desired = _rotation_toward((x, y), (float(target_xy[0]), float(target_xy[1])))
        relative = _clamp(_wrap_degrees(desired - rotation), -62.0, 62.0)
        if math.hypot(target_xy[0] - x, target_xy[1] - y) < 0.2:
            relative = 0.0
        smoothed = relative if smoothed is None else smoothed + (relative - smoothed) * 0.5
        weight = _ramp(frame, frame_start, frame_start + blend_frames)
        yaw = smoothed * weight
        neck.rotation_euler = (math.radians(-2.0 * weight), math.radians(-0.08 * yaw), math.radians(yaw))
        neck.keyframe_insert("rotation_euler", frame=frame)
