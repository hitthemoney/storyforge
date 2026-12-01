"""Shot camera creation and per-preset animation (runs inside Blender).

The planner (``storyforge.pipeline.camera_planner``) supplies start and end
camera transforms. This module turns them into a per-frame camera path whose
motion style depends on the preset:

* push-in / pull-back / low-angle / over-the-shoulder: eased dolly
* orbit: arc around the (moving) target instead of a straight chord
* tracking: camera offset follows the subject root frame by frame
* fast dramatic reveal: whip-fast ease-out over the first third of the shot
* static presets: a barely perceptible drift so frames never freeze

Optional seeded handheld noise (``camera.shake``) and selective depth of field
(focus on the focus actor's head) are applied on top. The final shot settles on
its end pose during the last ~1.5 s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import bpy
from mathutils import Quaternion, Vector

from sf_blender.common import ease_in_out, seeded_random

SENSOR_HEIGHT_MM = 36.0
FINAL_SETTLE_S = 1.5

STATIC_PRESETS = {"static_medium", "close_up", "reaction_close_up", "overhead", "establishing_wide"}
WIDE_PRESETS = {"establishing_wide", "overhead"}


@dataclass
class ActorTrack:
    """Per-frame world positions sampled from an animated rig (index 0 is frame 1)."""

    actor_id: str
    root: list[tuple[float, float, float]] = field(default_factory=list)
    head: list[tuple[float, float, float]] = field(default_factory=list)

    def root_at(self, index: int) -> Vector:
        return Vector(self.root[max(0, min(len(self.root) - 1, index))])

    def head_at(self, index: int) -> Vector:
        return Vector(self.head[max(0, min(len(self.head) - 1, index))])


@dataclass
class CameraPath:
    camera: Any
    positions: list[Vector]
    targets: list[Vector]
    lenses: list[float]
    focus_actor_id: str | None
    notes: list[str] = field(default_factory=list)

    def visible_height_at(self, index: int, point: Vector) -> float:
        """World-space height visible at the depth of ``point`` for frame ``index``."""
        index = max(0, min(len(self.positions) - 1, index))
        forward = (self.targets[index] - self.positions[index]).normalized()
        depth = max(0.2, (point - self.positions[index]).dot(forward))
        return depth * SENSOR_HEIGHT_MM / self.lenses[index]


def _vector(data: dict[str, Any]) -> Vector:
    return Vector((float(data["x"]), float(data["y"]), float(data["z"])))


def _ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def _motion_curve(preset: str, t: float) -> float:
    """Map linear shot time 0..1 to camera progress 0..1 for a preset."""
    if preset == "fast_dramatic_reveal":
        return _ease_out_cubic(t / 0.32)
    if preset in ("slow_push_in", "pull_back"):
        # Mostly constant speed with soft ends so the dolly reads as deliberate.
        return 0.55 * t + 0.45 * ease_in_out(t)
    if preset == "low_angle_reveal":
        return ease_in_out(t)
    if preset == "tracking":
        return t
    return ease_in_out(t)


def _orbit_point(start_pos: Vector, start_target: Vector, end_pos: Vector, end_target: Vector, s: float):
    """Interpolate a camera along an arc around a moving target."""
    target = start_target.lerp(end_target, s)
    start_offset = start_pos - start_target
    end_offset = end_pos - end_target
    start_angle = math.atan2(start_offset.y, start_offset.x)
    end_angle = math.atan2(end_offset.y, end_offset.x)
    delta = (end_angle - start_angle + math.pi) % (2.0 * math.pi) - math.pi
    radius = start_offset.xy.length + (end_offset.xy.length - start_offset.xy.length) * s
    angle = start_angle + delta * s
    height = start_offset.z + (end_offset.z - start_offset.z) * s
    position = target + Vector((math.cos(angle) * radius, math.sin(angle) * radius, height))
    return position, target


class _HandheldNoise:
    """Smooth seeded noise built from a few incommensurate sines per axis."""

    def __init__(self, seed: int, amplitude: float) -> None:
        rng = seeded_random(seed, "camera_shake")
        self.amplitude = amplitude
        self.components: list[list[tuple[float, float, float]]] = []
        for _axis in range(6):
            waves = []
            for weight in (1.0, 0.55, 0.3):
                frequency = rng.uniform(0.25, 1.4) * (1.0 + (1.0 - weight))
                phase = rng.uniform(0.0, 2.0 * math.pi)
                waves.append((frequency, phase, weight))
            self.components.append(waves)

    def sample(self, time_s: float) -> tuple[Vector, Vector]:
        values = []
        for waves in self.components:
            total = sum(
                weight * math.sin(2.0 * math.pi * frequency * time_s + phase) for frequency, phase, weight in waves
            )
            values.append(total / 1.85 * self.amplitude)
        return Vector(values[0:3]), Vector(values[3:6]) * 0.6


def build_camera(
    scene: bpy.types.Scene,
    shot: dict[str, Any],
    frame_count: int,
    fps: int,
    tracks: dict[str, ActorTrack],
    seed: int,
    is_final_shot: bool,
    collection: bpy.types.Collection | None = None,
    max_camera_z: float | None = None,
) -> CameraPath:
    """Create the shot camera, keyframe it on every frame and make it the scene camera."""
    camera_spec = shot["camera"]
    preset = str(camera_spec["preset"])
    start = camera_spec.get("start")
    end = camera_spec.get("end") or start
    if start is None:
        raise ValueError(f"{shot.get('id')}: camera start transform is missing")

    camera_data = bpy.data.cameras.new(f"SF_Camera_{shot['id']}")
    camera_data.sensor_fit = "VERTICAL"
    camera_data.sensor_height = SENSOR_HEIGHT_MM
    camera_data.sensor_width = SENSOR_HEIGHT_MM
    camera_data.clip_start = 0.05
    camera_data.clip_end = 200.0
    camera = bpy.data.objects.new(f"SF_Camera_{shot['id']}", camera_data)
    (collection or scene.collection).objects.link(camera)
    camera.rotation_mode = "QUATERNION"
    scene.camera = camera

    start_pos, start_target = _vector(start["position"]), _vector(start["target"])
    end_pos, end_target = _vector(end["position"]), _vector(end["target"])
    start_lens, end_lens = float(start["lens_mm"]), float(end["lens_mm"])
    notes: list[str] = []
    if max_camera_z is not None:
        start_pos, start_lens, lowered_start = _fit_under_ceiling(start_pos, start_target, start_lens, max_camera_z)
        end_pos, end_lens, lowered_end = _fit_under_ceiling(end_pos, end_target, end_lens, max_camera_z)
        if lowered_start or lowered_end:
            notes.append(f"camera kept under the ceiling (z <= {max_camera_z:.2f}) with a wider lens")

    if preset in STATIC_PRESETS and preset != "establishing_wide" and (start_pos - end_pos).length < 1e-3:
        # Micro dolly (4 % of the distance) keeps static shots alive without reading as a move.
        end_pos = start_pos.lerp(start_target, 0.04)

    subject_id = camera_spec.get("subject_actor_id")
    if subject_id not in tracks:
        subject_id = next(iter(tracks), None)
    focus_id = camera_spec.get("focus_actor_id") or subject_id
    if focus_id not in tracks:
        focus_id = subject_id

    motion_frames = frame_count
    settle_frames = round(FINAL_SETTLE_S * fps)
    if is_final_shot and frame_count - settle_frames >= max(6, frame_count // 2):
        motion_frames = frame_count - settle_frames
        notes.append(f"final shot settles for the last {settle_frames} frames")

    shake = float(camera_spec.get("shake", 0.0))
    noise = _HandheldNoise(seed, 0.035 * shake) if shake > 0.0 else None

    subject_track = tracks.get(subject_id) if subject_id else None
    positions: list[Vector] = []
    targets: list[Vector] = []
    lenses: list[float] = []
    for index in range(frame_count):
        linear = index / max(1, motion_frames - 1)
        progress = _motion_curve(preset, min(1.0, linear))
        if preset == "orbit":
            position, target = _orbit_point(start_pos, start_target, end_pos, end_target, progress)
        elif preset == "tracking" and subject_track is not None:
            root_start = subject_track.root_at(0)
            root_end = subject_track.root_at(motion_frames - 1)
            root_now = subject_track.root_at(min(index, motion_frames - 1))
            position_offset = (start_pos - root_start).lerp(end_pos - root_end, progress)
            target_offset = (start_target - root_start).lerp(end_target - root_end, progress)
            # Follow the horizontal root motion only; vertical bob would make the camera seasick.
            follow = Vector((root_now.x, root_now.y, root_start.z + (root_end.z - root_start.z) * progress))
            position = follow + position_offset
            target = follow + target_offset
        else:
            position = start_pos.lerp(end_pos, progress)
            target = start_target.lerp(end_target, progress)
        lens = start_lens + (end_lens - start_lens) * progress
        if noise is not None:
            fade = 1.0
            if is_final_shot and index >= motion_frames:
                fade = max(0.0, 1.0 - (index - motion_frames) / max(1, settle_frames * 0.5))
            position_noise, target_noise = noise.sample(index / fps)
            position = position + position_noise * fade
            target = target + target_noise * fade
        position.z = max(0.25, position.z)
        positions.append(position.copy())
        targets.append(target.copy())
        lenses.append(lens)

    _keyframe_camera(camera, positions, targets, lenses)
    _configure_depth_of_field(
        camera, camera_spec, preset, positions, targets, tracks.get(focus_id) if focus_id else None
    )
    return CameraPath(
        camera=camera, positions=positions, targets=targets, lenses=lenses, focus_actor_id=focus_id, notes=notes
    )


def _fit_under_ceiling(position: Vector, target: Vector, lens: float, max_z: float) -> tuple[Vector, float, bool]:
    """Slide the camera toward its target until it is below ``max_z``; widen the lens to keep the framing."""
    if position.z <= max_z or target.z >= max_z:
        return position, lens, False
    fraction = (position.z - max_z) / (position.z - target.z)
    moved = position.lerp(target, fraction)
    old_distance = (target - position).length
    new_distance = max(0.3, (target - moved).length)
    new_lens = max(14.0, lens * new_distance / max(1e-6, old_distance))
    return moved, new_lens, True


def _look_quaternion(position: Vector, target: Vector) -> Quaternion:
    direction = target - position
    if direction.length < 1e-6:
        direction = Vector((0.0, 1.0, 0.0))
    return direction.to_track_quat("-Z", "Y")


def _keyframe_camera(camera: Any, positions: list[Vector], targets: list[Vector], lenses: list[float]) -> None:
    previous: Quaternion | None = None
    lens_changes = max(lenses) - min(lenses) > 1e-3
    for index, (position, target, lens) in enumerate(zip(positions, targets, lenses, strict=True)):
        frame = index + 1
        quaternion = _look_quaternion(position, target)
        if previous is not None and previous.dot(quaternion) < 0.0:
            quaternion.negate()
        previous = quaternion
        camera.location = position
        camera.rotation_quaternion = quaternion
        camera.keyframe_insert(data_path="location", frame=frame)
        camera.keyframe_insert(data_path="rotation_quaternion", frame=frame)
        if lens_changes or index == 0:
            camera.data.lens = lens
            camera.data.keyframe_insert(data_path="lens", frame=frame)
    _set_linear(camera)
    _set_linear(camera.data)


def _set_linear(owner: Any) -> None:
    animation = getattr(owner, "animation_data", None)
    if animation is None or animation.action is None:
        return
    for curve in _action_fcurves(animation.action):
        for point in curve.keyframe_points:
            point.interpolation = "LINEAR"


def _action_fcurves(action: Any) -> list[Any]:
    """F-curves of an action for both legacy and layered (Blender 4.4+) actions."""
    curves = list(getattr(action, "fcurves", []) or [])
    if curves:
        return curves
    collected: list[Any] = []
    for layer in getattr(action, "layers", []):
        for strip in getattr(layer, "strips", []):
            for channelbag in getattr(strip, "channelbags", []):
                collected.extend(channelbag.fcurves)
    return collected


def _configure_depth_of_field(
    camera: Any,
    camera_spec: dict[str, Any],
    preset: str,
    positions: list[Vector],
    targets: list[Vector],
    focus_track: ActorTrack | None,
) -> None:
    dof = camera.data.dof
    # Over-the-shoulder always defocuses the foreground shoulder so the eye goes to the subject's face.
    over_the_shoulder = preset == "over_the_shoulder"
    if focus_track is None or not (camera_spec.get("depth_of_field", True) or over_the_shoulder):
        dof.use_dof = False
        return
    dof.use_dof = True
    f_stop = float(camera_spec.get("f_stop", 2.8))
    if over_the_shoulder:
        f_stop = min(max(f_stop, 1.8), 2.8)
    elif preset in WIDE_PRESETS:
        f_stop = max(f_stop, 5.6)
    elif preset in ("static_medium", "tracking", "orbit", "low_angle_reveal", "pull_back"):
        f_stop = max(f_stop, 4.0)
    else:
        f_stop = max(f_stop, 2.4)
    dof.aperture_fstop = f_stop
    dof.aperture_blades = 6
    for index, (position, target) in enumerate(zip(positions, targets, strict=True)):
        forward = (target - position).normalized()
        depth = max(0.3, (focus_track.head_at(index) - position).dot(forward))
        dof.focus_distance = depth
        camera.data.keyframe_insert(data_path="dof.focus_distance", frame=index + 1)
    _set_linear(camera.data)
