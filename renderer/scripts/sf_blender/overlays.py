"""Diegetic 3D supernatural overlays (runs inside Blender).

Every overlay is real geometry inside the scene: extruded emissive text with a
dark outline shell, voxel pixel-art icons, halo rings, sparkles and shatter
fragments. Floating overlays are billboarded with a Track To constraint so
they always face the camera, follow the actor's head over time and are scaled
from the camera distance so they stay readable in wide shots and never
overwhelm close-ups.

Object hierarchy for a floating overlay::

    anchor (empty; per-frame location, Track To camera)
        animator (empty; scale / spin / rise keyframes)
            value_k (empty; visibility via scale, used by count_up / glitch)
                text + outline meshes, or icon pixels

Visibility changes are keyframed scale changes (no frame-change handlers), so
background renders are fully deterministic.
"""

from __future__ import annotations

import colorsys
import contextlib
import math
from dataclasses import dataclass
from typing import Any

import bpy
from mathutils import Vector

from sf_blender import animation, characters
from sf_blender.cameras import ActorTrack, CameraPath
from sf_blender.common import add_empty, hex_to_linear_rgba, make_material, seeded_random

# Overlay geometry. Mirrored by the OVERLAY_* constants in storyforge/pipeline/camera_planner.py, which
# frames shots so these glyphs fit (tests/unit/test_camera_planner_overlays.py asserts both sides match).
TEXT_SIZE = 0.34
FLOAT_GAP = 0.08
GAP_GLYPH_RATIO = 0.3
MIN_SCALE = 0.45
MAX_SCALE = 2.6
TARGET_TEXT_FRACTION = 0.075
LINE_SPACING = 1.1
TEXT_HEAD_RATIO = 0.6
TEXT_SPLIT_LENGTH = 9
TEXT_WIDTH_FRACTION = 0.6
MULTILINE_SCALE = 0.7
RULE_GLOW_HALO_RISE = 0.14
RULE_GLOW_HALO_CLEARANCE = 0.1
# How far the "rise" animation drifts the glyph above its anchor by the end of the window (world units).
RISE_DRIFT = 0.08
# Free (actor-less) overlays: distance in front of the camera, height above the frame center (fraction of the
# visible height) and a slightly larger glyph, since the overlay is the hero element of an empty shot.
FREE_DISTANCE = 3.0
FREE_RAISE = 0.3
FREE_TEXT_FRACTION = 0.085

OUTLINE_HEX = "#140c1c"
WHITE_HEX = "#f6f4ee"
# Last-resort renderer guard; the planner keeps overlay tops >= 17 % below the frame top (OVERLAY_TOP_MARGIN).
SAFE_TOP = 0.12
SAFE_LEFT = 0.08
SAFE_RIGHT = 0.92
HIDDEN_SCALE = 0.0001
# Shadow double: a near-black, see-through copy of the actor, beside and slightly behind it.
SHADOW_DOUBLE_HEX = "#07060b"
# Linear coverage: 0.75 passes 25 % of the light, which after the display transform reads as about half see-through.
SHADOW_DOUBLE_ALPHA = 0.75
SHADOW_DOUBLE_SIDE_WIDTHS = 1.15  # lateral offset in torso widths (center to center): peeks out beside the actor
SHADOW_DOUBLE_MIN_SIDE = 0.3  # meters, lower bound of that offset
SHADOW_DOUBLE_BEHIND = 0.2  # meters behind the actor (along its back)
SHADOW_DOUBLE_LEAD_S = 0.5  # a mirroring double plays the actor's action this far ahead
SHADOW_DOUBLE_TRAVEL = 1.2  # meters a walk/run double covers when the actor itself stays put
SHADOW_DOUBLE_FADE_FRAMES = 6
SHADOW_SIDE_TIE = 0.03  # summed screen-center gain below which the sides count as equal

# Voxel pixel art for every OverlayIcon. '#': overlay color, 'w': white, 'o': dark.
ICON_PATTERNS: dict[str, list[str]] = {
    "heart": [
        ".##...##.",
        "####.####",
        "##w######",
        "#w#######",
        ".#######.",
        "..#####..",
        "...###...",
        "....#....",
    ],
    "exclamation": [
        ".###.",
        ".###.",
        ".###.",
        ".###.",
        "..#..",
        "..#..",
        ".....",
        ".###.",
        ".###.",
    ],
    "question": [
        ".#####.",
        "##...##",
        ".....##",
        "....##.",
        "...##..",
        "...##..",
        ".......",
        "...##..",
        "...##..",
    ],
    "skull": [
        "..#####..",
        ".#######.",
        "#########",
        "#oo###oo#",
        "#oo###oo#",
        "####o####",
        ".#######.",
        "..#o#o#..",
        "..#####..",
    ],
    "star": [
        "....#....",
        "...###...",
        "...###...",
        "#########",
        ".#######.",
        "..#####..",
        "..##.##..",
        ".##...##.",
        "##.....##",
    ],
    "lock": [
        "..###..",
        ".#...#.",
        ".#...#.",
        "#######",
        "###o###",
        "###o###",
        "#######",
    ],
    "eye": [
        "...wwwww...",
        ".ww#####ww.",
        "ww##ooo##ww",
        ".ww#####ww.",
        "...wwwww...",
    ],
    "clock": [
        "..#####..",
        ".#wwwww#.",
        "#wwww#ww#",
        "#wwww#ww#",
        "#wwww##w#",
        "#wwwwwww#",
        "#wwwwwww#",
        ".#wwwww#.",
        "..#####..",
    ],
}

FLOATING_KINDS = {"floating_number", "floating_text", "icon", "shatter"}


@dataclass
class OverlayBuild:
    name: str
    kind: str
    actor_id: str | None
    frame_start: int
    frame_end: int
    objects: list[Any]


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def _link(obj: Any, collection: bpy.types.Collection) -> Any:
    collection.objects.link(obj)
    return obj


def _cubes_mesh(name: str, centers: list[tuple[float, float, float]], size: float) -> bpy.types.Mesh:
    """One mesh containing an axis-aligned cube at each center (fast, no bpy.ops)."""
    half = size / 2.0
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int, int]] = []
    corner_offsets = [
        (-half, -half, -half),
        (half, -half, -half),
        (half, half, -half),
        (-half, half, -half),
        (-half, -half, half),
        (half, -half, half),
        (half, half, half),
        (-half, half, half),
    ]
    cube_faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    for center in centers:
        base = len(vertices)
        vertices.extend((center[0] + dx, center[1] + dy, center[2] + dz) for dx, dy, dz in corner_offsets)
        faces.extend(tuple(base + index for index in face) for face in cube_faces)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    return mesh


def _mesh_object(name: str, mesh: bpy.types.Mesh, material: Any, parent: Any, collection: Any) -> Any:
    obj = bpy.data.objects.new(name, mesh)
    _link(obj, collection)
    obj.data.materials.append(material)
    obj.parent = parent
    return obj


def _vivid_hex(color_hex: str, minimum_saturation: float = 0.88) -> str:
    """``color_hex`` at full value with at least ``minimum_saturation`` (keeps the hue; AgX desaturates emission)."""
    value_hex = color_hex.lstrip("#")
    red, green, blue = (int(value_hex[index : index + 2], 16) / 255.0 for index in (0, 2, 4))
    hue, saturation, value = colorsys.rgb_to_hsv(red, green, blue)
    if saturation < 0.12:
        # Near-white / gray overlays stay neutral instead of picking up a random hue.
        saturation, value = 0.0, max(value, 0.95)
    else:
        saturation, value = max(saturation, minimum_saturation), 1.0
    red, green, blue = colorsys.hsv_to_rgb(hue, saturation, value)
    return "#" + "".join(f"{max(0, min(255, round(channel * 255))):02x}" for channel in (red, green, blue))


def _emission_material(name: str, color_hex: str, strength: float) -> Any:
    """Pure emission material (unaffected by scene lights) so the overlay keeps its exact hue."""
    material_name = f"SF_{name}"
    existing = bpy.data.materials.get(material_name)
    if existing is not None:
        return existing
    material = bpy.data.materials.new(material_name)
    material.use_nodes = True
    tree = material.node_tree
    for node in list(tree.nodes):
        tree.nodes.remove(node)
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    emission = tree.nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = hex_to_linear_rgba(color_hex)
    emission.inputs["Strength"].default_value = strength
    tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])
    material.diffuse_color = hex_to_linear_rgba(color_hex)
    return material


def _glow_material(name: str, color_hex: str, strength: float = 1.6) -> Any:
    """Vivid emissive overlay material.

    Emission strength stays close to 1.0: under AgX, stronger emission rolls saturated colors off toward
    pastel white, while ~1.0 of a fully saturated color reads as a bright, clearly colored glow.
    """
    emission = max(0.95, min(1.35, 1.0 + 0.12 * (strength - 1.6)))
    return _emission_material(f"{name}_glow{emission:.2f}", _vivid_hex(color_hex), emission)


def _outline_material() -> Any:
    return make_material("overlay_outline", OUTLINE_HEX, roughness=0.8, specular=0.1)


def _text_object(name: str, body: str, material: Any, parent: Any, collection: Any, *, outline: bool) -> Any:
    curve = bpy.data.curves.new(name=f"{name}_curve", type="FONT")
    curve.body = body
    curve.align_x = "CENTER"
    curve.align_y = "CENTER"
    curve.size = TEXT_SIZE
    curve.space_character = 1.05
    curve.space_line = LINE_SPACING
    if outline:
        curve.offset = 0.045
        curve.extrude = 0.018
        curve.bevel_depth = 0.0
    else:
        curve.offset = 0.02
        curve.extrude = 0.035
        curve.bevel_depth = 0.006
        curve.bevel_resolution = 1
    curve.resolution_u = 4
    curve.render_resolution_u = 4
    obj = bpy.data.objects.new(name, curve)
    _link(obj, collection)
    obj.data.materials.append(material)
    obj.parent = parent
    obj.location = (0.0, 0.0, -0.035 if outline else 0.0)
    return obj


def _build_text_group(name: str, body: str, color_hex: str, parent: Any, collection: Any) -> list[Any]:
    glow = _text_object(
        f"{name}_text", body, _glow_material(f"overlay_{color_hex}", color_hex), parent, collection, outline=False
    )
    shell = _text_object(f"{name}_outline", body, _outline_material(), parent, collection, outline=True)
    return [glow, shell]


def _build_icon(name: str, icon: str, color_hex: str, parent: Any, collection: Any) -> list[Any]:
    pattern = ICON_PATTERNS.get(icon, ICON_PATTERNS["exclamation"])
    pixel = 0.036
    rows = len(pattern)
    columns = max(len(row) for row in pattern)
    cells: dict[str, list[tuple[float, float, float]]] = {"#": [], "w": [], "o": []}
    backing: list[tuple[float, float, float]] = []
    for row_index, row in enumerate(pattern):
        for column_index, cell in enumerate(row):
            if cell == ".":
                continue
            x = (column_index - (columns - 1) / 2.0) * pixel
            y = ((rows - 1) / 2.0 - row_index) * pixel
            cells.setdefault(cell, []).append((x, y, 0.0))
            backing.append((x, y, -0.03))
    objects: list[Any] = []
    materials = {
        "#": _glow_material(f"overlay_{color_hex}", color_hex),
        "w": _emission_material("overlay_white", WHITE_HEX, 1.0),
        "o": _outline_material(),
    }
    for cell, centers in cells.items():
        if centers:
            mesh = _cubes_mesh(f"{name}_{cell}_mesh", centers, pixel * 0.96)
            objects.append(_mesh_object(f"{name}_px_{ord(cell)}", mesh, materials[cell], parent, collection))
    outline_mesh = _cubes_mesh(f"{name}_backing_mesh", backing, pixel * 1.5)
    objects.append(_mesh_object(f"{name}_backing", outline_mesh, _outline_material(), parent, collection))
    return objects


# ---------------------------------------------------------------------------
# Keyframe helpers
# ---------------------------------------------------------------------------


def _action_fcurves(action: Any) -> list[Any]:
    curves = list(getattr(action, "fcurves", []) or [])
    if curves:
        return curves
    collected: list[Any] = []
    for layer in getattr(action, "layers", []):
        for strip in getattr(layer, "strips", []):
            for channelbag in getattr(strip, "channelbags", []):
                collected.extend(channelbag.fcurves)
    return collected


def _set_interpolation(obj: Any, interpolation: str, data_path: str | None = None) -> None:
    animation = getattr(obj, "animation_data", None)
    if animation is None or animation.action is None:
        return
    for curve in _action_fcurves(animation.action):
        if data_path is not None and curve.data_path != data_path:
            continue
        for point in curve.keyframe_points:
            point.interpolation = interpolation


def _key_scale(obj: Any, frame: float, value: float) -> None:
    value = max(HIDDEN_SCALE, value)
    obj.scale = (value, value, value)
    obj.keyframe_insert(data_path="scale", frame=frame)


def _key_location(obj: Any, frame: float, location: tuple[float, float, float] | Vector) -> None:
    obj.location = location
    obj.keyframe_insert(data_path="location", frame=frame)


def _window(overlay: dict[str, Any], frame_count: int) -> tuple[int, int]:
    start = 1 + round(float(overlay.get("start_fraction", 0.0)) * (frame_count - 1))
    end = 1 + round(float(overlay.get("end_fraction", 1.0)) * (frame_count - 1))
    end = max(end, min(frame_count, start + 4))
    return start, end


def _animate_presence(
    animator: Any,
    animation: str,
    frame_start: int,
    frame_end: int,
    frame_count: int,
    fps: int,
    rng: Any,
    holds_to_end: bool,
) -> None:
    """Scale-in / hold / scale-out keyframes plus the animation-specific motion."""
    span = max(2, frame_end - frame_start)
    in_frames = max(2, min(7, span // 4))
    out_frames = max(2, min(5, span // 5))
    if frame_start > 1:
        _key_scale(animator, 1, 0.0)
    _key_scale(animator, frame_start, 0.0)
    if animation == "pop":
        _key_scale(animator, frame_start + in_frames * 0.6, 1.2)
        _key_scale(animator, frame_start + in_frames, 1.0)
    elif animation == "rise":
        _key_scale(animator, frame_start + in_frames, 1.0)
        _key_location(animator, frame_start, (0.0, -0.35, 0.0))
        _key_location(animator, frame_start + min(span, in_frames * 3), (0.0, 0.0, 0.0))
        _key_location(animator, frame_end, (0.0, RISE_DRIFT, 0.0))
    else:
        _key_scale(animator, frame_start + in_frames, 1.0)

    hold_start = frame_start + in_frames
    hold_end = frame_end if holds_to_end else frame_end - out_frames
    if animation == "pulse":
        period = max(6, int(fps * 0.7))
        frame = hold_start + period // 2
        high = True
        while frame < hold_end:
            _key_scale(animator, frame, 1.12 if high else 0.94)
            high = not high
            frame += period // 2
    elif animation == "flicker":
        frame = hold_start + 2
        while frame < hold_end - 1:
            step = rng.randint(3, 9)
            if rng.random() < 0.45 and frame + 1 < hold_end:
                _key_scale(animator, frame, 1.0)
                _key_scale(animator, frame + 1, 0.0)
                _key_scale(animator, frame + 2, 1.0)
            frame += step
    elif animation == "spin":
        # One quick full turn on entry, then a gentle sway: the glyph faces the camera most of the time
        # (a continuous spin shows it edge-on in many frames and makes it unreadable).
        spin_frames = max(4, min(span, round(fps * 0.75)))
        animator.rotation_euler = (0.0, -2.0 * math.pi, 0.0)
        animator.keyframe_insert(data_path="rotation_euler", frame=frame_start)
        animator.rotation_euler = (0.0, 0.0, 0.0)
        animator.keyframe_insert(data_path="rotation_euler", frame=frame_start + spin_frames)
        sway_period = max(8, round(fps * 1.6))
        frame = frame_start + spin_frames + sway_period // 2
        direction = 1.0
        while frame < hold_end:
            animator.rotation_euler = (0.0, math.radians(14.0) * direction, 0.0)
            animator.keyframe_insert(data_path="rotation_euler", frame=frame)
            direction = -direction
            frame += sway_period // 2

    if holds_to_end:
        _key_scale(animator, max(hold_end, hold_start + 1), 1.0)
    else:
        _key_scale(animator, max(hold_start + 1, hold_end), 1.0)
        _key_scale(animator, max(hold_start + 2, frame_end), 0.0)
    if animation == "flicker":
        _set_interpolation(animator, "CONSTANT", "scale")


def _numeric(value: str) -> int | None:
    stripped = value.strip()
    if stripped.lstrip("-").isdigit():
        return int(stripped)
    return None


def _value_sequence(text: str, end_text: str | None, animation: str) -> list[str]:
    if not end_text or end_text == text:
        return [text]
    start_number, end_number = _numeric(text), _numeric(end_text)
    if animation == "count_up" and start_number is not None and end_number is not None:
        steps = min(6, abs(end_number - start_number))
        if steps <= 1:
            return [text, end_text]
        values = [round(start_number + (end_number - start_number) * index / steps) for index in range(steps + 1)]
        deduplicated: list[str] = []
        for value in values:
            label = str(value)
            if not deduplicated or deduplicated[-1] != label:
                deduplicated.append(label)
        return deduplicated
    return [text, end_text]


def _change_frame(overlay: dict[str, Any], frame_count: int) -> int | None:
    """Frame by which a count_up / glitch must show its end value (``change_at``, set from the captions)."""
    change_at = overlay.get("change_at")
    if change_at is None:
        return None
    return 1 + round(float(change_at) * (frame_count - 1))


def _animate_value_swaps(
    value_holders: list[Any],
    animation: str,
    frame_start: int,
    frame_end: int,
    rng: Any,
    animator: Any,
    change_frame: int | None = None,
) -> None:
    """Show exactly one value holder at a time; swaps happen mid-overlay.

    By default the last swap lands at 72 % of the overlay window. ``change_frame`` (from the spec's
    ``change_at``) moves the last swap earlier so the end value is on screen when the caption naming it appears.
    """
    if len(value_holders) <= 1:
        return
    span = max(4, frame_end - frame_start)
    deadline = None
    if change_frame is not None:
        deadline = max(frame_start + 2, min(frame_end, change_frame))
    if animation == "glitch":
        swap = frame_start + span // 2 if deadline is None else min(frame_start + span // 2, deadline)
        schedule = [(1, 0)]
        frame = swap - 6
        index = 1
        while frame < swap:
            schedule.append((frame, index))
            index = 1 - index
            frame += rng.randint(1, 2)
        schedule.append((swap, 1))
        _glitch_jitter(animator, swap - 6, swap + 2, rng)
    else:
        first = frame_start + int(span * 0.25)
        last = frame_start + int(span * 0.72)
        if deadline is not None and deadline < last:
            last = deadline
            first = frame_start + int((last - frame_start) * 0.35)
        count = len(value_holders)
        schedule = [(1, 0)]
        for index in range(1, count):
            schedule.append((first + int((last - first) * index / (count - 1)), index))
    for holder_index, holder in enumerate(value_holders):
        for frame, visible_index in schedule:
            _key_scale(holder, max(1, frame), 1.0 if visible_index == holder_index else 0.0)
        _set_interpolation(holder, "CONSTANT", "scale")


def _glitch_jitter(animator: Any, frame_start: int, frame_end: int, rng: Any) -> None:
    for frame in range(max(1, frame_start), frame_end + 1):
        offset = (rng.uniform(-0.05, 0.05), rng.uniform(-0.03, 0.03), 0.0)
        _key_location(animator, frame, offset)
    _key_location(animator, frame_end + 1, (0.0, 0.0, 0.0))
    _set_interpolation(animator, "CONSTANT", "location")


# ---------------------------------------------------------------------------
# Anchor placement
# ---------------------------------------------------------------------------


def _smoothed(points: list[Vector], window: int = 7) -> list[Vector]:
    if not points:
        return []
    half = window // 2
    smoothed: list[Vector] = []
    for index in range(len(points)):
        low = max(0, index - half)
        high = min(len(points), index + half + 1)
        total = Vector((0.0, 0.0, 0.0))
        for point in points[low:high]:
            total += point
        smoothed.append(total / (high - low))
    return smoothed


def project(path: CameraPath, index: int, point: Vector) -> tuple[float, float, float]:
    """(u, v_from_top, depth) of ``point`` for camera frame ``index`` (vertical sensor fit, 9:16)."""
    index = max(0, min(len(path.positions) - 1, index))
    position = path.positions[index]
    forward = (path.targets[index] - position).normalized()
    right = forward.cross(Vector((0.0, 0.0, 1.0)))
    if right.length < 1e-6:
        right = Vector((1.0, 0.0, 0.0))
    right.normalize()
    up = right.cross(forward).normalized()
    relative = point - position
    depth = relative.dot(forward)
    if depth <= 1e-6:
        return (0.5, 0.5, depth)
    scene = bpy.context.scene
    aspect = scene.render.resolution_x / max(1, scene.render.resolution_y)
    half_height = depth * 18.0 / path.lenses[index]
    half_width = half_height * aspect
    return (0.5 + relative.dot(right) / (2.0 * half_width), 0.5 - relative.dot(up) / (2.0 * half_height), depth)


def _overlay_scale(path: CameraPath, index: int, point: Vector, fraction: float = TARGET_TEXT_FRACTION) -> float:
    visible = path.visible_height_at(index, point)
    return max(MIN_SCALE, min(MAX_SCALE, fraction * visible / (TEXT_SIZE * 0.75)))


def float_gap(line_height: float) -> float:
    """Air between the top of the hair / headwear and the bottom of a floating glyph (mirrored in the planner)."""
    return FLOAT_GAP + GAP_GLYPH_RATIO * line_height


def text_lines(text: str) -> list[str]:
    """Split long floating text onto two lines at the space nearest the middle (mirrored in the planner)."""
    words = text.split()
    joined = " ".join(words)
    if len(joined) < TEXT_SPLIT_LENGTH or len(words) < 2:
        return [joined]
    middle = len(joined) / 2.0
    spaces = [index for index, character in enumerate(joined) if character == " "]
    split = min(spaces, key=lambda index: (abs(index - middle), index))
    return [joined[:split], joined[split + 1 :]]


def _measure_text_width(body: str) -> float:
    """Width in layout units (scale 1) of ``body`` including the outline shell, measured on a real text curve."""
    curve = bpy.data.curves.new(name="SF_measure_curve", type="FONT")
    curve.body = body
    curve.align_x = "CENTER"
    curve.size = TEXT_SIZE
    curve.space_character = 1.05
    curve.space_line = LINE_SPACING
    curve.offset = 0.045
    obj = bpy.data.objects.new("SF_measure", curve)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    width = float(obj.dimensions.x)
    bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.curves.remove(curve)
    return max(width, TEXT_SIZE * 0.3)


def _text_scale(
    scale: float, widest: float, lines: int, head_size: float, visible_height: float, aspect: float
) -> float:
    """Shrink floating text: smaller lines when split, capped by the head size and fitted to the frame width.

    ``widest`` is the measured layout width of the widest value (``_measure_text_width``).
    """
    if lines > 1:
        scale *= MULTILINE_SCALE
    scale = min(scale, TEXT_HEAD_RATIO * head_size / TEXT_SIZE)
    return min(scale, TEXT_WIDTH_FRACTION * visible_height * aspect / max(widest, 1e-3))


def _free_anchor_points(path: CameraPath) -> list[Vector]:
    """Anchor for overlays without an actor: mid-air in the upper-middle of the frame, in front of the camera."""
    points = []
    for index, position in enumerate(path.positions):
        forward = (path.targets[index] - position).normalized()
        right = forward.cross(Vector((0.0, 0.0, 1.0)))
        if right.length < 1e-6:
            right = Vector((1.0, 0.0, 0.0))
        up = right.normalized().cross(forward).normalized()
        visible = FREE_DISTANCE * 36.0 / path.lenses[index]
        points.append(position + forward * FREE_DISTANCE + up * (FREE_RAISE * visible))
    return _smoothed(points, 9)


def _overlay_half_width(overlay: dict[str, Any], bodies: list[str] | None = None) -> float:
    """Half the on-screen width of an overlay in layout units (before the distance scale)."""
    kind = str(overlay["kind"])
    if kind == "icon":
        pattern = ICON_PATTERNS.get(str(overlay.get("icon") or "exclamation"), ICON_PATTERNS["exclamation"])
        return max(len(row) for row in pattern) * 0.036 / 2.0 + 0.06
    if bodies:
        return max(_measure_text_width(body) for body in bodies) / 2.0 + 0.02
    values = [str(overlay.get("text") or "?"), str(overlay.get("end_text") or "")]
    characters = max(len(value) for value in values)
    return max(1, characters) * TEXT_SIZE * 0.62 / 2.0 + 0.05


STACK_GAP = 0.12


def _overlay_bodies(overlay: dict[str, Any]) -> list[str]:
    """Text bodies an overlay can show (used to measure its width before it is built)."""
    kind = str(overlay["kind"])
    values = _value_sequence(
        str(overlay.get("text") or ""), overlay.get("end_text"), str(overlay.get("animation", "pop"))
    )
    if kind == "floating_text":
        return ["\n".join(text_lines(value)) for value in values]
    if kind == "floating_number":
        return list(values)
    if kind == "shatter":
        return [str(overlay.get("text") or "?")]
    return []


def stack_offsets(half_widths: list[float], gap: float = STACK_GAP) -> list[float]:
    """Centers (layout units) for glyphs over one actor laid out in a row, edge to edge with ``gap`` between."""
    if not half_widths:
        return []
    total = sum(2.0 * half for half in half_widths) + gap * (len(half_widths) - 1)
    offsets: list[float] = []
    cursor = -total / 2.0
    for half in half_widths:
        offsets.append(cursor + half)
        cursor += 2.0 * half + gap
    return offsets


def _camera_axes(path: CameraPath, index: int) -> tuple[Vector, Vector, Vector]:
    position = path.positions[index]
    forward = (path.targets[index] - position).normalized()
    right = forward.cross(Vector((0.0, 0.0, 1.0)))
    if right.length < 1e-6:
        right = Vector((1.0, 0.0, 0.0))
    right.normalize()
    return forward, right, right.cross(forward).normalized()


def _keep_inside_frame(
    name: str,
    anchors: list[Vector],
    path: CameraPath,
    first_index: int,
    last_index: int,
    *,
    half_width: list[float],
    half_height: list[float],
    lateral: list[float],
    max_lower: list[float],
    notes: list[str],
    rise: float = 0.0,
) -> list[Vector]:
    """Shift a floating overlay toward the frame center (and down toward the head) so it is never cut off.

    Each visible frame is checked against the mobile-safe area; the per-frame corrections are smoothed
    so the overlay glides instead of jittering when the camera or actor moves. Sizes are per frame (the glyph
    scale follows the camera distance).
    """
    scene = bpy.context.scene
    aspect = scene.render.resolution_x / max(1, scene.render.resolution_y)
    count = len(anchors)
    lateral_shift = [0.0] * count
    vertical_shift = [0.0] * count
    top_samples: list[tuple[int, float, float]] = []
    for index in range(count):
        sample = max(first_index, min(last_index, index))
        _, right, _ = _camera_axes(path, min(sample, len(path.positions) - 1))
        center = anchors[sample] + right * lateral[sample]
        u, v, depth = project(path, sample, center)
        if depth <= 0.2:
            continue
        visible_height = path.visible_height_at(sample, center)
        visible_width = visible_height * aspect
        half_u = min(0.42, half_width[sample] / visible_width)
        low_u, high_u = SAFE_LEFT + half_u, SAFE_RIGHT - half_u
        # Only nudge overlays whose actor is (nearly) in frame; an off-screen actor keeps its overlay with it
        # instead of dragging the glyph over someone else. The nudge never exceeds ~1.5 glyph half-widths.
        limit = 1.5 * half_width[sample]
        if 0.0 <= u < low_u:
            lateral_shift[index] = min(limit, (low_u - u) * visible_width)
        elif high_u < u <= 1.0:
            lateral_shift[index] = max(-limit, (high_u - u) * visible_width)
        top_v = v - (half_height[sample] + rise) / visible_height
        if first_index <= index <= last_index:
            top_samples.append((index, top_v, visible_height))
        if top_v < SAFE_TOP and max_lower[sample] > 0.0:
            vertical_shift[index] = -min(max_lower[sample], (SAFE_TOP - top_v) * visible_height)
    if top_samples:
        index, top_v, _ = min(top_samples, key=lambda item: item[1])
        print(f"SF_LOG overlay {name}: highest top at v={top_v:.3f} (frame {index + 1})", flush=True)
    if not any(lateral_shift) and not any(vertical_shift):
        return anchors
    lateral_smooth = _smoothed([Vector((value, 0.0, 0.0)) for value in lateral_shift], 9)
    vertical_smooth = _smoothed([Vector((0.0, 0.0, value)) for value in vertical_shift], 9)
    adjusted: list[Vector] = []
    for index, anchor in enumerate(anchors):
        _, right, _ = _camera_axes(path, min(index, len(path.positions) - 1))
        horizontal = Vector((right.x, right.y, 0.0))
        if horizontal.length > 1e-6:
            horizontal.normalize()
        adjusted.append(anchor + horizontal * lateral_smooth[index].x + Vector((0.0, 0.0, vertical_smooth[index].z)))
    worst_lateral = max(abs(value) for value in lateral_shift)
    worst_lower = -min(vertical_shift)
    if worst_lateral > 0.0:
        notes.append(f"{name}: shifted up to {worst_lateral:.2f} toward the frame center to stay uncut")
    if worst_lower > 0.0:
        notes.append(f"{name}: lowered up to {worst_lower:.2f} to stay inside the safe area")
    return adjusted


def _billboard(anchor: Any, camera: Any) -> None:
    constraint = anchor.constraints.new(type="TRACK_TO")
    constraint.target = camera
    constraint.track_axis = "TRACK_Z"
    constraint.up_axis = "UP_Y"


# ---------------------------------------------------------------------------
# Overlay builders
# ---------------------------------------------------------------------------


def _floating_overlay(
    name: str,
    overlay: dict[str, Any],
    stack_offset_unit: float,
    track: ActorTrack | None,
    head_half: float,
    head_size: float,
    path: CameraPath,
    frame_count: int,
    fps: int,
    rng: Any,
    collection: Any,
    notes: list[str],
) -> OverlayBuild:
    """Billboarded glyph floating above an actor's hair / headwear (or mid-air when there is no actor).

    The glyph size follows the camera distance (TARGET_TEXT_FRACTION of the visible height); floating text is
    split onto two lines when long, capped relative to the head and shrunk to TEXT_WIDTH_FRACTION of the frame
    width at its depth. The camera planner frames shots so the whole block fits under the frame top.
    """
    kind = str(overlay["kind"])
    animation = str(overlay.get("animation", "pop"))
    color = str(overlay.get("color", "#ffd23f"))
    frame_start, frame_end = _window(overlay, frame_count)
    scene = bpy.context.scene
    aspect = scene.render.resolution_x / max(1, scene.render.resolution_y)

    values = _value_sequence(str(overlay.get("text") or ""), overlay.get("end_text"), animation)
    lines = 1
    bodies: list[str] = []
    if kind == "floating_text":
        layouts = [text_lines(value) for value in values]
        lines = max(len(layout) for layout in layouts)
        bodies = ["\n".join(layout) for layout in layouts]
    elif kind == "floating_number":
        bodies = list(values)
    elif kind == "shatter":
        bodies = [str(overlay.get("text") or "?")]

    half_width_unit = _overlay_half_width(overlay, bodies)
    widest = max(_measure_text_width(body) for body in bodies) if kind == "floating_text" else 0.0
    count = len(path.positions)

    def sized(index: int, point: Vector, fraction: float, head_cap: float) -> float:
        scale = _overlay_scale(path, index, point, fraction)
        if kind == "floating_text":
            visible = path.visible_height_at(index, point)
            scale = _text_scale(scale, widest, lines, head_cap, visible, aspect)
        return scale

    # The glyph scale follows the camera distance frame by frame (push-ins and pull-backs end on the size the
    # planner framed for), smoothed so it never pumps.
    if track is not None:
        heads = _smoothed([Vector(point) for point in track.head])
        probes = [head + Vector((0.0, 0.0, head_half + FLOAT_GAP)) for head in heads]
        raw = [
            sized(min(index, count - 1), probes[index], TARGET_TEXT_FRACTION, head_size) for index in range(len(heads))
        ]
    else:
        free_points = _free_anchor_points(path)
        raw = [sized(index, free_points[index], FREE_TEXT_FRACTION, 10.0) for index in range(len(free_points))]
    scales = [value.x for value in _smoothed([Vector((value, 0.0, 0.0)) for value in raw], 9)]
    line_heights = [TEXT_SIZE * scale for scale in scales]
    blocks = [line * (1.0 + LINE_SPACING * (lines - 1)) for line in line_heights]
    if track is not None:
        anchors = [
            head + Vector((0.0, 0.0, head_half + float_gap(line) + block / 2.0))
            for head, line, block in zip(heads, line_heights, blocks, strict=True)
        ]
        # Last-resort nudge only: never lower the glyph onto the hair (the planner leaves room above it).
        max_lower = [max(0.0, float_gap(line) - 0.04) for line in line_heights]
    else:
        anchors = free_points
        max_lower = [0.0] * len(anchors)
    anchors = _keep_inside_frame(
        name,
        anchors,
        path,
        frame_start - 1,
        frame_end - 1,
        half_width=[half_width_unit * scale for scale in scales],
        half_height=[block / 2.0 for block in blocks],
        lateral=[stack_offset_unit * scale for scale in scales],
        max_lower=max_lower,
        notes=notes,
        rise=RISE_DRIFT if animation == "rise" else 0.0,
    )

    anchor = add_empty(f"{name}_anchor", collection=collection)
    for index, point in enumerate(anchors):
        _key_location(anchor, index + 1, point)
    _set_interpolation(anchor, "LINEAR")
    _billboard(anchor, path.camera)

    animator = add_empty(f"{name}_animator", parent=anchor, collection=collection)
    holder_root = add_empty(f"{name}_layout", parent=animator, collection=collection)
    if max(scales) - min(scales) > 1e-3:
        for index, scale in enumerate(scales):
            _key_scale(holder_root, index + 1, scale)
            _key_location(holder_root, index + 1, (stack_offset_unit * scale, 0.0, 0.0))
        _set_interpolation(holder_root, "LINEAR")
    else:
        holder_root.location = (stack_offset_unit * scales[0], 0.0, 0.0)
        holder_root.scale = (scales[0], scales[0], scales[0])

    objects: list[Any] = [anchor, animator, holder_root]
    holds_to_end = float(overlay.get("end_fraction", 1.0)) >= 0.98
    if kind == "icon":
        holder = add_empty(f"{name}_value0", parent=holder_root, collection=collection)
        objects.extend(_build_icon(name, str(overlay.get("icon") or "exclamation"), color, holder, collection))
        _animate_presence(animator, animation, frame_start, frame_end, frame_count, fps, rng, holds_to_end)
    elif kind == "shatter":
        holder = add_empty(f"{name}_value0", parent=holder_root, collection=collection)
        text = str(overlay.get("text") or "?")
        objects.extend(_build_text_group(f"{name}_v0", text, color, holder, collection))
        objects.extend(_build_shatter(name, text, color, holder_root, holder, frame_start, frame_end, rng, collection))
        _animate_presence(animator, "pop", frame_start, frame_end, frame_count, fps, rng, holds_to_end=True)
    else:
        if kind == "floating_text":
            values = bodies
        holders = []
        for value_index, value in enumerate(values):
            holder = add_empty(f"{name}_value{value_index}", parent=holder_root, collection=collection)
            objects.extend(_build_text_group(f"{name}_v{value_index}", value, color, holder, collection))
            holders.append(holder)
        _animate_presence(animator, animation, frame_start, frame_end, frame_count, fps, rng, holds_to_end)
        change_frame = _change_frame(overlay, frame_count)
        _animate_value_swaps(holders, animation, frame_start, frame_end, rng, animator, change_frame)
    return OverlayBuild(name, kind, overlay.get("actor_id"), frame_start, frame_end, objects)


def _build_shatter(
    name: str,
    text: str,
    color: str,
    holder_root: Any,
    text_holder: Any,
    frame_start: int,
    frame_end: int,
    rng: Any,
    collection: Any,
) -> list[Any]:
    """The number holds, then bursts into voxel fragments that fly apart, tumble and shrink."""
    span = max(6, frame_end - frame_start)
    break_frame = frame_start + max(4, int(span * 0.45))
    _key_scale(text_holder, 1, 1.0)
    _key_scale(text_holder, break_frame - 1, 1.08)
    _key_scale(text_holder, break_frame + 1, 0.0)
    _set_interpolation(text_holder, "LINEAR", "scale")
    width = max(0.2, len(text) * TEXT_SIZE * 0.62)
    height = TEXT_SIZE * 0.75
    material = _glow_material(f"overlay_{color}", color, strength=2.2)
    fragments: list[Any] = []
    count = 26
    end_frame = min(frame_end, break_frame + max(10, int(span * 0.5)))
    for index in range(count):
        size = rng.uniform(0.04, 0.085)
        mesh = _cubes_mesh(f"{name}_shard{index}_mesh", [(0.0, 0.0, 0.0)], size)
        shard = _mesh_object(f"{name}_shard{index}", mesh, material, holder_root, collection)
        origin = Vector((rng.uniform(-width / 2, width / 2), rng.uniform(-height / 2, height / 2), 0.0))
        velocity = Vector((origin.x * 3.2 + rng.uniform(-0.6, 0.6), rng.uniform(0.2, 1.1), rng.uniform(-0.2, 0.6)))
        spin = Vector((rng.uniform(-6, 6), rng.uniform(-6, 6), rng.uniform(-6, 6)))
        _key_scale(shard, 1, 0.0)
        _key_scale(shard, break_frame - 1, 0.0)
        steps = max(2, end_frame - break_frame)
        for step in range(0, steps + 1, 2):
            t = step / steps
            seconds = t * 0.9
            position = origin + velocity * seconds + Vector((0.0, -2.6 * seconds * seconds, 0.0))
            _key_location(shard, break_frame + step, position)
            shard.rotation_euler = (spin.x * seconds, spin.y * seconds, spin.z * seconds)
            shard.keyframe_insert(data_path="rotation_euler", frame=break_frame + step)
            _key_scale(shard, break_frame + step, max(0.0, 1.0 - t**1.5))
        _key_scale(shard, break_frame + steps + 1, 0.0)
        _set_interpolation(shard, "LINEAR")
        fragments.append(shard)
    return fragments


def _rule_glow(
    name: str,
    overlay: dict[str, Any],
    track: ActorTrack,
    head_half: float,
    width: float,
    frame_count: int,
    fps: int,
    rng: Any,
    collection: Any,
) -> OverlayBuild:
    color = str(overlay.get("color", "#7df9ff"))
    animation = str(overlay.get("animation", "pulse"))
    frame_start, frame_end = _window(overlay, frame_count)
    material = _glow_material(f"overlay_{color}", color, strength=2.5)
    anchor = add_empty(f"{name}_anchor", collection=collection)
    roots = _smoothed([Vector(point) for point in track.root], 5)
    heads = _smoothed([Vector(point) for point in track.head], 5)
    for index, root in enumerate(roots):
        _key_location(anchor, index + 1, root)
    _set_interpolation(anchor, "LINEAR")
    animator = add_empty(f"{name}_animator", parent=anchor, collection=collection)

    ring_radius = max(0.42, width * 0.75)
    ground = [
        (math.cos(2 * math.pi * k / 22) * ring_radius, math.sin(2 * math.pi * k / 22) * ring_radius, 0.04)
        for k in range(22)
    ]
    ground_ring = _mesh_object(
        f"{name}_ground", _cubes_mesh(f"{name}_ground_mesh", ground, 0.07), material, animator, collection
    )
    head_height = heads[0].z - roots[0].z + head_half + RULE_GLOW_HALO_RISE
    halo = [
        (math.cos(2 * math.pi * k / 14) * 0.26, math.sin(2 * math.pi * k / 14) * 0.26, head_height) for k in range(14)
    ]
    halo_ring = _mesh_object(
        f"{name}_halo", _cubes_mesh(f"{name}_halo_mesh", halo, 0.055), material, animator, collection
    )
    light_data = bpy.data.lights.new(f"{name}_light", type="POINT")
    light_data.color = hex_to_linear_rgba(color)[:3]
    light_data.shadow_soft_size = 0.4
    light_data.energy = 0.0
    light = bpy.data.objects.new(f"{name}_light", light_data)
    _link(light, collection)
    light.parent = anchor
    light.location = (0.0, -0.35, head_height * 0.55)

    _animate_presence(animator, "steady", frame_start, frame_end, frame_count, fps, rng, frame_end >= frame_count)
    animator.rotation_euler = (0.0, 0.0, 0.0)
    animator.keyframe_insert(data_path="rotation_euler", frame=frame_start)
    animator.rotation_euler = (0.0, 0.0, math.radians(40.0 * (frame_end - frame_start) / fps))
    animator.keyframe_insert(data_path="rotation_euler", frame=frame_end)
    _set_interpolation(animator, "LINEAR", "rotation_euler")
    pulse = animation in ("pulse", "flicker", "pop")
    for frame in range(frame_start, frame_end + 1, 3):
        phase = (frame - frame_start) / fps
        level = 1.0 if not pulse else 0.75 + 0.25 * math.sin(phase * 2 * math.pi * 1.2)
        if frame < frame_start + 4:
            level *= (frame - frame_start) / 4.0
        light_data.energy = 55.0 * level
        light_data.keyframe_insert(data_path="energy", frame=frame)
    light_data.energy = 0.0
    light_data.keyframe_insert(data_path="energy", frame=min(frame_count, frame_end + 1))
    return OverlayBuild(
        name,
        "rule_glow",
        overlay.get("actor_id"),
        frame_start,
        frame_end,
        [anchor, animator, ground_ring, halo_ring, light],
    )


def _sparkles(
    name: str,
    overlay: dict[str, Any],
    track: ActorTrack | None,
    path: CameraPath,
    frame_count: int,
    fps: int,
    rng: Any,
    collection: Any,
) -> OverlayBuild:
    color = str(overlay.get("color", "#fff3a0"))
    frame_start, frame_end = _window(overlay, frame_count)
    material = _glow_material(f"overlay_{color}", color, strength=3.0)
    if track is not None:
        centers = _smoothed([Vector(point) for point in track.head], 7)
        centers = [center - Vector((0.0, 0.0, 0.35)) for center in centers]
    else:
        centers = _free_anchor_points(path)
    anchor = add_empty(f"{name}_anchor", collection=collection)
    for index, center in enumerate(centers):
        _key_location(anchor, index + 1, center)
    _set_interpolation(anchor, "LINEAR")
    objects: list[Any] = [anchor]
    span = max(4, frame_end - frame_start)
    for index in range(18):
        size = rng.uniform(0.03, 0.06)
        sparkle = _mesh_object(
            f"{name}_spark{index}",
            _cubes_mesh(f"{name}_spark{index}_mesh", [(0.0, 0.0, 0.0)], size),
            material,
            anchor,
            collection,
        )
        angle = rng.uniform(0, 2 * math.pi)
        radius = rng.uniform(0.25, 0.6)
        base_z = rng.uniform(-0.6, 0.5)
        rise = rng.uniform(0.25, 0.7)
        swirl = rng.uniform(0.6, 1.6) * (1 if rng.random() < 0.5 else -1)
        phase = rng.uniform(0, 1)
        _key_scale(sparkle, 1, 0.0)
        for step in range(0, span + 1, 2):
            frame = frame_start + step
            t = step / span
            current = angle + swirl * t * 2.0
            local_z = base_z + rise * ((t + phase) % 1.0)
            sparkle.location = (math.cos(current) * radius, math.sin(current) * radius, local_z)
            sparkle.keyframe_insert(data_path="location", frame=frame)
            twinkle = 0.5 + 0.5 * math.sin((t * 6.0 + phase) * 2 * math.pi)
            envelope = min(1.0, step / 4.0, (span - step) / 4.0 + 0.001)
            _key_scale(sparkle, frame, max(0.0, envelope) * (0.4 + 0.6 * twinkle))
        _key_scale(sparkle, frame_end + 1, 0.0)
        objects.append(sparkle)
    return OverlayBuild(name, "sparkles", overlay.get("actor_id"), frame_start, frame_end, objects)


# ---------------------------------------------------------------------------
# Shadow double
# ---------------------------------------------------------------------------


def _shadow_material(name: str) -> Any:
    """Near-black, see-through, matte material: alpha blended, no emission, casts no shadow."""
    material = bpy.data.materials.new(name=name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        output = nodes.get("Material Output") or nodes.new("ShaderNodeOutputMaterial")
        material.node_tree.links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba(SHADOW_DOUBLE_HEX)
    bsdf.inputs["Roughness"].default_value = 1.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.0
    bsdf.inputs["Alpha"].default_value = SHADOW_DOUBLE_ALPHA
    material.diffuse_color = hex_to_linear_rgba(SHADOW_DOUBLE_HEX, SHADOW_DOUBLE_ALPHA)
    if hasattr(material, "surface_render_method"):  # Eevee Next (Blender 4.2+)
        material.surface_render_method = "BLENDED"
    for attribute, value in (("blend_method", "BLEND"), ("shadow_method", "NONE")):  # Eevee Legacy
        if hasattr(material, attribute):
            with contextlib.suppress(TypeError, ValueError):
                setattr(material, attribute, value)
    # One translucent layer per box: back faces are culled so each part darkens the scene once. Transparency
    # overlap stays ON: with it off Eevee's per-object depth prepass hides most of the beveled torso and head.
    material.use_backface_culling = True
    for attribute in ("use_transparency_overlap", "show_transparent_back"):
        if hasattr(material, attribute):
            setattr(material, attribute, True)
    return material


def _rotated(x: float, y: float, degrees: float) -> tuple[float, float]:
    angle = math.radians(degrees)
    return (x * math.cos(angle) - y * math.sin(angle), x * math.sin(angle) + y * math.cos(angle))


def _shadow_side(path: CameraPath, track: ActorTrack, rotation_deg: float, half_height: float) -> float:
    """+1 or -1: the side of the actor (its local +X or -X) that keeps the double nearer the frame center."""
    side = Vector((*_rotated(1.0, 0.0, rotation_deg), 0.0))
    score = 0.0
    count = len(track.root)
    for index in sorted({0, (count - 1) // 2, count - 1}):
        center = Vector(track.root[index]) + Vector((0.0, 0.0, half_height))
        u_minus = project(path, index, center - side * 0.4)[0]
        u_plus = project(path, index, center + side * 0.4)[0]
        score += abs(u_minus - 0.5) - abs(u_plus - 0.5)
    # A centered actor ties (up to rounding noise): default to its +X side (screen-right when facing the camera).
    return 1.0 if score >= -SHADOW_SIDE_TIE else -1.0


def _offset_transform(transform: dict[str, Any], dx: float, dy: float) -> dict[str, Any]:
    moved = dict(transform)
    moved["x"] = float(transform.get("x", 0.0)) + dx
    moved["y"] = float(transform.get("y", 0.0)) + dy
    moved["z"] = 0.0
    return moved


def _shadow_double(
    name: str,
    overlay_index: int,
    overlay: dict[str, Any],
    shot: dict[str, Any],
    spec: dict[str, Any],
    track: ActorTrack,
    path: CameraPath,
    frame_count: int,
    fps: int,
    seed: int,
    collection: Any,
) -> OverlayBuild:
    """A dark, translucent copy of the actor beside and slightly behind it, performing a clip.

    With no ``clip`` the double mirrors the actor's own action ``SHADOW_DOUBLE_LEAD_S`` ahead in time, so it
    visibly does what the actor is about to do. It stands on the floor (a seated actor's double sits on the floor).
    """
    actor_id = str(overlay["actor_id"])
    frame_start, frame_end = _window(overlay, frame_count)
    action = next((item for item in shot.get("actions") or [] if item.get("actor_id") == actor_id), None) or {}
    first = track.root[0]
    start = dict(action.get("start") or {"x": first[0], "y": first[1], "z": 0.0, "rotation_deg": 0.0})
    end = dict(action.get("end") or start)
    rotation = float(start.get("rotation_deg", 0.0))

    rig = characters.build_character({**spec, "id": f"{actor_id}_double{overlay_index}"}, collection)
    width = float((rig.extras.get("dims") or {}).get("torso_width", 0.5))
    side = _shadow_side(path, track, rotation, float(rig.height) * 0.5)
    lateral = side * max(SHADOW_DOUBLE_MIN_SIDE, width * SHADOW_DOUBLE_SIDE_WIDTHS)
    # The character faces local -Y, so "behind" is local +Y.
    dx, dy = _rotated(lateral, SHADOW_DOUBLE_BEHIND, rotation)
    double_start = _offset_transform(start, dx, dy)
    double_end = _offset_transform(end, dx, dy)
    rig.root.location = (double_start["x"], double_start["y"], 0.0)
    rig.root.rotation_euler = (0.0, 0.0, math.radians(rotation))

    intensity = float(action.get("intensity", 0.7))
    # Same motion seed as the actor (render_project.animate_actors), so a mirroring double matches it exactly.
    rng = seeded_random(seed, f"{shot['id']}:{actor_id}:motion")
    clip = overlay.get("clip")
    if clip:
        clip = str(clip)
        travel = math.hypot(double_end["x"] - double_start["x"], double_end["y"] - double_start["y"])
        if clip in ("walk", "run") and travel < 0.3:
            # The actor stays put: the double sets off along the actor's facing.
            double_end = _offset_transform(double_start, *_rotated(0.0, -SHADOW_DOUBLE_TRAVEL, rotation))
        clip_end = max(frame_end, frame_start + 2)
        animation.apply_clip(rig, clip, frame_start, clip_end, double_start, double_end, intensity, fps, rng)
    else:
        lead = round(SHADOW_DOUBLE_LEAD_S * fps)
        clip = str(action.get("clip", "idle"))
        animation.apply_clip(rig, clip, 1 - lead, frame_count - lead, double_start, double_end, intensity, fps, rng)

    material = _shadow_material(f"SF_{name}_shade")
    meshes: list[Any] = []
    for obj in rig.root.children_recursive:
        if obj.type != "MESH":
            continue
        if not obj.material_slots:
            obj.data.materials.append(None)
        for slot in obj.material_slots:
            # Object-linked slots: the actor's (possibly shared) mesh data keeps its own materials.
            slot.link = "OBJECT"
            slot.material = material
        if hasattr(obj, "visible_shadow"):
            obj.visible_shadow = False
        meshes.append(obj)

    # Presence: the double is absent outside its window and fades in / out through the material alpha.
    root = rig.root
    if frame_start > 1:
        _key_scale(root, frame_start - 1, 0.0)
    _key_scale(root, frame_start, 1.0)
    if frame_end < frame_count:
        _key_scale(root, frame_end, 1.0)
        _key_scale(root, frame_end + 1, 0.0)
    _set_interpolation(root, "CONSTANT", "scale")
    alpha = material.node_tree.nodes["Principled BSDF"].inputs["Alpha"]
    fade = max(1, min(SHADOW_DOUBLE_FADE_FRAMES, (frame_end - frame_start) // 3))
    keys = [(frame_start, 0.0 if frame_start > 1 else SHADOW_DOUBLE_ALPHA), (frame_start + fade, SHADOW_DOUBLE_ALPHA)]
    if frame_end < frame_count:
        keys += [(frame_end - fade, SHADOW_DOUBLE_ALPHA), (frame_end, 0.0)]
    for frame, value in keys:
        alpha.default_value = value
        alpha.keyframe_insert("default_value", frame=frame)
    return OverlayBuild(name, "shadow_double", actor_id, frame_start, frame_end, [root, *meshes])


def build_overlays(
    shot: dict[str, Any],
    frame_count: int,
    fps: int,
    tracks: dict[str, ActorTrack],
    rigs: dict[str, Any],
    path: CameraPath,
    seed: int,
    collection: bpy.types.Collection,
    character_specs: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[OverlayBuild], list[str]]:
    """Create every overlay in ``shot['overlays']``. Returns builds and human-readable notes.

    ``character_specs`` (id -> CharacterSpec dict) is needed by ``shadow_double``, which rebuilds the actor's body.
    """
    overlays = list(shot.get("overlays") or [])
    builds: list[OverlayBuild] = []
    notes: list[str] = []
    # Glyphs over the same actor sit side by side, spaced by their measured widths (a wide word never overlaps
    # an icon next to it).
    stacks: dict[str | None, list[int]] = {}
    for overlay_index, overlay in enumerate(overlays):
        if str(overlay["kind"]) in FLOATING_KINDS:
            stacks.setdefault(overlay.get("actor_id"), []).append(overlay_index)
    stack_offset_by_index: dict[int, float] = {}
    for indices in stacks.values():
        halves = [_overlay_half_width(overlays[index], _overlay_bodies(overlays[index]) or None) for index in indices]
        offsets = stack_offsets(halves) if len(indices) > 1 else [0.0]
        stack_offset_by_index.update(zip(indices, offsets, strict=True))
    # Floating glyphs over an actor that also wears a rule-glow halo float above the halo, not through it.
    haloed = {overlay.get("actor_id") for overlay in overlays if str(overlay["kind"]) == "rule_glow"}
    for overlay_index, overlay in enumerate(overlays):
        kind = str(overlay["kind"])
        actor_id = overlay.get("actor_id")
        name = f"SF_Overlay_{overlay_index}_{kind}"
        rng = seeded_random(seed, f"{shot['id']}:{name}")
        track = tracks.get(actor_id) if actor_id else None
        if actor_id and track is None:
            notes.append(f"{name}: actor {actor_id} is not in the scene; overlay placed free in frame")
        rig = rigs.get(actor_id) if actor_id else None
        head_half = 0.25
        head_size = 0.5
        if rig is not None:
            head_size = float(getattr(rig, "head_size", 0.5))
            head_half = float(rig.extras.get("crown_offset", head_size / 2.0))
        if kind in FLOATING_KINDS:
            float_base = head_half + (RULE_GLOW_HALO_CLEARANCE if actor_id and actor_id in haloed else 0.0)
            builds.append(
                _floating_overlay(
                    name,
                    overlay,
                    stack_offset_by_index.get(overlay_index, 0.0),
                    track,
                    float_base,
                    head_size,
                    path,
                    frame_count,
                    fps,
                    rng,
                    collection,
                    notes,
                )
            )
        elif kind == "rule_glow":
            if track is None:
                # A rule glow needs a body to surround; fall back to sparkles in the frame.
                builds.append(_sparkles(name, overlay, None, path, frame_count, fps, rng, collection))
                notes.append(f"{name}: rule_glow without actor rendered as sparkles")
                continue
            width = 0.9 * (float(getattr(rig, "height", 1.9)) / 1.9 if rig is not None else 1.0)
            builds.append(_rule_glow(name, overlay, track, head_half, width, frame_count, fps, rng, collection))
        elif kind == "sparkles":
            builds.append(_sparkles(name, overlay, track, path, frame_count, fps, rng, collection))
        elif kind == "shadow_double":
            spec = (character_specs or {}).get(str(actor_id)) if actor_id else None
            if track is None or spec is None:
                notes.append(f"{name}: shadow_double needs actor {actor_id} in the scene; skipped")
                continue
            builds.append(
                _shadow_double(
                    name, overlay_index, overlay, shot, spec, track, path, frame_count, fps, seed, collection
                )
            )
        else:
            notes.append(f"{name}: unsupported overlay kind {kind}")
    return builds, notes
