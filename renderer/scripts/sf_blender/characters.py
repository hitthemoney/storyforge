"""Procedural blocky voxel characters, facial expressions and blinks (runs inside Blender).

Only the Python standard library, ``bpy`` and ``mathutils`` are used. Every part is built with the
data API (no ``bpy.ops``) so building is fast and independent of the UI context.

Character layout (all in the root's local space; the character faces -Y at rest):

    root (Empty, world placement)
      body (Empty at the hip center: bob, whole-body lean, sit/fall offsets)
        pelvis (mesh)
        leg_l / leg_r (thigh pivot at the hip joint, carries coat tails / apron skirt) -> shin -> foot -> shoe
        torso (Empty at the hip center: spine lean)
          chest, waistband, jacket/coat shell, backpack, badge, scarf (meshes)
          arm_l / arm_r (shoulder pivot) -> forearm (elbow pivot) -> hand
          neck_look (Empty at the top of the neck, used by look-at)
            head (Empty at the bottom of the head: nod/turn/tilt)
              head cube, ears, nose, hair, accessories, face pieces

``arm_l``/``leg_l``/``eye_l`` sit on the -X side (screen-left when the character faces the camera),
matching the rotation conventions documented on ``CharacterRig``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import bpy
from mathutils import Euler, Vector

from .common import (
    BASE_CHARACTER_HEIGHT,
    BUILD_HEIGHT_FACTORS,
    BUILD_WIDTH_FACTORS,
    CharacterRig,
    add_beveled_cube,
    add_empty,
    adjust_hex,
    make_material,
)

HIDDEN_SCALE = 0.001

EYE_WHITE_HEX = "#f8f8f3"
PUPIL_HEX = "#1c1a26"
CATCHLIGHT_HEX = "#ffffff"
MOUTH_HEX = "#5b2431"
MOUTH_INNER_HEX = "#34121b"
TEETH_HEX = "#fbfbf4"
TONGUE_HEX = "#d8606c"
BLUSH_HEX = "#ff8a9e"
TEAR_HEX = "#7fd3ff"
GOLD_HEX = "#f2c23a"
GEM_HEX = "#e8304a"
WHITE_COAT_HEX = "#f4f6f8"
APRON_HEX = "#f3efe4"
LENS_FRAME_HEX = "#23212b"

DEFAULT_ACCESSORY_COLORS = {
    "hat": "#3b3346",
    "cap": "#2f6fd6",
    "backpack": "#4a6fa5",
    "scarf": "#c8372d",
    "bow": "#ff5f9e",
    "headphones": "#2b2b33",
}

LEG_FRACTIONS = {"child": 0.44, "teen": 0.49, "adult": 0.5, "elder": 0.48, "broad": 0.48, "slim": 0.52}

EXPRESSIONS = (
    "neutral",
    "happy",
    "sad",
    "angry",
    "surprised",
    "afraid",
    "worried",
    "determined",
    "crying",
    "smirk",
    "confused",
)


# ---------------------------------------------------------------------------
# Dimensions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BodyDims:
    """Measured dimensions of one character (Blender units)."""

    height: float
    head_size: float
    neck: float
    leg_length: float
    torso_height: float
    torso_width: float
    torso_depth: float
    arm_width: float
    upper_arm: float
    forearm: float
    hand: float
    leg_width: float
    leg_depth: float
    thigh: float
    shin: float
    foot_height: float
    toe: float
    face_scale: float

    @property
    def hip_z(self) -> float:
        return self.leg_length

    @property
    def shoulder_top_z(self) -> float:
        return self.leg_length + self.torso_height

    @property
    def shoulder_pivot_z(self) -> float:
        return self.shoulder_top_z - self.arm_width / 2.0

    @property
    def arm_length(self) -> float:
        return self.arm_width / 2.0 + self.upper_arm + self.forearm + self.hand

    @property
    def head_center_z(self) -> float:
        return self.height - self.head_size / 2.0

    def as_dict(self) -> dict[str, float]:
        values = {name: getattr(self, name) for name in self.__dataclass_fields__}
        values.update(
            hip_z=self.hip_z,
            shoulder_top_z=self.shoulder_top_z,
            shoulder_pivot_z=self.shoulder_pivot_z,
            arm_length=self.arm_length,
            head_center_z=self.head_center_z,
        )
        return values


def compute_dimensions(spec: dict[str, Any]) -> BodyDims:
    """Derive every body measurement from a ``CharacterSpec`` dict (mirrors ``models/blocking.py``)."""
    proportions = spec.get("proportions") or {}
    build = str(proportions.get("build", "adult"))
    relative_height = float(proportions.get("height", 1.0))
    relative_width = float(proportions.get("width", 1.0))
    head_scale = float(proportions.get("head_scale", 1.0))
    build_height = BUILD_HEIGHT_FACTORS.get(build, 1.0)
    build_width = BUILD_WIDTH_FACTORS.get(build, 1.0)

    height = BASE_CHARACTER_HEIGHT * build_height * relative_height
    head_size = 0.5 * head_scale * build_height**0.5
    body_scale = height / BASE_CHARACTER_HEIGHT
    width_factor = build_width * relative_width
    neck = 0.05 * body_scale
    body_height = height - head_size - neck
    leg_length = body_height * LEG_FRACTIONS.get(build, 0.5)
    torso_height = body_height - leg_length

    torso_width = 0.47 * width_factor * (0.55 + 0.45 * body_scale)
    arm_width = 0.175 * (0.85 + 0.15 * width_factor) * (0.6 + 0.4 * body_scale)
    if build == "slim":
        arm_width *= 0.9
    torso_depth = 0.27 * (0.6 + 0.4 * body_scale) * (0.85 + 0.15 * width_factor)
    foot_height = 0.075 * body_scale
    thigh = (leg_length - foot_height) * 0.5
    shin = leg_length - foot_height - thigh
    return BodyDims(
        height=height,
        head_size=head_size,
        neck=neck,
        leg_length=leg_length,
        torso_height=torso_height,
        torso_width=torso_width,
        torso_depth=torso_depth,
        arm_width=arm_width,
        upper_arm=torso_height * 0.44,
        forearm=torso_height * 0.38,
        hand=torso_height * 0.2,
        leg_width=torso_width / 2.0 - 0.006,
        leg_depth=torso_depth * 0.92,
        thigh=thigh,
        shin=shin,
        foot_height=foot_height,
        toe=0.06 * body_scale,
        face_scale=head_size / 0.5,
    )


# ---------------------------------------------------------------------------
# Mesh helpers
# ---------------------------------------------------------------------------

Box = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]


def _box(
    size: tuple[float, float, float],
    center: tuple[float, float, float],
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Box:
    return (size, center, rotation_deg)


_CUBE_FACES = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


def add_box_cluster(
    name: str,
    boxes: list[Box],
    material: bpy.types.Material,
    parent: bpy.types.Object,
    collection: bpy.types.Collection,
    bevel: float = 0.015,
) -> bpy.types.Object:
    """One mesh object made of several (optionally rotated) boxes, built with the data API."""
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int, int]] = []
    smallest = 1.0
    for size, center, rotation_deg in boxes:
        half = Vector(size) / 2.0
        smallest = min(smallest, *size)
        rotation = Euler(tuple(math.radians(value) for value in rotation_deg), "XYZ").to_matrix()
        offset = len(vertices)
        for corner_x, corner_y, corner_z in (
            (-1, -1, -1),
            (1, -1, -1),
            (1, 1, -1),
            (-1, 1, -1),
            (-1, -1, 1),
            (1, -1, 1),
            (1, 1, 1),
            (-1, 1, 1),
        ):
            local = Vector((corner_x * half.x, corner_y * half.y, corner_z * half.z))
            world = rotation @ local + Vector(center)
            vertices.append((world.x, world.y, world.z))
        faces.extend(tuple(offset + index for index in face) for face in _CUBE_FACES)
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    obj.data.materials.append(material)
    obj.parent = parent
    if bevel > 0.0:
        modifier = obj.modifiers.new(name="Bevel", type="BEVEL")
        modifier.width = min(bevel, smallest * 0.4)
        modifier.segments = 2
        modifier.limit_method = "ANGLE"
    return obj


class _PartBuilder:
    """Small helper that keeps track of the collection, actor prefix and created meshes."""

    def __init__(self, actor_id: str, collection: bpy.types.Collection) -> None:
        self.actor_id = actor_id
        self.collection = collection
        self.meshes: list[bpy.types.Object] = []

    def name(self, part: str) -> str:
        return f"SF_{self.actor_id}_{part}"

    def cube(
        self,
        part: str,
        size: tuple[float, float, float],
        location: tuple[float, float, float],
        material: bpy.types.Material,
        parent: bpy.types.Object,
        bevel: float = 0.02,
    ) -> bpy.types.Object:
        obj = add_beveled_cube(
            self.name(part), size, location, material, parent=parent, bevel=bevel, collection=self.collection
        )
        self.meshes.append(obj)
        return obj

    def cluster(
        self,
        part: str,
        boxes: list[Box],
        material: bpy.types.Material,
        parent: bpy.types.Object,
        bevel: float = 0.015,
    ) -> bpy.types.Object | None:
        if not boxes:
            return None
        obj = add_box_cluster(self.name(part), boxes, material, parent, self.collection, bevel=bevel)
        self.meshes.append(obj)
        return obj

    def empty(
        self, part: str, location: tuple[float, float, float], parent: bpy.types.Object | None
    ) -> bpy.types.Object:
        return add_empty(self.name(part), location, parent=parent, collection=self.collection)


def _mat(part: str, color_hex: str, **kwargs: Any) -> bpy.types.Material:
    return make_material(f"char_{part}_{color_hex.lstrip('#')}", color_hex, **kwargs)


# ---------------------------------------------------------------------------
# Hair
# ---------------------------------------------------------------------------


def _hash_unit(index: int, salt: int) -> float:
    """Deterministic pseudo-random value in [-1, 1] (independent of Python's hash seed)."""
    value = (index * 73856093) ^ (salt * 19349663)
    value = (value * 1103515245 + 12345) & 0x7FFFFFFF
    return (value % 2001) / 1000.0 - 1.0


def _hair_boxes(style: str, half: float, k: float, covered_top: bool) -> tuple[list[Box], float]:
    """Return hair boxes in head-local space (head cube spans z 0..2*half) and the hair top z."""
    top = 2.0 * half
    thick = 0.07 * k
    over = 0.014 * k
    width = 2.0 * half + 2.0 * over
    boxes: list[Box] = []

    def cap(thickness: float) -> None:
        boxes.append(_box((width, width, thickness), (0.0, 0.0, top + thickness / 2.0 - 0.01 * k)))

    def back(z_bottom: float, depth: float = thick * 0.8) -> None:
        z_top = top + 0.01 * k
        boxes.append(
            _box((width, depth, z_top - z_bottom), (0.0, half + depth / 2.0 - 0.012 * k, (z_top + z_bottom) / 2))
        )

    def sides(z_bottom: float, depth: float = thick * 0.75, front_y: float = -half + 0.04 * k) -> None:
        z_top = top + 0.01 * k
        y_back = half + over
        length_y = y_back - front_y
        for sign in (-1.0, 1.0):
            boxes.append(
                _box(
                    (depth, length_y, z_top - z_bottom),
                    (sign * (half + depth / 2.0 - 0.012 * k), (y_back + front_y) / 2.0, (z_top + z_bottom) / 2.0),
                )
            )

    def fringe(lengths: list[float], depth: float = thick * 0.7) -> None:
        count = len(lengths)
        segment = width / count
        for index, length in enumerate(lengths):
            x_center = -width / 2.0 + segment * (index + 0.5)
            z_bottom = top - length
            boxes.append(
                _box(
                    (segment + 0.002, depth, length + 0.01 * k),
                    (x_center, -half - depth / 2.0 + 0.012 * k, (top + 0.01 * k + z_bottom) / 2.0),
                )
            )

    hair_top = top
    if style == "bald":
        return boxes, top
    if style == "buzz":
        boxes.append(_box((width - 0.01 * k, width - 0.01 * k, 0.035 * k), (0.0, 0.0, top + 0.012 * k)))
        back(0.85 * half, depth=0.03 * k)
        sides(1.12 * half, depth=0.03 * k, front_y=-half + 0.08 * k)
        fringe([0.06 * k] * 5, depth=0.025 * k)
        return boxes, top + 0.03 * k
    if style == "short":
        cap(thick)
        back(0.55 * half)
        sides(1.12 * half)
        fringe([0.13 * k, 0.16 * k, 0.12 * k, 0.09 * k, 0.07 * k])
        hair_top = top + thick - 0.01 * k
    elif style == "spiky":
        cap(thick)
        back(0.6 * half)
        sides(1.15 * half)
        fringe([0.1 * k, 0.15 * k, 0.09 * k, 0.14 * k, 0.08 * k])
        hair_top = top + thick - 0.01 * k
        if not covered_top:
            spike = 0.13 * k
            positions = [
                (-0.55, -0.55),
                (0.1, -0.6),
                (0.6, -0.35),
                (-0.3, 0.05),
                (0.35, 0.25),
                (-0.6, 0.55),
                (0.1, 0.62),
            ]
            for index, (px, py) in enumerate(positions):
                lift = spike * (0.35 + 0.15 * _hash_unit(index, 7))
                boxes.append(
                    _box(
                        (spike, spike, spike * 1.6),
                        (px * half * 0.85, py * half * 0.85, hair_top + lift),
                        (18.0 * _hash_unit(index, 3), 18.0 * _hash_unit(index, 5), 45.0),
                    )
                )
    elif style == "bob":
        cap(thick)
        back(0.28 * half, depth=thick)
        sides(0.3 * half, depth=thick * 0.9, front_y=-half - 0.02 * k)
        fringe([0.17 * k, 0.19 * k, 0.19 * k, 0.19 * k, 0.17 * k, 0.15 * k])
        for sign in (-1.0, 1.0):
            boxes.append(
                _box((thick * 1.15, 2.0 * half * 0.7, 0.08 * k), (sign * (half + thick * 0.45), 0.05 * k, 0.32 * half))
            )
        hair_top = top + thick - 0.01 * k
    elif style == "long":
        cap(thick)
        boxes.append(
            _box((width + 0.02 * k, thick * 1.1, top + 0.32 * k), (0.0, half + thick * 0.5, top / 2.0 - 0.15 * k))
        )
        sides(-0.12 * k, depth=thick * 0.9, front_y=-half - 0.02 * k)
        fringe([0.12 * k, 0.17 * k, 0.2 * k, 0.17 * k, 0.12 * k, 0.1 * k], depth=thick * 0.75)
        hair_top = top + thick - 0.01 * k
    elif style == "ponytail":
        cap(thick)
        back(0.45 * half)
        sides(1.0 * half)
        fringe([0.1 * k, 0.14 * k, 0.16 * k, 0.12 * k, 0.09 * k])
        hair_top = top + thick - 0.01 * k
        boxes.append(
            _box(
                (0.15 * k, 0.15 * k, 0.5 * k), (0.0, half + thick + 0.07 * k, 0.95 * half - 0.12 * k), (-14.0, 0.0, 0.0)
            )
        )
    elif style == "bun":
        cap(thick)
        back(0.5 * half)
        sides(1.05 * half)
        fringe([0.08 * k, 0.11 * k, 0.12 * k, 0.11 * k, 0.08 * k])
        hair_top = top + thick - 0.01 * k
        if not covered_top:
            # A rounded knot: narrow neck, wide middle, narrow crown (a straight stack reads as a top hat).
            boxes.append(_box((0.17 * k, 0.16 * k, 0.05 * k), (0.0, 0.66 * half, hair_top + 0.015 * k)))
            boxes.append(_box((0.25 * k, 0.23 * k, 0.1 * k), (0.0, 0.66 * half, hair_top + 0.085 * k)))
            boxes.append(_box((0.19 * k, 0.17 * k, 0.05 * k), (0.0, 0.66 * half, hair_top + 0.155 * k)))
            boxes.append(_box((0.11 * k, 0.1 * k, 0.025 * k), (0.0, 0.66 * half, hair_top + 0.19 * k)))
    elif style == "curly":
        puff = 0.15 * k
        grid = 4
        for row in range(grid):
            for column in range(grid):
                index = row * grid + column
                px = -half + (column + 0.5) * (2 * half / grid)
                py = -half + (row + 0.5) * (2 * half / grid)
                jitter = 0.025 * k * _hash_unit(index, 11)
                boxes.append(_box((puff, puff, puff), (px, py, top + 0.035 * k + jitter)))
        for level in range(3):
            z_center = top - 0.05 * k - level * 0.12 * k
            for column in range(4):
                index = 100 + level * 10 + column
                px = -half + (column + 0.5) * (2 * half / 4)
                jitter = 0.02 * k * _hash_unit(index, 13)
                boxes.append(_box((puff, puff * 0.9, puff), (px, half + 0.03 * k + jitter, z_center)))
            for sign in (-1.0, 1.0):
                for row in range(3):
                    index = 200 + level * 10 + row + (5 if sign > 0 else 0)
                    py = -half * 0.45 + row * half * 0.7
                    jitter = 0.02 * k * _hash_unit(index, 17)
                    if level == 2 and row == 0:
                        continue
                    boxes.append(_box((puff * 0.85, puff, puff), (sign * (half + 0.025 * k + jitter), py, z_center)))
        for column in range(5):
            px = -half + (column + 0.5) * (2 * half / 5)
            boxes.append(_box((puff * 0.95, puff * 0.6, puff * 0.8), (px, -half - 0.02 * k, top - 0.03 * k)))
        boxes.append(_box((width, width * 0.9, 0.07 * k), (0.0, 0.0, top + 0.02 * k)))
        hair_top = top + 0.1 * k
    elif style == "mohawk":
        boxes.append(_box((width - 0.01 * k, width - 0.01 * k, 0.02 * k), (0.0, 0.0, top + 0.005 * k)))
        hair_top = top + 0.015 * k
        if not covered_top:
            heights = [0.16, 0.2, 0.22, 0.19, 0.14]
            segment = (2.0 * half + 0.04 * k) / len(heights)
            for index, height in enumerate(heights):
                py = -half - 0.02 * k + segment * (index + 0.5)
                boxes.append(_box((0.14 * k, segment + 0.004, height * k), (0.0, py, top + height * k / 2.0)))
            boxes.append(_box((0.14 * k, 0.06 * k, 0.12 * k), (0.0, half + 0.03 * k, top - 0.02 * k)))
    else:
        cap(thick)
        back(0.55 * half)
        sides(1.12 * half)
        fringe([0.12 * k] * 5)
        hair_top = top + thick - 0.01 * k
    return boxes, hair_top


# ---------------------------------------------------------------------------
# Face
# ---------------------------------------------------------------------------

FACE_STYLE_EYES = {
    # (eye width, eye height, pupil width, pupil height, base lid amount)
    "round_eyes": (0.115, 0.135, 0.068, 0.09, 0.0),
    "square_eyes": (0.13, 0.13, 0.08, 0.08, 0.0),
    "sleepy_eyes": (0.125, 0.11, 0.07, 0.075, 0.42),
    "wide_eyes": (0.12, 0.165, 0.058, 0.075, 0.0),
    "freckled": (0.115, 0.135, 0.068, 0.09, 0.0),
    "bearded": (0.115, 0.13, 0.068, 0.085, 0.05),
}


def _build_face(
    builder: _PartBuilder,
    head: bpy.types.Object,
    dims: BodyDims,
    face_style: str,
    skin_hex: str,
    hair_hex: str,
    hair_style: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create every face piece slightly in front of the head's -Y face. Returns (face, info)."""
    k = dims.face_scale
    half = dims.head_size / 2.0
    front = -half
    eye_w, eye_h, pupil_w, pupil_h, base_lid = FACE_STYLE_EYES.get(face_style, FACE_STYLE_EYES["round_eyes"])
    eye_w *= k
    eye_h *= k
    pupil_w *= k
    pupil_h *= k
    eye_x = 0.118 * k
    eye_z = 0.47 * dims.head_size
    bearded = face_style == "bearded"
    mouth_depth = 0.032 * k if bearded else 0.0

    white_mat = _mat("eye_white", EYE_WHITE_HEX, roughness=0.35)
    pupil_mat = _mat("pupil", PUPIL_HEX, roughness=0.3)
    catch_mat = _mat("catchlight", CATCHLIGHT_HEX, roughness=0.2, emission_strength=0.6)
    brow_hex = adjust_hex(hair_hex, 0.72) if hair_style != "bald" else adjust_hex(skin_hex, 0.42)
    brow_mat = _mat("brow", brow_hex, roughness=0.8)
    lid_mat = _mat("lid", adjust_hex(skin_hex, 0.9), roughness=0.7)
    mouth_mat = _mat("mouth", MOUTH_HEX, roughness=0.6)
    inner_mat = _mat("mouth_inner", MOUTH_INNER_HEX, roughness=0.7)
    teeth_mat = _mat("teeth", TEETH_HEX, roughness=0.4)
    tongue_mat = _mat("tongue", TONGUE_HEX, roughness=0.6)
    blush_mat = _mat("blush", BLUSH_HEX, roughness=0.8, alpha=1.0)
    tear_mat = _mat("tear", TEAR_HEX, roughness=0.15, emission_strength=0.35)
    nose_mat = _mat("nose", adjust_hex(skin_hex, 0.93), roughness=0.7)

    face: dict[str, Any] = {}
    info: dict[str, Any] = {
        "eye_w": eye_w,
        "eye_h": eye_h,
        "pupil_w": pupil_w,
        "pupil_h": pupil_h,
        "base_lid": base_lid,
        "k": k,
    }
    small_bevel = 0.004 * k

    for side, sign in (("l", -1.0), ("r", 1.0)):
        group = builder.empty(f"eye_group_{side}", (sign * eye_x, front, eye_z), head)
        face[f"eye_group_{side}"] = group
        face[f"eye_{side}"] = builder.cube(
            f"eye_{side}", (eye_w, 0.014 * k, eye_h), (0.0, -0.007 * k, 0.0), white_mat, group, bevel=small_bevel
        )
        pupil = builder.cube(
            f"pupil_{side}",
            (pupil_w, 0.012 * k, pupil_h),
            (sign * -0.008 * k, -0.017 * k, -0.006 * k),
            pupil_mat,
            group,
            bevel=small_bevel,
        )
        face[f"pupil_{side}"] = pupil
        catch = 0.026 * k
        builder.cube(
            f"catchlight_{side}",
            (catch, 0.006 * k, catch),
            (pupil_w * 0.22, -0.008 * k, pupil_h * 0.24),
            catch_mat,
            pupil,
            bevel=0.0,
        )
        lid_pivot = builder.empty(f"lid_{side}", (sign * eye_x, front - 0.031 * k, eye_z + eye_h / 2 + 0.01 * k), head)
        builder.cube(
            f"lid_mesh_{side}",
            (eye_w + 0.026 * k, 0.01 * k, eye_h + 0.02 * k),
            (0.0, 0.0, -(eye_h + 0.02 * k) / 2.0),
            lid_mat,
            lid_pivot,
            bevel=small_bevel,
        )
        face[f"lid_{side}"] = lid_pivot
        face[f"brow_{side}"] = builder.cube(
            f"brow_{side}",
            (0.135 * k, 0.024 * k, 0.034 * k),
            (sign * (eye_x + 0.004 * k), front - 0.014 * k, eye_z + eye_h / 2.0 + 0.055 * k),
            brow_mat,
            head,
            bevel=small_bevel,
        )
        face[f"blush_{side}"] = builder.cube(
            f"blush_{side}",
            (0.075 * k, 0.008 * k, 0.036 * k),
            (sign * (eye_x + 0.035 * k), front - 0.005 * k, eye_z - eye_h / 2.0 - 0.045 * k),
            blush_mat,
            head,
            bevel=0.0,
        )
        tear_pivot = builder.empty(
            f"tear_pivot_{side}", (sign * (eye_x + 0.02 * k), front - 0.02 * k, eye_z - eye_h / 2.0 + 0.01 * k), head
        )
        face[f"tear_{side}"] = tear_pivot
        builder.cube(
            f"tear_mesh_{side}",
            (0.032 * k, 0.012 * k, 0.17 * k),
            (0.0, 0.0, -0.085 * k),
            tear_mat,
            tear_pivot,
            bevel=small_bevel,
        )
        builder.cube(
            f"tear_drop_{side}",
            (0.045 * k, 0.014 * k, 0.045 * k),
            (0.0, 0.0, -0.17 * k),
            tear_mat,
            tear_pivot,
            bevel=small_bevel,
        )

    mouth_z = 0.205 * dims.head_size
    mouth_y = front - 0.01 * k - mouth_depth
    face["mouth"] = builder.cube(
        "mouth", (0.12 * k, 0.02 * k, 0.032 * k), (0.0, mouth_y, mouth_z), mouth_mat, head, bevel=small_bevel
    )
    for side, sign in (("l", -1.0), ("r", 1.0)):
        face[f"mouth_corner_{side}"] = builder.cube(
            f"mouth_corner_{side}",
            (0.04 * k, 0.02 * k, 0.032 * k),
            (sign * 0.072 * k, mouth_y, mouth_z),
            mouth_mat,
            head,
            bevel=small_bevel,
        )
    mouth_open = builder.cube(
        "mouth_open",
        (0.14 * k, 0.016 * k, 0.1 * k),
        (0.0, mouth_y + 0.002 * k, mouth_z - 0.012 * k),
        inner_mat,
        head,
        bevel=small_bevel,
    )
    face["mouth_open"] = mouth_open
    builder.cube(
        "teeth", (0.12 * k, 0.006 * k, 0.026 * k), (0.0, -0.01 * k, 0.03 * k), teeth_mat, mouth_open, bevel=0.0
    )
    builder.cube(
        "tongue", (0.08 * k, 0.006 * k, 0.03 * k), (0.0, -0.01 * k, -0.032 * k), tongue_mat, mouth_open, bevel=0.0
    )

    builder.cube(
        "nose",
        (0.05 * k, 0.03 * k, 0.05 * k),
        (0.0, front - 0.012 * k, 0.33 * dims.head_size),
        nose_mat,
        head,
        0.008 * k,
    )

    if face_style == "freckled":
        freckle_mat = _mat("freckle", adjust_hex(skin_hex, 0.72), roughness=0.8)
        boxes: list[Box] = []
        for sign in (-1.0, 1.0):
            for offset_x, offset_z in ((0.0, 0.0), (0.035, 0.022), (0.05, -0.018), (-0.03, -0.02)):
                boxes.append(
                    _box(
                        (0.018 * k, 0.006 * k, 0.018 * k),
                        (
                            sign * (eye_x + offset_x * k),
                            front - 0.004 * k,
                            eye_z - eye_h / 2.0 - 0.035 * k + offset_z * k,
                        ),
                    )
                )
        builder.cluster("freckles", boxes, freckle_mat, head, bevel=0.0)
    if bearded:
        beard_mat = _mat("beard", adjust_hex(hair_hex, 0.92), roughness=0.9)
        beard_w = dims.head_size + 0.02 * k
        boxes = [
            _box((beard_w, 0.035 * k, 0.17 * k), (0.0, front - 0.012 * k, 0.07 * k)),
            _box((beard_w * 0.7, 0.05 * k, 0.07 * k), (0.0, front - 0.02 * k, -0.02 * k)),
            _box((0.17 * k, 0.03 * k, 0.04 * k), (0.0, front - 0.03 * k - mouth_depth * 0.3, mouth_z + 0.04 * k)),
        ]
        for sign in (-1.0, 1.0):
            boxes.append(_box((0.06 * k, 0.035 * k, 0.2 * k), (sign * (half - 0.025 * k), front - 0.012 * k, 0.2 * k)))
            boxes.append(
                _box((0.04 * k, dims.head_size * 0.55, 0.26 * k), (sign * (half + 0.012 * k), -half * 0.45, 0.14 * k))
            )
        builder.cluster("beard", boxes, beard_mat, head, bevel=0.01 * k)

    info["eye_x"] = eye_x
    info["eye_z"] = eye_z
    info["mouth_z"] = mouth_z
    return face, info


# ---------------------------------------------------------------------------
# Accessories
# ---------------------------------------------------------------------------


def _accessory_hex(accessory: str, accent: str | None) -> str:
    if accent and accessory in ("cap", "scarf", "bow", "backpack", "headphones", "hat"):
        return accent
    return DEFAULT_ACCESSORY_COLORS.get(accessory, GOLD_HEX)


def _build_head_accessories(
    builder: _PartBuilder,
    head: bpy.types.Object,
    dims: BodyDims,
    accessories: list[str],
    accent: str | None,
    hair_top: float,
    face_info: dict[str, Any],
) -> None:
    k = dims.face_scale
    half = dims.head_size / 2.0
    front = -half
    if "glasses" in accessories:
        frame_mat = _mat("glasses", LENS_FRAME_HEX, roughness=0.35, metallic=0.2)
        eye_x = face_info["eye_x"]
        eye_z = face_info["eye_z"]
        rim_w = face_info["eye_w"] + 0.06 * k
        rim_h = face_info["eye_h"] + 0.055 * k
        bar = 0.02 * k
        y = front - 0.05 * k
        boxes: list[Box] = []
        for sign in (-1.0, 1.0):
            cx = sign * eye_x
            boxes.append(_box((rim_w, bar, bar), (cx, y, eye_z + rim_h / 2.0)))
            boxes.append(_box((rim_w, bar, bar), (cx, y, eye_z - rim_h / 2.0)))
            boxes.append(_box((bar, bar, rim_h), (cx - rim_w / 2.0, y, eye_z)))
            boxes.append(_box((bar, bar, rim_h), (cx + rim_w / 2.0, y, eye_z)))
            boxes.append(
                _box(
                    (bar, half + 0.05 * k, bar),
                    (sign * (half + 0.012 * k), -half * 0.5 - 0.02 * k, eye_z + rim_h / 2.0),
                )
            )
            boxes.append(_box((0.05 * k, bar, bar), (sign * (half - 0.01 * k), y, eye_z + rim_h / 2.0)))
        boxes.append(_box((2 * eye_x - rim_w + 0.01 * k, bar, bar), (0.0, y, eye_z + 0.02 * k)))
        builder.cluster("glasses", boxes, frame_mat, head, bevel=0.004 * k)
    if "headphones" in accessories:
        color = _accessory_hex("headphones", accent)
        phone_mat = _mat("headphones", color, roughness=0.45)
        band = 0.045 * k
        boxes = [
            _box((dims.head_size + 0.12 * k, band * 1.2, band), (0.0, 0.0, hair_top + band / 2.0)),
        ]
        for sign in (-1.0, 1.0):
            boxes.append(
                _box(
                    (band, band * 1.2, hair_top - face_info["eye_z"]),
                    (sign * (half + 0.06 * k - band / 2), 0.0, (hair_top + face_info["eye_z"]) / 2),
                )
            )
            boxes.append(
                _box((0.08 * k, 0.17 * k, 0.17 * k), (sign * (half + 0.045 * k), 0.0, face_info["eye_z"] - 0.01 * k))
            )
        builder.cluster("headphones", boxes, phone_mat, head, bevel=0.012 * k)
    if "hat" in accessories:
        color = _accessory_hex("hat", None)
        hat_mat = _mat("hat", color, roughness=0.7)
        band_mat = _mat("hat_band", accent or "#c8372d", roughness=0.6)
        brim = dims.head_size + 0.2 * k
        base_z = hair_top - 0.02 * k
        builder.cluster(
            "hat",
            [
                _box((brim, brim, 0.04 * k), (0.0, 0.0, base_z + 0.02 * k)),
                _box((dims.head_size * 0.9, dims.head_size * 0.9, 0.26 * k), (0.0, 0.0, base_z + 0.17 * k)),
            ],
            hat_mat,
            head,
            bevel=0.012 * k,
        )
        builder.cluster(
            "hat_band",
            [_box((dims.head_size * 0.92, dims.head_size * 0.92, 0.05 * k), (0.0, 0.0, base_z + 0.07 * k))],
            band_mat,
            head,
            bevel=0.006 * k,
        )
    if "cap" in accessories:
        color = _accessory_hex("cap", accent)
        cap_mat = _mat("cap", color, roughness=0.6)
        base_z = hair_top - 0.03 * k
        width = dims.head_size + 0.05 * k
        builder.cluster(
            "cap",
            [
                _box((width, width, 0.14 * k), (0.0, 0.0, base_z + 0.07 * k)),
                _box((width * 0.84, 0.2 * k, 0.035 * k), (0.0, front - 0.1 * k, base_z + 0.02 * k)),
                _box((0.06 * k, 0.06 * k, 0.03 * k), (0.0, 0.0, base_z + 0.15 * k)),
            ],
            cap_mat,
            head,
            bevel=0.012 * k,
        )
    if "crown" in accessories:
        gold = _mat("gold", GOLD_HEX, roughness=0.25, metallic=0.85, emission_strength=0.15)
        gem = _mat("gem", GEM_HEX, roughness=0.15, emission_strength=0.8)
        span = dims.head_size * 0.82
        wall = 0.035 * k
        height = 0.12 * k
        base_z = hair_top - 0.015 * k
        boxes = []
        for sign in (-1.0, 1.0):
            boxes.append(_box((span, wall, height), (0.0, sign * span / 2.0, base_z + height / 2)))
            boxes.append(_box((wall, span, height), (sign * span / 2.0, 0.0, base_z + height / 2)))
        for px in (-1.0, 0.0, 1.0):
            for py in (-1.0, 1.0):
                boxes.append(
                    _box(
                        (0.06 * k, 0.06 * k, 0.06 * k),
                        (px * span / 2.0, py * span / 2.0, base_z + height + 0.025 * k),
                        (45.0, 0.0, 0.0) if px == 0.0 else (0.0, 45.0, 0.0),
                    )
                )
        builder.cluster("crown", boxes, gold, head, bevel=0.006 * k)
        builder.cube(
            "crown_gem",
            (0.05 * k, 0.02 * k, 0.05 * k),
            (0.0, -span / 2.0 - 0.02 * k, base_z + height / 2),
            gem,
            head,
            0.006 * k,
        )
    if "bow" in accessories:
        color = _accessory_hex("bow", accent)
        bow_mat = _mat("bow", color, roughness=0.5)
        center = (half * 0.55, -half * 0.25, hair_top + 0.03 * k)
        builder.cluster(
            "bow",
            [
                _box((0.06 * k, 0.06 * k, 0.06 * k), center),
                _box(
                    (0.1 * k, 0.05 * k, 0.1 * k),
                    (center[0] - 0.075 * k, center[1], center[2] + 0.01 * k),
                    (0.0, -15.0, 0.0),
                ),
                _box(
                    (0.1 * k, 0.05 * k, 0.1 * k),
                    (center[0] + 0.075 * k, center[1], center[2] + 0.01 * k),
                    (0.0, 15.0, 0.0),
                ),
            ],
            bow_mat,
            head,
            bevel=0.01 * k,
        )


def _build_body_accessories(
    builder: _PartBuilder,
    torso: bpy.types.Object,
    body: bpy.types.Object,
    dims: BodyDims,
    accessories: list[str],
    accent: str | None,
    front_y: float,
) -> None:
    th = dims.torso_height
    tw = dims.torso_width
    td = dims.torso_depth
    if "backpack" in accessories:
        color = _accessory_hex("backpack", accent)
        pack_mat = _mat("backpack", color, roughness=0.7)
        strap_mat = _mat("backpack_strap", adjust_hex(color, 0.65), roughness=0.7)
        builder.cluster(
            "backpack",
            [
                _box((tw * 0.78, td * 0.55, th * 0.68), (0.0, td / 2 + td * 0.27, th * 0.52)),
                _box((tw * 0.6, td * 0.2, th * 0.3), (0.0, td / 2 + td * 0.6, th * 0.36)),
            ],
            pack_mat,
            torso,
            bevel=0.02,
        )
        boxes: list[Box] = []
        for sign in (-1.0, 1.0):
            boxes.append(_box((tw * 0.13, 0.02, th * 0.72), (sign * tw * 0.27, front_y - 0.012, th * 0.6)))
            boxes.append(_box((tw * 0.13, td + 0.04, 0.025), (sign * tw * 0.27, 0.0, th + 0.008)))
        builder.cluster("backpack_straps", boxes, strap_mat, torso, bevel=0.006)
    if "scarf" in accessories:
        color = _accessory_hex("scarf", accent)
        scarf_mat = _mat("scarf", color, roughness=0.85, voxel_noise=0.12)
        neck_w = dims.head_size * 0.62
        ring = 0.07 * dims.face_scale
        z = th + dims.neck * 0.25
        boxes = [
            _box((neck_w + ring * 2, ring, ring * 1.3), (0.0, -neck_w / 2 - ring / 2 + 0.01, z)),
            _box((neck_w + ring * 2, ring, ring * 1.3), (0.0, neck_w / 2 + ring / 2 - 0.01, z)),
            _box((ring, neck_w, ring * 1.3), (-neck_w / 2 - ring / 2 + 0.01, 0.0, z)),
            _box((ring, neck_w, ring * 1.3), (neck_w / 2 + ring / 2 - 0.01, 0.0, z)),
            _box((ring * 1.2, ring * 0.5, th * 0.42), (tw * 0.18, front_y - ring * 0.25 - 0.005, th - th * 0.2)),
        ]
        builder.cluster("scarf", boxes, scarf_mat, torso, bevel=0.012)
    if "badge" in accessories:
        badge_mat = _mat("badge", GOLD_HEX, roughness=0.3, metallic=0.7, emission_strength=0.2)
        size = 0.07 * (0.6 + 0.4 * dims.face_scale)
        builder.cube("badge", (size, 0.016, size), (tw * 0.24, front_y - 0.008, th * 0.72), badge_mat, torso, 0.006)
    if "apron" in accessories:
        apron_mat = _mat("apron", APRON_HEX, roughness=0.8)
        strap_mat = _mat("apron_strap", accent or adjust_hex(APRON_HEX, 0.8), roughness=0.8)
        builder.cube("apron_bib", (tw * 0.6, 0.02, th * 0.5), (0.0, front_y - 0.012, th * 0.4), apron_mat, torso, 0.006)
        builder.cube(
            "apron_pocket", (tw * 0.3, 0.012, th * 0.12), (0.0, front_y - 0.026, th * 0.3), strap_mat, torso, 0.004
        )
        builder.cube(
            "apron_ties",
            (tw + 0.02, td + 0.03, 0.04),
            (0.0, 0.0, th * 0.12),
            strap_mat,
            torso,
            0.006,
        )


# ---------------------------------------------------------------------------
# Character builder
# ---------------------------------------------------------------------------


def _shell_boxes(dims: BodyDims, thickness: float, z_bottom: float, z_top: float, open_front: bool) -> list[Box]:
    """Open-front layer (jacket / coat) wrapped around the torso, in torso-local space."""
    tw = dims.torso_width
    td = dims.torso_depth
    height = z_top - z_bottom
    z_center = (z_top + z_bottom) / 2.0
    outer_w = tw + 2 * thickness
    boxes = [
        _box((outer_w, thickness, height), (0.0, td / 2 + thickness / 2 - 0.004, z_center)),
        _box((thickness, td + 2 * thickness - 0.008, height), (-(tw / 2 + thickness / 2 - 0.004), 0.0, z_center)),
        _box((thickness, td + 2 * thickness - 0.008, height), (tw / 2 + thickness / 2 - 0.004, 0.0, z_center)),
    ]
    panel = tw * (0.3 if open_front else 0.5)
    for sign in (-1.0, 1.0):
        boxes.append(
            _box(
                (panel + thickness, thickness, height),
                (sign * (outer_w / 2 - (panel + thickness) / 2), -td / 2 - thickness / 2 + 0.004, z_center),
            )
        )
        boxes.append(
            _box(
                (tw * 0.32, td + 2 * thickness - 0.008, thickness),
                (sign * (tw / 2 - tw * 0.16 + thickness / 2), 0.0, z_top - thickness / 2 + 0.002),
            )
        )
    if open_front:
        lapel = tw * 0.12
        for sign in (-1.0, 1.0):
            boxes.append(
                _box(
                    (lapel, thickness * 1.2, dims.torso_height * 0.32),
                    (sign * (tw * 0.2 - lapel / 2 + 0.01), -td / 2 - thickness * 1.1, z_top - dims.torso_height * 0.18),
                    (0.0, sign * 14.0, 0.0),
                )
            )
    return boxes


def _build_leg_layers(
    builder: _PartBuilder,
    hip: bpy.types.Object,
    dims: BodyDims,
    side: str,
    sign: float,
    layer: float,
    white_coat: bool,
    apron: bool,
) -> None:
    """Coat tails and apron skirt split per thigh so they follow the legs (walk, sit, fall)."""
    tw = dims.torso_width
    ld = dims.leg_depth
    lw = dims.leg_width
    z_top = 0.02
    if white_coat:
        coat_mat = _mat("white_coat", WHITE_COAT_HEX, roughness=0.75)
        length = dims.thigh * 0.95
        boxes = [
            _box(
                (lw + layer + 0.01, layer, length), (sign * layer / 2.0, ld / 2 + layer / 2 + 0.006, z_top - length / 2)
            ),
            _box((layer, ld + 2 * layer, length), (sign * (lw / 2 + layer / 2 + 0.006), 0.0, z_top - length / 2)),
            _box(
                (tw * 0.26, layer, length * 0.8), (sign * tw * 0.12, -ld / 2 - layer / 2 - 0.006, z_top - length * 0.4)
            ),
        ]
        builder.cluster(f"coat_tail_{side}", boxes, coat_mat, hip, bevel=0.01)
    if apron:
        apron_mat = _mat("apron", APRON_HEX, roughness=0.8)
        length = dims.thigh * 0.85
        offset = 0.032 if white_coat else 0.012
        builder.cube(
            f"apron_skirt_{side}",
            (lw * 0.92, 0.02, length),
            (-sign * 0.01, -ld / 2 - offset, z_top - length / 2 + 0.03),
            apron_mat,
            hip,
            0.006,
        )


def build_character(spec: dict[str, Any], collection: bpy.types.Collection) -> CharacterRig:
    """Build a blocky humanoid from a ``CharacterSpec`` dict; the root empty sits at the world origin."""
    actor_id = str(spec["id"])
    dims = compute_dimensions(spec)
    builder = _PartBuilder(actor_id, collection)
    clothing = spec.get("clothing") or {}
    hair = spec.get("hair") or {}
    skin_hex = str(spec.get("skin_color", "#e0b48c"))
    shirt_hex = str(clothing.get("shirt", "#4a90d9"))
    pants_hex = str(clothing.get("pants", "#34495e"))
    shoes_hex = str(clothing.get("shoes", "#2c2c2c"))
    jacket_hex = clothing.get("jacket")
    accent_hex = clothing.get("accent")
    hair_style = str(hair.get("style", "short"))
    hair_hex = str(hair.get("color", "#3b2a20"))
    face_style = str(spec.get("face_style", "round_eyes"))
    accessories = [str(item) for item in spec.get("accessories") or []]
    build = str((spec.get("proportions") or {}).get("build", "adult"))
    white_coat = "white_coat" in accessories
    sleeve_hex = WHITE_COAT_HEX if white_coat else (jacket_hex or shirt_hex)
    has_long_sleeves = bool(white_coat or jacket_hex)

    skin = _mat("skin", skin_hex, roughness=0.6)
    shirt = _mat("shirt", shirt_hex, roughness=0.8, voxel_noise=0.05)
    pants = _mat("pants", pants_hex, roughness=0.8, voxel_noise=0.05)
    shoes = _mat("shoes", shoes_hex, roughness=0.55)
    sole = _mat(
        "sole", adjust_hex(shoes_hex, 0.55) if shoes_hex.lower() not in ("#000000",) else "#3a3a3a", roughness=0.7
    )
    belt = _mat("belt", adjust_hex(pants_hex, 0.62), roughness=0.6)
    sleeve = _mat("sleeve", sleeve_hex, roughness=0.8, voxel_noise=0.05)
    hair_mat = _mat("hair", hair_hex, roughness=0.75, voxel_noise=0.08)
    collar = _mat("collar", adjust_hex(shirt_hex, 0.8), roughness=0.8)

    root = builder.empty("root", (0.0, 0.0, 0.0), None)
    root.name = f"SF_actor_{actor_id}"
    root.rotation_mode = "XYZ"
    body = builder.empty("body", (0.0, 0.0, dims.hip_z), root)
    torso = builder.empty("torso", (0.0, 0.0, 0.0), body)

    tw = dims.torso_width
    td = dims.torso_depth
    th = dims.torso_height
    bevel = 0.022 * (0.7 + 0.3 * dims.face_scale)

    # Pelvis: hidden inside the thighs at rest, fills the crotch when legs swing or sit.
    builder.cube("pelvis", (tw - 0.016, dims.leg_depth - 0.012, 0.16), (0.0, 0.0, -0.06), pants, body, bevel)

    # Torso (shirt) with waistband / belt at the bottom.
    waist = 0.07 * (0.6 + 0.4 * dims.face_scale)
    builder.cube("chest", (tw, td, th - waist + 0.01), (0.0, 0.0, waist + (th - waist) / 2.0), shirt, torso, bevel)
    builder.cube("waist", (tw - 0.004, td - 0.004, waist + 0.01), (0.0, 0.0, waist / 2.0), pants, torso, bevel * 0.6)
    builder.cube("belt", (tw + 0.01, td + 0.01, 0.03), (0.0, 0.0, waist - 0.005), belt, torso, 0.006)
    builder.cube("collar", (dims.head_size * 0.66, td * 0.82, 0.03), (0.0, 0.0, th + 0.004), collar, torso, 0.008)
    builder.cube(
        "neck",
        (dims.head_size * 0.52, td * 0.72, dims.neck + 0.06),
        (0.0, 0.0, th + dims.neck / 2.0),
        skin,
        torso,
        0.01,
    )
    front_y = -td / 2.0
    layer = 0.03 * (0.6 + 0.4 * dims.face_scale)
    if white_coat:
        coat_mat = _mat("white_coat", WHITE_COAT_HEX, roughness=0.75)
        builder.cluster("coat", _shell_boxes(dims, layer, 0.0, th + 0.01, True), coat_mat, torso, bevel=0.01)
        front_y -= layer
    elif jacket_hex:
        jacket_mat = _mat("jacket", str(jacket_hex), roughness=0.75, voxel_noise=0.05)
        builder.cluster("jacket", _shell_boxes(dims, layer, 0.012, th + 0.01, True), jacket_mat, torso, bevel=0.01)

    # Arms: shoulder pivot -> forearm (elbow pivot) -> hand.
    aw = dims.arm_width
    arms: dict[str, bpy.types.Object] = {}
    forearms: dict[str, bpy.types.Object] = {}
    hands: dict[str, bpy.types.Object] = {}
    for side, sign in (("l", -1.0), ("r", 1.0)):
        shoulder = builder.empty(f"arm_{side}", (sign * (tw / 2.0 + aw / 2.0 + 0.004), 0.0, th - aw / 2.0), torso)
        shoulder.rotation_mode = "XYZ"
        upper_len = dims.upper_arm + aw / 2.0
        sleeve_w = aw + (0.012 if has_long_sleeves else 0.0)
        builder.cube(
            f"upper_arm_{side}",
            (sleeve_w, sleeve_w, upper_len + 0.02),
            (0.0, 0.0, aw / 2.0 - upper_len / 2.0),
            sleeve,
            shoulder,
            bevel,
        )
        elbow = builder.empty(f"forearm_{side}", (0.0, 0.0, -dims.upper_arm), shoulder)
        elbow.rotation_mode = "XYZ"
        fore_mat = sleeve if has_long_sleeves else skin
        fore_w = aw - 0.004 + (0.008 if has_long_sleeves else 0.0)
        builder.cube(
            f"lower_arm_{side}",
            (fore_w, fore_w, dims.forearm + aw * 0.4),
            (0.0, 0.0, aw * 0.2 - dims.forearm / 2.0),
            fore_mat,
            elbow,
            bevel,
        )
        if not has_long_sleeves:
            builder.cube(
                f"sleeve_cuff_{side}",
                (aw + 0.01, aw + 0.01, 0.05),
                (0.0, 0.0, -dims.upper_arm + 0.035),
                sleeve,
                shoulder,
                0.008,
            )
        hand = builder.cube(
            f"hand_{side}",
            (aw * 0.94, aw * 0.94, dims.hand),
            (0.0, 0.0, -dims.forearm - dims.hand / 2.0 + 0.01),
            skin,
            elbow,
            bevel,
        )
        arms[side] = shoulder
        forearms[side] = elbow
        hands[side] = hand

    # Legs: hip pivot -> shin (knee pivot) -> foot (ankle pivot) -> shoe.
    legs: dict[str, bpy.types.Object] = {}
    shins: dict[str, bpy.types.Object] = {}
    feet: dict[str, bpy.types.Object] = {}
    lw = dims.leg_width
    ld = dims.leg_depth
    for side, sign in (("l", -1.0), ("r", 1.0)):
        hip = builder.empty(f"leg_{side}", (sign * (tw / 4.0), 0.0, 0.0), body)
        hip.rotation_mode = "XYZ"
        builder.cube(
            f"thigh_{side}", (lw, ld, dims.thigh + 0.03), (0.0, 0.0, 0.015 - dims.thigh / 2.0), pants, hip, bevel
        )
        knee = builder.empty(f"shin_{side}", (0.0, 0.0, -dims.thigh), hip)
        knee.rotation_mode = "XYZ"
        builder.cube(
            f"calf_{side}",
            (lw - 0.004, ld - 0.004, dims.shin + ld * 0.35),
            (0.0, 0.0, ld * 0.175 - dims.shin / 2.0),
            pants,
            knee,
            bevel,
        )
        ankle = builder.empty(f"foot_{side}", (0.0, 0.0, -dims.shin), knee)
        ankle.rotation_mode = "XYZ"
        shoe_len = ld + dims.toe
        builder.cube(
            f"shoe_{side}",
            (lw + 0.012, shoe_len, dims.foot_height + 0.02),
            (0.0, -dims.toe / 2.0, -dims.foot_height / 2.0 + 0.01),
            shoes,
            ankle,
            bevel * 0.8,
        )
        builder.cube(
            f"sole_{side}",
            (lw + 0.016, shoe_len + 0.006, 0.022),
            (0.0, -dims.toe / 2.0, -dims.foot_height + 0.011),
            sole,
            ankle,
            0.005,
        )
        _build_leg_layers(builder, hip, dims, side, sign, layer, white_coat, "apron" in accessories)
        legs[side] = hip
        shins[side] = knee
        feet[side] = ankle

    # Neck look pivot and head.
    neck_look = builder.empty("neck_look", (0.0, 0.0, th + dims.neck), torso)
    neck_look.rotation_mode = "XYZ"
    head = builder.empty("head", (0.0, 0.0, 0.0), neck_look)
    head.rotation_mode = "XYZ"
    half = dims.head_size / 2.0
    builder.cube(
        "head_cube",
        (dims.head_size, dims.head_size, dims.head_size),
        (0.0, 0.0, half),
        skin,
        head,
        0.03 * dims.face_scale,
    )
    k = dims.face_scale
    ear_boxes = [
        _box((0.05 * k, 0.1 * k, 0.13 * k), (sign * (half + 0.018 * k), 0.02 * k, 0.45 * dims.head_size))
        for sign in (-1.0, 1.0)
    ]
    builder.cluster("ears", ear_boxes, skin, head, bevel=0.01 * k)

    covered_top = "hat" in accessories or "cap" in accessories
    hair_boxes, hair_top = _hair_boxes(hair_style, half, k, covered_top)
    builder.cluster("hair", hair_boxes, hair_mat, head, bevel=0.012 * k)
    if hair_style in ("ponytail", "bun"):
        tie_mat = _mat("hair_tie", accent_hex or "#e8505b", roughness=0.5)
        if hair_style == "ponytail":
            tie = _box((0.18 * k, 0.12 * k, 0.06 * k), (0.0, half + 0.12 * k, 0.95 * half + 0.1 * k), (-14.0, 0.0, 0.0))
        else:
            tie = _box((0.19 * k, 0.18 * k, 0.03 * k), (0.0, 0.66 * half, hair_top + 0.025 * k))
        if hair_style == "ponytail" or not covered_top:
            builder.cluster("hair_tie", [tie], tie_mat, head, bevel=0.006 * k)

    face, face_info = _build_face(builder, head, dims, face_style, skin_hex, hair_hex, hair_style)
    _build_head_accessories(builder, head, dims, accessories, accent_hex, hair_top, face_info)
    _build_body_accessories(builder, torso, body, dims, accessories, accent_hex, front_y)

    for obj in (root, body, torso, head, neck_look):
        obj.rotation_mode = "XYZ"
    for obj in face.values():
        obj.rotation_mode = "XYZ"

    colors = {"skin": skin_hex, "shirt": shirt_hex, "pants": pants_hex, "shoes": shoes_hex, "hair": hair_hex}
    if jacket_hex:
        colors["jacket"] = str(jacket_hex)
    if accent_hex:
        colors["accent"] = str(accent_hex)
    if white_coat:
        colors["white_coat"] = WHITE_COAT_HEX

    face_rest = {name: (tuple(obj.location), tuple(obj.rotation_euler), tuple(obj.scale)) for name, obj in face.items()}
    rig = CharacterRig(
        actor_id=actor_id,
        root=root,
        body=body,
        torso=torso,
        head=head,
        arm_l=arms["l"],
        arm_r=arms["r"],
        leg_l=legs["l"],
        leg_r=legs["r"],
        face=face,
        height=dims.height,
        head_center_z=dims.head_center_z,
        head_size=dims.head_size,
        shoulder_z=dims.shoulder_pivot_z,
        hip_z=dims.hip_z,
        arm_length=dims.arm_length,
        leg_length=dims.leg_length,
        colors=colors,
        meshes=list(builder.meshes),
        extras={
            "dims": dims.as_dict(),
            "build": build,
            "forearm_l": forearms["l"],
            "forearm_r": forearms["r"],
            "hand_l": hands["l"],
            "hand_r": hands["r"],
            "shin_l": shins["l"],
            "shin_r": shins["r"],
            "foot_l": feet["l"],
            "foot_r": feet["r"],
            "neck_look": neck_look,
            "face_info": face_info,
            "face_rest": face_rest,
            "hair_top_z": dims.height - dims.head_size + hair_top,
            "face_style": face_style,
            "back_extent": td * 0.85 if "backpack" in accessories else 0.0,
            "default_expression": str(spec.get("default_expression", "neutral")),
        },
    )
    _set_face_pose(rig, _expression_targets(rig, rig.extras["default_expression"]))
    rig.extras["expression_state"] = rig.extras["default_expression"]
    return rig


# ---------------------------------------------------------------------------
# Expressions
# ---------------------------------------------------------------------------

# Parameters per expression. Pairs are (left, right). Units: brow_dz in head-size fractions,
# brow_angle degrees (positive = inner end down / angry), eye scales are multipliers,
# pupil offsets are fractions of the eye size, lid is added to the face style's base lid,
# corner lift is -1 (frown) .. 1 (smile), open is (scale_x, scale_z) of the open mouth or None.
EXPRESSION_PARAMS: dict[str, dict[str, Any]] = {
    "neutral": {},
    "happy": {
        "brow_dz": (0.025, 0.025),
        "brow_angle": (-8.0, -8.0),
        "eye_sz": 0.88,
        "lid": (-0.2, -0.2),
        "closed": False,
        "open": (1.0, 0.55),
        "corner": (1.0, 1.0),
        "blush": 0.8,
    },
    "sad": {
        "brow_dz": (0.012, 0.012),
        "brow_angle": (-20.0, -20.0),
        "eye_sz": 0.9,
        "pupil_dz": -0.28,
        "lid": (0.22, 0.22),
        "mouth_w": 0.8,
        "corner": (-1.0, -1.0),
    },
    "angry": {
        "brow_dz": (-0.035, -0.035),
        "brow_angle": (26.0, 26.0),
        "eye_sz": 0.85,
        "pupil_s": 0.9,
        "lid": (0.28, 0.28),
        "closed": False,
        "open": (0.95, 0.38),
        "corner": (-0.8, -0.8),
    },
    "surprised": {
        "brow_dz": (0.075, 0.075),
        "brow_angle": (-4.0, -4.0),
        "eye_sx": 1.15,
        "eye_sz": 1.28,
        "pupil_s": 0.72,
        "lid": (-1.0, -1.0),
        "closed": False,
        "open": (0.55, 1.05),
        "corners_visible": False,
    },
    "afraid": {
        "brow_dz": (0.055, 0.055),
        "brow_angle": (-22.0, -22.0),
        "eye_sx": 1.12,
        "eye_sz": 1.22,
        "pupil_s": 0.6,
        "lid": (-1.0, -1.0),
        "closed": False,
        "open": (0.9, 0.55),
        "corner": (-0.9, -0.9),
    },
    "worried": {
        "brow_dz": (0.03, 0.03),
        "brow_angle": (-17.0, -17.0),
        "eye_sz": 1.04,
        "pupil_dx": 0.2,
        "pupil_dz": -0.1,
        "mouth_w": 0.7,
        "mouth_dx": 0.012,
        "corner": (-0.55, -0.4),
    },
    "determined": {
        "brow_dz": (-0.028, -0.028),
        "brow_angle": (15.0, 15.0),
        "eye_sz": 0.82,
        "lid": (0.3, 0.3),
        "mouth_w": 1.1,
        "corner": (-0.25, -0.25),
    },
    "crying": {
        "brow_dz": (0.022, 0.022),
        "brow_angle": (-24.0, -24.0),
        "eye_sz": 0.55,
        "lid": (0.4, 0.4),
        "tears": 1.0,
        "closed": False,
        "open": (0.9, 0.72),
        "corner": (-1.0, -1.0),
        "blush": 0.55,
    },
    "smirk": {
        "brow_dz": (0.05, -0.01),
        "brow_angle": (-8.0, 10.0),
        "eye_sz": 0.9,
        "lid": (0.2, 0.2),
        "pupil_dx": 0.25,
        "mouth_w": 0.9,
        "mouth_dx": 0.014,
        "corner": (0.05, 1.0),
    },
    "confused": {
        "brow_dz": (0.065, -0.02),
        "brow_angle": (-12.0, 14.0),
        "pupil_dx": -0.22,
        "pupil_dz": 0.25,
        "mouth_w": 0.6,
        "mouth_dx": -0.014,
        "corner": (-0.45, 0.45),
    },
}

FaceTargets = dict[str, tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]]


def _expression_targets(rig: CharacterRig, expression: str) -> FaceTargets:
    """Location/rotation/scale for every face piece for ``expression`` (unknown names act as neutral)."""
    params = EXPRESSION_PARAMS.get(expression, EXPRESSION_PARAMS["neutral"])
    rest = rig.extras["face_rest"]
    info = rig.extras["face_info"]
    k = info["k"]
    head_size = rig.head_size
    targets: FaceTargets = {}

    def put(name: str, location: tuple, rotation: tuple, scale: tuple) -> None:
        if name in rest:
            targets[name] = (tuple(location), tuple(rotation), tuple(scale))

    brow_dz = params.get("brow_dz", (0.0, 0.0))
    brow_angle = params.get("brow_angle", (0.0, 0.0))
    eye_sx = params.get("eye_sx", 1.0)
    eye_sz = params.get("eye_sz", 1.0)
    pupil_s = params.get("pupil_s", 1.0)
    pupil_dx = params.get("pupil_dx", 0.0)
    pupil_dz = params.get("pupil_dz", 0.0)
    lid = params.get("lid", (0.0, 0.0))
    closed = params.get("closed", True)
    open_shape = params.get("open")
    corner = params.get("corner", (0.0, 0.0))
    corners_visible = params.get("corners_visible", True)
    mouth_w = params.get("mouth_w", 1.0)
    mouth_dx = params.get("mouth_dx", 0.0) * k
    blush = params.get("blush", 0.0)
    tears = params.get("tears", 0.0)
    base_lid = info["base_lid"]

    for index, side in enumerate(("l", "r")):
        sign = -1.0 if side == "l" else 1.0
        location, rotation, scale = rest[f"brow_{side}"]
        angle = math.radians(brow_angle[index]) * (1.0 if side == "l" else -1.0)
        put(
            f"brow_{side}",
            (location[0], location[1], location[2] + brow_dz[index] * head_size + (eye_sz - 1.0) * info["eye_h"] * 0.4),
            (rotation[0], angle, rotation[2]),
            scale,
        )
        location, rotation, scale = rest[f"eye_{side}"]
        put(f"eye_{side}", location, rotation, (eye_sx, 1.0, eye_sz))
        location, rotation, scale = rest[f"pupil_{side}"]
        put(
            f"pupil_{side}",
            (
                location[0] + pupil_dx * info["eye_w"] * 0.5 * eye_sx,
                location[1],
                location[2] + pupil_dz * info["eye_h"] * 0.5 * eye_sz,
            ),
            rotation,
            (pupil_s, 1.0, pupil_s),
        )
        lid_amount = max(0.0, min(0.92, base_lid + lid[index]))
        location, rotation, scale = rest[f"lid_{side}"]
        lid_scale = lid_amount if lid_amount > 0.005 else HIDDEN_SCALE
        put(
            f"lid_{side}",
            (location[0], location[1], location[2] + (eye_sz - 1.0) * info["eye_h"] * 0.5),
            rotation,
            (eye_sx if lid_amount > 0.005 else HIDDEN_SCALE, 1.0, lid_scale),
        )
        location, rotation, scale = rest[f"blush_{side}"]
        blush_scale = blush if blush > 0.01 else HIDDEN_SCALE
        put(f"blush_{side}", location, rotation, (blush_scale, 1.0, blush_scale))
        location, rotation, scale = rest[f"tear_{side}"]
        tear_scale = tears if tears > 0.01 else HIDDEN_SCALE
        put(f"tear_{side}", location, rotation, (tear_scale, 1.0, tear_scale))
        location, rotation, scale = rest[f"mouth_corner_{side}"]
        lift = corner[index]
        visible = corners_visible and (closed or open_shape is not None)
        width_shift = (mouth_w - 1.0) * 0.06 * k * sign
        corner_z = location[2] + lift * 0.028 * k
        if open_shape is not None:
            width_shift = (open_shape[0] - 1.0) * 0.07 * k * sign + sign * 0.004 * k
            open_top = location[2] - 0.012 * k - (open_shape[1] - 0.5) * 0.03 * k + 0.05 * k * open_shape[1]
            corner_z = open_top - 0.012 * k + lift * 0.016 * k
        put(
            f"mouth_corner_{side}",
            (location[0] + width_shift + mouth_dx, location[1] - 0.002 * k, corner_z),
            (rotation[0], math.radians(28.0 * lift) * (1.0 if side == "l" else -1.0), rotation[2]),
            (1.0, 1.0, 1.0) if visible else (HIDDEN_SCALE, HIDDEN_SCALE, HIDDEN_SCALE),
        )

    location, rotation, scale = rest["mouth"]
    put(
        "mouth",
        (location[0] + mouth_dx, location[1], location[2]),
        rotation,
        (mouth_w, 1.0, 1.0) if closed else (HIDDEN_SCALE, HIDDEN_SCALE, HIDDEN_SCALE),
    )
    location, rotation, scale = rest["mouth_open"]
    if open_shape is not None:
        put(
            "mouth_open",
            (location[0] + mouth_dx, location[1], location[2] - (open_shape[1] - 0.5) * 0.03 * k),
            rotation,
            (open_shape[0], 1.0, open_shape[1]),
        )
    else:
        put("mouth_open", location, rotation, (HIDDEN_SCALE, HIDDEN_SCALE, HIDDEN_SCALE))
    return targets


def _set_face_pose(rig: CharacterRig, targets: FaceTargets) -> None:
    for name, (location, rotation, scale) in targets.items():
        obj = rig.face[name]
        obj.location = location
        obj.rotation_euler = rotation
        obj.scale = scale


def _key_face_pose(rig: CharacterRig, targets: FaceTargets, frame: int) -> None:
    _set_face_pose(rig, targets)
    for name in targets:
        obj = rig.face[name]
        obj.keyframe_insert("location", frame=frame)
        obj.keyframe_insert("rotation_euler", frame=frame)
        obj.keyframe_insert("scale", frame=frame)


def apply_expression(rig: CharacterRig, expression: str, frame: int, blend_frames: int = 4) -> None:
    """Keyframe the face so ``expression`` is fully reached at ``frame + blend_frames``.

    The previous expression is held until ``frame`` so expressions can change mid-shot.
    Unknown expression names fall back to neutral.
    """
    name = expression if expression in EXPRESSION_PARAMS else "neutral"
    previous = rig.extras.get("expression_state")
    keyed = rig.extras.get("expression_keyed", False)
    frame = int(frame)
    blend_frames = max(0, int(blend_frames))
    if blend_frames > 0 and previous is not None and (keyed or previous != name):
        _key_face_pose(rig, _expression_targets(rig, str(previous)), frame)
        _key_face_pose(rig, _expression_targets(rig, name), frame + blend_frames)
    else:
        _key_face_pose(rig, _expression_targets(rig, name), frame)
    rig.extras["expression_state"] = name
    rig.extras["expression_keyed"] = True


def add_blink(rig: CharacterRig, frame_start: int, frame_end: int, rng: Any) -> None:
    """Periodic natural blinks (every ~2.2-4.5 s, occasional double blink) on the eye groups."""
    fps = max(1, int(bpy.context.scene.render.fps))
    groups = [rig.face.get("eye_group_l"), rig.face.get("eye_group_r")]
    groups = [group for group in groups if group is not None]
    if not groups:
        return
    close_frames = max(1, round(fps * 0.06))
    open_frames = max(2, round(fps * 0.1))

    def key(frame: int, value: float) -> None:
        for group in groups:
            group.scale = (1.0, 1.0, value)
            group.keyframe_insert("scale", index=2, frame=frame)

    key(frame_start, 1.0)
    frame = frame_start + int(fps * rng.uniform(0.6, 2.0))
    last_end = frame_start
    while frame + close_frames + open_frames < frame_end:
        if frame - 1 > last_end:
            key(frame - 1, 1.0)
        key(frame + close_frames, 0.08)
        key(frame + close_frames + open_frames, 1.0)
        last_end = frame + close_frames + open_frames
        if rng.random() < 0.18 and last_end + close_frames + open_frames < frame_end:
            key(last_end + close_frames, 0.1)
            key(last_end + close_frames + open_frames, 1.0)
            last_end += close_frames + open_frames
        frame = last_end + int(fps * rng.uniform(2.2, 4.5))
    key(max(frame_end, last_end + 1), 1.0)
