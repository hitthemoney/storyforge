"""Shared helpers for the StoryForge Blender renderer (runs inside Blender's Python).

Only the Python standard library and ``bpy``/``mathutils`` may be imported here.

World conventions (mirrors ``storyforge/models/blocking.py``):
    * Z up, floor at z = 0, Blender units ~ meters.
    * Default camera at -Y looking toward +Y; +X is screen-right.
    * Actor ``rotation_deg`` 0 faces -Y; +90 faces +X; 180 faces away.
    * Acting area |x| <= 3.2, -2.0 <= y <= 2.6 must stay free of props.
    * An ADULT character with height 1.0 is 1.9 units tall (top of head).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

import bpy

RENDERER_VERSION = "1.0.0"

STAGE_HALF_WIDTH = 3.2
STAGE_MIN_Y = -2.0
STAGE_MAX_Y = 2.6
BASE_CHARACTER_HEIGHT = 1.9

BUILD_HEIGHT_FACTORS = {"child": 0.68, "teen": 0.88, "adult": 1.0, "elder": 0.95, "broad": 1.02, "slim": 1.0}
BUILD_WIDTH_FACTORS = {"child": 0.85, "teen": 0.92, "adult": 1.0, "elder": 1.0, "broad": 1.2, "slim": 0.86}


def hex_to_linear_rgba(hex_color: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    """Convert '#rrggbb' (sRGB) to a linear RGBA tuple for Blender material inputs."""
    value = hex_color.lstrip("#")
    channels = [int(value[index : index + 2], 16) / 255.0 for index in (0, 2, 4)]

    def to_linear(channel: float) -> float:
        if channel <= 0.04045:
            return channel / 12.92
        return ((channel + 0.055) / 1.055) ** 2.4

    red, green, blue = (to_linear(channel) for channel in channels)
    return (red, green, blue, alpha)


def adjust_hex(hex_color: str, factor: float) -> str:
    """Lighten (factor > 1) or darken (factor < 1) an sRGB hex color."""
    value = hex_color.lstrip("#")
    channels = [int(value[index : index + 2], 16) for index in (0, 2, 4)]
    adjusted = [max(0, min(255, round(channel * factor))) for channel in channels]
    return "#" + "".join(f"{channel:02x}" for channel in adjusted)


_MATERIAL_CACHE: dict[str, bpy.types.Material] = {}


def clear_material_cache() -> None:
    """Forget cached materials (call after a scene reset or factory-settings reload)."""
    _MATERIAL_CACHE.clear()


def _cached_material(key: str) -> bpy.types.Material | None:
    """Return the cached material for ``key`` only while it is still a live datablock in ``bpy.data``."""
    cached = _MATERIAL_CACHE.get(key)
    if cached is None:
        return None
    try:
        name = cached.name
    except ReferenceError:
        _MATERIAL_CACHE.pop(key, None)
        return None
    live = bpy.data.materials.get(name)
    if live is None or live != cached:
        _MATERIAL_CACHE.pop(key, None)
        return None
    return cached


def make_material(
    name: str,
    color_hex: str,
    roughness: float = 0.65,
    metallic: float = 0.0,
    emission_strength: float = 0.0,
    emission_hex: str | None = None,
    alpha: float = 1.0,
    voxel_noise: float = 0.0,
    specular: float = 0.35,
) -> bpy.types.Material:
    """Create (or reuse) a Principled BSDF material.

    ``voxel_noise`` > 0 adds a subtle blocky per-voxel color variation (procedural, no image textures).
    Every material is fully procedural so renders never contain missing (magenta) textures.
    """
    key = f"{name}|{color_hex}|{roughness}|{metallic}|{emission_strength}|{emission_hex}|{alpha}|{voxel_noise}"
    cached = _cached_material(key)
    if cached is not None:
        return cached
    material = bpy.data.materials.new(name=f"SF_{name}")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        output = nodes.get("Material Output") or nodes.new("ShaderNodeOutputMaterial")
        links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    base = hex_to_linear_rgba(color_hex)
    bsdf.inputs["Base Color"].default_value = base
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular
    if emission_strength > 0.0:
        emission_color = hex_to_linear_rgba(emission_hex or color_hex)
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = emission_color
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    if alpha < 1.0:
        bsdf.inputs["Alpha"].default_value = alpha
        if hasattr(material, "surface_render_method"):
            material.surface_render_method = "BLENDED"
    if voxel_noise > 0.0:
        coord = nodes.new("ShaderNodeTexCoord")
        mapping = nodes.new("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = (4.0, 4.0, 4.0)
        snap = nodes.new("ShaderNodeVectorMath")
        snap.operation = "SNAP"
        snap.inputs[1].default_value = (1.0, 1.0, 1.0)
        noise = nodes.new("ShaderNodeTexWhiteNoise")
        noise.noise_dimensions = "3D"
        ramp = nodes.new("ShaderNodeMapRange")
        ramp.inputs["To Min"].default_value = 1.0 - voxel_noise
        ramp.inputs["To Max"].default_value = 1.0 + voxel_noise * 0.5
        mix = nodes.new("ShaderNodeVectorMath")
        mix.operation = "SCALE"
        mix.inputs[0].default_value = base[:3]
        links.new(coord.outputs["Object"], mapping.inputs["Vector"])
        links.new(mapping.outputs["Vector"], snap.inputs[0])
        links.new(snap.outputs["Vector"], noise.inputs["Vector"])
        links.new(noise.outputs["Value"], ramp.inputs["Value"])
        links.new(ramp.outputs["Result"], mix.inputs["Scale"])
        links.new(mix.outputs["Vector"], bsdf.inputs["Base Color"])
    _MATERIAL_CACHE[key] = material
    return material


def add_beveled_cube(
    name: str,
    size: tuple[float, float, float],
    location: tuple[float, float, float],
    material: bpy.types.Material,
    parent: bpy.types.Object | None = None,
    bevel: float = 0.02,
    collection: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    """Create a box mesh of ``size`` (full extents) centered at ``location`` with a small bevel.

    Mesh data is built directly (no bpy.ops) so it is fast and context-independent.
    ``location`` is relative to ``parent`` when a parent is given.
    """
    half_x, half_y, half_z = (component / 2.0 for component in size)
    vertices = [
        (-half_x, -half_y, -half_z),
        (half_x, -half_y, -half_z),
        (half_x, half_y, -half_z),
        (-half_x, half_y, -half_z),
        (-half_x, -half_y, half_z),
        (half_x, -half_y, half_z),
        (half_x, half_y, half_z),
        (-half_x, half_y, half_z),
    ]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    obj.data.materials.append(material)
    if parent is not None:
        obj.parent = parent
    obj.location = location
    if bevel > 0.0:
        modifier = obj.modifiers.new(name="Bevel", type="BEVEL")
        modifier.width = min(bevel, min(size) * 0.45)
        modifier.segments = 2
        modifier.limit_method = "ANGLE"
        modifier.harden_normals = False
    for polygon in mesh.polygons:
        polygon.use_smooth = False
    return obj


def add_empty(
    name: str,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    parent: bpy.types.Object | None = None,
    collection: bpy.types.Collection | None = None,
) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, None)
    obj.empty_display_size = 0.1
    (collection or bpy.context.scene.collection).objects.link(obj)
    if parent is not None:
        obj.parent = parent
    obj.location = location
    obj.hide_render = True
    return obj


def seeded_random(seed: int, salt: str) -> random.Random:
    """Deterministic RNG per (seed, purpose) so renders are reproducible."""
    mixed = seed
    for character in salt:
        mixed = (mixed * 131 + ord(character)) % (2**31 - 1)
    return random.Random(mixed)


def ease_in_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def deg(value: float) -> float:
    return math.radians(value)


@dataclass
class CharacterRig:
    """Handles to a procedurally built character. Built by ``characters.build_character``.

    Pivot conventions (all are Empties or meshes whose origin is the joint):
        root:   world placement; location (x, y, z) and rotation_euler.z = rotation_deg.
        body:   pivot at hip center; use for bob (location.z), lean (rotation_euler.x/y) and sit offset.
        torso:  pivot at hip center under body; chest/spine bend (rotation_euler.x).
        head:   pivot at neck; nod = rotation_euler.x, turn = rotation_euler.z, tilt = rotation_euler.y.
        arm_l / arm_r: pivot at shoulder; rotation_euler.x swings forward(-)/back(+) like walking,
                       rotation_euler.y raises sideways (arm_l positive raises out to the left side,
                       arm_r negative raises out to the right side). Arms hang straight down at rest.
        leg_l / leg_r: pivot at hip joint; rotation_euler.x swings forward(-)/back(+).
        face:   name -> object for 'eye_l', 'eye_r', 'pupil_l', 'pupil_r', 'brow_l', 'brow_r', 'mouth',
                plus optional extras ('tear_l', 'tear_r', 'blush_l', 'blush_r', 'mouth_open').
    """

    actor_id: str
    root: Any
    body: Any
    torso: Any
    head: Any
    arm_l: Any
    arm_r: Any
    leg_l: Any
    leg_r: Any
    face: dict[str, Any] = field(default_factory=dict)
    height: float = BASE_CHARACTER_HEIGHT
    head_center_z: float = 1.65
    head_size: float = 0.5
    shoulder_z: float = 1.3
    hip_z: float = 0.8
    arm_length: float = 0.7
    leg_length: float = 0.8
    colors: dict[str, str] = field(default_factory=dict)
    meshes: list[Any] = field(default_factory=list)
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class LocationBuild:
    """Result of ``environments.build_location``."""

    kind: str
    collection: Any
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    interior: bool
    ground_z: float = 0.0
    practical_lights: list[Any] = field(default_factory=list)
    sit_points: list[tuple[float, float, float]] = field(default_factory=list)
    sit_facings: list[float] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
