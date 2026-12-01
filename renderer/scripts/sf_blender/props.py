"""Procedural voxel props for StoryForge environments (runs inside Blender's Python).

Every prop is assembled from axis-aligned boxes that are accumulated into a few merged meshes
(:class:`VoxelBatch`) instead of thousands of separate objects, which keeps scene construction fast.
Prop functions take a :class:`PropKit`, a floor position and a ``rotation_deg`` that follows the world
convention (0 means the prop's front faces -Y, toward the default camera; +90 faces +X).

Only original procedural geometry and colors are used: no textures, logos, readable text or downloaded assets.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

import bpy

from .common import adjust_hex, make_material, seeded_random

Vector3 = tuple[float, float, float]

_BOX_FACES: tuple[tuple[int, int, int, int], ...] = (
    (0, 3, 2, 1),
    (4, 5, 6, 7),
    (0, 1, 5, 4),
    (1, 2, 6, 5),
    (2, 3, 7, 6),
    (3, 0, 4, 7),
)


@dataclass(frozen=True)
class Placement:
    """Floor position and yaw of a prop; converts prop-local coordinates to world coordinates."""

    x: float
    y: float
    z: float = 0.0
    rotation_deg: float = 0.0

    def to_world(self, local_x: float, local_y: float, local_z: float) -> Vector3:
        angle = math.radians(self.rotation_deg)
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        return (
            self.x + local_x * cos_a - local_y * sin_a,
            self.y + local_x * sin_a + local_y * cos_a,
            self.z + local_z,
        )


class VoxelBatch:
    """Accumulates boxes (with per-box materials) and emits one merged, lightly beveled mesh object."""

    def __init__(self, name: str, collection: Any, bevel: float = 0.02) -> None:
        self.name = name
        self.collection = collection
        self.bevel = bevel
        self.vertices: list[Vector3] = []
        self.faces: list[tuple[int, int, int, int]] = []
        self.face_materials: list[int] = []
        self.materials: list[bpy.types.Material] = []
        self._material_slots: dict[str, int] = {}

    @property
    def box_count(self) -> int:
        return len(self.faces) // 6

    def _slot(self, material: bpy.types.Material) -> int:
        key = material.name
        slot = self._material_slots.get(key)
        if slot is None:
            slot = len(self.materials)
            self.materials.append(material)
            self._material_slots[key] = slot
        return slot

    def box(
        self,
        material: bpy.types.Material,
        size: Vector3,
        center: Vector3,
        placement: Placement | None = None,
    ) -> None:
        """Add a box of full extents ``size`` centered at ``center`` (prop-local when ``placement`` is given)."""
        half_x, half_y, half_z = size[0] / 2.0, size[1] / 2.0, size[2] / 2.0
        center_x, center_y, center_z = center
        corners = (
            (center_x - half_x, center_y - half_y, center_z - half_z),
            (center_x + half_x, center_y - half_y, center_z - half_z),
            (center_x + half_x, center_y + half_y, center_z - half_z),
            (center_x - half_x, center_y + half_y, center_z - half_z),
            (center_x - half_x, center_y - half_y, center_z + half_z),
            (center_x + half_x, center_y - half_y, center_z + half_z),
            (center_x + half_x, center_y + half_y, center_z + half_z),
            (center_x - half_x, center_y + half_y, center_z + half_z),
        )
        if placement is not None:
            corners = tuple(placement.to_world(*corner) for corner in corners)
        base = len(self.vertices)
        self.vertices.extend(corners)
        slot = self._slot(material)
        for face in _BOX_FACES:
            self.faces.append((face[0] + base, face[1] + base, face[2] + base, face[3] + base))
            self.face_materials.append(slot)

    def box_span(
        self,
        material: bpy.types.Material,
        min_corner: Vector3,
        max_corner: Vector3,
        placement: Placement | None = None,
    ) -> None:
        """Add a box from its minimum and maximum corners."""
        size = (
            max_corner[0] - min_corner[0],
            max_corner[1] - min_corner[1],
            max_corner[2] - min_corner[2],
        )
        center = (
            (max_corner[0] + min_corner[0]) / 2.0,
            (max_corner[1] + min_corner[1]) / 2.0,
            (max_corner[2] + min_corner[2]) / 2.0,
        )
        self.box(material, size, center, placement)

    def finalize(self) -> bpy.types.Object | None:
        """Create the merged mesh object; returns None when the batch is empty."""
        if not self.faces:
            return None
        mesh = bpy.data.meshes.new(f"{self.name}_mesh")
        mesh.from_pydata(self.vertices, [], self.faces)
        for material in self.materials:
            mesh.materials.append(material)
        mesh.polygons.foreach_set("material_index", self.face_materials)
        mesh.polygons.foreach_set("use_smooth", [False] * len(self.faces))
        mesh.update()
        obj = bpy.data.objects.new(self.name, mesh)
        self.collection.objects.link(obj)
        if self.bevel > 0.0:
            modifier = obj.modifiers.new(name="Bevel", type="BEVEL")
            modifier.width = self.bevel
            modifier.segments = 1
            modifier.limit_method = "ANGLE"
            modifier.harden_normals = False
            if hasattr(modifier, "use_clamp_overlap"):
                modifier.use_clamp_overlap = True
        return obj


@dataclass
class PropKit:
    """Shared state for building props: merged batches, RNG, results (sit points, practical lights)."""

    collection: Any
    seed: int
    time_of_day: str = "day"
    props: VoxelBatch | None = None
    structure: VoxelBatch | None = None
    rng: random.Random = field(default_factory=random.Random)
    sit_points: list[Vector3] = field(default_factory=list)
    sit_facings: list[float] = field(default_factory=list)
    practical_lights: list[Any] = field(default_factory=list)
    emissive_objects: list[str] = field(default_factory=list)
    prop_counts: dict[str, int] = field(default_factory=dict)
    max_practical_lights: int = 10

    def add_sit_point(
        self, place: Placement, local_x: float, local_y: float, local_z: float, facing_offset_deg: float = 0.0
    ) -> None:
        """Record a seat (world position) and the actor rotation that sits on it facing away from the backrest."""
        self.sit_points.append(place.to_world(local_x, local_y, local_z))
        self.sit_facings.append(round(((place.rotation_deg + facing_offset_deg + 180.0) % 360.0) - 180.0, 3))

    def __post_init__(self) -> None:
        if self.props is None:
            self.props = VoxelBatch("SF_Props", self.collection, bevel=0.018)
        if self.structure is None:
            self.structure = VoxelBatch("SF_Structure", self.collection, bevel=0.012)
        self.rng = seeded_random(self.seed, "props")

    @property
    def night(self) -> bool:
        return self.time_of_day == "night"

    @property
    def dark(self) -> bool:
        return self.time_of_day in ("night", "dusk")

    def count(self, prop_name: str) -> None:
        self.prop_counts[prop_name] = self.prop_counts.get(prop_name, 0) + 1

    def box(self, material: bpy.types.Material, size: Vector3, center: Vector3, place: Placement) -> None:
        assert self.props is not None
        self.props.box(material, size, center, place)

    def point_light(
        self,
        name: str,
        location: Vector3,
        color_hex: str,
        energy: float,
        radius: float = 0.25,
        shadow: bool = False,
    ) -> bpy.types.Object | None:
        """Add a practical point light (bounded by ``max_practical_lights`` for render speed)."""
        if len(self.practical_lights) >= self.max_practical_lights:
            return None
        light = bpy.data.lights.new(name=f"{name}_light", type="POINT")
        light.color = _hex_to_rgb(color_hex)
        light.energy = energy
        light.shadow_soft_size = radius
        light.use_shadow = shadow
        if hasattr(light, "use_soft_falloff"):
            light.use_soft_falloff = True
        obj = bpy.data.objects.new(name, light)
        obj.location = location
        obj["sf_base_energy"] = energy
        obj["sf_practical"] = True
        self.collection.objects.link(obj)
        self.practical_lights.append(obj)
        return obj

    def area_light(
        self,
        name: str,
        location: Vector3,
        color_hex: str,
        energy: float,
        size: float = 1.5,
        shadow: bool = False,
    ) -> bpy.types.Object | None:
        """Add a downward-facing practical area light (ceiling fixtures)."""
        if len(self.practical_lights) >= self.max_practical_lights:
            return None
        light = bpy.data.lights.new(name=f"{name}_light", type="AREA")
        light.color = _hex_to_rgb(color_hex)
        light.energy = energy
        light.shape = "SQUARE"
        light.size = size
        light.use_shadow = shadow
        obj = bpy.data.objects.new(name, light)
        obj.location = location
        obj["sf_base_energy"] = energy
        obj["sf_practical"] = True
        self.collection.objects.link(obj)
        self.practical_lights.append(obj)
        return obj

    def finalize(self) -> list[bpy.types.Object]:
        objects: list[bpy.types.Object] = []
        for batch in (self.structure, self.props):
            if batch is None:
                continue
            obj = batch.finalize()
            if obj is not None:
                objects.append(obj)
        return objects


def _hex_to_rgb(hex_color: str) -> tuple[float, float, float]:
    value = hex_color.lstrip("#")
    return tuple(int(value[index : index + 2], 16) / 255.0 for index in (0, 2, 4))  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Material palette helpers
# ---------------------------------------------------------------------------


def wood(hex_color: str = "#9a6a3f", noise: float = 0.18) -> bpy.types.Material:
    return make_material(f"wood_{hex_color}", hex_color, roughness=0.7, voxel_noise=noise)


def paint(hex_color: str, roughness: float = 0.6, noise: float = 0.08) -> bpy.types.Material:
    return make_material(f"paint_{hex_color}", hex_color, roughness=roughness, voxel_noise=noise)


def fabric(hex_color: str) -> bpy.types.Material:
    return make_material(f"fabric_{hex_color}", hex_color, roughness=0.9, voxel_noise=0.1, specular=0.2)


def metal(hex_color: str = "#8f969e", roughness: float = 0.38) -> bpy.types.Material:
    return make_material(f"metal_{hex_color}", hex_color, roughness=roughness, metallic=0.75, voxel_noise=0.04)


def stone(hex_color: str = "#8b8b86", noise: float = 0.22) -> bpy.types.Material:
    return make_material(f"stone_{hex_color}", hex_color, roughness=0.85, voxel_noise=noise)


def foliage(hex_color: str) -> bpy.types.Material:
    return make_material(f"leaf_{hex_color}", hex_color, roughness=0.8, voxel_noise=0.3, specular=0.25)


def glow(hex_color: str, strength: float, base_hex: str | None = None) -> bpy.types.Material:
    return make_material(
        f"glow_{hex_color}_{strength:.2f}",
        base_hex or hex_color,
        roughness=0.4,
        emission_strength=strength,
        emission_hex=hex_color,
    )


def window_glass(kit: PropKit, exterior: bool = False) -> bpy.types.Material:
    """Emissive window pane whose glow follows the time of day.

    Interior windows show the sky; exterior (house) windows show lit rooms at night and glassy blue by day.
    """
    if exterior:
        if kit.night:
            lit = kit.rng.random() < 0.7
            return glow("#ffcf7a", 3.2, "#f3c06a") if lit else glow("#27324d", 0.25, "#1c2333")
        if kit.time_of_day == "dusk":
            return glow("#ffc27d", 1.2, "#e2a66a")
        return make_material("glass_day_ext", "#7ea7c8", roughness=0.15, emission_strength=0.35, emission_hex="#a9cbe6")
    if kit.night:
        return glow("#3b5390", 0.9, "#22304f")
    if kit.time_of_day == "dusk":
        return glow("#ffb070", 2.2, "#f09a5a")
    return glow("#d8ecff", 2.6, "#cfe6ff")


# ---------------------------------------------------------------------------
# Furniture and fixtures
# ---------------------------------------------------------------------------


def door(
    kit: PropKit,
    x: float,
    y: float,
    rotation_deg: float = 0.0,
    color_hex: str = "#8a5a34",
    frame_hex: str = "#e8e1d2",
    width: float = 1.1,
    height: float = 2.3,
) -> None:
    """Door set into a wall: the door's front faces local -Y; its back sits at local y = 0.06."""
    place = Placement(x, y, 0.0, rotation_deg)
    frame = paint(frame_hex)
    slab = wood(color_hex, 0.12)
    inset = wood(adjust_hex(color_hex, 0.82), 0.1)
    knob = metal("#d8b65a", 0.3)
    kit.box(frame, (0.14, 0.14, height + 0.14), (-width / 2 - 0.07, 0.0, (height + 0.14) / 2), place)
    kit.box(frame, (0.14, 0.14, height + 0.14), (width / 2 + 0.07, 0.0, (height + 0.14) / 2), place)
    kit.box(frame, (width + 0.28, 0.14, 0.14), (0.0, 0.0, height + 0.07), place)
    kit.box(slab, (width, 0.08, height), (0.0, 0.02, height / 2), place)
    for panel_z in (0.62, 1.62):
        kit.box(inset, (width * 0.62, 0.03, 0.7), (0.0, -0.035, panel_z), place)
    kit.box(knob, (0.08, 0.1, 0.08), (width * 0.36, -0.07, 1.05), place)
    kit.count("door")


def window(
    kit: PropKit,
    x: float,
    y: float,
    z: float,
    rotation_deg: float = 0.0,
    width: float = 1.8,
    height: float = 1.6,
    frame_hex: str = "#f0ece2",
    exterior: bool = False,
) -> None:
    """Wall window with mullions and a sill; centered at height ``z``; pane is emissive (sky glow)."""
    place = Placement(x, y, z, rotation_deg)
    frame = paint(frame_hex, 0.5)
    pane = window_glass(kit, exterior)
    kit.box(pane, (width, 0.04, height), (0.0, 0.02, 0.0), place)
    bar = 0.1
    kit.box(frame, (width + 2 * bar, 0.12, bar), (0.0, 0.0, height / 2 + bar / 2), place)
    kit.box(frame, (width + 2 * bar, 0.12, bar), (0.0, 0.0, -height / 2 - bar / 2), place)
    kit.box(frame, (bar, 0.12, height), (-width / 2 - bar / 2, 0.0, 0.0), place)
    kit.box(frame, (bar, 0.12, height), (width / 2 + bar / 2, 0.0, 0.0), place)
    kit.box(frame, (0.06, 0.08, height), (0.0, -0.01, 0.0), place)
    kit.box(frame, (width, 0.08, 0.06), (0.0, -0.01, 0.0), place)
    kit.box(frame, (width + 0.4, 0.22, 0.07), (0.0, -0.08, -height / 2 - bar - 0.02), place)
    kit.count("window")


def desk(
    kit: PropKit,
    x: float,
    y: float,
    rotation_deg: float = 0.0,
    top_hex: str = "#b98a55",
    leg_hex: str = "#5d6670",
    width: float = 1.0,
    depth: float = 0.6,
    with_items: bool = True,
) -> None:
    """School/office desk (top at 0.76)."""
    place = Placement(x, y, 0.0, rotation_deg)
    top = wood(top_hex)
    legs = metal(leg_hex, 0.5)
    kit.box(top, (width, depth, 0.06), (0.0, 0.0, 0.76), place)
    for leg_x in (-width / 2 + 0.06, width / 2 - 0.06):
        for leg_y in (-depth / 2 + 0.06, depth / 2 - 0.06):
            kit.box(legs, (0.06, 0.06, 0.73), (leg_x, leg_y, 0.365), place)
    kit.box(legs, (width - 0.12, 0.04, 0.2), (0.0, depth / 2 - 0.06, 0.6), place)
    if with_items:
        rng = kit.rng
        if rng.random() < 0.7:
            book_hex = rng.choice(("#c0392b", "#2e86c1", "#27ae60", "#f1c40f", "#8e44ad"))
            kit.box(paint(book_hex), (0.26, 0.2, 0.05), (rng.uniform(-0.25, 0.25), 0.02, 0.815), place)
        if rng.random() < 0.4:
            kit.box(paint("#f4f1ea", 0.8), (0.22, 0.28, 0.012), (rng.uniform(-0.3, 0.3), -0.05, 0.796), place)
    kit.count("desk")


def chair(
    kit: PropKit,
    x: float,
    y: float,
    rotation_deg: float = 0.0,
    seat_hex: str = "#c48a4f",
    frame_hex: str = "#5d6670",
    record_sit_point: bool = True,
) -> None:
    """Chair whose sitter faces local -Y (backrest at local +Y). Seat top at 0.47."""
    place = Placement(x, y, 0.0, rotation_deg)
    seat = wood(seat_hex)
    frame = metal(frame_hex, 0.5)
    kit.box(seat, (0.46, 0.44, 0.05), (0.0, 0.0, 0.445), place)
    for leg_x in (-0.19, 0.19):
        for leg_y in (-0.18, 0.18):
            kit.box(frame, (0.045, 0.045, 0.42), (leg_x, leg_y, 0.21), place)
    kit.box(frame, (0.045, 0.045, 0.5), (-0.19, 0.2, 0.72), place)
    kit.box(frame, (0.045, 0.045, 0.5), (0.19, 0.2, 0.72), place)
    kit.box(seat, (0.46, 0.05, 0.24), (0.0, 0.205, 0.84), place)
    if record_sit_point:
        kit.add_sit_point(place, 0.0, -0.02, 0.47)
    kit.count("chair")


def bed(
    kit: PropKit,
    x: float,
    y: float,
    rotation_deg: float = 0.0,
    blanket_hex: str = "#4f7cc4",
    frame_hex: str = "#8a5a34",
    width: float = 1.5,
    length: float = 2.2,
) -> None:
    """Bed with its headboard at local +Y (foot toward local -Y). Mattress top at 0.62."""
    place = Placement(x, y, 0.0, rotation_deg)
    frame = wood(frame_hex)
    mattress = fabric("#f2efe8")
    blanket = fabric(blanket_hex)
    blanket_trim = fabric(adjust_hex(blanket_hex, 0.78))
    pillow = fabric("#ffffff")
    half_length = length / 2
    kit.box(frame, (width + 0.1, length, 0.3), (0.0, 0.0, 0.25), place)
    for leg_x in (-width / 2, width / 2):
        for leg_y in (-half_length + 0.06, half_length - 0.06):
            kit.box(frame, (0.1, 0.1, 0.12), (leg_x, leg_y, 0.06), place)
    kit.box(frame, (width + 0.2, 0.12, 1.15), (0.0, half_length + 0.02, 0.575), place)
    kit.box(frame, (width + 0.2, 0.12, 0.62), (0.0, -half_length - 0.02, 0.31), place)
    kit.box(mattress, (width, length - 0.06, 0.2), (0.0, 0.0, 0.5), place)
    kit.box(blanket, (width + 0.04, length * 0.62, 0.1), (0.0, -length * 0.17, 0.62), place)
    kit.box(blanket_trim, (width + 0.05, 0.16, 0.11), (0.0, length * 0.13, 0.625), place)
    kit.box(pillow, (width * 0.38, 0.36, 0.13), (-width * 0.22, half_length - 0.3, 0.665), place)
    kit.box(pillow, (width * 0.38, 0.36, 0.13), (width * 0.22, half_length - 0.3, 0.665), place)
    kit.add_sit_point(place, -width / 2 - 0.05, -0.2, 0.6, facing_offset_deg=-90.0)
    kit.add_sit_point(place, width / 2 + 0.05, -0.2, 0.6, facing_offset_deg=90.0)
    kit.count("bed")


def hospital_bed(kit: PropKit, x: float, y: float, rotation_deg: float = 0.0, blanket_hex: str = "#7fc8c2") -> None:
    """Hospital bed with rails, wheels and a raised head section (head at local +Y)."""
    place = Placement(x, y, 0.0, rotation_deg)
    steel = metal("#c9ced3", 0.35)
    dark = metal("#4b525a", 0.5)
    sheet = fabric("#f7f8f8")
    blanket = fabric(blanket_hex)
    kit.box(steel, (1.0, 2.1, 0.12), (0.0, 0.0, 0.5), place)
    for leg_x in (-0.42, 0.42):
        for leg_y in (-0.95, 0.95):
            kit.box(steel, (0.06, 0.06, 0.4), (leg_x, leg_y, 0.27), place)
            kit.box(dark, (0.1, 0.12, 0.12), (leg_x, leg_y, 0.06), place)
    kit.box(sheet, (0.92, 1.4, 0.16), (0.0, -0.35, 0.64), place)
    kit.box(sheet, (0.92, 0.5, 0.2), (0.0, 0.55, 0.72), place)
    kit.box(sheet, (0.92, 0.3, 0.2), (0.0, 0.88, 0.86), place)
    kit.box(fabric("#ffffff"), (0.6, 0.26, 0.12), (0.0, 0.86, 1.0), place)
    kit.box(blanket, (0.96, 1.05, 0.06), (0.0, -0.45, 0.74), place)
    kit.box(steel, (1.06, 0.06, 1.0), (0.0, 1.06, 0.6), place)
    kit.box(steel, (1.06, 0.06, 0.75), (0.0, -1.06, 0.48), place)
    for rail_x in (-0.52, 0.52):
        kit.box(steel, (0.04, 0.9, 0.04), (rail_x, 0.25, 0.95), place)
        kit.box(steel, (0.04, 0.04, 0.3), (rail_x, -0.15, 0.8), place)
        kit.box(steel, (0.04, 0.04, 0.3), (rail_x, 0.65, 0.8), place)
    kit.add_sit_point(place, -0.55, -0.4, 0.66, facing_offset_deg=-90.0)
    kit.count("hospital_bed")


def iv_stand(kit: PropKit, x: float, y: float) -> None:
    place = Placement(x, y)
    steel = metal("#c9ced3", 0.3)
    kit.box(steel, (0.5, 0.06, 0.05), (0.0, 0.0, 0.05), place)
    kit.box(steel, (0.06, 0.5, 0.05), (0.0, 0.0, 0.05), place)
    kit.box(steel, (0.04, 0.04, 1.9), (0.0, 0.0, 1.0), place)
    kit.box(steel, (0.34, 0.03, 0.03), (0.0, 0.0, 1.92), place)
    kit.box(make_material("iv_bag", "#dff2ef", roughness=0.2), (0.16, 0.06, 0.26), (0.14, 0.0, 1.74), place)
    kit.count("iv_stand")


def monitor(kit: PropKit, x: float, y: float, z: float, rotation_deg: float = 0.0) -> None:
    """Medical/computer monitor with an emissive screen showing a simple trace."""
    place = Placement(x, y, z, rotation_deg)
    body = paint("#2f343a", 0.45)
    kit.box(body, (0.56, 0.12, 0.42), (0.0, 0.0, 0.21), place)
    kit.box(glow("#0f2a2c", 0.6, "#0c1d1f"), (0.48, 0.02, 0.32), (0.0, -0.065, 0.22), place)
    trace = glow("#5dffb0", 3.0)
    heights = (0.0, 0.0, 0.05, -0.04, 0.09, 0.0, 0.0, 0.0)
    for index, offset in enumerate(heights):
        kit.box(trace, (0.05, 0.02, 0.02), (-0.2 + index * 0.057, -0.078, 0.22 + offset), place)
    kit.emissive_objects.append("monitor")
    kit.count("monitor")


def shelf(
    kit: PropKit,
    x: float,
    y: float,
    rotation_deg: float = 0.0,
    width: float = 1.6,
    height: float = 2.0,
    depth: float = 0.45,
    frame_hex: str = "#8a5a34",
    style: str = "books",
    levels: int = 4,
) -> None:
    """Shelf unit (front faces local -Y) filled with blocky items (books, goods or jars)."""
    place = Placement(x, y, 0.0, rotation_deg)
    frame = wood(frame_hex)
    back = wood(adjust_hex(frame_hex, 0.75), 0.1)
    kit.box(frame, (0.06, depth, height), (-width / 2, 0.0, height / 2), place)
    kit.box(frame, (0.06, depth, height), (width / 2, 0.0, height / 2), place)
    kit.box(back, (width, 0.04, height), (0.0, depth / 2 - 0.02, height / 2), place)
    spacing = (height - 0.1) / levels
    rng = kit.rng
    book_colors = ("#b03a2e", "#2471a3", "#1e8449", "#d4ac0d", "#7d3c98", "#ca6f1e", "#566573", "#e8e1d2")
    goods_colors = ("#e74c3c", "#f39c12", "#27ae60", "#3498db", "#f5f5f0", "#9b59b6", "#e67e22", "#16a085")
    for level in range(levels + 1):
        board_z = 0.05 + level * spacing
        kit.box(frame, (width, depth, 0.05), (0.0, 0.0, board_z), place)
        if level == levels:
            break
        cursor = -width / 2 + 0.06
        while cursor < width / 2 - 0.12:
            if style == "books":
                item_width = rng.uniform(0.05, 0.11)
                item_height = rng.uniform(0.6, 0.9) * (spacing - 0.06)
                item_depth = depth * rng.uniform(0.6, 0.8)
                color = rng.choice(book_colors)
                gap = 0.004 if rng.random() > 0.12 else rng.uniform(0.08, 0.2)
            elif style == "jars":
                item_width = rng.uniform(0.12, 0.18)
                item_height = rng.uniform(0.18, 0.28)
                item_depth = item_width
                color = rng.choice(("#d9e7e5", "#f2f2f2", "#cfe3f2", "#f6e7c1"))
                gap = rng.uniform(0.04, 0.1)
            else:
                item_width = rng.uniform(0.14, 0.24)
                item_height = rng.uniform(0.45, 0.85) * (spacing - 0.06)
                item_depth = depth * rng.uniform(0.55, 0.8)
                color = rng.choice(goods_colors)
                gap = rng.uniform(0.02, 0.05)
            if cursor + item_width > width / 2 - 0.04:
                break
            if rng.random() > 0.08:
                kit.box(
                    paint(color, 0.55, 0.06),
                    (item_width, item_depth, item_height),
                    (cursor + item_width / 2, -0.02, board_z + 0.025 + item_height / 2),
                    place,
                )
            cursor += item_width + gap
    kit.count("shelf")


def counter(
    kit: PropKit,
    x: float,
    y: float,
    rotation_deg: float = 0.0,
    length: float = 2.4,
    body_hex: str = "#9c6b3d",
    top_hex: str = "#e9e4da",
    accent_hex: str = "#2f8f83",
    register: bool = True,
) -> None:
    """Shop counter (customer side local -Y) with an optional register block."""
    place = Placement(x, y, 0.0, rotation_deg)
    body = wood(body_hex)
    top = stone(top_hex, 0.08)
    accent = paint(accent_hex)
    kit.box(body, (length, 0.7, 0.95), (0.0, 0.0, 0.475), place)
    kit.box(top, (length + 0.1, 0.8, 0.07), (0.0, 0.0, 0.985), place)
    kit.box(accent, (length - 0.1, 0.03, 0.16), (0.0, -0.36, 0.75), place)
    kit.box(paint(adjust_hex(body_hex, 0.7)), (length - 0.1, 0.03, 0.1), (0.0, -0.36, 0.08), place)
    for panel_x in (-length / 3, 0.0, length / 3):
        kit.box(wood(adjust_hex(body_hex, 0.86), 0.1), (length / 3 - 0.16, 0.025, 0.42), (panel_x, -0.36, 0.42), place)
    if register:
        cash_register(kit, place.to_world(length * 0.25, 0.05, 1.02), rotation_deg)
    kit.count("counter")


def cash_register(kit: PropKit, position: Vector3, rotation_deg: float) -> None:
    place = Placement(position[0], position[1], position[2], rotation_deg)
    body = paint("#3d434a", 0.45)
    kit.box(body, (0.46, 0.4, 0.16), (0.0, 0.0, 0.08), place)
    kit.box(body, (0.4, 0.2, 0.12), (0.0, 0.05, 0.22), place)
    kit.box(glow("#6fe3ff", 1.6, "#1d3c48"), (0.3, 0.02, 0.1), (0.0, -0.06, 0.24), place)
    keys = paint("#d6d9dc", 0.5)
    for key_x in (-0.12, -0.04, 0.04, 0.12):
        kit.box(keys, (0.06, 0.06, 0.02), (key_x, -0.12, 0.17), place)
    kit.count("register")


def lamp(kit: PropKit, x: float, y: float, z: float = 0.0, kind: str = "table", shade_hex: str = "#f3d9a4") -> None:
    """Table or floor lamp; shade glows, and a practical light is added when it is dark."""
    place = Placement(x, y, z)
    base = metal("#3e3a36", 0.45)
    shade_strength = 2.6 if kit.dark else 0.6
    shade = glow(shade_hex, shade_strength, shade_hex)
    if kind == "floor":
        kit.box(base, (0.36, 0.36, 0.05), (0.0, 0.0, 0.025), place)
        kit.box(base, (0.05, 0.05, 1.5), (0.0, 0.0, 0.78), place)
        kit.box(shade, (0.46, 0.46, 0.36), (0.0, 0.0, 1.62), place)
        light_z = 1.55
    else:
        kit.box(base, (0.2, 0.2, 0.05), (0.0, 0.0, 0.025), place)
        kit.box(base, (0.05, 0.05, 0.3), (0.0, 0.0, 0.18), place)
        kit.box(shade, (0.32, 0.32, 0.24), (0.0, 0.0, 0.42), place)
        light_z = 0.4
    if kit.dark:
        kit.point_light("Practical_Lamp", place.to_world(0.0, 0.0, light_z), "#ffc27a", 60.0, 0.2, shadow=True)
    kit.count("lamp")


def ceiling_light(kit: PropKit, x: float, y: float, ceiling_z: float, lit: bool = True, size: float = 1.4) -> None:
    """Flush ceiling panel; emits light downward when ``lit``."""
    place = Placement(x, y, ceiling_z)
    rim = paint("#d9d9d4", 0.5)
    kit.box(rim, (size + 0.12, size * 0.5 + 0.12, 0.06), (0.0, 0.0, -0.03), place)
    panel = glow("#fff6e6", 5.0 if lit else 0.4, "#f5f2ea")
    kit.box(panel, (size, size * 0.5, 0.04), (0.0, 0.0, -0.07), place)
    if lit:
        kit.area_light("Practical_Ceiling", (x, y, ceiling_z - 0.15), "#fff1dc", 160.0, size=size)
    kit.count("ceiling_light")


def blackboard(kit: PropKit, x: float, y: float, z: float, width: float = 4.2, height: float = 1.5) -> None:
    """Green chalkboard on a back wall (front faces -Y) with abstract chalk marks (no readable text)."""
    place = Placement(x, y, z)
    frame = wood("#7b4f2c", 0.1)
    board = make_material("chalkboard", "#2e4a3a", roughness=0.92, voxel_noise=0.08)
    chalk = paint("#e9efe6", 0.9, 0.0)
    kit.box(board, (width, 0.05, height), (0.0, 0.0, 0.0), place)
    kit.box(frame, (width + 0.16, 0.08, 0.08), (0.0, -0.01, height / 2 + 0.04), place)
    kit.box(frame, (width + 0.16, 0.08, 0.08), (0.0, -0.01, -height / 2 - 0.04), place)
    kit.box(frame, (0.08, 0.08, height), (-width / 2 - 0.04, -0.01, 0.0), place)
    kit.box(frame, (0.08, 0.08, height), (width / 2 + 0.04, -0.01, 0.0), place)
    kit.box(frame, (width * 0.9, 0.12, 0.04), (0.0, -0.08, -height / 2 - 0.08), place)
    rng = kit.rng
    for row in range(3):
        cursor = -width / 2 + 0.3 + rng.uniform(0.0, 0.3)
        row_z = height * 0.28 - row * height * 0.24
        limit = width * (0.42 if row == 0 else 0.2) - 0.3
        while cursor < limit:
            dash = rng.uniform(0.12, 0.38)
            kit.box(chalk, (dash, 0.012, 0.035), (cursor + dash / 2, -0.03, row_z + rng.uniform(-0.02, 0.02)), place)
            cursor += dash + rng.uniform(0.05, 0.14)
    for index in range(5):
        kit.box(chalk, (0.05, 0.012, 0.05), (width * 0.25 + index * 0.12, -0.03, height * 0.05 + index * 0.08), place)
    kit.box(chalk, (0.1, 0.03, 0.03), (width * 0.2, -0.1, -height / 2 - 0.05), place)
    kit.count("blackboard")


def whiteboard(kit: PropKit, x: float, y: float, z: float, width: float = 2.4, height: float = 1.2) -> None:
    place = Placement(x, y, z)
    frame = metal("#b6bcc2", 0.35)
    board = make_material("whiteboard", "#f6f7f5", roughness=0.25)
    kit.box(board, (width, 0.04, height), (0.0, 0.0, 0.0), place)
    for side in (-1, 1):
        kit.box(frame, (0.05, 0.06, height + 0.05), (side * (width / 2 + 0.025), 0.0, 0.0), place)
        kit.box(frame, (width + 0.1, 0.06, 0.05), (0.0, 0.0, side * (height / 2 + 0.025)), place)
    rng = kit.rng
    for marker_hex in ("#2e86c1", "#c0392b", "#27ae60"):
        mark = paint(marker_hex, 0.6, 0.0)
        start_x = rng.uniform(-width / 2 + 0.2, 0.2)
        mark_z = rng.uniform(-height / 3, height / 3)
        for step in range(rng.randint(3, 6)):
            kit.box(mark, (0.16, 0.012, 0.03), (start_x + step * 0.2, -0.025, mark_z + (step % 2) * 0.04), place)
    kit.count("whiteboard")


def picture_frame(
    kit: PropKit,
    x: float,
    y: float,
    z: float,
    rotation_deg: float = 0.0,
    width: float = 0.8,
    height: float = 0.6,
    frame_hex: str = "#6b4a2e",
) -> None:
    """Framed abstract landscape (sky, hills, sun) made of a few blocks."""
    place = Placement(x, y, z, rotation_deg)
    frame = wood(frame_hex, 0.1)
    rng = kit.rng
    sky_hex = rng.choice(("#8cc7e8", "#f2b880", "#b9a3d6", "#9ed8c7"))
    kit.box(paint(sky_hex, 0.8, 0.0), (width, 0.03, height), (0.0, 0.0, 0.0), place)
    kit.box(paint("#5f9e4f", 0.8, 0.0), (width, 0.035, height * 0.35), (0.0, -0.005, -height * 0.325), place)
    kit.box(paint("#3f7a45", 0.8, 0.0), (width * 0.45, 0.04, height * 0.22), (width * 0.2, -0.01, -height * 0.1), place)
    kit.box(
        paint("#fff1a8", 0.8, 0.0), (height * 0.16, 0.04, height * 0.16), (-width * 0.25, -0.01, height * 0.2), place
    )
    for side in (-1, 1):
        kit.box(frame, (width + 0.12, 0.06, 0.06), (0.0, -0.01, side * (height / 2 + 0.03)), place)
        kit.box(frame, (0.06, 0.06, height), (side * (width / 2 + 0.03), -0.01, 0.0), place)
    kit.count("picture_frame")


def clock(kit: PropKit, x: float, y: float, z: float, rotation_deg: float = 0.0, size: float = 0.5) -> None:
    """Square-ish wall clock with hands at a fixed time (no numerals)."""
    place = Placement(x, y, z, rotation_deg)
    rim = paint("#2f3338", 0.4)
    face = paint("#fbfaf4", 0.6, 0.0)
    hand = paint("#1d1f22", 0.5, 0.0)
    kit.box(rim, (size, 0.06, size), (0.0, 0.0, 0.0), place)
    kit.box(rim, (size * 0.7, 0.06, size * 1.14), (0.0, 0.0, 0.0), place)
    kit.box(rim, (size * 1.14, 0.06, size * 0.7), (0.0, 0.0, 0.0), place)
    kit.box(face, (size * 0.84, 0.02, size * 0.84), (0.0, -0.035, 0.0), place)
    for tick_x, tick_z in ((0.0, 0.34), (0.0, -0.34), (0.34, 0.0), (-0.34, 0.0)):
        kit.box(hand, (0.03, 0.01, 0.03), (tick_x * size, -0.05, tick_z * size), place)
    kit.box(hand, (0.025, 0.012, size * 0.32), (0.0, -0.05, size * 0.15), place)
    kit.box(hand, (size * 0.24, 0.012, 0.03), (size * 0.11, -0.055, 0.0), place)
    kit.count("clock")


def curtain(
    kit: PropKit,
    x: float,
    y: float,
    rotation_deg: float = 0.0,
    width: float = 2.0,
    height: float = 2.3,
    color_hex: str = "#8fd0c8",
    rail_z: float = 2.5,
) -> None:
    """Pleated privacy/window curtain hanging from a rail; spans local X."""
    place = Placement(x, y, 0.0, rotation_deg)
    rail = metal("#b8bec4", 0.3)
    cloth = fabric(color_hex)
    cloth_dark = fabric(adjust_hex(color_hex, 0.84))
    kit.box(rail, (width + 0.1, 0.05, 0.05), (0.0, 0.0, rail_z), place)
    pleat = 0.2
    count = max(2, int(width / pleat))
    bottom = rail_z - height
    for index in range(count):
        pleat_x = -width / 2 + pleat / 2 + index * (width / count)
        depth_offset = 0.04 if index % 2 == 0 else -0.04
        material = cloth if index % 2 == 0 else cloth_dark
        kit.box(material, (width / count + 0.01, 0.05, height), (pleat_x, depth_offset, bottom + height / 2), place)
    kit.count("curtain")


def potted_plant(kit: PropKit, x: float, y: float, z: float = 0.0, size: float = 1.0) -> None:
    place = Placement(x, y, z)
    pot = make_material("terracotta", "#b5603a", roughness=0.8, voxel_noise=0.15)
    soil = stone("#4a3424", 0.2)
    leaves = foliage(kit.rng.choice(("#3f8f3a", "#4ea64a", "#2f7a3a")))
    leaves_light = foliage("#69b85a")
    kit.box(pot, (0.4 * size, 0.4 * size, 0.38 * size), (0.0, 0.0, 0.19 * size), place)
    kit.box(pot, (0.46 * size, 0.46 * size, 0.06 * size), (0.0, 0.0, 0.36 * size), place)
    kit.box(soil, (0.36 * size, 0.36 * size, 0.02), (0.0, 0.0, 0.39 * size), place)
    kit.box(leaves, (0.3 * size, 0.3 * size, 0.42 * size), (0.0, 0.0, 0.6 * size), place)
    kit.box(leaves_light, (0.22 * size, 0.22 * size, 0.24 * size), (0.15 * size, 0.05 * size, 0.72 * size), place)
    kit.box(leaves, (0.24 * size, 0.2 * size, 0.28 * size), (-0.14 * size, -0.04 * size, 0.78 * size), place)
    kit.box(leaves_light, (0.18 * size, 0.18 * size, 0.2 * size), (0.0, 0.0, 0.92 * size), place)
    kit.count("potted_plant")


def crate(kit: PropKit, x: float, y: float, z: float = 0.0, size: float = 0.7, rotation_deg: float = 0.0) -> None:
    place = Placement(x, y, z, rotation_deg)
    body = wood("#b08453", 0.2)
    edge = wood("#7a5530", 0.1)
    half = size / 2
    kit.box(body, (size * 0.96, size * 0.96, size * 0.96), (0.0, 0.0, half), place)
    for edge_x in (-half + 0.04, half - 0.04):
        for edge_y in (-half + 0.04, half - 0.04):
            kit.box(edge, (0.09, 0.09, size), (edge_x, edge_y, half), place)
    for edge_z in (0.04, size - 0.04):
        kit.box(edge, (size, 0.09, 0.09), (0.0, -half + 0.04, edge_z), place)
        kit.box(edge, (size, 0.09, 0.09), (0.0, half - 0.04, edge_z), place)
    kit.count("crate")


def rug(
    kit: PropKit,
    x: float,
    y: float,
    width: float = 3.0,
    depth: float = 2.0,
    color_hex: str = "#b5523b",
    border_hex: str = "#e8d6a8",
) -> None:
    """Very low rug (top at 0.02) that may sit inside the acting area."""
    place = Placement(x, y)
    kit.box(fabric(border_hex), (width, depth, 0.012), (0.0, 0.0, 0.006), place)
    kit.box(fabric(color_hex), (width - 0.24, depth - 0.24, 0.016), (0.0, 0.0, 0.008), place)
    kit.box(fabric(border_hex), (width * 0.5, depth * 0.5, 0.02), (0.0, 0.0, 0.01), place)
    kit.box(fabric(color_hex), (width * 0.5 - 0.16, depth * 0.5 - 0.16, 0.022), (0.0, 0.0, 0.011), place)
    kit.count("rug")


def nightstand(kit: PropKit, x: float, y: float, rotation_deg: float = 0.0, color_hex: str = "#9a6a3f") -> None:
    place = Placement(x, y, 0.0, rotation_deg)
    body = wood(color_hex)
    kit.box(body, (0.5, 0.45, 0.55), (0.0, 0.0, 0.275), place)
    kit.box(wood(adjust_hex(color_hex, 0.8), 0.1), (0.42, 0.02, 0.18), (0.0, -0.23, 0.36), place)
    kit.box(metal("#d8b65a"), (0.08, 0.03, 0.03), (0.0, -0.25, 0.36), place)
    kit.count("nightstand")


def wardrobe(kit: PropKit, x: float, y: float, rotation_deg: float = 0.0, color_hex: str = "#8a5a34") -> None:
    place = Placement(x, y, 0.0, rotation_deg)
    body = wood(color_hex)
    doors = wood(adjust_hex(color_hex, 1.1), 0.12)
    kit.box(body, (1.2, 0.6, 2.2), (0.0, 0.0, 1.1), place)
    kit.box(doors, (0.56, 0.03, 1.95), (-0.29, -0.31, 1.12), place)
    kit.box(doors, (0.56, 0.03, 1.95), (0.29, -0.31, 1.12), place)
    knob = metal("#d8b65a")
    kit.box(knob, (0.04, 0.04, 0.14), (-0.05, -0.34, 1.15), place)
    kit.box(knob, (0.04, 0.04, 0.14), (0.05, -0.34, 1.15), place)
    kit.count("wardrobe")


def cabinet(kit: PropKit, x: float, y: float, rotation_deg: float = 0.0, width: float = 1.6) -> None:
    """Low clinical/office cabinet with drawers."""
    place = Placement(x, y, 0.0, rotation_deg)
    body = paint("#e8ecee", 0.4)
    handle = metal("#9aa3ab", 0.3)
    kit.box(body, (width, 0.55, 0.9), (0.0, 0.0, 0.45), place)
    kit.box(stone("#cfd6d8", 0.05), (width + 0.06, 0.6, 0.05), (0.0, 0.0, 0.925), place)
    for drawer_z in (0.2, 0.45, 0.7):
        kit.box(handle, (width * 0.3, 0.03, 0.03), (0.0, -0.29, drawer_z), place)
    kit.count("cabinet")


def bench(
    kit: PropKit,
    x: float,
    y: float,
    rotation_deg: float = 0.0,
    length: float = 1.8,
    wood_hex: str = "#a8743f",
    iron_hex: str = "#2f3338",
) -> None:
    """Park bench; sitters face local -Y. Seat top at 0.47."""
    place = Placement(x, y, 0.0, rotation_deg)
    slat = wood(wood_hex)
    iron = metal(iron_hex, 0.5)
    for slat_y in (-0.15, 0.0, 0.15):
        kit.box(slat, (length, 0.12, 0.05), (0.0, slat_y, 0.45), place)
    for slat_z in (0.66, 0.82):
        kit.box(slat, (length, 0.05, 0.12), (0.0, 0.24, slat_z), place)
    for side in (-1, 1):
        leg_x = side * (length / 2 - 0.12)
        kit.box(iron, (0.06, 0.5, 0.06), (leg_x, 0.0, 0.4), place)
        kit.box(iron, (0.06, 0.06, 0.42), (leg_x, -0.2, 0.21), place)
        kit.box(iron, (0.06, 0.06, 0.92), (leg_x, 0.22, 0.46), place)
        kit.box(iron, (0.06, 0.4, 0.05), (leg_x, 0.0, 0.66), place)
    for seat_x in (-length / 4, length / 4):
        kit.add_sit_point(place, seat_x, -0.02, 0.47)
    kit.count("bench")


def fence(
    kit: PropKit,
    start: tuple[float, float],
    end: tuple[float, float],
    color_hex: str = "#e9e2d0",
    height: float = 0.9,
) -> None:
    """Picket fence between two floor points (axis-aligned runs)."""
    material = wood(color_hex, 0.12)
    length = math.hypot(end[0] - start[0], end[1] - start[1])
    if length < 0.2:
        return
    rotation = math.degrees(math.atan2(end[1] - start[1], end[0] - start[0]))
    place = Placement(start[0], start[1], 0.0, rotation)
    picket_count = int(length / 0.3) + 1
    for index in range(picket_count):
        kit.box(material, (0.1, 0.06, height), (index * (length / max(1, picket_count - 1)), 0.0, height / 2), place)
    for rail_z in (height * 0.3, height * 0.75):
        kit.box(material, (length, 0.05, 0.08), (length / 2, 0.04, rail_z), place)
    kit.count("fence")


def sign(
    kit: PropKit,
    x: float,
    y: float,
    rotation_deg: float = 0.0,
    panel_hex: str = "#2f8f83",
    symbol_hex: str = "#f5f1e6",
    symbol: str = "arrow",
    height: float = 2.2,
    post: bool = True,
) -> None:
    """Blank sign panel with a simple pictogram (arrow, circle, star or bars); never readable text."""
    place = Placement(x, y, 0.0, rotation_deg)
    pole = metal("#5a6068", 0.45)
    panel = paint(panel_hex, 0.5)
    mark = paint(symbol_hex, 0.6, 0.0)
    panel_w = 1.0
    panel_h = 0.7
    if post:
        kit.box(pole, (0.08, 0.08, height), (0.0, 0.0, height / 2), place)
    panel_z = height + panel_h / 2 - 0.1 if post else height
    kit.box(panel, (panel_w, 0.06, panel_h), (0.0, -0.06, panel_z), place)
    kit.box(paint(adjust_hex(panel_hex, 0.7)), (panel_w + 0.08, 0.04, panel_h + 0.08), (0.0, -0.03, panel_z), place)
    cell = 0.08
    patterns = {
        "arrow": ["...#..", "....#.", "######", "....#.", "...#.."],
        "circle": [".###.", "#...#", "#...#", "#...#", ".###."],
        "star": ["..#..", ".###.", "#####", ".#.#.", "#...#"],
        "bars": ["#.#.#", "#.#.#", "#.#.#", "#.#.#", "#####"],
        "cross": ["..#..", "..#..", "#####", "..#..", "..#.."],
        "house": ["..#..", ".###.", "#####", ".#.#.", ".###."],
    }
    rows = patterns.get(symbol, patterns["circle"])
    columns = len(rows[0])
    for row_index, row in enumerate(rows):
        for column_index, character in enumerate(row):
            if character != "#":
                continue
            local_x = (column_index - (columns - 1) / 2) * cell
            local_z = panel_z + ((len(rows) - 1) / 2 - row_index) * cell
            kit.box(mark, (cell * 0.95, 0.02, cell * 0.95), (local_x, -0.1, local_z), place)
    kit.count("sign")


def streetlight(kit: PropKit, x: float, y: float, rotation_deg: float = 0.0, height: float = 3.6) -> None:
    """Street lamp; the head overhangs local -Y. Emissive head, practical light at dusk/night."""
    place = Placement(x, y, 0.0, rotation_deg)
    pole = metal("#2f3338", 0.45)
    head_glow = glow("#ffd89a", 6.0 if kit.dark else 0.8, "#f6e3b8")
    kit.box(pole, (0.3, 0.3, 0.3), (0.0, 0.0, 0.15), place)
    kit.box(pole, (0.12, 0.12, height), (0.0, 0.0, height / 2), place)
    kit.box(pole, (0.1, 0.7, 0.1), (0.0, -0.3, height - 0.05), place)
    kit.box(pole, (0.42, 0.42, 0.12), (0.0, -0.62, height - 0.12), place)
    kit.box(head_glow, (0.32, 0.32, 0.22), (0.0, -0.62, height - 0.29), place)
    if kit.dark:
        kit.point_light(
            "Practical_Streetlight",
            place.to_world(0.0, -0.62, height - 0.55),
            "#ffc98a",
            420.0 if kit.night else 200.0,
            0.3,
            shadow=True,
        )
    kit.count("streetlight")


def tree(kit: PropKit, x: float, y: float, variant: str = "oak", scale: float = 1.0) -> None:
    """Blocky tree: stacked trunk plus layered leaf clusters (oak, pine or birch)."""
    rng = kit.rng
    place = Placement(x, y, 0.0, rng.choice((0.0, 90.0, 180.0, 270.0)))
    trunk_hex = "#e8e4da" if variant == "birch" else rng.choice(("#6b4a2b", "#5c3f25", "#7a5532"))
    trunk = wood(trunk_hex, 0.25)
    leaf_colors = {
        "oak": ("#3d8b37", "#4a9e3f", "#357a32"),
        "birch": ("#7fb54a", "#93c457", "#6ea640"),
        "pine": ("#2c5e3a", "#2f6b40", "#25523a"),
    }[variant]
    leaf_materials = [foliage(color) for color in leaf_colors]
    trunk_height = (rng.uniform(2.2, 3.2) if variant != "pine" else rng.uniform(1.2, 1.8)) * scale
    trunk_width = 0.45 * scale
    kit.box(trunk, (trunk_width, trunk_width, trunk_height), (0.0, 0.0, trunk_height / 2), place)
    if variant == "birch":
        for band_z in (0.5, 1.3, 2.0):
            if band_z < trunk_height:
                kit.box(
                    paint("#3a3a36", 0.8), (trunk_width + 0.01, trunk_width + 0.01, 0.08), (0.0, 0.0, band_z), place
                )
    block = 0.5 * scale
    if variant == "pine":
        layers = ((2.4, 0.0), (1.9, 0.9), (1.4, 1.7), (0.9, 2.4), (0.45, 3.0))
        for layer_width, layer_z in layers:
            material = rng.choice(leaf_materials)
            kit.box(
                material,
                (layer_width * scale, layer_width * scale, 0.75 * scale),
                (0.0, 0.0, trunk_height + layer_z * scale + 0.35 * scale),
                place,
            )
        kit.count("tree")
        return
    canopy_base = trunk_height - 0.5 * scale
    for level, (half_cells, height_cells) in enumerate(((2, 2), (1, 1))):
        for cell_x in range(-half_cells, half_cells + 1):
            for cell_y in range(-half_cells, half_cells + 1):
                corner = abs(cell_x) == half_cells and abs(cell_y) == half_cells
                if corner and rng.random() < 0.75:
                    continue
                for cell_z in range(height_cells):
                    if level == 0 and cell_z == 1 and abs(cell_x) == half_cells and rng.random() < 0.4:
                        continue
                    kit.box(
                        rng.choice(leaf_materials),
                        (block, block, block),
                        (cell_x * block, cell_y * block, canopy_base + (level * 2 + cell_z) * block + block / 2),
                        place,
                    )
    kit.box(rng.choice(leaf_materials), (block, block, block), (0.0, 0.0, canopy_base + 3 * block + block / 2), place)
    kit.count("tree")


def bush(kit: PropKit, x: float, y: float, size: float = 1.0) -> None:
    rng = kit.rng
    place = Placement(x, y)
    for _ in range(3):
        cube = rng.uniform(0.45, 0.7) * size
        kit.box(
            foliage(rng.choice(("#3d8b37", "#4a9e3f", "#2f7a35"))),
            (cube, cube, cube * 0.85),
            (rng.uniform(-0.25, 0.25) * size, rng.uniform(-0.25, 0.25) * size, cube * 0.42),
            place,
        )
    kit.count("bush")


def rock(kit: PropKit, x: float, y: float, size: float = 1.0) -> None:
    rng = kit.rng
    place = Placement(x, y, 0.0, rng.uniform(0.0, 90.0))
    material = stone(rng.choice(("#8b8b86", "#7a7b78", "#9a9993")))
    kit.box(material, (0.8 * size, 0.6 * size, 0.45 * size), (0.0, 0.0, 0.22 * size), place)
    kit.box(material, (0.5 * size, 0.45 * size, 0.3 * size), (0.12 * size, 0.05 * size, 0.55 * size), place)
    kit.count("rock")


def mushroom(kit: PropKit, x: float, y: float, size: float = 1.0) -> None:
    rng = kit.rng
    place = Placement(x, y)
    cap_hex = rng.choice(("#c0392b", "#d35400", "#e9d8b4"))
    glowing = kit.night and rng.random() < 0.5
    cap = glow("#7cf2d0", 1.5, cap_hex) if glowing else paint(cap_hex, 0.6)
    kit.box(paint("#efe6d2", 0.8), (0.12 * size, 0.12 * size, 0.24 * size), (0.0, 0.0, 0.12 * size), place)
    kit.box(cap, (0.36 * size, 0.36 * size, 0.12 * size), (0.0, 0.0, 0.28 * size), place)
    kit.box(cap, (0.22 * size, 0.22 * size, 0.06 * size), (0.0, 0.0, 0.36 * size), place)
    if cap_hex == "#c0392b":
        dots = paint("#ffffff", 0.6, 0.0)
        kit.box(dots, (0.06, 0.06, 0.02), (0.08 * size, 0.05 * size, 0.345 * size), place)
        kit.box(dots, (0.05, 0.05, 0.02), (-0.09 * size, -0.07 * size, 0.345 * size), place)
    kit.count("mushroom")


def flower_bed(kit: PropKit, x: float, y: float, width: float = 2.0, depth: float = 0.8) -> None:
    rng = kit.rng
    place = Placement(x, y)
    border = stone("#a7a29a", 0.15)
    soil = stone("#5a3f2a", 0.25)
    kit.box(border, (width, depth, 0.3), (0.0, 0.0, 0.15), place)
    kit.box(soil, (width - 0.16, depth - 0.16, 0.04), (0.0, 0.0, 0.31), place)
    stem = foliage("#3f8f3a")
    flower_colors = ("#e74c3c", "#f1c40f", "#ffffff", "#e84393", "#9b59b6", "#ff8c42")
    columns = max(2, int((width - 0.2) / 0.28))
    rows = max(1, int((depth - 0.2) / 0.28))
    for column in range(columns):
        for row in range(rows):
            local_x = -width / 2 + 0.2 + column * (width - 0.4) / max(1, columns - 1)
            local_y = -depth / 2 + 0.2 + row * (depth - 0.4) / max(1, rows - 1) if rows > 1 else 0.0
            stem_height = rng.uniform(0.12, 0.28)
            kit.box(stem, (0.06, 0.06, stem_height), (local_x, local_y, 0.33 + stem_height / 2), place)
            kit.box(
                paint(rng.choice(flower_colors), 0.6, 0.0),
                (0.14, 0.14, 0.1),
                (local_x, local_y, 0.33 + stem_height + 0.05),
                place,
            )
    kit.count("flower_bed")


def fountain(kit: PropKit, x: float, y: float, radius: float = 1.6) -> None:
    """Stepped stone fountain with emissive-tinted water; seats around the rim."""
    place = Placement(x, y)
    rim = stone("#c9c3b5", 0.15)
    rim_dark = stone("#a59f92", 0.15)
    water_strength = 0.7 if kit.dark else 0.15
    water = make_material(
        f"fountain_water_{water_strength}",
        "#4aa3d8",
        roughness=0.08,
        emission_strength=water_strength,
        emission_hex="#6cc6ff",
    )
    spray = make_material("fountain_spray", "#bfe7ff", roughness=0.1, emission_strength=0.8, emission_hex="#d8f1ff")
    cells = int(radius / 0.4)
    for cell_x in range(-cells, cells + 1):
        for cell_y in range(-cells, cells + 1):
            distance = math.hypot(cell_x, cell_y)
            if distance > cells + 0.4:
                continue
            local = (cell_x * 0.4, cell_y * 0.4)
            if distance > cells - 0.6:
                material = rim if (cell_x + cell_y) % 2 == 0 else rim_dark
                kit.box(material, (0.4, 0.4, 0.55), (local[0], local[1], 0.275), place)
            else:
                kit.box(water, (0.4, 0.4, 0.38), (local[0], local[1], 0.19), place)
    kit.box(rim, (0.5, 0.5, 1.3), (0.0, 0.0, 0.65), place)
    kit.box(rim_dark, (1.3, 1.3, 0.18), (0.0, 0.0, 1.3), place)
    kit.box(water, (1.1, 1.1, 0.06), (0.0, 0.0, 1.4), place)
    kit.box(rim, (0.26, 0.26, 0.6), (0.0, 0.0, 1.7), place)
    kit.box(spray, (0.16, 0.16, 0.5), (0.0, 0.0, 2.2), place)
    kit.box(spray, (0.5, 0.5, 0.1), (0.0, 0.0, 2.45), place)
    for angle_deg in (200.0, 250.0, 290.0, 340.0):
        angle = math.radians(angle_deg)
        kit.add_sit_point(
            place,
            math.cos(angle) * radius,
            math.sin(angle) * radius,
            0.55,
            facing_offset_deg=angle_deg + 90.0,
        )
    if kit.dark:
        kit.point_light("Practical_Fountain", place.to_world(0.0, 0.0, 0.8), "#7cc8ff", 120.0, 0.6)
    kit.count("fountain")


def house(
    kit: PropKit,
    x: float,
    y: float,
    rotation_deg: float = 0.0,
    width: float = 5.0,
    depth: float = 4.0,
    floors: int = 2,
    wall_hex: str = "#e7d3b0",
    roof_hex: str = "#9c4a3a",
    trim_hex: str = "#f7f2e8",
    door_hex: str = "#7a4b2c",
) -> None:
    """Voxel house whose facade faces local -Y; stepped roof, framed windows, door and chimney."""
    place = Placement(x, y, 0.0, rotation_deg)
    rng = kit.rng
    wall = make_material(f"house_wall_{wall_hex}", wall_hex, roughness=0.8, voxel_noise=0.14)
    base = stone(adjust_hex(wall_hex, 0.62), 0.2)
    trim = paint(trim_hex, 0.6)
    roof = make_material(f"roof_{roof_hex}", roof_hex, roughness=0.7, voxel_noise=0.22)
    floor_height = 2.8
    wall_height = floors * floor_height
    kit.box(base, (width + 0.1, depth + 0.1, 0.5), (0.0, 0.0, 0.25), place)
    kit.box(wall, (width, depth, wall_height - 0.5), (0.0, 0.0, 0.5 + (wall_height - 0.5) / 2), place)
    for corner_x in (-width / 2, width / 2):
        kit.box(trim, (0.22, 0.22, wall_height), (corner_x, -depth / 2, wall_height / 2), place)
    for floor_index in range(1, floors):
        kit.box(trim, (width + 0.1, 0.12, 0.14), (0.0, -depth / 2 - 0.03, floor_index * floor_height), place)
    step = 0.5
    steps = int(depth / 2 / step) + 1
    for step_index in range(steps):
        run_depth = depth + 0.6 - step_index * 2 * step
        if run_depth <= 0.2:
            break
        kit.box(roof, (width + 0.5, run_depth, step), (0.0, 0.0, wall_height + step_index * step + step / 2), place)
    kit.box(base, (0.6, 0.6, 1.6), (width * 0.28, depth * 0.15, wall_height + 1.2), place)
    pane_material = window_glass(kit, exterior=True)
    door_place_x = rng.choice((-width * 0.25, width * 0.25)) if width > 3.5 else 0.0
    door_width = 1.0
    front = -depth / 2 - 0.02
    kit.box(wood(door_hex, 0.12), (door_width, 0.06, 2.1), (door_place_x, front - 0.02, 0.5 + 1.05), place)
    kit.box(trim, (door_width + 0.24, 0.08, 0.14), (door_place_x, front - 0.03, 2.67), place)
    kit.box(stone("#9a958b", 0.1), (door_width + 0.5, 0.5, 0.18), (door_place_x, front - 0.25, 0.09), place)
    window_columns = max(1, int(width / 1.8))
    for floor_index in range(floors):
        window_z = floor_index * floor_height + (1.7 if floor_index == 0 else 1.5)
        for column in range(window_columns):
            column_x = -width / 2 + (column + 0.5) * width / window_columns
            if floor_index == 0 and abs(column_x - door_place_x) < 1.1:
                continue
            if floor_index > 0 or kit.night:
                pane_material = window_glass(kit, exterior=True)
            kit.box(pane_material, (0.9, 0.06, 1.0), (column_x, front - 0.02, window_z), place)
            kit.box(trim, (1.08, 0.1, 0.1), (column_x, front - 0.04, window_z + 0.55), place)
            kit.box(trim, (1.2, 0.18, 0.1), (column_x, front - 0.07, window_z - 0.55), place)
            kit.box(trim, (0.06, 0.08, 1.0), (column_x, front - 0.05, window_z), place)
    kit.count("house")


def shop(
    kit: PropKit,
    x: float,
    y: float,
    rotation_deg: float = 0.0,
    width: float = 5.0,
    depth: float = 4.0,
    wall_hex: str = "#d9c7a8",
    awning_hex: str = "#c0392b",
    symbol: str = "circle",
) -> None:
    """Shop front: big display window, striped awning, blank pictogram sign; facade faces local -Y."""
    place = Placement(x, y, 0.0, rotation_deg)
    wall = make_material(f"shop_wall_{wall_hex}", wall_hex, roughness=0.8, voxel_noise=0.14)
    trim = paint("#f4efe4", 0.6)
    height = 4.6
    front = -depth / 2
    kit.box(wall, (width, depth, height), (0.0, 0.0, height / 2), place)
    kit.box(stone(adjust_hex(wall_hex, 0.6), 0.2), (width + 0.1, depth + 0.1, 0.4), (0.0, 0.0, 0.2), place)
    kit.box(trim, (width + 0.3, depth + 0.3, 0.3), (0.0, 0.0, height + 0.15), place)
    display = window_glass(kit, exterior=True)
    if kit.dark:
        display = glow("#ffd99a", 3.0, "#f2cf8a")
    kit.box(display, (width * 0.55, 0.06, 1.6), (-width * 0.15, front - 0.02, 1.45), place)
    kit.box(trim, (width * 0.55 + 0.2, 0.12, 0.12), (-width * 0.15, front - 0.04, 2.3), place)
    kit.box(trim, (width * 0.55 + 0.2, 0.2, 0.14), (-width * 0.15, front - 0.06, 0.6), place)
    kit.box(wood("#6b4a2e", 0.12), (1.0, 0.06, 2.2), (width * 0.32, front - 0.02, 1.5), place)
    stripe_count = max(4, int(width / 0.5))
    stripe_width = (width + 0.2) / stripe_count
    awning_light = paint("#f7f2e8", 0.7, 0.0)
    awning_color = paint(awning_hex, 0.7, 0.0)
    for index in range(stripe_count):
        stripe_x = -width / 2 - 0.1 + stripe_width * (index + 0.5)
        material = awning_color if index % 2 == 0 else awning_light
        kit.box(material, (stripe_width, 0.6, 0.12), (stripe_x, front - 0.3, 2.85), place)
        kit.box(material, (stripe_width, 0.12, 0.35), (stripe_x, front - 0.6, 2.7), place)
    sign(
        kit,
        *place.to_world(0.0, front - 0.02, 0.0)[:2],
        rotation_deg=rotation_deg,
        panel_hex=awning_hex,
        symbol=symbol,
        height=3.7,
        post=False,
    )
    kit.count("shop")


def hill(kit: PropKit, x: float, y: float, width: float, height: float, color_hex: str, depth: float = 6.0) -> None:
    """Distant stepped hill made of a few large voxel layers (backdrop so wide shots never see a void)."""
    material = make_material(f"hill_{color_hex}", color_hex, roughness=0.95, voxel_noise=0.12, specular=0.15)
    place = Placement(x, y)
    layers = max(2, int(height / 1.5))
    for layer in range(layers):
        fraction = 1.0 - layer / layers
        kit.box(
            material,
            (width * fraction, depth * (0.6 + 0.4 * fraction), height / layers),
            (0.0, 0.0, (layer + 0.5) * height / layers),
            place,
        )
    kit.count("hill")


def sofa(
    kit: PropKit, x: float, y: float, rotation_deg: float = 0.0, color_hex: str = "#6c8fb3", length: float = 2.2
) -> None:
    """Blocky sofa; sitters face local -Y. Seat top at 0.48."""
    place = Placement(x, y, 0.0, rotation_deg)
    body = fabric(color_hex)
    cushion = fabric(adjust_hex(color_hex, 1.12))
    feet = wood("#4a3424", 0.1)
    kit.box(body, (length, 0.9, 0.3), (0.0, 0.0, 0.25), place)
    kit.box(body, (length, 0.25, 0.65), (0.0, 0.33, 0.73), place)
    for side in (-1, 1):
        kit.box(body, (0.25, 0.9, 0.62), (side * (length / 2 - 0.125), 0.0, 0.41), place)
        kit.box(feet, (0.1, 0.1, 0.1), (side * (length / 2 - 0.1), -0.35, 0.05), place)
        kit.box(feet, (0.1, 0.1, 0.1), (side * (length / 2 - 0.1), 0.35, 0.05), place)
    seat_width = (length - 0.5) / 2
    for side in (-1, 1):
        kit.box(cushion, (seat_width - 0.03, 0.62, 0.14), (side * seat_width / 2, -0.08, 0.47), place)
        kit.box(cushion, (seat_width - 0.05, 0.16, 0.42), (side * seat_width / 2, 0.16, 0.78), place)
        kit.add_sit_point(place, side * seat_width / 2, -0.12, 0.48)
    kit.count("sofa")


def car(kit: PropKit, x: float, y: float, rotation_deg: float = 0.0, color_hex: str = "#c0392b") -> None:
    """Generic blocky car (no branding); length runs along local X."""
    place = Placement(x, y, 0.0, rotation_deg)
    body = make_material(f"car_{color_hex}", color_hex, roughness=0.3, metallic=0.3, voxel_noise=0.04)
    tire = paint("#1f2124", 0.8, 0.0)
    rim = metal("#c9ced3", 0.3)
    glass = window_glass(kit, exterior=True) if not kit.night else glow("#24324a", 0.3, "#1a2233")
    kit.box(body, (3.8, 1.7, 0.6), (0.0, 0.0, 0.65), place)
    kit.box(body, (2.1, 1.55, 0.6), (-0.2, 0.0, 1.25), place)
    kit.box(glass, (2.0, 1.58, 0.42), (-0.2, 0.0, 1.25), place)
    kit.box(glass, (2.14, 1.4, 0.42), (-0.2, 0.0, 1.25), place)
    for wheel_x in (-1.25, 1.25):
        for wheel_y in (-0.8, 0.8):
            kit.box(tire, (0.7, 0.3, 0.7), (wheel_x, wheel_y, 0.35), place)
            kit.box(rim, (0.32, 0.32, 0.32), (wheel_x, wheel_y, 0.35), place)
    head = glow("#fff4d6", 4.0 if kit.dark else 0.6, "#f4f0e6")
    tail = glow("#ff3b30", 2.0 if kit.dark else 0.4, "#b02a22")
    for side in (-0.55, 0.55):
        kit.box(head, (0.05, 0.32, 0.16), (1.91, side, 0.75), place)
        kit.box(tail, (0.05, 0.32, 0.16), (-1.91, side, 0.75), place)
    kit.count("car")


def hydrant(kit: PropKit, x: float, y: float) -> None:
    place = Placement(x, y)
    red = paint("#c0392b", 0.45)
    kit.box(red, (0.3, 0.3, 0.6), (0.0, 0.0, 0.3), place)
    kit.box(red, (0.22, 0.22, 0.16), (0.0, 0.0, 0.68), place)
    kit.box(red, (0.5, 0.14, 0.14), (0.0, 0.0, 0.42), place)
    kit.count("hydrant")


def mailbox(kit: PropKit, x: float, y: float, rotation_deg: float = 0.0, color_hex: str = "#3b5ba5") -> None:
    place = Placement(x, y, 0.0, rotation_deg)
    kit.box(wood("#6b4a2e", 0.1), (0.1, 0.1, 1.0), (0.0, 0.0, 0.5), place)
    kit.box(paint(color_hex, 0.5), (0.3, 0.5, 0.3), (0.0, 0.0, 1.12), place)
    kit.box(paint("#e74c3c", 0.5, 0.0), (0.03, 0.05, 0.22), (0.16, 0.1, 1.3), place)
    kit.count("mailbox")


def log(kit: PropKit, x: float, y: float, rotation_deg: float = 0.0, length: float = 2.4) -> None:
    place = Placement(x, y, 0.0, rotation_deg)
    bark = wood("#5c3f25", 0.25)
    rings = wood("#c8a274", 0.1)
    kit.box(bark, (length, 0.5, 0.5), (0.0, 0.0, 0.25), place)
    kit.box(rings, (0.02, 0.4, 0.4), (length / 2 + 0.005, 0.0, 0.25), place)
    kit.box(rings, (0.02, 0.4, 0.4), (-length / 2 - 0.005, 0.0, 0.25), place)
    kit.box(foliage("#4f8f3a"), (0.6, 0.52, 0.06), (0.3, 0.0, 0.52), place)
    kit.add_sit_point(place, 0.0, -0.1, 0.5)
    kit.count("log")


def drinks_cooler(kit: PropKit, x: float, y: float, rotation_deg: float = 0.0, width: float = 1.6) -> None:
    """Glass-front cooler with glowing interior and rows of colorful bottles."""
    place = Placement(x, y, 0.0, rotation_deg)
    body = paint("#e9ecee", 0.4)
    inner = glow("#e8f6ff", 1.6, "#dfeef6")
    kit.box(body, (width, 0.7, 2.2), (0.0, 0.05, 1.1), place)
    kit.box(inner, (width - 0.2, 0.04, 1.8), (0.0, -0.31, 1.15), place)
    rng = kit.rng
    for level in range(4):
        shelf_z = 0.4 + level * 0.45
        kit.box(metal("#c9ced3", 0.3), (width - 0.2, 0.1, 0.03), (0.0, -0.36, shelf_z - 0.02), place)
        for column in range(int((width - 0.3) / 0.12)):
            bottle_hex = rng.choice(("#e74c3c", "#27ae60", "#f39c12", "#3498db", "#8e44ad"))
            kit.box(
                paint(bottle_hex, 0.3, 0.0),
                (0.08, 0.06, 0.26),
                (-width / 2 + 0.2 + column * 0.12, -0.36, shelf_z + 0.13),
                place,
            )
    kit.box(paint("#2f3338", 0.5), (0.06, 0.06, 1.8), (0.0, -0.38, 1.15), place)
    kit.count("drinks_cooler")


def globe(kit: PropKit, x: float, y: float, z: float) -> None:
    place = Placement(x, y, z)
    stand = wood("#6b4a2e", 0.1)
    ocean = paint("#2e86c1", 0.5, 0.0)
    land = paint("#58a55c", 0.6, 0.0)
    kit.box(stand, (0.22, 0.22, 0.05), (0.0, 0.0, 0.025), place)
    kit.box(stand, (0.04, 0.04, 0.16), (0.0, 0.0, 0.12), place)
    kit.box(ocean, (0.3, 0.3, 0.3), (0.0, 0.0, 0.35), place)
    kit.box(ocean, (0.22, 0.34, 0.22), (0.0, 0.0, 0.35), place)
    kit.box(land, (0.14, 0.32, 0.1), (0.06, 0.0, 0.42), place)
    kit.box(land, (0.32, 0.12, 0.1), (0.0, 0.05, 0.3), place)
    kit.count("globe")


PROP_BUILDERS: dict[str, Any] = {
    "door": door,
    "desk": desk,
    "chair": chair,
    "bed": bed,
    "tree": tree,
    "sign": sign,
    "streetlight": streetlight,
    "shelf": shelf,
    "counter": counter,
    "window": window,
    "lamp": lamp,
    "blackboard": blackboard,
    "whiteboard": whiteboard,
    "hospital_bed": hospital_bed,
    "curtain": curtain,
    "potted_plant": potted_plant,
    "crate": crate,
    "bench": bench,
    "fountain": fountain,
    "flower_bed": flower_bed,
    "rug": rug,
    "picture_frame": picture_frame,
    "clock": clock,
    "nightstand": nightstand,
    "wardrobe": wardrobe,
    "cabinet": cabinet,
    "fence": fence,
    "bush": bush,
    "rock": rock,
    "mushroom": mushroom,
    "house": house,
    "shop": shop,
    "iv_stand": iv_stand,
    "monitor": monitor,
    "ceiling_light": ceiling_light,
    "hill": hill,
    "sofa": sofa,
    "car": car,
    "hydrant": hydrant,
    "mailbox": mailbox,
    "log": log,
    "drinks_cooler": drinks_cooler,
    "globe": globe,
}
