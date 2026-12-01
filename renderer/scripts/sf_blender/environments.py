"""Procedural voxel locations for StoryForge (runs inside Blender's Python).

``build_location(spec, seed, collection)`` builds one of the supported ``LocationKind`` sets from merged
voxel meshes (see :mod:`props`). Layout rules shared by every kind:

* The acting area (|x| <= 3.2, -2.0 <= y <= 2.6) stays free of furniture; only rugs may sit inside it.
* Furniture goes behind the actors (y > 2.8) and to the sides (|x| > 3.4).
* Interiors are closed sets: back wall at y = 5.2, side walls at x = +-6.2, an open front that continues into
  a wider "hall" (to y = -21) so cameras anywhere from the stage to y = -14 (and reverse angles) never see a void.
* Exteriors have a large voxel ground, building/tree backdrops and distant hills; the sky comes from the world
  shader configured by :mod:`lighting`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from . import props
from .common import LocationBuild, adjust_hex, make_material, seeded_random
from .props import Placement, PropKit

ROOM_HALF_WIDTH = 6.2
BACK_WALL_Y = 5.2
ROOM_FRONT_Y = -7.0
HALL_HALF_WIDTH = 12.0
HALL_BACK_Y = -21.0
WALL_THICKNESS = 0.3

ACTING_HALF_WIDTH = 3.2
ACTING_MIN_Y = -2.0
ACTING_MAX_Y = 2.6


@dataclass(frozen=True)
class Palette:
    wall: str
    floor: str
    accent: str
    trim: str
    wainscot: str


DEFAULT_PALETTES: dict[str, Palette] = {
    "classroom": Palette(wall="#e3d5b8", floor="#a87a4a", accent="#3f6fb5", trim="#f4efe3", wainscot="#7d9f86"),
    "bedroom": Palette(wall="#a9c6dc", floor="#b07d4f", accent="#e07a5f", trim="#f6f1e7", wainscot="#86a9c4"),
    "town_street": Palette(wall="#e7d3b0", floor="#7fb069", accent="#c0392b", trim="#f7f2e8", wainscot="#9c4a3a"),
    "forest": Palette(wall="#5a8f3c", floor="#5f9e45", accent="#c0392b", trim="#6b4a2b", wainscot="#3d6b30"),
    "town_plaza": Palette(wall="#e3cfa9", floor="#a39e94", accent="#2f8f83", trim="#f7f2e8", wainscot="#8a8478"),
    "store": Palette(wall="#f1ece0", floor="#e6e1d6", accent="#2f8f83", trim="#ffffff", wainscot="#c8dcd8"),
    "hospital": Palette(wall="#eef4f3", floor="#dfe8e7", accent="#3aa7a0", trim="#ffffff", wainscot="#9fd3ce"),
    "custom_room": Palette(wall="#d9cfc0", floor="#a87b52", accent="#6c8fb3", trim="#f4efe5", wainscot="#b9ab97"),
}

INTERIOR_KINDS = {"classroom", "bedroom", "store", "hospital", "custom_room"}


@dataclass
class BuildContext:
    spec: dict[str, Any]
    kind: str
    seed: int
    kit: PropKit
    palette: Palette
    density: float
    time_of_day: str

    def keep(self, probability: float = 1.0) -> bool:
        """Deterministic density gate: keep an optional prop with ``probability * density`` odds."""
        return self.kit.rng.random() < probability * (0.35 + 0.65 * self.density)


def _resolve_palette(spec: dict[str, Any], kind: str) -> Palette:
    base = DEFAULT_PALETTES.get(kind, DEFAULT_PALETTES["custom_room"])
    wall = spec.get("wall_color") or base.wall
    floor = spec.get("floor_color") or base.floor
    accent = spec.get("accent_color") or base.accent
    wainscot = base.wainscot if not spec.get("wall_color") else adjust_hex(wall, 0.8)
    return Palette(wall=wall, floor=floor, accent=accent, trim=base.trim, wainscot=wainscot)


def in_acting_area(x: float, y: float, margin: float = 0.0) -> bool:
    return abs(x) <= ACTING_HALF_WIDTH + margin and ACTING_MIN_Y - margin <= y <= ACTING_MAX_Y + margin


# ---------------------------------------------------------------------------
# Floors and grounds
# ---------------------------------------------------------------------------


def _plank_floor(context: BuildContext, x_range: tuple[float, float], y_range: tuple[float, float]) -> None:
    kit = context.kit
    assert kit.structure is not None
    shades = [props.wood(adjust_hex(context.palette.floor, factor), 0.16) for factor in (0.92, 1.0, 1.08)]
    groove = props.wood(adjust_hex(context.palette.floor, 0.62), 0.05)
    rng = seeded_random(context.seed, "planks")
    plank_width = 0.4
    kit.structure.box_span(groove, (x_range[0], y_range[0], -0.2), (x_range[1], y_range[1], -0.01))
    row_y = y_range[0]
    while row_y < y_range[1] - 1e-6:
        row_top = min(row_y + plank_width, y_range[1])
        cursor = x_range[0] - rng.uniform(0.0, 1.2)
        while cursor < x_range[1]:
            length = rng.uniform(1.2, 2.4)
            start = max(cursor, x_range[0])
            end = min(cursor + length, x_range[1])
            if end - start > 0.05:
                kit.structure.box_span(
                    rng.choice(shades), (start + 0.01, row_y + 0.01, -0.06), (end - 0.01, row_top - 0.01, 0.0)
                )
            cursor += length
        row_y = row_top


def _tile_floor(
    context: BuildContext,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    tile: float = 0.8,
    contrast: float = 0.86,
) -> None:
    kit = context.kit
    assert kit.structure is not None
    light = make_material(f"tile_{context.palette.floor}", context.palette.floor, roughness=0.32, voxel_noise=0.05)
    dark_hex = adjust_hex(context.palette.floor, contrast)
    dark = make_material(f"tile_{dark_hex}", dark_hex, roughness=0.32, voxel_noise=0.05)
    grout = props.stone(adjust_hex(context.palette.floor, 0.7), 0.02)
    kit.structure.box_span(grout, (x_range[0], y_range[0], -0.2), (x_range[1], y_range[1], -0.012))
    columns = round((x_range[1] - x_range[0]) / tile)
    rows = round((y_range[1] - y_range[0]) / tile)
    for column in range(columns):
        for row in range(rows):
            x0 = x_range[0] + column * tile
            y0 = y_range[0] + row * tile
            material = light if (column + row) % 2 == 0 else dark
            kit.structure.box_span(
                material, (x0 + 0.015, y0 + 0.015, -0.05), (x0 + tile - 0.015, y0 + tile - 0.015, 0.0)
            )


def _block_ground(
    context: BuildContext,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    colors: list[str],
    block: float = 1.0,
    top_z: float = 0.0,
    roughness: float = 0.9,
    noise: float = 0.2,
    skip: Callable[[float, float], bool] | None = None,
    salt: str = "ground",
) -> None:
    """Grid of voxel blocks (grass, cobble, sidewalk...) whose tops sit at ``top_z``."""
    kit = context.kit
    assert kit.structure is not None
    materials = [make_material(f"ground_{color}", color, roughness=roughness, voxel_noise=noise) for color in colors]
    rng = seeded_random(context.seed, salt)
    columns = round((x_range[1] - x_range[0]) / block)
    rows = round((y_range[1] - y_range[0]) / block)
    for column in range(columns):
        for row in range(rows):
            x0 = x_range[0] + column * block
            y0 = y_range[0] + row * block
            center_x = x0 + block / 2
            center_y = y0 + block / 2
            if skip is not None and skip(center_x, center_y):
                continue
            kit.structure.box_span(rng.choice(materials), (x0, y0, top_z - 0.5), (x0 + block, y0 + block, top_z))


def _far_ground(context: BuildContext, color_hex: str, z: float = -0.55) -> None:
    """Huge ground slab under everything so no camera ever sees below the horizon into the void."""
    kit = context.kit
    assert kit.structure is not None
    material = make_material(f"far_ground_{color_hex}", color_hex, roughness=0.95, voxel_noise=0.1)
    kit.structure.box_span(material, (-140.0, -140.0, z - 1.0), (140.0, 200.0, z))


def _backdrop_hills(context: BuildContext, base_y: float, colors: tuple[str, str, str]) -> None:
    kit = context.kit
    rng = seeded_random(context.seed, "hills")
    for index in range(7):
        x = -72.0 + index * 24.0 + rng.uniform(-5.0, 5.0)
        props.hill(kit, x, base_y + rng.uniform(0.0, 10.0), rng.uniform(26.0, 40.0), rng.uniform(7.0, 14.0), colors[0])
    for index in range(6):
        x = -60.0 + index * 24.0 + rng.uniform(-5.0, 5.0)
        props.hill(kit, x, base_y + 22.0, rng.uniform(30.0, 46.0), rng.uniform(12.0, 20.0), colors[1], depth=10.0)
    for index in range(4):
        x = -54.0 + index * 36.0
        props.hill(kit, x, base_y + 48.0, 60.0, rng.uniform(20.0, 28.0), colors[2], depth=14.0)


def _tree_line(context: BuildContext, y: float, x_span: float, color_hex: str, height: float = 7.0) -> None:
    """Distant flat-ish canopy silhouette (cheap boxes) filling the horizon behind exteriors."""
    kit = context.kit
    rng = seeded_random(context.seed, f"treeline_{y}")
    material = props.foliage(color_hex)
    trunk = props.wood("#4d3622", 0.1)
    x = -x_span
    while x < x_span:
        width = rng.uniform(2.5, 4.5)
        crown = height * rng.uniform(0.7, 1.15)
        kit.box(trunk, (0.5, 0.5, crown * 0.4), (0.0, 0.0, crown * 0.2), Placement(x, y + rng.uniform(-1.5, 1.5)))
        kit.box(material, (width, width, crown * 0.7), (0.0, 0.0, crown * 0.62), Placement(x, y))
        x += width * rng.uniform(0.8, 1.05)


# ---------------------------------------------------------------------------
# Interior shell
# ---------------------------------------------------------------------------


def _room_shell(context: BuildContext, floor_style: str, ceiling_height: float) -> None:
    """Back/side walls with wainscot and trim, ceiling, and the wider closed hall in front of the room."""
    kit = context.kit
    structure = kit.structure
    assert structure is not None
    palette = context.palette
    wall = make_material(f"wall_{palette.wall}", palette.wall, roughness=0.85, voxel_noise=0.07)
    wainscot = make_material(f"wainscot_{palette.wainscot}", palette.wainscot, roughness=0.7, voxel_noise=0.08)
    trim = props.paint(palette.trim, 0.55)
    hall_wall_hex = adjust_hex(palette.wall, 0.86)
    hall_wall = make_material(f"wall_{hall_wall_hex}", hall_wall_hex, roughness=0.85, voxel_noise=0.07)
    ceiling_hex = "#f1eee8"
    ceiling = make_material(
        f"ceiling_{ceiling_hex}", ceiling_hex, roughness=0.9, voxel_noise=0.03, emission_strength=0.18
    )
    height = ceiling_height
    thickness = WALL_THICKNESS
    room_x = ROOM_HALF_WIDTH

    if floor_style == "tiles":
        _tile_floor(context, (-room_x, room_x), (ROOM_FRONT_Y, BACK_WALL_Y))
    elif floor_style == "small_tiles":
        _tile_floor(context, (-room_x, room_x), (ROOM_FRONT_Y, BACK_WALL_Y), tile=0.6, contrast=0.93)
    else:
        _plank_floor(context, (-room_x, room_x), (ROOM_FRONT_Y, BACK_WALL_Y))
    hall_floor_hex = adjust_hex(palette.floor, 0.85)
    hall_floor = make_material(f"hall_floor_{hall_floor_hex}", hall_floor_hex, roughness=0.7, voxel_noise=0.12)
    structure.box_span(hall_floor, (-HALL_HALF_WIDTH, HALL_BACK_Y, -0.3), (HALL_HALF_WIDTH, ROOM_FRONT_Y, -0.005))
    structure.box_span(hall_floor, (-HALL_HALF_WIDTH, ROOM_FRONT_Y, -0.3), (-room_x, BACK_WALL_Y, -0.005))
    structure.box_span(hall_floor, (room_x, ROOM_FRONT_Y, -0.3), (HALL_HALF_WIDTH, BACK_WALL_Y, -0.005))

    # Back wall and side walls (inner faces at y = BACK_WALL_Y and x = +-room_x).
    structure.box_span(
        wall, (-room_x - thickness, BACK_WALL_Y, 0.0), (room_x + thickness, BACK_WALL_Y + thickness, height)
    )
    for side in (-1, 1):
        inner = side * room_x
        outer = side * (room_x + thickness)
        structure.box_span(
            wall, (min(inner, outer), ROOM_FRONT_Y, 0.0), (max(inner, outer), BACK_WALL_Y + thickness, height)
        )
    # Wainscot band, chair rail, baseboard and crown trim on all three room walls.
    wainscot_height = 1.05
    structure.box_span(wainscot, (-room_x, BACK_WALL_Y - 0.04, 0.0), (room_x, BACK_WALL_Y, wainscot_height))
    structure.box_span(
        trim, (-room_x, BACK_WALL_Y - 0.07, wainscot_height), (room_x, BACK_WALL_Y, wainscot_height + 0.08)
    )
    structure.box_span(trim, (-room_x, BACK_WALL_Y - 0.06, 0.0), (room_x, BACK_WALL_Y, 0.16))
    structure.box_span(trim, (-room_x, BACK_WALL_Y - 0.1, height - 0.2), (room_x, BACK_WALL_Y, height))
    for side in (-1, 1):
        inner = side * room_x
        face = side * (room_x - 0.04)
        structure.box_span(
            wainscot, (min(inner, face), ROOM_FRONT_Y, 0.0), (max(inner, face), BACK_WALL_Y, wainscot_height)
        )
        rail = side * (room_x - 0.07)
        structure.box_span(
            trim,
            (min(inner, rail), ROOM_FRONT_Y, wainscot_height),
            (max(inner, rail), BACK_WALL_Y, wainscot_height + 0.08),
        )
        crown = side * (room_x - 0.1)
        structure.box_span(
            trim, (min(inner, crown), ROOM_FRONT_Y, height - 0.2), (max(inner, crown), BACK_WALL_Y, height)
        )
        # Wall pillars closing the hall around the room opening.
        pillar_inner = side * room_x
        pillar_outer = side * HALL_HALF_WIDTH
        structure.box_span(
            hall_wall,
            (min(pillar_inner, pillar_outer), ROOM_FRONT_Y - thickness, 0.0),
            (max(pillar_inner, pillar_outer), ROOM_FRONT_Y, height),
        )
        structure.box_span(
            trim,
            (min(pillar_inner, pillar_outer), ROOM_FRONT_Y - thickness - 0.06, 0.0),
            (max(pillar_inner, pillar_outer), ROOM_FRONT_Y - thickness, 0.16),
        )
        # Hall side walls.
        hall_inner = side * HALL_HALF_WIDTH
        hall_outer = side * (HALL_HALF_WIDTH + thickness)
        structure.box_span(
            hall_wall,
            (min(hall_inner, hall_outer), HALL_BACK_Y, 0.0),
            (max(hall_inner, hall_outer), ROOM_FRONT_Y, height),
        )
    # Opening frame (thick lintel-free posts) so the room edge reads as architecture.
    for side in (-1, 1):
        post_x = side * (room_x + 0.15)
        structure.box_span(trim, (post_x - 0.25, ROOM_FRONT_Y - 0.4, 0.0), (post_x + 0.25, ROOM_FRONT_Y + 0.1, height))
    structure.box_span(
        hall_wall, (-HALL_HALF_WIDTH, HALL_BACK_Y - thickness, 0.0), (HALL_HALF_WIDTH, HALL_BACK_Y, height)
    )
    structure.box_span(
        ceiling,
        (-HALL_HALF_WIDTH - thickness, HALL_BACK_Y - thickness, height),
        (HALL_HALF_WIDTH + thickness, BACK_WALL_Y + thickness, height + 0.3),
    )
    beam = make_material("ceiling_beam", "#e4e0d8", roughness=0.85, voxel_noise=0.04, emission_strength=0.12)
    for beam_y in (ROOM_FRONT_Y + 0.2, -1.6, 2.4):
        structure.box_span(beam, (-room_x, beam_y - 0.15, height - 0.3), (room_x, beam_y + 0.15, height))
    # Hall dressing so reverse angles look like a lived-in space instead of a blank wall.
    hall_rng = seeded_random(context.seed, "hall")
    props.door(kit, 0.0, HALL_BACK_Y + 0.07, 180.0, color_hex="#7a4b2c", frame_hex=palette.trim)
    for side in (-1, 1):
        props.window(kit, side * 4.5, HALL_BACK_Y + 0.06, 2.0, 180.0, width=2.0, height=1.5, frame_hex=palette.trim)
        props.picture_frame(kit, side * 8.5, HALL_BACK_Y + 0.05, 1.9, 180.0, 1.2, 0.9)
        props.potted_plant(kit, side * 11.2, HALL_BACK_Y + 0.8, size=1.4)
        props.window(kit, side * (HALL_HALF_WIDTH - 0.06), -15.0, 2.0, -90.0 * side, 2.2, 1.6, palette.trim)
        props.shelf(kit, side * (HALL_HALF_WIDTH - 0.25), -10.5, -90.0 * side, width=1.6, height=1.9)
        if hall_rng.random() < 0.7:
            props.crate(kit, side * 10.8, -8.2, size=0.7, rotation_deg=hall_rng.uniform(0.0, 30.0))
    for light_x in (-6.0, 0.0, 6.0):
        props.ceiling_light(kit, light_x, -14.0, height, lit=False, size=1.6)


# ---------------------------------------------------------------------------
# Interior locations
# ---------------------------------------------------------------------------


def _wall_point(side: str, along: float) -> tuple[float, float, float]:
    """(x, y, rotation_deg) for a wall-mounted prop on 'back', 'left' or 'right' walls, facing into the room."""
    if side == "back":
        return (along, BACK_WALL_Y, 0.0)
    if side == "left":
        return (-ROOM_HALF_WIDTH, along, 90.0)
    return (ROOM_HALF_WIDTH, along, -90.0)


def _wall_mount(side: str, along: float, offset: float) -> tuple[float, float, float]:
    x, y, rotation = _wall_point(side, along)
    if side == "back":
        return (x, y - offset, rotation)
    if side == "left":
        return (x + offset, y, rotation)
    return (x - offset, y, rotation)


def _build_classroom(context: BuildContext) -> LocationBuild:
    kit = context.kit
    palette = context.palette
    height = 5.0
    _room_shell(context, "planks", height)
    board_x, board_y, _ = _wall_mount("back", 0.0, 0.03)
    props.blackboard(kit, board_x, board_y, 2.25, width=4.6, height=1.6)
    props.clock(kit, 0.0, BACK_WALL_Y - 0.03, 3.75)
    for side in (-1, 1):
        props.picture_frame(kit, side * 3.25, BACK_WALL_Y - 0.03, 2.35, 0.0, 0.7, 0.9, frame_hex=palette.accent)
    window_x, window_y, window_rotation = _wall_mount("back", -4.8, 0.06)
    props.window(kit, window_x, window_y, 2.3, window_rotation, width=1.6, height=1.7, frame_hex=palette.trim)
    door_x, door_y, door_rotation = _wall_mount("back", 4.8, 0.07)
    props.door(kit, door_x, door_y, door_rotation, frame_hex=palette.trim)
    for along in (-4.6, -1.4, 1.8):
        x, y, rotation = _wall_mount("left", along, 0.06)
        props.window(kit, x, y, 2.3, rotation, width=2.0, height=1.8, frame_hex=palette.trim)
    for along in (-4.0, 0.4):
        x, y, rotation = _wall_mount("right", along, 0.03)
        props.picture_frame(kit, x, y, 2.2, rotation, 1.0, 0.7)
    x, y, rotation = _wall_mount("right", 3.0, 0.03)
    props.whiteboard(kit, x, y, 2.1, width=2.0, height=1.1)

    # Teacher's desk behind the acting area, facing the camera, with the teacher's chair behind it.
    props.desk(kit, -1.7, 3.55, 0.0, top_hex="#8f6237", leg_hex="#4b525a", width=1.7, depth=0.8)
    props.chair(kit, -1.7, 4.3, 0.0, seat_hex="#5d6670")
    props.globe(kit, -2.3, 3.55, 0.79)
    kit.box(props.paint("#c0392b", 0.4, 0.0), (0.12, 0.12, 0.12), (0.0, 0.0, 0.86), Placement(-1.15, 3.45))
    props.shelf(kit, 2.6, 4.92, 0.0, width=1.5, height=1.0, levels=2, frame_hex="#9a6a3f")
    props.potted_plant(kit, 3.6, 4.7, size=1.1)
    # Student desks with chairs in columns on both sides, facing the blackboard (+Y).
    for column_x in (-5.3, -4.05, 4.05, 5.3):
        for row_y in (-3.8, -2.2, -0.6, 1.0, 2.6, 4.1):
            if column_x > 0 and row_y > 3.5:
                continue
            if column_x < 0 and row_y > 3.5 and column_x < -5.0:
                continue
            if not context.keep(0.95):
                continue
            props.desk(kit, column_x, row_y, 180.0, top_hex="#c99a62", width=0.95, depth=0.6)
            props.chair(kit, column_x, row_y - 0.6, 180.0, seat_hex=palette.accent)
    for along_x, along_y in ((-3.0, -1.6), (3.0, -1.6)):
        props.ceiling_light(kit, along_x, along_y, height - 0.3, lit=True)
    for along_x, along_y in ((-3.0, 2.4), (3.0, 2.4), (-3.0, -5.0), (3.0, -5.0)):
        props.ceiling_light(kit, along_x, along_y, height - 0.3, lit=False)
    return _interior_result(context, height)


def _build_bedroom(context: BuildContext) -> LocationBuild:
    kit = context.kit
    palette = context.palette
    height = 4.6
    _room_shell(context, "planks", height)
    bed_x = -2.2
    props.bed(kit, bed_x, 4.04, 0.0, blanket_hex=palette.accent, width=1.6, length=2.2)
    for side in (-1, 1):
        props.nightstand(kit, bed_x + side * 1.35, 4.85)
        props.lamp(kit, bed_x + side * 1.35, 4.85, 0.55, kind="table")
    props.picture_frame(kit, bed_x, BACK_WALL_Y - 0.03, 2.35, 0.0, 1.3, 0.8)
    window_x, window_y, window_rotation = _wall_mount("back", 1.6, 0.06)
    props.window(kit, window_x, window_y, 2.1, window_rotation, width=1.8, height=1.6, frame_hex=palette.trim)
    curtain_hex = adjust_hex(palette.accent, 1.1)
    for side in (-1, 1):
        props.curtain(kit, 1.6 + side * 1.25, BACK_WALL_Y - 0.15, 0.0, 0.6, 2.6, curtain_hex, rail_z=3.15)
    props.shelf(kit, 4.1, 4.95, 0.0, width=1.6, height=2.1, style="books")
    props.desk(kit, 1.6, 4.75, 0.0, top_hex="#9a6a3f", width=1.4, depth=0.6)
    props.wardrobe(kit, -5.75, 1.2, 90.0)
    props.chair(kit, 1.6, 4.2, 180.0, seat_hex=palette.accent)
    props.lamp(kit, 2.1, 4.8, 0.79, kind="table", shade_hex="#fff0c2")
    props.sofa(kit, 5.6, 0.0, -90.0, color_hex=adjust_hex(palette.accent, 0.8), length=2.0)
    props.rug(kit, 0.0, 0.6, width=3.8, depth=2.8, color_hex=adjust_hex(palette.accent, 0.85), border_hex="#efe3c4")
    if context.keep(0.9):
        props.potted_plant(kit, -2.3, 4.8, size=1.2)
    if context.keep(0.9):
        props.crate(kit, 5.5, 3.6, size=0.6)
    for along in (-3.0, 1.2):
        x, y, rotation = _wall_mount("left", along, 0.06)
        props.window(kit, x, y, 2.1, rotation, width=1.6, height=1.5, frame_hex=palette.trim)
    x, y, rotation = _wall_mount("right", 2.6, 0.03)
    props.picture_frame(kit, x, y, 2.0, rotation, 0.8, 0.6)
    door_x, door_y, door_rotation = _wall_mount("right", -3.8, 0.07)
    props.door(kit, door_x, door_y, door_rotation, frame_hex=palette.trim)
    props.ceiling_light(kit, 0.0, 1.0, height - 0.3, lit=context.time_of_day == "night", size=1.0)
    props.clock(kit, 3.7, BACK_WALL_Y - 0.03, 2.75, size=0.4)
    return _interior_result(context, height)


def _build_store(context: BuildContext) -> LocationBuild:
    kit = context.kit
    palette = context.palette
    height = 5.0
    _room_shell(context, "tiles", height)
    for shelf_x in (-5.3, -3.6, -1.9, -0.2):
        props.shelf(kit, shelf_x, 4.95, 0.0, width=1.65, height=2.3, style="goods", levels=5, frame_hex="#e9ecee")
    props.drinks_cooler(kit, 1.6, 4.82, 0.0, width=1.6)
    props.shelf(kit, 4.9, 4.95, 0.0, width=1.8, height=2.3, style="jars", levels=5, frame_hex="#8a5a34")
    props.counter(kit, 3.9, 3.55, 0.0, length=2.6, accent_hex=palette.accent)
    for side in (-1, 1):
        for along in (-4.6, -2.6, -0.6, 1.4):
            x = side * 4.6
            props.shelf(
                kit, x, along, -90.0 * side, width=1.9, height=1.8, style="goods", levels=4, frame_hex="#e9ecee"
            )
            props.shelf(kit, x + side * 0.46, along, 90.0 * side, width=1.9, height=1.8, style="goods", levels=4)
    for crate_x in (-4.9, -4.1):
        if context.keep(1.0):
            props.crate(kit, crate_x, 3.3, size=0.62, rotation_deg=kit.rng.uniform(-10.0, 10.0))
    produce = (props.paint("#e74c3c", 0.5, 0.0), props.paint("#f1c40f", 0.5, 0.0), props.paint("#27ae60", 0.5, 0.0))
    for index, crate_x in enumerate((-4.9, -4.1)):
        kit.box(produce[index], (0.5, 0.5, 0.1), (0.0, 0.0, 0.66), Placement(crate_x, 3.3))
    props.sign(kit, -2.0, BACK_WALL_Y - 0.05, 0.0, panel_hex=palette.accent, symbol="star", height=3.4, post=False)
    props.sign(kit, 2.6, BACK_WALL_Y - 0.05, 0.0, panel_hex="#e67e22", symbol="circle", height=3.4, post=False)
    stripe = props.paint(palette.accent, 0.6, 0.0)
    assert kit.structure is not None
    kit.structure.box_span(stripe, (-ROOM_HALF_WIDTH, BACK_WALL_Y - 0.05, 2.75), (ROOM_HALF_WIDTH, BACK_WALL_Y, 2.95))
    for along_x in (-2.6, 2.6):
        props.ceiling_light(kit, along_x, 0.4, height - 0.3, lit=True, size=1.8)
        props.ceiling_light(kit, along_x, -4.2, height - 0.3, lit=False, size=1.8)
    props.ceiling_light(kit, 0.0, 3.6, height - 0.3, lit=False, size=1.8)
    props.potted_plant(kit, 5.7, 3.0, size=1.2)
    return _interior_result(context, height)


def _build_hospital(context: BuildContext) -> LocationBuild:
    kit = context.kit
    palette = context.palette
    height = 5.0
    _room_shell(context, "small_tiles", height)
    props.hospital_bed(kit, 0.0, 4.05, 0.0, blanket_hex=palette.accent)
    props.iv_stand(kit, 0.95, 4.5)
    props.cabinet(kit, -1.35, 4.85, 0.0, width=0.9)
    props.monitor(kit, -1.35, 4.85, 0.95)
    for side in (-1, 1):
        props.curtain(
            kit, side * 2.3, 4.05, 90.0, width=2.2, height=2.5, color_hex=adjust_hex(palette.accent, 1.25), rail_z=2.8
        )
        props.hospital_bed(kit, side * 4.6, 4.05, 0.0, blanket_hex=palette.accent)
        props.curtain(
            kit, side * 3.7, 2.7, 0.0, width=1.2, height=2.5, color_hex=adjust_hex(palette.accent, 1.25), rail_z=2.8
        )
        x, y, rotation = _wall_mount("back", side * 4.6, 0.06)
        props.window(kit, x, y, 2.6, rotation, width=1.5, height=1.2, frame_hex=palette.trim)
    props.chair(kit, 1.6, 3.2, 0.0, seat_hex=palette.accent)
    props.sign(
        kit,
        0.0,
        BACK_WALL_Y - 0.05,
        0.0,
        panel_hex="#ffffff",
        symbol_hex="#d64541",
        symbol="cross",
        height=3.2,
        post=False,
    )
    stripe = props.paint(palette.accent, 0.5, 0.0)
    assert kit.structure is not None
    kit.structure.box_span(stripe, (-ROOM_HALF_WIDTH, BACK_WALL_Y - 0.05, 1.3), (ROOM_HALF_WIDTH, BACK_WALL_Y, 1.42))
    for side in (-1, 1):
        x = side * (ROOM_HALF_WIDTH - 0.3)
        props.cabinet(kit, x, -3.2, -90.0 * side, width=1.8)
        props.shelf(
            kit,
            side * (ROOM_HALF_WIDTH - 0.25),
            0.4,
            -90.0 * side,
            width=1.4,
            height=2.0,
            style="jars",
            frame_hex="#e9ecee",
        )
        props.iv_stand(kit, side * 5.0, 2.3)
    door_x, door_y, door_rotation = _wall_mount("left", -4.8, 0.07)
    props.door(kit, door_x, door_y, door_rotation, color_hex="#cfd8da", frame_hex="#ffffff", width=1.4)
    props.potted_plant(kit, 5.6, -5.5, size=1.2)
    for along_x in (-2.6, 2.6):
        props.ceiling_light(kit, along_x, 0.2, height - 0.3, lit=True, size=1.8)
        props.ceiling_light(kit, along_x, -4.4, height - 0.3, lit=False, size=1.8)
    props.ceiling_light(kit, 0.0, 3.6, height - 0.3, lit=False, size=1.8)
    return _interior_result(context, height)


def _build_custom_room(context: BuildContext) -> LocationBuild:
    kit = context.kit
    palette = context.palette
    height = 4.6
    _room_shell(context, "planks", height)
    props.sofa(kit, 0.0, 4.6, 0.0, color_hex=palette.accent, length=2.4)
    props.rug(kit, 0.0, 0.4, width=4.0, depth=2.8, color_hex=adjust_hex(palette.accent, 0.8), border_hex=palette.trim)
    for side in (-1, 1):
        props.lamp(kit, side * 1.75, 4.75, kind="floor")
        x, y, rotation = _wall_mount("back", side * 3.9, 0.06)
        props.window(kit, x, y, 2.2, rotation, width=1.6, height=1.6, frame_hex=palette.trim)
        props.potted_plant(kit, side * 5.5, 4.6, size=1.3)
    props.picture_frame(kit, -0.5, BACK_WALL_Y - 0.03, 2.3, 0.0, 1.1, 0.75)
    props.picture_frame(kit, 0.75, BACK_WALL_Y - 0.03, 2.45, 0.0, 0.55, 0.7)
    props.shelf(kit, -5.75, -0.5, 90.0, width=1.8, height=2.1)
    props.shelf(kit, 5.75, -0.5, -90.0, width=1.8, height=2.1, style="jars")
    door_x, door_y, door_rotation = _wall_mount("right", -4.6, 0.07)
    props.door(kit, door_x, door_y, door_rotation, frame_hex=palette.trim)
    props.clock(kit, -5.8 + 0.06, 2.8, 2.6, 90.0, size=0.45)
    if context.keep(0.8):
        props.crate(kit, 4.8, 3.4, size=0.6)
    props.ceiling_light(kit, 0.0, 1.0, height - 0.3, lit=context.time_of_day != "day", size=1.0)
    return _interior_result(context, height)


def _interior_result(context: BuildContext, height: float) -> LocationBuild:
    return LocationBuild(
        kind=context.kind,
        collection=context.kit.collection,
        bounds_min=(-ROOM_HALF_WIDTH, ROOM_FRONT_Y, 0.0),
        bounds_max=(ROOM_HALF_WIDTH, BACK_WALL_Y, height),
        interior=True,
        ground_z=0.0,
    )


# ---------------------------------------------------------------------------
# Exterior locations
# ---------------------------------------------------------------------------

HOUSE_WALLS = ("#e7d3b0", "#d9e2ec", "#f1c9a5", "#c9dcc0", "#e8c3c3", "#f3e6c4", "#cfc6e0")
HOUSE_ROOFS = ("#9c4a3a", "#4a5a7a", "#6b4a3a", "#3f6b5a", "#7a3b4a")


def _street_houses(context: BuildContext, front_y: float, facing_deg: float, x_span: float) -> None:
    kit = context.kit
    rng = seeded_random(context.seed, f"houses_{front_y}")
    x = -x_span
    while x < x_span:
        width = rng.choice((4.5, 5.0, 5.5, 6.0))
        depth = rng.uniform(4.5, 5.5)
        floors = rng.choice((1, 2, 2, 3))
        center_y = front_y + depth / 2 if facing_deg == 0.0 else front_y - depth / 2
        props.house(
            kit,
            x + width / 2,
            center_y,
            facing_deg,
            width=width,
            depth=depth,
            floors=floors,
            wall_hex=rng.choice(HOUSE_WALLS),
            roof_hex=rng.choice(HOUSE_ROOFS),
        )
        x += width + rng.uniform(1.4, 2.6)


def _build_town_street(context: BuildContext) -> LocationBuild:
    kit = context.kit
    palette = context.palette
    structure = kit.structure
    assert structure is not None
    _far_ground(context, "#6f9d55")
    road_material = make_material("asphalt", "#4b4f55", roughness=0.85, voxel_noise=0.12)
    structure.box_span(road_material, (-60.0, -6.4, -0.6), (60.0, -1.4, -0.12))
    dash = props.paint("#f2d14b", 0.7, 0.0)
    for dash_x in range(-58, 60, 4):
        structure.box_span(dash, (dash_x, -3.98, -0.13), (dash_x + 2.0, -3.82, -0.115))
    white = props.paint("#eeeeea", 0.7, 0.0)
    for stripe_x in (-10.0, -9.2, -8.4, -7.6, -6.8):
        structure.box_span(white, (stripe_x, -6.2, -0.125), (stripe_x + 0.5, -1.6, -0.11))
    curb = props.stone("#b9b5ad", 0.1)
    structure.box_span(curb, (-60.0, -1.55, -0.6), (60.0, -1.3, 0.02))
    structure.box_span(curb, (-60.0, -6.5, -0.6), (60.0, -6.25, 0.02))
    _block_ground(
        context, (-30.0, 30.0), (-1.3, 3.7), ["#c9c5bc", "#bdb9b0", "#d2cec6"], block=1.0, noise=0.1, salt="sidewalk"
    )
    _block_ground(
        context,
        (-30.0, 30.0),
        (-9.3, -6.3),
        ["#c9c5bc", "#bdb9b0", "#d2cec6"],
        block=1.0,
        noise=0.1,
        salt="sidewalk_far",
    )
    _block_ground(context, (-30.0, 30.0), (3.7, 6.0), ["#6fae52", "#7cbb5c", "#65a14b"], block=1.0, salt="yards")
    _block_ground(context, (-30.0, 30.0), (-15.6, -9.3), ["#6fae52", "#7cbb5c", "#65a14b"], block=1.0, salt="yards_far")
    _street_houses(context, 6.0, 0.0, 30.0)
    _street_houses(context, -15.6, 180.0, 30.0)
    for start_x in range(-28, 28, 6):
        props.fence(kit, (start_x + 0.3, 4.6), (start_x + 2.2, 4.6), color_hex="#f1ece0", height=0.8)
    for light_x in (-12.0, -4.6, 4.6, 12.0):
        props.streetlight(kit, light_x, 3.1, 0.0)
        props.streetlight(kit, light_x * 1.6, -8.6, 180.0)
    props.sign(kit, -3.9, 3.2, 0.0, panel_hex="#2f6f4f", symbol="arrow", height=2.3)
    props.bench(kit, 6.8, 2.9, 0.0, length=1.8)
    props.hydrant(kit, 3.8, -0.9)
    props.mailbox(kit, -5.6, 3.4, 0.0, color_hex=palette.accent)
    rng = seeded_random(context.seed, "street_trees")
    for tree_x in (-9.5, -16.0, 9.0, 17.0, -22.0, 23.0):
        props.tree(
            kit, tree_x + rng.uniform(-0.8, 0.8), 4.8 + rng.uniform(-0.3, 0.3), "oak", scale=rng.uniform(0.9, 1.15)
        )
    for tree_x in (-6.0, 8.5, -18.0):
        props.tree(kit, tree_x, -10.5, "oak", scale=1.0)
    car_colors = ("#c0392b", "#2e86c1", "#f1c40f", "#7f8c8d", "#27ae60")
    props.car(kit, 9.5, -2.6, 0.0, rng.choice(car_colors))
    props.car(kit, -12.0, -5.2, 180.0, rng.choice(car_colors))
    if context.keep(0.8):
        props.bush(kit, -2.2, 5.0)
        props.bush(kit, 2.8, 5.1)
    _tree_line(context, 24.0, 60.0, "#3f7f3a", 9.0)
    _tree_line(context, -32.0, 60.0, "#3f7f3a", 9.0)
    _backdrop_hills(context, 40.0, ("#5d9450", "#7fa86f", "#9fb9a2"))
    return LocationBuild(
        kind=context.kind,
        collection=kit.collection,
        bounds_min=(-30.0, -16.0, -0.12),
        bounds_max=(30.0, 12.0, 10.0),
        interior=False,
        ground_z=0.0,
    )


def _forest_clear(x: float, y: float) -> bool:
    """True where trees must not grow: the acting area (plus margin) and the camera corridor toward -Y."""
    if abs(x) < 5.2 and -3.6 < y < 4.8:
        return True
    if -17.0 <= y <= -3.4:
        corridor = 4.0 + (-y) * 0.55
        return abs(x) < corridor
    return False


def _build_forest(context: BuildContext) -> LocationBuild:
    kit = context.kit
    structure = kit.structure
    assert structure is not None
    _far_ground(context, "#4f8a3c")

    def path_cell(x: float, y: float) -> bool:
        return abs(x - 0.6 * ((y - 2.0) / 10.0) ** 2 * (1 if y > 2 else 0)) < 1.3 and y > -20.0

    _block_ground(
        context,
        (-26.0, 26.0),
        (-22.0, 34.0),
        ["#5f9e45", "#6aab4c", "#558f3f", "#4f8a3c"],
        block=1.0,
        skip=path_cell,
        salt="forest_grass",
    )
    _block_ground(
        context,
        (-26.0, 26.0),
        (-22.0, 34.0),
        ["#8a6a45", "#7b5d3c", "#957452"],
        block=1.0,
        top_z=-0.03,
        skip=lambda x, y: not path_cell(x, y),
        salt="forest_path",
    )
    rng = seeded_random(context.seed, "forest")
    density = 0.55 + 0.45 * context.density
    spacing = 2.9
    row = 0
    tree_y = -22.0
    while tree_y < 34.0:
        tree_x = -26.0 + (spacing / 2 if row % 2 else 0.0)
        while tree_x < 26.0:
            jitter_x = tree_x + rng.uniform(-0.9, 0.9)
            jitter_y = tree_y + rng.uniform(-0.9, 0.9)
            if not _forest_clear(jitter_x, jitter_y) and rng.random() < density:
                distance = abs(jitter_y)
                if distance > 16.0:
                    variant = "pine"
                else:
                    variant = rng.choice(("oak", "oak", "pine", "birch"))
                props.tree(kit, jitter_x, jitter_y, variant, scale=rng.uniform(0.95, 1.35))
            tree_x += spacing
        tree_y += spacing * 0.9
        row += 1
    for _ in range(int(26 * (0.5 + context.density))):
        bush_x = rng.uniform(-14.0, 14.0)
        bush_y = rng.uniform(-6.0, 14.0)
        if in_acting_area(bush_x, bush_y, 0.6) or _forest_clear(bush_x, bush_y) or abs(bush_x) < 1.8:
            continue
        choice = rng.random()
        if choice < 0.4:
            props.bush(kit, bush_x, bush_y, size=rng.uniform(0.8, 1.3))
        elif choice < 0.7:
            props.rock(kit, bush_x, bush_y, size=rng.uniform(0.6, 1.3))
        else:
            props.mushroom(kit, bush_x, bush_y, size=rng.uniform(0.8, 1.5))
    for mushroom_x, mushroom_y in ((-3.6, 2.9), (3.7, 3.1), (-4.0, -1.0), (4.2, 0.6)):
        props.mushroom(kit, mushroom_x, mushroom_y, size=1.2)
    props.log(kit, 4.6, 3.4, 20.0)
    props.rock(kit, -4.8, 3.6, size=1.4)
    props.flower_bed(kit, -5.4, 0.8, 1.2, 0.8)
    _tree_line(context, 40.0, 80.0, "#2f5e35", 12.0)
    _tree_line(context, -34.0, 80.0, "#2f5e35", 12.0)
    _backdrop_hills(context, 52.0, ("#3d6e3a", "#5f8a62", "#8aa79a"))
    return LocationBuild(
        kind=context.kind,
        collection=kit.collection,
        bounds_min=(-26.0, -22.0, 0.0),
        bounds_max=(26.0, 34.0, 12.0),
        interior=False,
        ground_z=0.0,
        notes=["fog"],
    )


def _build_town_plaza(context: BuildContext) -> LocationBuild:
    kit = context.kit
    palette = context.palette
    _far_ground(context, "#7aa35f")
    _block_ground(
        context,
        (-24.0, 24.0),
        (-20.0, 20.0),
        ["#a39e94", "#b2ada2", "#959086", "#aaa49a"],
        block=0.8,
        noise=0.12,
        roughness=0.8,
        salt="cobble",
    )
    inlay = props.stone("#9c8a76", 0.15)
    assert kit.structure is not None
    kit.structure.box_span(inlay, (-0.6, -20.0, -0.02), (0.6, 3.8, 0.005))
    kit.structure.box_span(inlay, (-3.6, 3.6, -0.02), (3.6, 7.8, 0.003))
    props.fountain(kit, 0.0, 5.7, radius=1.6)
    for side in (-1, 1):
        props.bench(kit, side * 4.7, 0.2, -90.0 * side, length=1.8)
        props.bench(kit, side * 4.7, -3.4, -90.0 * side, length=1.8)
        props.streetlight(kit, side * 3.9, 3.6, 0.0, height=3.4)
        props.flower_bed(kit, side * 5.6, 4.6, 2.0, 0.9)
        props.tree(kit, side * 7.4, 6.2, "oak", scale=1.1)
        props.tree(kit, side * 8.2, -2.2, "oak", scale=1.0)
        props.streetlight(kit, side * 7.0, -6.5, 0.0, height=3.4)
        props.potted_plant(kit, side * 3.5, 7.6, size=1.5)
    props.sign(kit, -5.4, 2.7, 0.0, panel_hex=palette.accent, symbol="arrow", height=2.0)
    awnings = ("#c0392b", "#2e86c1", "#27ae60", "#e67e22", "#8e44ad", "#16a085")
    symbols = ("circle", "star", "house", "bars", "arrow", "cross")
    rng = seeded_random(context.seed, "plaza_shops")
    x = -22.0
    index = 0
    while x < 22.0:
        width = rng.choice((5.0, 6.0, 7.0))
        props.shop(
            kit,
            x + width / 2,
            12.0 + 2.5,
            0.0,
            width=width,
            depth=5.0,
            wall_hex=rng.choice(HOUSE_WALLS),
            awning_hex=awnings[index % len(awnings)],
            symbol=symbols[index % len(symbols)],
        )
        x += width + 0.3
        index += 1
    for side in (-1, 1):
        y = -14.0
        while y < 10.0:
            width = rng.choice((5.0, 6.0))
            props.house(
                kit,
                side * 15.5,
                y + width / 2,
                -90.0 * side,
                width=width,
                depth=5.0,
                floors=rng.choice((2, 3)),
                wall_hex=rng.choice(HOUSE_WALLS),
                roof_hex=rng.choice(HOUSE_ROOFS),
            )
            y += width + 0.4
    _street_houses(context, -22.0, 180.0, 24.0)
    for crate_x in (-9.0, 8.6):
        props.crate(kit, crate_x, 10.6, size=0.7)
        props.crate(kit, crate_x + 0.8, 10.8, size=0.6, rotation_deg=15.0)
    _tree_line(context, 30.0, 70.0, "#3f7f3a", 10.0)
    _backdrop_hills(context, 44.0, ("#5d9450", "#7fa86f", "#9fb9a2"))
    return LocationBuild(
        kind=context.kind,
        collection=kit.collection,
        bounds_min=(-24.0, -20.0, 0.0),
        bounds_max=(24.0, 20.0, 12.0),
        interior=False,
        ground_z=0.0,
    )


BUILDERS: dict[str, Callable[[BuildContext], LocationBuild]] = {
    "classroom": _build_classroom,
    "bedroom": _build_bedroom,
    "town_street": _build_town_street,
    "forest": _build_forest,
    "town_plaza": _build_town_plaza,
    "store": _build_store,
    "hospital": _build_hospital,
    "custom_room": _build_custom_room,
}


def build_location(spec: dict[str, Any], seed: int, collection: Any) -> LocationBuild:
    """Build the voxel set for ``spec`` (a ``LocationSpec.model_dump(mode="json")``) into ``collection``.

    Deterministic for a given (spec, seed). Unknown kinds fall back to ``custom_room`` (noted in the result).
    """
    requested_kind = str(spec.get("kind") or "custom_room")
    kind = requested_kind if requested_kind in BUILDERS else "custom_room"
    time_of_day = str(spec.get("time_of_day") or "day")
    if time_of_day not in ("day", "dusk", "night"):
        time_of_day = "day"
    density_value = spec.get("prop_density")
    density = 0.6 if density_value is None else max(0.0, min(1.0, float(density_value)))
    location_seed = seed
    for character in str(spec.get("id") or kind):
        location_seed = (location_seed * 31 + ord(character)) % (2**31 - 1)
    kit = PropKit(collection=collection, seed=location_seed, time_of_day=time_of_day)
    context = BuildContext(
        spec=spec,
        kind=kind,
        seed=location_seed,
        kit=kit,
        palette=_resolve_palette(spec, kind),
        density=density,
        time_of_day=time_of_day,
    )
    result = BUILDERS[kind](context)
    objects = kit.finalize()
    result.practical_lights = list(kit.practical_lights)
    result.sit_points = [(round(point[0], 4), round(point[1], 4), round(point[2], 4)) for point in kit.sit_points]
    result.sit_facings = list(kit.sit_facings)
    result.notes = [
        *result.notes,
        f"time_of_day:{time_of_day}",
        f"boxes:{sum(batch.box_count for batch in (kit.structure, kit.props) if batch is not None)}",
        f"objects:{len(objects)}",
        "props:" + ",".join(f"{name}={count}" for name, count in sorted(kit.prop_counts.items())),
    ]
    if kind != requested_kind:
        result.notes.append(f"unknown_kind_fallback:{requested_kind}")
    if kind in INTERIOR_KINDS:
        result.notes.append("interior")
    return result
