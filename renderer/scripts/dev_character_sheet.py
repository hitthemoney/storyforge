"""Developer harness: render contact sheets of StoryForge characters, expressions and clip poses.

Not used in production. Run with:

    blender --background --factory-startup --python renderer/scripts/dev_character_sheet.py -- \
        --out /path/to/output_dir [--sheets lineup,expressions,clips,walk] [--width 1600 --height 900]

Every sheet is a single Eevee render of many characters placed on a neutral floor with a simple
three-point light rig, so a whole set of variations is checked in one image.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import bpy
from mathutils import Vector

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from sf_blender import animation, characters  # noqa: E402
from sf_blender.common import add_beveled_cube, make_material  # noqa: E402

FPS = 24

CAST: list[dict[str, Any]] = [
    {
        "id": "mia",
        "name": "Mia",
        "role": "protagonist",
        "description": "Curious kid",
        "proportions": {"build": "child", "height": 1.0, "width": 1.0, "head_scale": 1.1},
        "skin_color": "#f1c9a5",
        "clothing": {"shirt": "#ff8c42", "pants": "#3d5a80", "shoes": "#f4f4f4", "jacket": None, "accent": "#ff5f9e"},
        "hair": {"style": "ponytail", "color": "#5a3825"},
        "face_style": "round_eyes",
        "default_expression": "happy",
        "accessories": ["backpack", "bow"],
        "voice_hint": "",
    },
    {
        "id": "leo",
        "name": "Leo",
        "role": "supporting",
        "description": "Teen with headphones",
        "proportions": {"build": "teen", "height": 1.0, "width": 1.0, "head_scale": 1.0},
        "skin_color": "#8d5524",
        "clothing": {
            "shirt": "#2ec4b6",
            "pants": "#22223b",
            "shoes": "#e63946",
            "jacket": "#3a86ff",
            "accent": "#ffbe0b",
        },
        "hair": {"style": "curly", "color": "#1b1b1b"},
        "face_style": "wide_eyes",
        "default_expression": "neutral",
        "accessories": ["headphones"],
        "voice_hint": "",
    },
    {
        "id": "dr_reyes",
        "name": "Dr. Reyes",
        "role": "supporting",
        "description": "Doctor",
        "proportions": {"build": "adult", "height": 1.0, "width": 1.0, "head_scale": 1.0},
        "skin_color": "#c68642",
        "clothing": {"shirt": "#8ecae6", "pants": "#264653", "shoes": "#3d405b", "jacket": None, "accent": None},
        "hair": {"style": "bob", "color": "#2b2118"},
        "face_style": "square_eyes",
        "default_expression": "neutral",
        "accessories": ["glasses", "white_coat", "badge"],
        "voice_hint": "",
    },
    {
        "id": "grandpa",
        "name": "Grandpa Joe",
        "role": "supporting",
        "description": "Elder",
        "proportions": {"build": "elder", "height": 1.0, "width": 1.0, "head_scale": 1.0},
        "skin_color": "#e8b796",
        "clothing": {"shirt": "#6a994e", "pants": "#7f5539", "shoes": "#3b2f2f", "jacket": None, "accent": "#bc4749"},
        "hair": {"style": "buzz", "color": "#d9d9d9"},
        "face_style": "bearded",
        "default_expression": "neutral",
        "accessories": ["hat", "scarf"],
        "voice_hint": "",
    },
    {
        "id": "king",
        "name": "Big Ray",
        "role": "antagonist",
        "description": "Broad shopkeeper",
        "proportions": {"build": "broad", "height": 1.05, "width": 1.1, "head_scale": 1.0},
        "skin_color": "#ffdbac",
        "clothing": {"shirt": "#9b2226", "pants": "#1d3557", "shoes": "#111111", "jacket": None, "accent": "#e9c46a"},
        "hair": {"style": "mohawk", "color": "#f4a261"},
        "face_style": "sleepy_eyes",
        "default_expression": "smirk",
        "accessories": ["crown", "apron"],
        "voice_hint": "",
    },
    {
        "id": "zoe",
        "name": "Zoe",
        "role": "extra",
        "description": "Slim runner",
        "proportions": {"build": "slim", "height": 1.0, "width": 1.0, "head_scale": 1.05},
        "skin_color": "#f9d7b5",
        "clothing": {"shirt": "#ffd166", "pants": "#118ab2", "shoes": "#ef476f", "jacket": None, "accent": "#06d6a0"},
        "hair": {"style": "long", "color": "#d4a373"},
        "face_style": "freckled",
        "default_expression": "happy",
        "accessories": ["cap"],
        "voice_hint": "",
    },
    {
        "id": "sam",
        "name": "Sam",
        "role": "extra",
        "description": "Kid with spiky hair",
        "proportions": {"build": "child", "height": 0.95, "width": 1.0, "head_scale": 1.15},
        "skin_color": "#a0663c",
        "clothing": {"shirt": "#80ed99", "pants": "#495057", "shoes": "#1b263b", "jacket": None, "accent": None},
        "hair": {"style": "spiky", "color": "#3c2a1e"},
        "face_style": "round_eyes",
        "default_expression": "surprised",
        "accessories": [],
        "voice_hint": "",
    },
    {
        "id": "ana",
        "name": "Ana",
        "role": "extra",
        "description": "Adult with bun",
        "proportions": {"build": "adult", "height": 0.97, "width": 0.95, "head_scale": 1.0},
        "skin_color": "#e0ac69",
        "clothing": {"shirt": "#cdb4db", "pants": "#3a3a55", "shoes": "#6d6875", "jacket": None, "accent": "#ff006e"},
        "hair": {"style": "bun", "color": "#101010"},
        "face_style": "round_eyes",
        "default_expression": "neutral",
        "accessories": [],
        "voice_hint": "",
    },
    {
        "id": "tom",
        "name": "Tom",
        "role": "extra",
        "description": "Bald adult",
        "proportions": {"build": "adult", "height": 1.0, "width": 1.0, "head_scale": 1.0},
        "skin_color": "#d1a17a",
        "clothing": {"shirt": "#ffffff", "pants": "#2a9d8f", "shoes": "#264653", "jacket": "#6c584c", "accent": None},
        "hair": {"style": "bald", "color": "#000000"},
        "face_style": "round_eyes",
        "default_expression": "neutral",
        "accessories": [],
        "voice_hint": "",
    },
    {
        "id": "kai",
        "name": "Kai",
        "role": "extra",
        "description": "Short-haired teen",
        "proportions": {"build": "teen", "height": 1.0, "width": 1.0, "head_scale": 1.0},
        "skin_color": "#f2d0b1",
        "clothing": {"shirt": "#e76f51", "pants": "#2b2d42", "shoes": "#edf2f4", "jacket": None, "accent": None},
        "hair": {"style": "short", "color": "#8d5524"},
        "face_style": "round_eyes",
        "default_expression": "neutral",
        "accessories": [],
        "voice_hint": "",
    },
]


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Render StoryForge character contact sheets")
    parser.add_argument("--out", required=True)
    parser.add_argument("--sheets", default="lineup,expressions,clips,walk")
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--clip-frames", default="14,30,52")
    parser.add_argument("--pose-subject", default="9")
    return parser.parse_args(argv)


def reset_scene(width: int, height: int, samples: int) -> bpy.types.Scene:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for collection in list(bpy.data.collections):
        bpy.data.collections.remove(collection)
    for action in list(bpy.data.actions):
        bpy.data.actions.remove(action)
    characters_module_cache = getattr(sys.modules.get("sf_blender.common"), "_MATERIAL_CACHE", None)
    if characters_module_cache is not None:
        characters_module_cache.clear()
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS
    scene.render.image_settings.file_format = "PNG"
    if hasattr(scene, "eevee"):
        scene.eevee.taa_render_samples = samples
    world = scene.world or bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    if background is not None:
        background.inputs["Color"].default_value = (0.55, 0.62, 0.72, 1.0)
        background.inputs["Strength"].default_value = 0.6
    return scene


def add_light(name: str, kind: str, location: tuple[float, float, float], energy: float, size: float = 2.0) -> None:
    data = bpy.data.lights.new(name, kind)
    data.energy = energy
    if kind == "AREA":
        data.size = size
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = location
    direction = Vector((0.0, 0.0, 1.0)) - Vector(location)
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def setup_stage(center: tuple[float, float, float], extent: float, lights: bool = True) -> None:
    floor_mat = make_material("dev_floor", "#9aa39a", roughness=0.9, voxel_noise=0.1)
    add_beveled_cube("dev_floor", (extent * 4, extent * 4, 0.2), (center[0], center[1], -0.1), floor_mat, bevel=0.0)
    if not lights:
        return
    add_light("key", "AREA", (center[0] - 4.0, center[1] - 6.0, 6.0), 900.0 * max(1.0, extent / 4.0), 5.0)
    add_light("fill", "AREA", (center[0] + 6.0, center[1] - 4.0, 3.0), 300.0 * max(1.0, extent / 4.0), 6.0)
    add_light("rim", "AREA", (center[0], center[1] + 6.0, 5.0), 500.0 * max(1.0, extent / 4.0), 4.0)
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = 1.5
    sun_obj = bpy.data.objects.new("sun", sun)
    bpy.context.scene.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (math.radians(50), 0.0, math.radians(-30))


def add_camera(
    location: tuple[float, float, float], target: tuple[float, float, float], ortho: float | None, lens: float = 50.0
) -> None:
    data = bpy.data.cameras.new("cam")
    if ortho is not None:
        data.type = "ORTHO"
        data.ortho_scale = ortho
    else:
        data.lens = lens
    obj = bpy.data.objects.new("cam", data)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = location
    direction = Vector(target) - Vector(location)
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = obj


def add_label(text: str, location: tuple[float, float, float], size: float = 0.18) -> None:
    curve = bpy.data.curves.new(f"label_{text}", "FONT")
    curve.body = text
    curve.size = size
    curve.align_x = "CENTER"
    obj = bpy.data.objects.new(f"label_{text}", curve)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = location
    obj.rotation_euler = (math.radians(90), 0.0, 0.0)
    obj.data.materials.append(make_material("dev_label", "#111111", roughness=0.9))


def render(path: Path, frame: int = 1) -> None:
    scene = bpy.context.scene
    scene.frame_set(frame)
    scene.render.filepath = str(path)
    started = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    print(f"SF_DEV rendered {path.name} in {time.perf_counter() - started:.2f}s", flush=True)


def build(spec: dict[str, Any], location: tuple[float, float], rotation_deg: float = 0.0) -> Any:
    collection = bpy.data.collections.new(f"actor_{spec['id']}_{len(bpy.data.collections)}")
    bpy.context.scene.collection.children.link(collection)
    started = time.perf_counter()
    rig = characters.build_character(spec, collection)
    elapsed = time.perf_counter() - started
    rig.root.location = (location[0], location[1], 0.0)
    rig.root.rotation_euler = (0.0, 0.0, math.radians(rotation_deg))
    print(f"SF_DEV build {spec['id']} {elapsed * 1000:.1f} ms ({len(rig.meshes)} meshes)", flush=True)
    return rig


def sheet_lineup(out_dir: Path, args: argparse.Namespace) -> None:
    for view, camera_location, rotation in (
        ("front", (0.0, -17.0, 1.6), 0.0),
        ("three_quarter", (9.0, -14.0, 3.0), 0.0),
        ("back", (0.0, 17.0, 1.6), 0.0),
    ):
        reset_scene(args.width, args.height, args.samples)
        setup_stage((0.0, 0.0, 0.0), 6.0)
        spacing = 1.25
        count = len(CAST)
        for index, spec in enumerate(CAST):
            x = (index - (count - 1) / 2.0) * spacing
            build(spec, (x, 0.0), rotation)
            if view == "front":
                add_label(spec["id"], (x, -0.6, 0.02), 0.16)
        add_camera(camera_location, (0.0, 0.0, 1.0), None, lens=50.0)
        render(out_dir / f"lineup_{view}.png")


def sheet_expressions(out_dir: Path, args: argparse.Namespace) -> None:
    subjects = [CAST[0], CAST[2], CAST[3]]
    for subject in subjects:
        reset_scene(args.width, args.height, args.samples)
        setup_stage((0.0, 0.0, -20.0), 5.0)
        columns = 6
        spacing_x = 0.95
        spacing_z = 1.0
        rigs = []
        for index, expression in enumerate(characters.EXPRESSIONS):
            column = index % columns
            row = index // columns
            x = (column - (columns - 1) / 2.0) * spacing_x
            rig = build(subject, (x, 0.0))
            rig.root.location.z = -row * spacing_z * 1.6
            characters.apply_expression(rig, expression, 1, blend_frames=0)
            rigs.append(rig)
            add_label(expression, (x, -0.4, rig.head_center_z - rig.head_size * 0.75 - row * spacing_z * 1.6), 0.07)
        top = rigs[0].head_center_z
        add_camera((0.0, -8.0, top - 0.8), (0.0, 0.0, top - 0.8), 5.4)
        render(out_dir / f"expressions_{subject['id']}.png")


def sheet_clips(out_dir: Path, args: argparse.Namespace) -> None:
    frames = [int(value) for value in args.clip_frames.split(",") if value]
    columns = 7
    spacing_x = 2.0
    subject = CAST[9]
    clips = list(animation.CLIPS)
    for row in range((len(clips) + columns - 1) // columns):
        reset_scene(args.width, args.height // 2, args.samples)
        scene = bpy.context.scene
        scene.frame_start = 1
        scene.frame_end = 72
        setup_stage((0.0, 0.0, 0.0), 8.0)
        row_clips = clips[row * columns : (row + 1) * columns]
        for index, clip in enumerate(row_clips):
            x = (index - (columns - 1) / 2.0) * spacing_x
            rig = build(subject, (x, 0.0))
            start = {"x": x, "y": 0.0, "z": 0.0, "rotation_deg": 0.0}
            end = dict(start)
            if clip in ("walk", "run"):
                start["x"] = x - 0.6
                end["x"] = x + 0.6
            if clip == "turn":
                end["rotation_deg"] = 90.0
            rng = random.Random(index)
            animation.apply_clip(rig, clip, 1, 72, start, end, 0.8, FPS, rng)
            characters.add_blink(rig, 1, 72, rng)
            add_label(clip, (x, -0.9, 0.02), 0.2)
        add_camera((0.0, -21.0, 3.0), (0.0, 0.0, 0.85), None, lens=42.0)
        for frame in frames:
            render(out_dir / f"clips_row{row}_f{frame:02d}.png", frame)
        add_camera((-15.0, -13.0, 3.0), (0.0, 0.0, 0.85), None, lens=40.0)
        render(out_dir / f"clips_row{row}_side_f{frames[len(frames) // 2]:02d}.png", frames[len(frames) // 2])


def sheet_poses(out_dir: Path, args: argparse.Namespace) -> None:
    """One portrait close render per clip at three moments (for tiling into a contact sheet)."""
    reset_scene(540, 960, args.samples)
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 72
    subject = CAST[int(args.pose_subject)]
    spacing = 12.0
    for index, clip in enumerate(animation.CLIPS):
        x = index * spacing
        setup_stage((x, 0.0, 0.0), 1.5, lights=index == 0)
        rig = build(subject, (x, 0.0))
        start = {"x": x, "y": 0.0, "z": 0.0, "rotation_deg": 0.0}
        end = dict(start)
        if clip in ("walk", "run"):
            start["x"] = x - 0.5
            end["x"] = x + 0.5
            end["rotation_deg"] = 0.0
        if clip == "turn":
            end["rotation_deg"] = 90.0
        rng = random.Random(index)
        animation.apply_clip(rig, clip, 1, 72, start, end, 0.8, FPS, rng)
        characters.add_blink(rig, 1, 72, rng)
    for index, clip in enumerate(animation.CLIPS):
        x = index * spacing
        for light in [obj for obj in bpy.data.objects if obj.type == "LIGHT" and obj.data.type == "AREA"]:
            light.location.x += x - light.get("sf_x", 0.0)
            light["sf_x"] = x
        add_camera((x + 1.9, -3.4, 1.35), (x, 0.0, 0.75), None, lens=35.0)
        for frame in (10, 24, 60):
            render(out_dir / f"pose_{index:02d}_{clip}_f{frame:02d}.png", frame)


def sheet_walk(out_dir: Path, args: argparse.Namespace) -> None:
    reset_scene(args.width, args.height, args.samples)
    scene = bpy.context.scene
    setup_stage((0.0, 0.0, 0.0), 5.0)
    walker = build(CAST[1], (-1.5, 0.0))
    animation.apply_clip(
        walker,
        "walk",
        1,
        48,
        {"x": -1.5, "y": 0.0, "rotation_deg": 0.0},
        {"x": 1.5, "y": 0.0, "rotation_deg": 0.0},
        0.7,
        FPS,
        random.Random(3),
    )
    runner = build(CAST[6], (-1.5, 1.8))
    animation.apply_clip(
        runner,
        "run",
        1,
        48,
        {"x": -2.0, "y": 1.8, "rotation_deg": 0.0},
        {"x": 2.5, "y": 1.8, "rotation_deg": 0.0},
        0.9,
        FPS,
        random.Random(4),
    )
    target_rig = build(CAST[2], (0.0, -1.2), 0.0)
    animation.apply_clip(
        target_rig, "idle", 1, 48, {"x": 0.0, "y": -1.2}, {"x": 0.0, "y": -1.2}, 0.5, FPS, random.Random(5)
    )
    animation.apply_look_at(target_rig, None, 1, 48)
    characters.apply_expression(target_rig, "neutral", 1)
    characters.apply_expression(target_rig, "surprised", 24, 4)
    scene.frame_start = 1
    scene.frame_end = 48
    add_camera((0.0, -10.0, 1.4), (0.0, 0.5, 0.9), 7.5)
    for frame in (1, 8, 16, 24, 32, 40, 48):
        render(out_dir / f"walk_front_f{frame:02d}.png", frame)
    add_camera((-9.0, 0.6, 1.0), (0.0, 0.6, 0.9), 6.0)
    for frame in (12, 16, 20, 24):
        render(out_dir / f"walk_side_f{frame:02d}.png", frame)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    sheets = {name.strip() for name in args.sheets.split(",") if name.strip()}
    if "lineup" in sheets:
        sheet_lineup(out_dir, args)
    if "expressions" in sheets:
        sheet_expressions(out_dir, args)
    if "clips" in sheets:
        sheet_clips(out_dir, args)
    if "walk" in sheets:
        sheet_walk(out_dir, args)
    if "poses" in sheets:
        sheet_poses(out_dir, args)


if __name__ == "__main__":
    main()
