"""Developer harness: render every StoryForge location kind for visual review (not used in production).

Usage:
    blender --background --factory-startup --python renderer/scripts/dev_location_sheet.py -- \
        --out /path/to/dir [--kinds classroom,forest] [--times day,night] [--views standard,wide,low] \
        [--mood warm_day] [--samples 8] [--width 540 --height 960]

For each (kind, time of day) it builds the location, applies lighting, places three placeholder
figures (1.9 tall) in the acting area, renders each requested camera view with Eevee and writes
``<kind>_<time>_<view>.png`` plus ``timings.json`` (build/lighting/render seconds, mean brightness).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from array import array
from pathlib import Path

import bpy

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from sf_blender import common, environments, lighting  # noqa: E402

KINDS = ("classroom", "bedroom", "town_street", "forest", "town_plaza", "store", "hospital", "custom_room")

VIEWS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float], float]] = {
    "standard": ((0.0, -9.0, 1.6), (0.0, 0.0, 1.2), 32.0),
    "wide": ((0.0, -14.0, 4.0), (0.0, 0.0, 1.2), 30.0),
    "low": ((0.6, -4.6, 0.35), (0.0, 0.6, 1.7), 28.0),
    "side": ((5.2, -6.5, 1.8), (0.0, 0.6, 1.2), 32.0),
    "reverse": ((0.0, 2.2, 1.7), (0.0, -8.0, 1.3), 32.0),
    "close": ((0.4, -3.2, 1.65), (0.0, 0.0, 1.55), 45.0),
}

DEFAULT_MOODS = {"day": "warm_day", "dusk": "golden_hour", "night": "night"}


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Render StoryForge location review sheets.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--kinds", default=",".join(KINDS))
    parser.add_argument("--times", default="day,night")
    parser.add_argument("--views", default="standard,wide,low")
    parser.add_argument("--mood", default="")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--width", type=int, default=540)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wall-color", default="")
    parser.add_argument("--accent-color", default="")
    return parser.parse_args(argv)


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    common._MATERIAL_CACHE.clear()


def configure_render(width: int, height: int, samples: int) -> None:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    if hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = samples


def add_placeholder_figures(collection: bpy.types.Collection) -> None:
    """Three simple box figures (1.9 tall) with a skin-toned head and dark eyes, for scale and readability."""
    skin = common.make_material("dev_skin", "#e0ac84", roughness=0.6)
    eye = common.make_material("dev_eye", "#1d1f22", roughness=0.4)
    shirts = ("#d9534f", "#3f7fd9", "#e2b53a")
    for index, (x, y) in enumerate(((-1.3, 0.0), (0.0, 0.3), (1.3, 0.0))):
        shirt = common.make_material(f"dev_shirt_{index}", shirts[index], roughness=0.8)
        pants = common.make_material("dev_pants", "#3a3f4a", roughness=0.8)
        common.add_beveled_cube(f"DevLegs{index}", (0.5, 0.3, 0.8), (x, y, 0.4), pants, collection=collection)
        common.add_beveled_cube(f"DevTorso{index}", (0.62, 0.34, 0.6), (x, y, 1.1), shirt, collection=collection)
        common.add_beveled_cube(f"DevHead{index}", (0.48, 0.48, 0.48), (x, y, 1.66), skin, collection=collection)
        for eye_x in (-0.11, 0.11):
            common.add_beveled_cube(
                f"DevEye{index}_{eye_x}", (0.08, 0.02, 0.1), (x + eye_x, y - 0.245, 1.7), eye, collection=collection
            )


def add_camera(view: str) -> bpy.types.Object:
    location, target, lens = VIEWS[view]
    camera_data = bpy.data.cameras.new(f"DevCamera_{view}")
    camera_data.lens = lens
    camera_data.sensor_fit = "AUTO"
    camera_data.clip_start = 0.05
    camera_data.clip_end = 400.0
    camera = bpy.data.objects.new(f"DevCamera_{view}", camera_data)
    bpy.context.scene.collection.objects.link(camera)
    camera.location = location
    from mathutils import Vector

    direction = Vector(target) - Vector(location)
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return camera


def mean_brightness(path: Path) -> float:
    image = bpy.data.images.load(str(path))
    pixel_count = image.size[0] * image.size[1]
    buffer = array("f", [0.0]) * (pixel_count * 4)
    image.pixels.foreach_get(buffer)
    total = 0.0
    step = 4 * 7
    samples = 0
    for offset in range(0, len(buffer), step):
        total += 0.2126 * buffer[offset] + 0.7152 * buffer[offset + 1] + 0.0722 * buffer[offset + 2]
        samples += 1
    bpy.data.images.remove(image)
    return total / max(1, samples)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    timings: list[dict[str, object]] = []
    for kind in [value for value in args.kinds.split(",") if value]:
        for time_of_day in [value for value in args.times.split(",") if value]:
            reset_scene()
            configure_render(args.width, args.height, args.samples)
            spec = {
                "id": f"{kind}_loc",
                "kind": kind,
                "name": kind.replace("_", " ").title(),
                "description": f"Review build of {kind}",
                "time_of_day": time_of_day,
                "wall_color": args.wall_color or None,
                "floor_color": None,
                "accent_color": args.accent_color or None,
                "prop_density": 0.7,
            }
            collection = bpy.data.collections.new("SF_Location")
            bpy.context.scene.collection.children.link(collection)
            started = time.perf_counter()
            build = environments.build_location(spec, args.seed, collection)
            built = time.perf_counter()
            mood = args.mood or DEFAULT_MOODS[time_of_day]
            report = lighting.apply_lighting(
                mood, time_of_day, build, {"volumetrics": True}, common.seeded_random(args.seed, "lighting")
            )
            lit = time.perf_counter()
            add_placeholder_figures(collection)
            entry: dict[str, object] = {
                "kind": kind,
                "time_of_day": time_of_day,
                "mood": report["mood"],
                "build_s": round(built - started, 3),
                "lighting_s": round(lit - built, 3),
                "sit_points": len(build.sit_points),
                "practical_lights": len(build.practical_lights),
                "notes": build.notes,
                "lighting": report,
                "views": {},
            }
            for view in [value for value in args.views.split(",") if value]:
                camera = add_camera(view)
                bpy.context.scene.camera = camera
                path = out_dir / f"{kind}_{time_of_day}_{view}.png"
                bpy.context.scene.render.filepath = str(path)
                render_started = time.perf_counter()
                bpy.ops.render.render(write_still=True)
                render_s = time.perf_counter() - render_started
                entry["views"][view] = {  # type: ignore[index]
                    "render_s": round(render_s, 2),
                    "mean_brightness": round(mean_brightness(path), 4),
                }
            timings.append(entry)
            print(f"SF_SHEET {kind} {time_of_day} build={entry['build_s']}s views={entry['views']}", flush=True)
    (out_dir / "timings.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
