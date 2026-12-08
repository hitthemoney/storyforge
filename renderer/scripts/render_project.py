"""Blender entry point: render one StoryForge shot from a ``ShotRenderJob`` JSON file.

Usage (always launched by ``storyforge.renderers.voxel_blender``)::

    blender --background --factory-startup --python renderer/scripts/render_project.py -- --job <job.json>

Builds the procedural location, the shot's characters, their animation,
diegetic overlays, the animated camera, lighting and render settings, then
renders the shot to ``<frames_dir>/frame_%04d.png`` (numbered 1..R consecutively)
while printing ``SF_PROGRESS <done> <total>`` lines, and writes a
``ShotRenderReport`` JSON. Exits with a nonzero status and an ``SF_ERROR`` line
on failure.

The scene always runs on the output timeline (``settings.fps``, 24): animation,
camera moves, overlays and sound-cue timing are keyed in output frames. When
``settings.render_fps`` is lower (12 = "on twos") Blender renders every
``fps // render_fps``-th frame (``scene.frame_step``) and the frames are renamed
consecutively; the Python adapter duplicates them back to the output fps. The
resolution is ``render_width x render_height`` when set (fast mode renders
720x1280 and FFmpeg upscales), otherwise ``width x height``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bpy  # noqa: E402
from bpy_extras.object_utils import world_to_camera_view  # noqa: E402
from mathutils import Vector  # noqa: E402
from sf_blender import (  # noqa: E402
    animation,
    cameras,
    characters,
    environments,
    lighting,
    overlays,
    render_settings,
)
from sf_blender.common import RENDERER_VERSION, clear_material_cache, seeded_random  # noqa: E402

# Facial expressions and blinks live with the character rig; prefer animation-module versions when present.
apply_expression = getattr(animation, "apply_expression", None) or characters.apply_expression
add_blink = getattr(animation, "add_blink", None) or characters.add_blink

EXPRESSION_SETTLE = {
    "surprised": "worried",
    "afraid": "worried",
    "angry": "determined",
    "confused": "worried",
    "smirk": "happy",
}


class RenderFailure(RuntimeError):
    """A clear, user-facing failure inside the Blender render script."""


def log(message: str) -> None:
    print(f"SF_LOG {message}", flush=True)


def parse_arguments(argv: list[str]) -> argparse.Namespace:
    arguments = argv[argv.index("--") + 1 :] if "--" in argv else []
    parser = argparse.ArgumentParser(prog="render_project.py", description="Render one StoryForge shot.")
    parser.add_argument("--job", required=True, help="Path to a ShotRenderJob JSON file.")
    parser.add_argument("--frames", type=int, default=0, help="Render only the first N frames (diagnostics).")
    parser.add_argument("--still", type=int, default=0, help="Render a single still frame (diagnostics).")
    return parser.parse_args(arguments)


def reset_scene() -> bpy.types.Scene:
    """Remove every object and orphan datablock left by the startup file."""
    scene = bpy.context.scene
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for collection in list(bpy.data.collections):
        bpy.data.collections.remove(collection)
    for datablocks in (bpy.data.meshes, bpy.data.cameras, bpy.data.lights, bpy.data.materials, bpy.data.curves):
        for block in list(datablocks):
            if block.users == 0:
                datablocks.remove(block)
    scene.world = scene.world or bpy.data.worlds.new("SF_World")
    clear_material_cache()
    return scene


def new_collection(scene: bpy.types.Scene, name: str) -> bpy.types.Collection:
    collection = bpy.data.collections.new(name)
    scene.collection.children.link(collection)
    return collection


def load_job(path: str) -> dict[str, Any]:
    job_path = Path(path)
    if not job_path.is_file():
        raise RenderFailure(f"job file not found: {job_path}")
    try:
        return json.loads(job_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RenderFailure(f"job file is not valid JSON: {error}") from error


def frame_count_for(job: dict[str, Any]) -> int:
    """Frames on the output timeline (``round(duration * fps)``); every animation is keyed against these."""
    shot = job["shot"]
    fps = int(job["settings"]["fps"])
    return max(1, round(float(shot["duration_s"]) * fps))


def frame_step_for(settings: dict[str, Any]) -> int:
    """Render every N-th timeline frame (2 when rendering 12 fps for a 24 fps output)."""
    fps = int(settings["fps"])
    render_fps = int(settings.get("render_fps") or fps)
    return max(1, fps // max(1, render_fps))


def render_size_for(settings: dict[str, Any]) -> tuple[int, int]:
    width = int(settings.get("render_width") or settings["width"])
    height = int(settings.get("render_height") or settings["height"])
    return width, height


def rendered_frame_numbers(frame_count: int, step: int) -> list[int]:
    """Timeline frames Blender renders: 1, 1 + step, ... (ceil(frame_count / step) frames)."""
    return list(range(1, frame_count + 1, max(1, step)))


def renumber_frames(frames_dir: Path, frame_numbers: list[int]) -> None:
    """Rename frame_0001, frame_0003, ... to consecutive frame_0001, frame_0002, ... (in place, ascending)."""
    for index, number in enumerate(frame_numbers, start=1):
        if index == number:
            continue
        source = frames_dir / f"frame_{number:04d}.png"
        if not source.exists():
            raise RenderFailure(f"expected rendered frame {source.name} is missing")
        source.replace(frames_dir / f"frame_{index:04d}.png")


# ---------------------------------------------------------------------------
# Characters and animation
# ---------------------------------------------------------------------------


def transform_xy(transform: dict[str, Any]) -> tuple[float, float]:
    return (float(transform["x"]), float(transform["y"]))


def build_characters(job: dict[str, Any], collection: bpy.types.Collection) -> tuple[dict[str, Any], dict[str, Vector]]:
    """Build a rig for every actor in the shot and record each head-center offset in head-local space."""
    specs = {character["id"]: character for character in job["characters"]}
    rigs: dict[str, Any] = {}
    head_offsets: dict[str, Vector] = {}
    for actor_id in job["shot"]["actor_ids"]:
        spec = specs.get(actor_id)
        if spec is None:
            raise RenderFailure(f"character {actor_id} is referenced by the shot but missing from the job")
        rig = characters.build_character(spec, collection)
        rigs[actor_id] = rig
    bpy.context.view_layer.update()
    for actor_id, rig in rigs.items():
        rest_head_center = rig.root.matrix_world @ Vector((0.0, 0.0, float(rig.head_center_z)))
        head_offsets[actor_id] = rig.head.matrix_world.inverted() @ rest_head_center
        # Hats, buns and crowns rise above the head cube; overlays must float above the tallest piece.
        rig.extras["crown_offset"] = max(float(rig.head_size) / 2.0, _rest_top_z(rig) - float(rig.head_center_z))
    return rigs, head_offsets


def _rest_top_z(rig: Any) -> float:
    top = float(rig.height)
    for obj in rig.meshes:
        if obj.hide_render:
            continue
        for corner in obj.bound_box:
            top = max(top, (obj.matrix_world @ Vector(corner)).z)
    return top


SEATED_CLIPS = {"sit", "stand"}
SEAT_SNAP_DISTANCE = 0.75
# The camera was planned for the actor's own facing; only take a seat that faces roughly the same way.
SEAT_MAX_TURN_DEG = 60.0


def seat_actors(job: dict[str, Any], rigs: dict[str, Any], location_build: Any) -> list[str]:
    """Put actors that sit (or stand up) next to a set seat onto that seat; others sit on the floor.

    Sets ``rig.extras['seat_height']`` (read by ``animation.apply_clip``) and moves the action's start/end
    transforms onto the seat, facing away from its backrest.
    """
    sit_points = list(getattr(location_build, "sit_points", []) or [])
    facings = list(getattr(location_build, "sit_facings", []) or [])
    notes: list[str] = []
    taken: set[int] = set()
    for action in job["shot"]["actions"]:
        if str(action["clip"]) not in SEATED_CLIPS or action.get("start") is None:
            continue
        rig = rigs.get(action["actor_id"])
        if rig is None:
            continue
        start = action["start"]
        best_index = None
        best_distance = SEAT_SNAP_DISTANCE
        planned_rotation = float(start.get("rotation_deg", 0.0))
        for index, point in enumerate(sit_points):
            distance = ((point[0] - float(start["x"])) ** 2 + (point[1] - float(start["y"])) ** 2) ** 0.5
            facing = facings[index] if index < len(facings) else planned_rotation
            turn = abs((facing - planned_rotation + 180.0) % 360.0 - 180.0)
            if index not in taken and distance <= best_distance and turn <= SEAT_MAX_TURN_DEG:
                best_index, best_distance = index, distance
        if best_index is None:
            continue
        taken.add(best_index)
        seat = sit_points[best_index]
        rotation = facings[best_index] if best_index < len(facings) else float(start.get("rotation_deg", 0.0))
        seated = {"x": float(seat[0]), "y": float(seat[1]), "z": 0.0, "rotation_deg": float(rotation)}
        action["start"] = dict(seated)
        action["end"] = dict(seated)
        rig.extras["seat_height"] = float(seat[2])
        notes.append(f"{action['actor_id']} sits on the seat at ({seat[0]:.2f}, {seat[1]:.2f})")
    return notes


def animate_actors(job: dict[str, Any], rigs: dict[str, Any], frame_count: int) -> None:
    shot = job["shot"]
    fps = int(job["settings"]["fps"])
    seed = int(job["seed"])
    subject_id = shot["camera"].get("subject_actor_id") or (shot["actor_ids"][0] if shot["actor_ids"] else None)
    actions = {action["actor_id"]: action for action in shot["actions"]}
    starts: dict[str, dict[str, Any]] = {}
    for actor_id, action in actions.items():
        if action.get("start") is None:
            raise RenderFailure(f"{shot['id']}: action for {actor_id} has no start transform")
        starts[actor_id] = action["start"]
    for actor_id, rig in rigs.items():
        action = actions[actor_id]
        start = action["start"]
        end = action.get("end") or start
        rig.root.location = (float(start["x"]), float(start["y"]), float(start.get("z", 0.0)))
        rig.root.rotation_euler = (0.0, 0.0, _radians(float(start.get("rotation_deg", 0.0))))
        rng = seeded_random(seed, f"{shot['id']}:{actor_id}:motion")
        animation.apply_clip(
            rig,
            str(action["clip"]),
            1,
            frame_count,
            start,
            end,
            float(action.get("intensity", 0.7)),
            fps,
            rng,
        )
        expression = str(action["expression"])
        # The shot opens on its expression (no visible blend from the rest face after a cut).
        apply_expression(rig, expression, 1, blend_frames=0)
        settled = EXPRESSION_SETTLE.get(expression)
        if settled and actor_id != subject_id and frame_count >= int(3.5 * fps):
            apply_expression(rig, settled, int(frame_count * 0.72))
        add_blink(rig, 1, frame_count, seeded_random(seed, f"{shot['id']}:{actor_id}:blink"))
        look_target = action.get("look_at_actor_id")
        if not look_target and action.get("facing") == "toward_subject" and subject_id != actor_id:
            look_target = subject_id
        if look_target and look_target in starts and look_target != actor_id:
            animation.apply_look_at(rig, transform_xy(starts[look_target]), 1, frame_count)


def _radians(degrees: float) -> float:
    return degrees * 3.141592653589793 / 180.0


def sample_tracks(
    scene: bpy.types.Scene, rigs: dict[str, Any], head_offsets: dict[str, Vector], frame_count: int
) -> dict[str, cameras.ActorTrack]:
    tracks = {actor_id: cameras.ActorTrack(actor_id=actor_id) for actor_id in rigs}
    for frame in range(1, frame_count + 1):
        scene.frame_set(frame)
        for actor_id, rig in rigs.items():
            root = rig.root.matrix_world.translation
            head = rig.head.matrix_world @ head_offsets[actor_id]
            tracks[actor_id].root.append((root.x, root.y, root.z))
            tracks[actor_id].head.append((head.x, head.y, head.z))
    scene.frame_set(1)
    return tracks


# ---------------------------------------------------------------------------
# Scene checks
# ---------------------------------------------------------------------------


def _world_bbox(obj: Any) -> tuple[Vector, Vector]:
    corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    low = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)))
    high = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
    return low, high


def _contains(low: Vector, high: Vector, point: Vector, margin: float = 0.05) -> bool:
    return all(low[axis] - margin <= point[axis] <= high[axis] + margin for axis in range(3))


def clear_occluders(
    scene: bpy.types.Scene,
    location_collection: bpy.types.Collection,
    tracks: dict[str, cameras.ActorTrack],
    path: cameras.CameraPath,
    frame_count: int,
) -> list[str]:
    """Hide set geometry (walls, foreground props) that blocks the camera's view of an actor's head or chest."""
    location_objects = set(location_collection.all_objects)
    notes: list[str] = []
    hidden: set[str] = set()
    sample_indices = sorted({0, (frame_count - 1) // 2, frame_count - 1})
    for index in sample_indices:
        origin = path.positions[index]
        for actor_id, track in tracks.items():
            head = track.head_at(index)
            root = track.root_at(index)
            for point in (head, root.lerp(head, 0.6)):
                for _attempt in range(6):
                    depsgraph = bpy.context.evaluated_depsgraph_get()
                    direction = point - origin
                    distance = direction.length - 0.45
                    if distance <= 0.05:
                        break
                    hit, location, _normal, _index, obj, _matrix = scene.ray_cast(
                        depsgraph, origin, direction.normalized(), distance=distance
                    )
                    if not hit or obj is None:
                        break
                    original = obj.original if hasattr(obj, "original") else obj
                    if original not in location_objects:
                        break
                    low, high = _world_bbox(original)
                    if _contains(low, high, point, margin=0.0):
                        # An enclosing mesh (whole room in one object): clip it away near the camera instead.
                        clip = min((location - origin).length + 0.05, max(0.05, direction.length - 1.2))
                        path.camera.data.clip_start = max(path.camera.data.clip_start, clip)
                        notes.append(f"clip_start raised to {clip:.2f} to see {actor_id} through {original.name}")
                        break
                    original.hide_render = True
                    original.hide_viewport = True
                    hidden.add(original.name)
    if hidden:
        notes.append(f"hid occluding set pieces: {', '.join(sorted(hidden))}")
    bpy.context.view_layer.update()
    return notes


def find_missing_materials(scene: bpy.types.Scene) -> list[str]:
    missing: list[str] = []
    for obj in scene.objects:
        if obj.hide_render or obj.type not in {"MESH", "CURVE", "FONT", "SURFACE", "META"}:
            continue
        slots = [slot.material for slot in obj.material_slots]
        if not slots or any(material is None for material in slots):
            missing.append(obj.name)
            continue
        for material in slots:
            if material.use_nodes and material.node_tree is not None:
                for node in material.node_tree.nodes:
                    if node.type == "TEX_IMAGE" and (node.image is None or not node.image.has_data):
                        missing.append(f"{obj.name}:{material.name}")
    return sorted(set(missing))


def actor_screen_boxes(
    scene: bpy.types.Scene, rigs: dict[str, Any], camera: Any, frames: list[int]
) -> list[dict[str, Any]]:
    boxes: list[dict[str, Any]] = []
    for frame in frames:
        scene.frame_set(frame)
        for actor_id, rig in rigs.items():
            xs: list[float] = []
            ys: list[float] = []
            in_front = False
            for obj in rig.meshes:
                if obj.hide_render:
                    continue
                for corner in obj.bound_box:
                    world = obj.matrix_world @ Vector(corner)
                    projected = world_to_camera_view(scene, camera, world)
                    if projected.z > 0.0:
                        in_front = True
                        xs.append(projected.x)
                        ys.append(1.0 - projected.y)
            if not xs:
                boxes.append(
                    {
                        "actor_id": actor_id,
                        "frame": frame,
                        "x_min": 0.0,
                        "y_min": 0.0,
                        "x_max": 0.0,
                        "y_max": 0.0,
                        "visible": False,
                    }
                )
                continue
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)
            visible = in_front and x_max > 0.0 and x_min < 1.0 and y_max > 0.0 and y_min < 1.0
            boxes.append(
                {
                    "actor_id": actor_id,
                    "frame": frame,
                    "x_min": round(x_min, 4),
                    "y_min": round(y_min, 4),
                    "x_max": round(x_max, 4),
                    "y_max": round(y_max, 4),
                    "visible": bool(visible),
                }
            )
    scene.frame_set(1)
    return boxes


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render_frames(scene: bpy.types.Scene, frame_count: int, still: int) -> None:
    """Render the animation; ``frame_count`` is the number of frames Blender writes (after frame_step)."""
    state = {"done": 0}

    def on_frame_written(_scene: Any, _depsgraph: Any = None) -> None:
        state["done"] += 1
        print(f"SF_PROGRESS {state['done']} {frame_count}", flush=True)

    bpy.app.handlers.render_write.append(on_frame_written)
    try:
        print(f"SF_PROGRESS 0 {frame_count}", flush=True)
        if still:
            scene.frame_set(still)
            scene.render.filepath = os.path.join(os.path.dirname(scene.render.filepath), f"frame_{still:04d}")
            bpy.ops.render.render(write_still=True)
        else:
            bpy.ops.render.render(animation=True)
    finally:
        if on_frame_written in bpy.app.handlers.render_write:
            bpy.app.handlers.render_write.remove(on_frame_written)
    if not still and state["done"] < frame_count:
        raise RenderFailure(f"Blender wrote {state['done']} of {frame_count} frames")


def run(arguments: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    job = load_job(arguments.job)
    shot = job["shot"]
    settings = job["settings"]
    fps = int(settings["fps"])
    seed = int(job["seed"])
    frame_count = frame_count_for(job)
    frame_step = frame_step_for(settings)
    render_width, render_height = render_size_for(settings)
    frames_dir = Path(job["frames_dir"])
    frames_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    scene = reset_scene()
    scene.render.fps = fps
    # The output resolution must be set before cameras and overlays are planned: their screen-space
    # projections (safe-area fitting, edge clamping) depend on the frame aspect ratio.
    scene.render.resolution_x = render_width
    scene.render.resolution_y = render_height
    scene.render.resolution_percentage = 100
    scene.frame_start = 1
    scene.frame_end = frame_count

    location_collection = new_collection(scene, "SF_Location")
    character_collection = new_collection(scene, "SF_Characters")
    overlay_collection = new_collection(scene, "SF_Overlays")
    camera_collection = new_collection(scene, "SF_Camera")

    location_build = environments.build_location(job["location"], seed, location_collection)
    # Location notes are build statistics (prop tallies, fog, time of day); they go to the log, not the report.
    log(f"location notes: {'; '.join(str(note) for note in getattr(location_build, 'notes', []) or [])}")
    rigs, head_offsets = build_characters(job, character_collection)
    for note in seat_actors(job, rigs, location_build):
        log(note)
    animate_actors(job, rigs, frame_count)
    tracks = sample_tracks(scene, rigs, head_offsets, frame_count)
    build_done = time.perf_counter()

    max_camera_z = None
    if bool(getattr(location_build, "interior", False)):
        max_camera_z = float(location_build.bounds_max[2]) - 0.35
    path = cameras.build_camera(
        scene,
        shot,
        frame_count,
        fps,
        tracks,
        seed,
        bool(job.get("is_final_shot")),
        camera_collection,
        max_camera_z=max_camera_z,
    )
    warnings.extend(path.notes)
    character_specs = {str(character["id"]): character for character in job["characters"]}
    _, overlay_notes = overlays.build_overlays(
        shot, frame_count, fps, tracks, rigs, path, seed, overlay_collection, character_specs
    )
    warnings.extend(overlay_notes)
    lighting_info = lighting.apply_lighting(
        str(shot.get("lighting_mood", "warm_day")),
        str(job["location"].get("time_of_day", "day")),
        location_build,
        settings,
        seeded_random(seed, f"{shot['id']}:lighting"),
    )
    focus_track = tracks.get(path.focus_actor_id) if path.focus_actor_id else None
    if focus_track is not None:
        middle_index = (frame_count - 1) // 2
        subject_root = focus_track.root_at(middle_index)
        camera_position = path.positions[middle_index]
        lighting_info["rig_rotation_deg"] = lighting.orient_to_camera(
            (subject_root.x, subject_root.y), (camera_position.x, camera_position.y), location_build
        )
    render_summary = render_settings.configure_render(
        scene,
        settings,
        frame_count,
        str(frames_dir),
        interior=bool(getattr(location_build, "interior", True)),
        frame_step=frame_step,
    )
    warnings.extend(clear_occluders(scene, location_collection, tracks, path, frame_count))

    missing_materials = find_missing_materials(scene)
    if missing_materials:
        warnings.append(f"objects without materials: {len(missing_materials)}")
    middle = max(1, (frame_count + 1) // 2)
    sample_frames = sorted({1, middle, frame_count})
    boxes = actor_screen_boxes(scene, rigs, path.camera, sample_frames)
    framed_ids = {shot["camera"].get("subject_actor_id"), shot["camera"].get("focus_actor_id")} - {None}
    hidden_framed = sorted({box["frame"] for box in boxes if not box["visible"] and box["actor_id"] in framed_ids})
    if hidden_framed:
        warnings.append(f"camera subject not visible at frames {hidden_framed}")
    offscreen = sorted({box["actor_id"] for box in boxes if not box["visible"] and box["actor_id"] not in framed_ids})
    if offscreen:
        log(f"non-subject actors outside the frame at some sampled frames: {', '.join(offscreen)}")

    if arguments.frames:
        frame_count = max(1, min(frame_count, arguments.frames))
        scene.frame_end = frame_count
    frame_numbers = rendered_frame_numbers(frame_count, frame_step)
    setup_s = time.perf_counter() - started
    log(
        f"scene built in {setup_s:.2f}s (rigs+animation {build_done - started:.2f}s); rendering {len(frame_numbers)} "
        f"of {frame_count} timeline frames (step {frame_step}) at {render_width}x{render_height}"
    )
    render_started = time.perf_counter()
    render_frames(scene, len(frame_numbers), arguments.still)
    if not arguments.still:
        renumber_frames(frames_dir, frame_numbers)
    render_s = time.perf_counter() - render_started
    log(f"rendered {len(frame_numbers)} frames in {render_s:.2f}s ({render_s / max(1, len(frame_numbers)):.2f}s/frame)")

    report = {
        "shot_id": shot["id"],
        "renderer": "voxel",
        "renderer_version": RENDERER_VERSION,
        "frame_count": frame_count,
        "fps": fps,
        "width": render_width,
        "height": render_height,
        "rendered_frames": len(frame_numbers),
        "rendered_fps": fps // frame_step,
        "samples": int(settings.get("samples", 16)),
        "motion_blur": bool(settings.get("motion_blur", False)),
        "render_time_s": round(time.perf_counter() - started, 3),
        "actor_boxes": boxes,
        "character_colors": {actor_id: dict(getattr(rig, "colors", {}) or {}) for actor_id, rig in rigs.items()},
        "missing_materials": missing_materials,
        "warnings": [str(warning) for warning in warnings][:50],
        "keyframes": [],
    }
    report_path = Path(job["report_path"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"render settings {json.dumps(render_summary)} lighting {json.dumps(_jsonable(lighting_info))}")
    return report


def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return str(value)


def main() -> int:
    try:
        arguments = parse_arguments(sys.argv)
        run(arguments)
    except RenderFailure as error:
        print(f"SF_ERROR {error}", file=sys.stderr, flush=True)
        return 2
    except Exception as error:
        traceback.print_exc(file=sys.stderr)
        print(f"SF_ERROR {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    if exit_code != 0:
        os._exit(exit_code)
