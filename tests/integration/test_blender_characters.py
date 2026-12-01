"""Blender-side checks for procedural characters, expressions and animation clips.

Runs a short script inside Blender (background, factory startup) that builds every hair style, face
style, build and accessory, keys every expression and every clip, and reports measurements as JSON.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from storyforge.models.blocking import character_height
from storyforge.models.enums import Accessory, AnimationClip, BodyBuild, Expression, FaceStyle, HairStyle
from storyforge.models.specs import CharacterSpec

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "renderer" / "scripts"
BLENDER_CANDIDATES = ["/Applications/Blender.app/Contents/MacOS/Blender", "blender"]

CHECK_SCRIPT = r"""
import json, math, random, sys, time
sys.path.insert(0, SCRIPTS_DIR)
import bpy
from mathutils import Vector
from sf_blender import animation, characters

for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)
specs = json.loads(SPECS_JSON)
results = {"characters": {}, "clips": {}, "expressions": [], "build_ms": []}
depsgraph = bpy.context.evaluated_depsgraph_get()

def world_points(meshes):
    points = []
    for obj in meshes:
        for corner in obj.bound_box:
            points.append(obj.matrix_world @ Vector(corner))
    return points

for index, spec in enumerate(specs):
    collection = bpy.data.collections.new("c_" + spec["id"])
    bpy.context.scene.collection.children.link(collection)
    started = time.perf_counter()
    rig = characters.build_character(spec, collection)
    results["build_ms"].append((time.perf_counter() - started) * 1000.0)
    rig.root.location = (index * 3.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    head_cube = bpy.data.objects["SF_" + spec["id"] + "_head_cube"]
    head_points = world_points([head_cube])
    head_front_y = min(p.y for p in head_points)
    face_ys = []
    for name in ("eye_l", "eye_r", "pupil_l", "pupil_r", "brow_l", "brow_r", "mouth"):
        obj = rig.face[name]
        face_ys.append(max(p.y for p in world_points([obj])))
    body_points = world_points(rig.meshes)
    arm_l_x = rig.arm_l.matrix_world.translation.x - rig.root.location.x
    results["characters"][spec["id"]] = {
        "root_name": rig.root.name,
        "head_top": max(p.z for p in head_points),
        "head_center_z": rig.head_center_z,
        "rig_height": rig.height,
        "head_front_y": head_front_y,
        "face_max_y": max(face_ys),
        "min_z": min(p.z for p in body_points),
        "colors": rig.colors,
        "arm_l_x": arm_l_x,
        "face_keys": sorted(rig.face),
    }
    for expression in characters.EXPRESSIONS:
        characters.apply_expression(rig, expression, 1 + len(results["expressions"]) % 50, 3)
    results["expressions"].append(spec["id"])

clip_spec = specs[0]
for index, clip in enumerate(animation.CLIPS):
    collection = bpy.data.collections.new("clip_" + clip)
    bpy.context.scene.collection.children.link(collection)
    spec = dict(clip_spec, id="clip_" + clip)
    rig = characters.build_character(spec, collection)
    x = index * 3.0
    start = {"x": x, "y": 10.0, "z": 0.0, "rotation_deg": 0.0}
    end = dict(start)
    if clip in ("walk", "run"):
        end["x"] = x + 1.5
    if clip == "turn":
        end["rotation_deg"] = 0.0
    animation.apply_clip(rig, clip, 1, 60, start, end, 0.8, 24, random.Random(index))
    characters.add_blink(rig, 1, 60, random.Random(index))
    animation.apply_look_at(rig, (x + 1.0, 8.0), 1, 60)
    lowest = 10.0
    poses = []
    for frame in (1, 12, 24, 36, 48, 60):
        bpy.context.scene.frame_set(frame)
        points = world_points(rig.meshes)
        lowest = min(lowest, min(p.z for p in points))
        poses.append([round(v, 4) for v in rig.arm_r.rotation_euler] + [round(rig.body.location.z, 4)])
    bpy.context.scene.frame_set(60)
    results["clips"][clip] = {
        "lowest": lowest,
        "end_x": rig.root.location.x - x,
        "end_rot": math.degrees(rig.root.rotation_euler.z),
        "moving": len({tuple(p) for p in poses}) > 1,
    }
print("SF_CHECK " + json.dumps(results))
"""


def _blender() -> str | None:
    for candidate in BLENDER_CANDIDATES:
        path = shutil.which(candidate) or (candidate if Path(candidate).exists() else None)
        if path:
            return path
    return None


def _specs() -> list[dict[str, object]]:
    hair_styles = list(HairStyle)
    face_styles = list(FaceStyle)
    builds = list(BodyBuild)
    accessories = list(Accessory)
    specs: list[dict[str, object]] = []
    for index, hair in enumerate(hair_styles):
        chosen = [accessories[(index * 2 + offset) % len(accessories)] for offset in range(2)]
        spec = CharacterSpec(
            id=f"actor_{index}",
            name=f"Actor {index}",
            role="supporting",
            description="test character",
            proportions={"build": builds[index % len(builds)], "height": 1.0, "width": 1.0, "head_scale": 1.0},
            skin_color="#e0b48c",
            clothing={
                "shirt": "#336699",
                "pants": "#222222",
                "shoes": "#111111",
                "jacket": "#884422" if index % 3 == 0 else None,
            },
            hair={"style": hair, "color": "#3b2a20"},
            face_style=face_styles[index % len(face_styles)],
            default_expression=Expression.NEUTRAL,
            accessories=chosen,
        )
        specs.append(spec.model_dump(mode="json"))
    return specs


@pytest.mark.blender
def test_characters_and_clips_in_blender(tmp_path: Path) -> None:
    blender = _blender()
    if blender is None:
        pytest.skip("Blender is not installed")
    specs = _specs()
    script = CHECK_SCRIPT.replace("SCRIPTS_DIR", repr(str(SCRIPTS_DIR))).replace("SPECS_JSON", repr(json.dumps(specs)))
    script_path = tmp_path / "check_characters.py"
    script_path.write_text(script, encoding="utf-8")
    completed = subprocess.run(
        [blender, "--background", "--factory-startup", "--python", str(script_path)],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    lines = [line for line in completed.stdout.splitlines() if line.startswith("SF_CHECK ")]
    assert lines, f"Blender check failed: {completed.stderr[-2000:]} {completed.stdout[-2000:]}"
    results = json.loads(lines[-1][len("SF_CHECK ") :])

    for spec in specs:
        measured = results["characters"][spec["id"]]
        expected_height = character_height(CharacterSpec.model_validate(spec))
        assert measured["root_name"] == f"SF_actor_{spec['id']}"
        assert abs(measured["head_top"] - expected_height) < 0.01
        assert abs(measured["rig_height"] - expected_height) < 1e-6
        assert measured["face_max_y"] < measured["head_front_y"] + 0.005, "face pieces must sit on the -Y side"
        assert -0.01 <= measured["min_z"] < 0.02, "characters stand on the floor"
        assert measured["colors"]["skin"] == spec["skin_color"]
        assert measured["colors"]["shirt"] == spec["clothing"]["shirt"]
        assert measured["arm_l_x"] < 0.0
        for key in (
            "eye_l",
            "eye_r",
            "pupil_l",
            "pupil_r",
            "brow_l",
            "brow_r",
            "mouth",
            "mouth_open",
            "tear_l",
            "blush_r",
        ):
            assert key in measured["face_keys"]

    assert set(results["clips"]) == {clip.value for clip in AnimationClip}
    for clip, measured in results["clips"].items():
        assert measured["lowest"] > -0.04, f"{clip} intersects the floor ({measured['lowest']:.3f})"
        assert measured["moving"], f"{clip} looks frozen"
    assert abs(results["clips"]["walk"]["end_x"] - 1.5) < 0.02
    assert abs(results["clips"]["run"]["end_x"] - 1.5) < 0.02
    assert abs(abs(results["clips"]["turn"]["end_rot"]) - 180.0) < 1.0
    assert max(results["build_ms"]) < 250.0
