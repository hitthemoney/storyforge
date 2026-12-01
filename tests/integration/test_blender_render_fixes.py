"""Blender-side regression checks for renderer integration fixes.

Runs a small script inside Blender (background, factory startup) that exercises:
    * ``common.make_material`` surviving a deleted cached material (no ReferenceError) and
      ``clear_material_cache`` after a scene reset;
    * seat snapping in ``render_project.seat_actors`` (only seats facing the planned direction);
    * overlay colors staying fully saturated, overlays floating above tall headwear and being nudged
      back inside the frame when their actor stands at the frame edge.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from storyforge.config import find_blender

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "renderer" / "scripts"
BLENDER = find_blender()

CHECK_SCRIPT = r"""
import json, sys
sys.path.insert(0, SCRIPTS_DIR)
import bpy
from mathutils import Vector
import render_project
from sf_blender import cameras, characters, common, overlays

results = {}

# Material cache: a cached material deleted behind the cache's back must be recreated, not crash.
first = common.make_material("probe", "#336699")
bpy.data.materials.remove(first)
second = common.make_material("probe", "#336699")
results["material_recreated"] = second.name in bpy.data.materials
render_project.reset_scene()
results["cache_cleared"] = len(common._MATERIAL_CACHE) == 0
third = common.make_material("probe", "#336699")
results["material_after_reset"] = third.name in bpy.data.materials

# Seat snapping.
scene = render_project.reset_scene()
collection = render_project.new_collection(scene, "chars")
spec = json.loads(SPEC_JSON)
rig = characters.build_character(spec, collection)
location = common.LocationBuild(
    kind="classroom", collection=collection, bounds_min=(-6.2, -7.0, 0.0), bounds_max=(6.2, 5.2, 4.6),
    interior=True, sit_points=[(1.2, 0.3, 0.47), (0.1, 0.2, 0.47)], sit_facings=[0.0, 180.0],
)
job = {"shot": {"actions": [
    {"actor_id": spec["id"], "clip": "sit", "start": {"x": 1.0, "y": 0.0, "z": 0.0, "rotation_deg": 10.0}},
]}}
notes = render_project.seat_actors(job, {spec["id"]: rig}, location)
results["seated_notes"] = notes
results["seat_height"] = rig.extras.get("seat_height")
results["seated_start"] = job["shot"]["actions"][0]["start"]

# Overlays: saturated colors, above headwear, nudged inside the frame.
results["vivid"] = overlays._vivid_hex("#ffd23f")
results["neutral"] = overlays._vivid_hex("#f0f0f0")
scene = render_project.reset_scene()
scene.render.resolution_x = 720
scene.render.resolution_y = 1280
collection = render_project.new_collection(scene, "chars")
hatted = dict(spec, accessories=["hat"])
rig = characters.build_character(hatted, collection)
rigs, head_offsets = {spec["id"]: rig}, {}
bpy.context.view_layer.update()
rest_center = rig.root.matrix_world @ Vector((0.0, 0.0, float(rig.head_center_z)))
head_offsets[spec["id"]] = rig.head.matrix_world.inverted() @ rest_center
rig.extras["crown_offset"] = max(rig.head_size / 2.0, render_project._rest_top_z(rig) - rig.head_center_z)
results["crown_offset"] = rig.extras["crown_offset"]
results["head_half"] = rig.head_size / 2.0
rig.root.location = (1.05, 0.0, 0.0)
bpy.context.view_layer.update()
tracks = render_project.sample_tracks(scene, rigs, head_offsets, 12)
shot = {
    "id": "shot_01",
    "lighting_mood": "warm_day",
    "camera": {"preset": "static_medium", "subject_actor_id": spec["id"], "depth_of_field": False,
               "start": {"position": {"x": 0.0, "y": -4.0, "z": 1.6}, "target": {"x": 0.0, "y": 0.0, "z": 1.5},
                         "lens_mm": 35.0}},
    "overlays": [{"kind": "floating_number", "actor_id": spec["id"], "text": "100", "animation": "steady",
                  "start_fraction": 0.0, "end_fraction": 1.0, "color": "#ff3355"}],
}
path = cameras.build_camera(scene, shot, 12, 24, tracks, 1, False, collection)
_, overlay_notes = overlays.build_overlays(shot, 12, 24, tracks, rigs, path, 1, collection)
anchor = bpy.data.objects["SF_Overlay_0_floating_number_anchor"]
scene.frame_set(6)
u, v, depth = overlays.project(path, 5, anchor.matrix_world.translation)
results["overlay_u"] = u
results["overlay_notes"] = overlay_notes
results["anchor_z"] = anchor.matrix_world.translation.z
results["hat_top_z"] = render_project._rest_top_z(rig)
print("SF_TEST_RESULT " + json.dumps(results))
"""

SPEC = {
    "id": "ada",
    "name": "Ada",
    "role": "protagonist",
    "description": "Test.",
    "proportions": {"build": "adult", "height": 1.0, "width": 1.0, "head_scale": 1.0},
    "skin_color": "#d9a066",
    "clothing": {"shirt": "#4f86f7", "pants": "#2d3142", "shoes": "#222222", "jacket": None, "accent": None},
    "hair": {"style": "short", "color": "#3b2314"},
    "face_style": "round_eyes",
    "default_expression": "neutral",
    "accessories": [],
    "voice_hint": "",
}


@pytest.mark.blender
@pytest.mark.skipif(BLENDER is None, reason="Blender is not installed")
def test_renderer_integration_fixes(tmp_path: Path) -> None:
    script = tmp_path / "check.py"
    script.write_text(
        f"SCRIPTS_DIR = {str(SCRIPTS_DIR)!r}\nSPEC_JSON = {json.dumps(json.dumps(SPEC))}\n" + CHECK_SCRIPT,
        encoding="utf-8",
    )
    completed = subprocess.run(
        [str(BLENDER), "--background", "--factory-startup", "--python", str(script)],
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
        stdin=subprocess.DEVNULL,
    )
    lines = [line for line in completed.stdout.splitlines() if line.startswith("SF_TEST_RESULT ")]
    assert lines, completed.stdout[-2000:] + completed.stderr[-2000:]
    results = json.loads(lines[-1].removeprefix("SF_TEST_RESULT "))

    assert results["material_recreated"]
    assert results["cache_cleared"]
    assert results["material_after_reset"]

    # The seat facing 0 deg (close to the planned 10 deg) is taken; the nearer one facing away is not.
    assert results["seat_height"] == pytest.approx(0.47)
    assert results["seated_start"]["x"] == pytest.approx(1.2)
    assert results["seated_start"]["rotation_deg"] == pytest.approx(0.0)
    assert len(results["seated_notes"]) == 1

    assert results["vivid"] != "#ffd23f"
    vivid = results["vivid"].lstrip("#")
    red, green, blue = (int(vivid[index : index + 2], 16) for index in (0, 2, 4))
    assert max(red, green, blue) == 255 and min(red, green, blue) < 40
    assert results["neutral"] in ("#f2f2f2", "#f0f0f0")

    # The hat raises the overlay anchor above the hat, not just the head cube.
    assert results["crown_offset"] > results["head_half"] + 0.2
    assert results["anchor_z"] > results["hat_top_z"]
    # The actor stands near the right frame edge; the overlay is nudged back inside the safe width.
    assert 0.08 <= results["overlay_u"] <= 0.92
    assert any("toward the frame center" in note for note in results["overlay_notes"])
