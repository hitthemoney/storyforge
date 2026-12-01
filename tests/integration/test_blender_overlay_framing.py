"""Blender check: planner-framed overlays render fully inside the frame and floating text fits the width.

The camera planner frames a reaction close-up of a curly-haired child (the acceptance story's Mira) carrying
either a floating number or long floating text. Inside Blender the real rig, camera path and overlays are
built and every glyph mesh's world bounding box is projected through the render camera.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from storyforge.config import find_blender
from storyforge.models.enums import CameraPreset, OverlayKind
from storyforge.models.specs import (
    ActorActionSpec,
    CameraSpec,
    CharacterSpec,
    OverlaySpec,
    ShotSpec,
    Transform,
)
from storyforge.pipeline.camera_planner import plan_camera

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "renderer" / "scripts"
BLENDER = find_blender()
FRAMES = 24

CHECK_SCRIPT = r"""
import json, sys
sys.path.insert(0, SCRIPTS_DIR)
import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
import render_project
from sf_blender import cameras, characters, overlays

results = {}
spec = json.loads(SPEC_JSON)
for case_name, shot in json.loads(SHOTS_JSON).items():
    scene = render_project.reset_scene()
    scene.render.resolution_x = 720
    scene.render.resolution_y = 1280
    collection = render_project.new_collection(scene, "chars")
    rig = characters.build_character(spec, collection)
    rigs = {spec["id"]: rig}
    bpy.context.view_layer.update()
    rest_center = rig.root.matrix_world @ Vector((0.0, 0.0, float(rig.head_center_z)))
    head_offsets = {spec["id"]: rig.head.matrix_world.inverted() @ rest_center}
    rig.extras["crown_offset"] = max(rig.head_size / 2.0, render_project._rest_top_z(rig) - rig.head_center_z)
    start = shot["actions"][0]["start"]
    rig.root.location = (start["x"], start["y"], 0.0)
    bpy.context.view_layer.update()
    tracks = render_project.sample_tracks(scene, rigs, head_offsets, FRAMES)
    path = cameras.build_camera(scene, shot, FRAMES, 24, tracks, 1, False, collection)
    builds, notes = overlays.build_overlays(shot, FRAMES, 24, tracks, rigs, path, 1, collection)
    glyphs = [
        obj for build in builds for obj in build.objects
        if obj.type in ("FONT", "MESH") and not obj.name.endswith("_backing")
    ]
    hair_top = render_project._rest_top_z(rig)
    case = {"notes": notes, "frames": []}
    for frame in (FRAMES // 2, FRAMES):
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        us, vs, zs = [], [], []
        for obj in glyphs:
            if obj.matrix_world.to_scale().x < 0.01:
                continue
            for corner in obj.bound_box:
                world = obj.matrix_world @ Vector(corner)
                projected = world_to_camera_view(scene, scene.camera, world)
                us.append(projected.x)
                vs.append(1.0 - projected.y)
                zs.append(world.z)
        head = rig.head.matrix_world.translation
        head_view = world_to_camera_view(scene, scene.camera, rig.root.matrix_world @ Vector((0, 0, rig.head_center_z)))
        case["frames"].append({
            "frame": frame,
            "u_min": min(us), "u_max": max(us), "v_top": min(vs), "glyph_bottom_z": min(zs),
            "hair_top_z": hair_top, "head_v": 1.0 - head_view.y,
        })
    results[case_name] = case
print("SF_TEST_RESULT " + json.dumps(results))
"""

MIRA = CharacterSpec.model_validate(
    {
        "id": "mira",
        "name": "Mira",
        "role": "protagonist",
        "description": "Test.",
        "proportions": {"build": "child", "height": 0.8, "width": 0.85, "head_scale": 1.1},
        "skin_color": "#e8b98f",
        "clothing": {"shirt": "#f4a300", "pants": "#3b3b58", "shoes": "#704214", "jacket": None, "accent": None},
        "hair": {"style": "curly", "color": "#5b3a29"},
        "face_style": "round_eyes",
        "default_expression": "neutral",
        "accessories": [],
        "voice_hint": "",
    }
)


def planned_shot(overlay: OverlaySpec) -> dict:
    transform = Transform(x=0.0, y=0.05, rotation_deg=0.0)
    shot = ShotSpec(
        id="shot_01",
        sequence=1,
        beat="hook",
        description="Test shot.",
        duration_s=1.5,
        location_id="town_plaza",
        actor_ids=["mira"],
        actions=[ActorActionSpec(actor_id="mira", clip="idle", expression="sad", start=transform, end=transform)],
        camera=CameraSpec(preset=CameraPreset.REACTION_CLOSE_UP, subject_actor_id="mira", depth_of_field=False),
        overlays=[overlay],
    )
    start, end = plan_camera(shot, {"mira": (transform, transform)}, {"mira": MIRA})
    shot = shot.model_copy(update={"camera": shot.camera.model_copy(update={"start": start, "end": end})})
    data = shot.model_dump(mode="json")
    data["lighting_mood"] = "warm_day"
    return data


@pytest.mark.blender
@pytest.mark.skipif(BLENDER is None, reason="Blender is not installed")
def test_planned_overlays_render_inside_the_frame(tmp_path: Path) -> None:
    shots = {
        "number": planned_shot(
            OverlaySpec(kind=OverlayKind.FLOATING_NUMBER, actor_id="mira", text="1", animation="steady")
        ),
        "text": planned_shot(
            OverlaySpec(kind=OverlayKind.FLOATING_TEXT, actor_id="mira", text="GHOST LIAR", animation="steady")
        ),
    }
    script = tmp_path / "check.py"
    script.write_text(
        f"SCRIPTS_DIR = {str(SCRIPTS_DIR)!r}\nFRAMES = {FRAMES}\n"
        f"SPEC_JSON = {json.dumps(MIRA.model_dump_json())}\nSHOTS_JSON = {json.dumps(json.dumps(shots))}\n"
        + CHECK_SCRIPT,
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

    for name, case in results.items():
        # The planner left room: the renderer never had to push the glyph down onto the hair.
        assert not any("lowered" in note for note in case["notes"]), (name, case["notes"])
        for frame in case["frames"]:
            assert frame["v_top"] >= 0.08, (name, frame)
            assert frame["u_min"] >= 0.0 and frame["u_max"] <= 1.0, (name, frame)
            assert frame["glyph_bottom_z"] > frame["hair_top_z"], (name, frame)
            assert 0.4 <= frame["head_v"] <= 0.58, (name, frame)
    for frame in results["text"]["frames"]:
        # Long text is split and shrunk to ~60 % of the frame width (outline shell included).
        assert frame["u_max"] - frame["u_min"] <= 0.66, frame
