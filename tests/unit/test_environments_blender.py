"""Blender-backed checks for the voxel environments, props and lighting moods."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "renderer" / "scripts"
BLENDER_CANDIDATES = ("/Applications/Blender.app/Contents/MacOS/Blender", "blender")

CHECK_SCRIPT = """
import json
import sys
import time

sys.path.insert(0, {scripts_dir!r})

import bpy

from sf_blender import common, environments, lighting

results = []
for kind in ("classroom", "bedroom", "town_street", "forest", "town_plaza", "store", "hospital", "custom_room"):
    for time_of_day, mood in (("day", "warm_day"), ("night", "suspense")):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        common._MATERIAL_CACHE.clear()
        collection = bpy.data.collections.new("SF_Location")
        bpy.context.scene.collection.children.link(collection)
        spec = {{
            "id": "loc_" + kind,
            "kind": kind,
            "name": kind,
            "description": "test",
            "time_of_day": time_of_day,
            "wall_color": None,
            "floor_color": None,
            "accent_color": "#aa3355",
            "prop_density": 0.6,
        }}
        started = time.perf_counter()
        build = environments.build_location(spec, 7, collection)
        rng = common.seeded_random(7, "l")
        report = lighting.apply_lighting(mood, time_of_day, build, {{"volumetrics": True}}, rng)
        elapsed = time.perf_counter() - started
        intrusions = 0
        vertex_count = 0
        for obj in collection.objects:
            if obj.type != "MESH":
                continue
            for vertex in obj.data.vertices:
                world = obj.matrix_world @ vertex.co
                vertex_count += 1
                if abs(world.x) < 3.15 and -1.95 < world.y < 2.55 and 0.05 < world.z < 2.4:
                    intrusions += 1
        materials_ok = all(material.use_nodes for material in bpy.data.materials)
        results.append(
            {{
                "kind": kind,
                "time": time_of_day,
                "elapsed": elapsed,
                "intrusions": intrusions,
                "vertices": vertex_count,
                "interior": build.interior,
                "sit_points": len(build.sit_points),
                "lights": report["lights"],
                "mood": report["mood"],
                "atmosphere": report["atmosphere"],
                "view_transform": report["color_management"]["view_transform"],
                "materials_ok": materials_ok,
                "world": bpy.context.scene.world is not None,
            }}
        )
print("SF_RESULT " + json.dumps(results))
"""


def _blender_path() -> str | None:
    for candidate in BLENDER_CANDIDATES:
        resolved = shutil.which(candidate) or (candidate if Path(candidate).exists() else None)
        if resolved:
            return resolved
    return None


@pytest.mark.blender
def test_every_location_builds_fast_and_keeps_acting_area_clear(tmp_path: Path) -> None:
    blender = _blender_path()
    if blender is None:
        pytest.skip("Blender is not installed")
    script_path = tmp_path / "check_locations.py"
    script_path.write_text(CHECK_SCRIPT.format(scripts_dir=str(SCRIPTS_DIR)), encoding="utf-8")
    completed = subprocess.run(
        [blender, "--background", "--factory-startup", "--python", str(script_path)],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    lines = [line for line in completed.stdout.splitlines() if line.startswith("SF_RESULT ")]
    assert lines, completed.stdout[-2000:] + completed.stderr[-2000:]
    results = json.loads(lines[-1][len("SF_RESULT ") :])
    assert len(results) == 16
    for result in results:
        label = f"{result['kind']}/{result['time']}"
        assert result["elapsed"] < 3.0, label
        assert result["intrusions"] == 0, label
        assert result["vertices"] > 1000, label
        assert result["materials_ok"], label
        assert result["world"], label
        assert {"SF_Key", "SF_Fill", "SF_Rim"} <= set(result["lights"]), label
        assert result["view_transform"] in {"AgX", "Filmic", "Standard"}, label
        if result["time"] == "night":
            assert result["mood"] == "suspense", label
            assert result["atmosphere"], label
    interiors = {result["kind"] for result in results if result["interior"]}
    assert interiors == {"classroom", "bedroom", "store", "hospital", "custom_room"}
    seated = {result["kind"] for result in results if result["sit_points"] > 0}
    assert {"classroom", "bedroom", "town_plaza", "hospital", "custom_room"} <= seated


def test_lighting_mood_resolution_is_importable_without_blender() -> None:
    """The mood table lives in a Blender-only module; verify the enum coverage textually."""
    source = (SCRIPTS_DIR / "sf_blender" / "lighting.py").read_text(encoding="utf-8")
    sys.path.insert(0, str(REPO_ROOT))
    from storyforge.models.enums import LightingMood, LocationKind

    for mood in LightingMood:
        assert f'"{mood.value}": MoodPreset(' in source
    environments_source = (SCRIPTS_DIR / "sf_blender" / "environments.py").read_text(encoding="utf-8")
    for kind in LocationKind:
        assert f'"{kind.value}": _build_' in environments_source
