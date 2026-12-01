"""Lighting moods, world sky and atmosphere for StoryForge shots (runs inside Blender's Python).

``apply_lighting`` builds a soft three-point rig (large area KEY, weaker opposite FILL, RIM/back light toward
the camera), an overhead bounce for interiors, a sun for exteriors, a gradient sky world (with separate
camera-visible and lighting strengths so night skies look dark while faces stay readable), optional
low-density volumetric atmosphere, and an AgX color grade per mood. All settings degrade gracefully
when a Blender version lacks an attribute or enum item.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import bpy
from mathutils import Vector

from .common import LocationBuild, hex_to_linear_rgba

MOODS = ("warm_day", "cool_day", "golden_hour", "night", "suspense", "dramatic", "dreamy", "clinical")


@dataclass(frozen=True)
class MoodPreset:
    key_hex: str
    key_energy: float
    fill_hex: str
    fill_ratio: float
    rim_hex: str
    rim_energy: float
    bounce_energy: float
    sun_hex: str
    sun_strength: float
    sun_elevation_deg: float
    sun_azimuth_deg: float
    zenith_hex: str
    horizon_hex: str
    ground_hex: str
    sky_strength: float
    ambient_strength: float
    exposure: float
    gamma: float
    looks: tuple[str, ...]
    fog_density: float
    fog_hex: str
    practical_scale: float
    key_side: float = -1.0


PRESETS: dict[str, MoodPreset] = {
    "warm_day": MoodPreset(
        key_hex="#fff0d8",
        key_energy=825.0,
        fill_hex="#dfe9ff",
        fill_ratio=0.38,
        rim_hex="#fff4e0",
        rim_energy=357.5,
        bounce_energy=173.2,
        sun_hex="#fff1d6",
        sun_strength=3.2,
        sun_elevation_deg=52.0,
        sun_azimuth_deg=-35.0,
        zenith_hex="#5f9fe0",
        horizon_hex="#cfe5f7",
        ground_hex="#8c9a7a",
        sky_strength=1.0,
        ambient_strength=0.9,
        exposure=0.0,
        gamma=1.0,
        looks=("AgX - Medium High Contrast", "AgX - Base Contrast", "Medium High Contrast"),
        fog_density=0.0,
        fog_hex="#e8eef5",
        practical_scale=1.0,
    ),
    "cool_day": MoodPreset(
        key_hex="#f2f6ff",
        key_energy=770.0,
        fill_hex="#d9e6ff",
        fill_ratio=0.42,
        rim_hex="#e8f0ff",
        rim_energy=330.0,
        bounce_energy=173.2,
        sun_hex="#f1f5ff",
        sun_strength=2.8,
        sun_elevation_deg=48.0,
        sun_azimuth_deg=-25.0,
        zenith_hex="#4f86c6",
        horizon_hex="#c4d7e8",
        ground_hex="#7f8c86",
        sky_strength=1.0,
        ambient_strength=0.95,
        exposure=0.0,
        gamma=1.0,
        looks=("AgX - Base Contrast", "AgX - Medium High Contrast"),
        fog_density=0.0,
        fog_hex="#dde6ef",
        practical_scale=1.0,
    ),
    "golden_hour": MoodPreset(
        key_hex="#ffc68a",
        key_energy=825.0,
        fill_hex="#b9c8ff",
        fill_ratio=0.34,
        rim_hex="#ffb066",
        rim_energy=550.0,
        bounce_energy=123.8,
        sun_hex="#ffb46b",
        sun_strength=3.0,
        sun_elevation_deg=16.0,
        sun_azimuth_deg=150.0,
        zenith_hex="#5a6fb0",
        horizon_hex="#ffb27a",
        ground_hex="#7a6a5a",
        sky_strength=1.1,
        ambient_strength=0.75,
        exposure=0.05,
        gamma=1.0,
        looks=("AgX - Punchy", "AgX - Medium High Contrast"),
        fog_density=0.006,
        fog_hex="#ffd2a6",
        practical_scale=0.8,
    ),
    "night": MoodPreset(
        key_hex="#b8ccff",
        key_energy=660.0,
        fill_hex="#7f95d6",
        fill_ratio=0.45,
        rim_hex="#9fc0ff",
        rim_energy=495.0,
        bounce_energy=107.2,
        sun_hex="#9fb4ff",
        sun_strength=0.5,
        sun_elevation_deg=40.0,
        sun_azimuth_deg=-50.0,
        zenith_hex="#0b1430",
        horizon_hex="#2a3b6b",
        ground_hex="#1a1f2c",
        sky_strength=1.0,
        ambient_strength=0.9,
        exposure=0.25,
        gamma=1.0,
        looks=("AgX - Base Contrast", "AgX - Medium High Contrast"),
        fog_density=0.012,
        fog_hex="#9fb2e0",
        practical_scale=1.0,
    ),
    "suspense": MoodPreset(
        key_hex="#c9d6ff",
        key_energy=632.5,
        fill_hex="#6f86c8",
        fill_ratio=0.32,
        rim_hex="#8fe0d8",
        rim_energy=605.0,
        bounce_energy=82.5,
        sun_hex="#a8b8e6",
        sun_strength=0.6,
        sun_elevation_deg=30.0,
        sun_azimuth_deg=-60.0,
        zenith_hex="#121a2e",
        horizon_hex="#34405a",
        ground_hex="#1b1f28",
        sky_strength=1.0,
        ambient_strength=0.75,
        exposure=0.2,
        gamma=1.0,
        looks=("AgX - Medium High Contrast", "AgX - Base Contrast"),
        fog_density=0.02,
        fog_hex="#a7b6d6",
        practical_scale=0.75,
    ),
    "dramatic": MoodPreset(
        key_hex="#ffe2bf",
        key_energy=1045.0,
        fill_hex="#8ea0d8",
        fill_ratio=0.22,
        rim_hex="#ffd29a",
        rim_energy=715.0,
        bounce_energy=66.0,
        sun_hex="#ffd3a1",
        sun_strength=2.6,
        sun_elevation_deg=24.0,
        sun_azimuth_deg=-70.0,
        zenith_hex="#2f3f66",
        horizon_hex="#c98d6a",
        ground_hex="#3a3330",
        sky_strength=0.9,
        ambient_strength=0.55,
        exposure=0.05,
        gamma=1.0,
        looks=("AgX - Punchy", "AgX - High Contrast", "AgX - Medium High Contrast"),
        fog_density=0.012,
        fog_hex="#d8c0a8",
        practical_scale=0.9,
        key_side=1.0,
    ),
    "dreamy": MoodPreset(
        key_hex="#ffe6f2",
        key_energy=715.0,
        fill_hex="#d6dcff",
        fill_ratio=0.5,
        rim_hex="#ffd0f0",
        rim_energy=495.0,
        bounce_energy=198.0,
        sun_hex="#ffe8f4",
        sun_strength=2.4,
        sun_elevation_deg=40.0,
        sun_azimuth_deg=140.0,
        zenith_hex="#9fa8f0",
        horizon_hex="#ffd6ea",
        ground_hex="#b0a0b8",
        sky_strength=1.0,
        ambient_strength=0.85,
        exposure=-0.1,
        gamma=1.05,
        looks=("AgX - Medium Low Contrast", "AgX - Low Contrast", "AgX - Base Contrast"),
        fog_density=0.007,
        fog_hex="#ffe0f0",
        practical_scale=1.0,
    ),
    "clinical": MoodPreset(
        key_hex="#f4fbff",
        key_energy=825.0,
        fill_hex="#e6f6ff",
        fill_ratio=0.55,
        rim_hex="#d8fff8",
        rim_energy=302.5,
        bounce_energy=231.0,
        sun_hex="#f4fbff",
        sun_strength=2.8,
        sun_elevation_deg=55.0,
        sun_azimuth_deg=-20.0,
        zenith_hex="#8fb8d8",
        horizon_hex="#e4f1f6",
        ground_hex="#9aa6a8",
        sky_strength=1.0,
        ambient_strength=1.0,
        exposure=-0.15,
        gamma=1.0,
        looks=("AgX - Base Contrast", "AgX - Medium High Contrast"),
        fog_density=0.0,
        fog_hex="#e8f4f6",
        practical_scale=1.0,
    ),
}

FOG_MOODS = {"night", "suspense", "dramatic", "dreamy"}


# The three-point rig is designed for the default camera (at -Y) looking at this stage point.
STAGE_TARGET = (0.0, 0.4, 1.25)
CAMERA_RELATIVE_LIGHTS = ("SF_Key", "SF_Fill", "SF_Rim")
LIGHT_WALL_MARGIN = 0.45


def orient_to_camera(
    subject_xy: tuple[float, float],
    camera_xy: tuple[float, float],
    location: LocationBuild,
) -> float:
    """Rotate the key/fill/rim rig around the shot's subject so it keeps its look from the camera's side.

    The rig is authored for a camera at -Y; reverse angles, three-quarter close-ups and side tracking
    shots would otherwise put the subject's face in the fill side or backlight it. Interior lights are
    kept inside the room walls. Returns the applied rotation in degrees.
    """
    dx = camera_xy[0] - subject_xy[0]
    dy = camera_xy[1] - subject_xy[1]
    if math.hypot(dx, dy) < 1e-3:
        return 0.0
    azimuth = math.atan2(dx, -dy)
    cos_a, sin_a = math.cos(azimuth), math.sin(azimuth)

    def transform(point: tuple[float, float, float]) -> tuple[float, float, float]:
        local_x = point[0] - STAGE_TARGET[0]
        local_y = point[1] - STAGE_TARGET[1]
        return (
            subject_xy[0] + local_x * cos_a - local_y * sin_a,
            subject_xy[1] + local_x * sin_a + local_y * cos_a,
            point[2],
        )

    for name in CAMERA_RELATIVE_LIGHTS:
        obj = bpy.data.objects.get(name)
        if obj is None or "sf_target" not in obj:
            continue
        target = transform(tuple(obj["sf_target"]))
        position = list(transform(tuple(obj.location)))
        if location.interior:
            for axis in (0, 1):
                low = float(location.bounds_min[axis]) + LIGHT_WALL_MARGIN
                high = float(location.bounds_max[axis]) - LIGHT_WALL_MARGIN
                position[axis] = max(low, min(high, position[axis]))
        obj.location = position
        _aim(obj, target)
        obj["sf_target"] = target
    return round(math.degrees(azimuth), 2)


def mood_for_location(mood: str, time_of_day: str) -> str:
    """Resolve the effective mood: daylight moods become golden hour at dusk and night at night."""
    resolved = mood if mood in PRESETS else "warm_day"
    if time_of_day == "night" and resolved in ("warm_day", "cool_day", "golden_hour", "clinical"):
        return "night" if resolved != "clinical" else "clinical"
    if time_of_day == "dusk" and resolved in ("warm_day", "cool_day"):
        return "golden_hour"
    return resolved


def _rgb(hex_color: str) -> tuple[float, float, float]:
    value = hex_color.lstrip("#")
    return tuple(int(value[index : index + 2], 16) / 255.0 for index in (0, 2, 4))  # type: ignore[return-value]


def _aim(obj: bpy.types.Object, target: tuple[float, float, float]) -> None:
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _area_light(
    collection: Any,
    name: str,
    location: tuple[float, float, float],
    target: tuple[float, float, float],
    color_hex: str,
    energy: float,
    size: float,
    shadow: bool = True,
    size_y: float | None = None,
) -> bpy.types.Object:
    light = bpy.data.lights.new(name=name, type="AREA")
    light.color = _rgb(color_hex)
    light.energy = energy
    if size_y is not None and hasattr(light, "shape"):
        light.shape = "RECTANGLE"
        light.size = size
        light.size_y = size_y
    else:
        light.shape = "SQUARE"
        light.size = size
    light.use_shadow = shadow
    if hasattr(light, "use_soft_falloff"):
        light.use_soft_falloff = True
    if hasattr(light, "volume_factor"):
        light.volume_factor = 0.15
    if hasattr(light, "shadow_jitter_overblur"):
        light.shadow_jitter_overblur = 10.0
    obj = bpy.data.objects.new(name, light)
    obj.location = location
    collection.objects.link(obj)
    _aim(obj, target)
    obj["sf_target"] = tuple(float(component) for component in target)
    return obj


def _sun_light(collection: Any, preset: MoodPreset) -> bpy.types.Object:
    light = bpy.data.lights.new(name="SF_Sun", type="SUN")
    light.color = _rgb(preset.sun_hex)
    light.energy = preset.sun_strength
    light.angle = math.radians(6.0)
    light.use_shadow = True
    obj = bpy.data.objects.new("SF_Sun", light)
    collection.objects.link(obj)
    elevation = math.radians(preset.sun_elevation_deg)
    azimuth = math.radians(preset.sun_azimuth_deg)
    # Azimuth 0 = sun in front of the stage (toward -Y, behind the camera); 180 = behind the stage (backlight).
    sun_direction = Vector(
        (math.sin(azimuth) * math.cos(elevation), -math.cos(azimuth) * math.cos(elevation), math.sin(elevation))
    )
    obj.location = sun_direction * 30.0
    obj.rotation_euler = (-sun_direction).to_track_quat("-Z", "Y").to_euler()
    return obj


def _build_world(scene: bpy.types.Scene, preset: MoodPreset, ambient_scale: float) -> bpy.types.World:
    """Gradient sky: separate strengths for camera rays (what you see) and lighting (ambient fill)."""
    world = bpy.data.worlds.new("SF_World")
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputWorld")
    coords = nodes.new("ShaderNodeTexCoord")
    separate = nodes.new("ShaderNodeSeparateXYZ")
    remap = nodes.new("ShaderNodeMapRange")
    remap.inputs["From Min"].default_value = -1.0
    remap.inputs["From Max"].default_value = 1.0
    ramp = nodes.new("ShaderNodeValToRGB")
    elements = ramp.color_ramp.elements
    elements[0].position = 0.0
    elements[0].color = hex_to_linear_rgba(preset.ground_hex)
    elements[1].position = 1.0
    elements[1].color = hex_to_linear_rgba(preset.zenith_hex)
    for position, hex_color in ((0.47, preset.ground_hex), (0.505, preset.horizon_hex), (0.62, preset.horizon_hex)):
        element = elements.new(position)
        element.color = hex_to_linear_rgba(hex_color)
    # Soften the upper horizon band into the zenith.
    mid = elements.new(0.75)
    horizon = hex_to_linear_rgba(preset.horizon_hex)
    zenith = hex_to_linear_rgba(preset.zenith_hex)
    mid.color = tuple(0.5 * (h + z) for h, z in zip(horizon, zenith, strict=True))
    camera_background = nodes.new("ShaderNodeBackground")
    camera_background.inputs["Strength"].default_value = preset.sky_strength
    lighting_background = nodes.new("ShaderNodeBackground")
    lighting_background.inputs["Strength"].default_value = preset.ambient_strength * ambient_scale
    light_path = nodes.new("ShaderNodeLightPath")
    mix = nodes.new("ShaderNodeMixShader")
    links.new(coords.outputs["Generated"], separate.inputs["Vector"])
    links.new(separate.outputs["Z"], remap.inputs["Value"])
    links.new(remap.outputs["Result"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], camera_background.inputs["Color"])
    links.new(ramp.outputs["Color"], lighting_background.inputs["Color"])
    links.new(light_path.outputs["Is Camera Ray"], mix.inputs["Fac"])
    links.new(lighting_background.outputs["Background"], mix.inputs[1])
    links.new(camera_background.outputs["Background"], mix.inputs[2])
    links.new(mix.outputs["Shader"], output.inputs["Surface"])
    scene.world = world
    return world


def _add_atmosphere(collection: Any, location: LocationBuild, preset: MoodPreset, density: float) -> bpy.types.Object:
    """Large low-density Principled Volume box enclosing the set and the camera positions."""
    if location.interior:
        min_corner = (location.bounds_min[0] - 6.0, -21.0, 0.0)
        max_corner = (location.bounds_max[0] + 6.0, location.bounds_max[1] + 0.3, location.bounds_max[2])
    else:
        min_corner = (-40.0, -30.0, -0.5)
        max_corner = (40.0, 45.0, 16.0)
    size = tuple(max_corner[index] - min_corner[index] for index in range(3))
    center = tuple((max_corner[index] + min_corner[index]) / 2.0 for index in range(3))
    half = tuple(component / 2.0 for component in size)
    vertices = [
        (-half[0], -half[1], -half[2]),
        (half[0], -half[1], -half[2]),
        (half[0], half[1], -half[2]),
        (-half[0], half[1], -half[2]),
        (-half[0], -half[1], half[2]),
        (half[0], -half[1], half[2]),
        (half[0], half[1], half[2]),
        (-half[0], half[1], half[2]),
    ]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    mesh = bpy.data.meshes.new("SF_Atmosphere_mesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new("SF_Atmosphere", mesh)
    obj.location = center
    collection.objects.link(obj)
    material = bpy.data.materials.new("SF_Atmosphere_volume")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    volume = nodes.new("ShaderNodeVolumePrincipled")
    volume.inputs["Color"].default_value = hex_to_linear_rgba(preset.fog_hex)
    volume.inputs["Density"].default_value = density
    if "Anisotropy" in volume.inputs:
        volume.inputs["Anisotropy"].default_value = 0.35
    links.new(volume.outputs["Volume"], output.inputs["Volume"])
    mesh.materials.append(material)
    return obj


def _set_enum(owner: Any, attribute: str, candidates: tuple[str, ...]) -> str | None:
    for candidate in candidates:
        try:
            setattr(owner, attribute, candidate)
        except (TypeError, ValueError):
            continue
        return candidate
    return None


def _configure_color_management(scene: bpy.types.Scene, preset: MoodPreset) -> dict[str, Any]:
    view = scene.view_settings
    transform = _set_enum(view, "view_transform", ("AgX", "Filmic", "Standard"))
    look: str | None = None
    if transform == "AgX":
        look = _set_enum(view, "look", (*preset.looks, "None"))
    elif transform == "Filmic":
        look = _set_enum(view, "look", ("Filmic - Medium High Contrast", "Medium High Contrast", "None"))
    view.exposure = preset.exposure
    view.gamma = preset.gamma
    return {"view_transform": transform, "look": look, "exposure": preset.exposure, "gamma": preset.gamma}


def _configure_eevee(scene: bpy.types.Scene, volumetrics: bool, exterior: bool) -> None:
    eevee = scene.eevee
    options: dict[str, Any] = {
        "use_shadows": True,
        "use_soft_shadows": True,
        "shadow_ray_count": 2,
        "shadow_step_count": 8,
        "light_threshold": 0.02,
    }
    if volumetrics:
        options.update(
            {
                "volumetric_start": 0.5,
                "volumetric_end": 70.0 if exterior else 40.0,
                "volumetric_tile_size": "8",
                "volumetric_samples": 48,
                "use_volumetric_shadows": True,
                "volumetric_shadow_samples": 8,
                "volumetric_light_clamp": 10.0,
            }
        )
    for attribute, value in options.items():
        if not hasattr(eevee, attribute):
            continue
        try:
            setattr(eevee, attribute, value)
        except (TypeError, ValueError, AttributeError):
            continue


def apply_lighting(
    mood: str,
    time_of_day: str,
    location: LocationBuild,
    settings: dict[str, Any],
    rng: random.Random,
) -> dict[str, Any]:
    """Create the light rig, world sky, atmosphere and color grade for one shot; returns a report dict."""
    scene = bpy.context.scene
    effective_mood = mood_for_location(mood, time_of_day)
    preset = PRESETS[effective_mood]
    collection = bpy.data.collections.new("SF_Lighting")
    scene.collection.children.link(collection)
    interior = location.interior
    ceiling = location.bounds_max[2] if interior else 30.0
    light_ceiling = min(ceiling - 0.35, 6.5)
    side = preset.key_side
    jitter = rng.uniform(-0.3, 0.3)
    stage_target = STAGE_TARGET
    lights: list[str] = []

    key = _area_light(
        collection,
        "SF_Key",
        (side * (4.2 + jitter), -6.2, min(4.6, light_ceiling)),
        stage_target,
        preset.key_hex,
        preset.key_energy,
        size=4.5,
    )
    lights.append(key.name)
    fill = _area_light(
        collection,
        "SF_Fill",
        (-side * 5.0, -5.4, min(2.6, light_ceiling)),
        stage_target,
        preset.fill_hex,
        preset.key_energy * preset.fill_ratio,
        size=6.0,
        shadow=False,
    )
    lights.append(fill.name)
    rim_y = 4.4 if interior else 5.5
    rim = _area_light(
        collection,
        "SF_Rim",
        (-side * 2.2, rim_y, min(3.8, light_ceiling)),
        (0.0, -0.2, 1.45),
        preset.rim_hex,
        preset.rim_energy,
        size=2.5,
    )
    lights.append(rim.name)
    # Night interiors keep the faces lit by the key but let the room fall off, so they read as night.
    night_interior = interior and effective_mood in ("night", "suspense")
    room_fill_scale = 0.55 if night_interior else 1.0
    if interior:
        bounce = _area_light(
            collection,
            "SF_Bounce",
            (0.0, -2.0, light_ceiling),
            (0.0, -2.0, 0.0),
            preset.fill_hex,
            preset.bounce_energy * room_fill_scale,
            size=9.0,
            size_y=12.0,
            shadow=False,
        )
        lights.append(bounce.name)
        back_wash = _area_light(
            collection,
            "SF_BackWash",
            (0.0, 1.0, light_ceiling),
            (0.0, 4.6, 1.2),
            preset.key_hex,
            preset.bounce_energy * 0.9 * room_fill_scale,
            size=8.0,
            size_y=2.0,
            shadow=False,
        )
        lights.append(back_wash.name)
    else:
        sun = _sun_light(collection, preset)
        lights.append(sun.name)

    practical_scale = preset.practical_scale
    for practical in location.practical_lights:
        base_energy = float(practical.get("sf_base_energy", practical.data.energy))
        practical.data.energy = base_energy * practical_scale

    ambient_scale = (0.5 if night_interior else 0.75) if interior else 1.0
    world = _build_world(scene, preset, ambient_scale)
    volumetrics_enabled = bool(settings.get("volumetrics", True))
    fog_density = preset.fog_density
    if "fog" in location.notes:
        fog_density = max(fog_density, 0.012)
    if time_of_day == "night":
        fog_density = max(fog_density, 0.01)
    if interior:
        fog_density *= 0.8
    use_fog = (
        volumetrics_enabled
        and fog_density > 0.0
        and (effective_mood in FOG_MOODS or "fog" in location.notes or time_of_day in ("night", "dusk"))
    )
    atmosphere_name: str | None = None
    if use_fog:
        atmosphere = _add_atmosphere(collection, location, preset, fog_density)
        atmosphere_name = atmosphere.name
    _configure_eevee(scene, use_fog, not interior)
    grade = _configure_color_management(scene, preset)
    return {
        "requested_mood": mood,
        "mood": effective_mood,
        "time_of_day": time_of_day,
        "lights": lights,
        "practical_lights": [practical.name for practical in location.practical_lights],
        "world": world.name,
        "atmosphere": atmosphere_name,
        "fog_density": round(fog_density, 4) if use_fog else 0.0,
        "color_management": grade,
    }
