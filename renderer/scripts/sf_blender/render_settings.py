"""Eevee render configuration for StoryForge shots (runs inside Blender).

Every optional feature is guarded with ``hasattr`` so the module works across
Blender 4.2+ (``BLENDER_EEVEE_NEXT``) and 5.x (``BLENDER_EEVEE``).
Color management (view transform, look, exposure) belongs to ``lighting``.
"""

from __future__ import annotations

import os
from typing import Any

import bpy

PNG_COMPRESSION = 15


def eevee_engine_id() -> str:
    """Return the identifier of the Eevee engine available in this Blender build."""
    items = [item.identifier for item in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    for candidate in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        if candidate in items:
            return candidate
    raise RuntimeError(f"Eevee render engine is not available in this Blender build (engines: {items})")


def _set_if_present(target: Any, attribute: str, value: Any) -> bool:
    if target is not None and hasattr(target, attribute):
        try:
            setattr(target, attribute, value)
            return True
        except (AttributeError, TypeError, ValueError):
            return False
    return False


def configure_render(
    scene: bpy.types.Scene,
    settings: dict[str, Any],
    frame_count: int,
    frames_dir: str,
    *,
    interior: bool = True,
    frame_step: int = 1,
) -> dict[str, Any]:
    """Apply resolution, sampling, effects and PNG output settings. Returns a summary of what was enabled.

    ``frame_count`` is the length of the output timeline; ``frame_step`` > 1 renders every N-th frame of it
    (animation "on twos" when 2). The resolution is the render resolution (``render_width``/``render_height``
    when set, otherwise the output ``width``/``height``).
    """
    render = scene.render
    render.engine = eevee_engine_id()
    width = int(settings.get("render_width") or settings.get("width", 1080))
    height = int(settings.get("render_height") or settings.get("height", 1920))
    fps = int(settings.get("fps", 24))
    samples = int(settings.get("samples", 16))
    quality = str(settings.get("quality", "final"))

    render.resolution_x = width
    render.resolution_y = height
    render.resolution_percentage = 100
    render.pixel_aspect_x = 1.0
    render.pixel_aspect_y = 1.0
    render.fps = fps
    render.fps_base = 1.0
    render.film_transparent = False
    render.use_border = False
    _set_if_present(render, "use_stamp", False)
    _set_if_present(render, "use_persistent_data", True)
    _set_if_present(render, "use_simplify", False)
    _set_if_present(render, "use_lock_interface", True)
    _set_if_present(render, "use_compositing", False)
    _set_if_present(render, "use_sequencer", False)
    _set_if_present(render, "use_high_quality_normals", False)
    _set_if_present(render, "threads_mode", "AUTO")

    scene.frame_start = 1
    scene.frame_end = max(1, int(frame_count))
    scene.frame_step = max(1, int(frame_step))
    scene.frame_current = 1

    motion_blur = bool(settings.get("motion_blur", False))
    render.use_motion_blur = motion_blur
    if motion_blur:
        render.motion_blur_shutter = 0.5
        _set_if_present(render, "motion_blur_position", "CENTER")

    eevee = scene.eevee
    _set_if_present(eevee, "taa_render_samples", samples)
    _set_if_present(eevee, "taa_samples", min(samples, 16))
    _set_if_present(eevee, "use_taa_reprojection", True)
    _set_if_present(eevee, "use_shadows", True)
    _set_if_present(eevee, "shadow_ray_count", 1)
    _set_if_present(eevee, "shadow_step_count", 6 if quality == "final" else 4)
    _set_if_present(eevee, "shadow_resolution_scale", 1.0 if quality == "final" else 0.5)
    _set_if_present(eevee, "use_shadow_jitter_viewport", False)

    # Screen-space ray tracing gives contact shadows / ambient occlusion style darkening in Eevee Next.
    raytracing = _set_if_present(eevee, "use_raytracing", True)
    _set_if_present(eevee, "ray_tracing_method", "SCREEN")
    options = getattr(eevee, "ray_tracing_options", None)
    _set_if_present(options, "resolution_scale", "2" if quality == "final" else "4")
    _set_if_present(options, "use_denoise", True)
    _set_if_present(options, "trace_max_roughness", 0.5)
    _set_if_present(eevee, "use_fast_gi", True)
    _set_if_present(eevee, "fast_gi_method", "AMBIENT_OCCLUSION_ONLY")
    _set_if_present(eevee, "fast_gi_resolution", "2" if quality == "final" else "4")
    _set_if_present(eevee, "fast_gi_distance", 1.2 if interior else 2.0)
    _set_if_present(eevee, "fast_gi_ray_count", 2)
    _set_if_present(eevee, "fast_gi_step_count", 8)
    # Legacy (Blender <= 4.1) ambient occlusion / soft shadows names.
    _set_if_present(eevee, "use_gtao", True)
    _set_if_present(eevee, "gtao_distance", 1.2)
    _set_if_present(eevee, "use_soft_shadows", True)

    volumetrics = bool(settings.get("volumetrics", False))
    _set_if_present(eevee, "volumetric_tile_size", "8" if quality == "final" else "16")
    _set_if_present(eevee, "volumetric_samples", 48 if quality == "final" else 24)
    _set_if_present(eevee, "use_volumetric_shadows", volumetrics and quality == "final")
    _set_if_present(eevee, "volumetric_end", 40.0)
    _set_if_present(eevee, "bokeh_max_size", 60.0)
    _set_if_present(eevee, "use_bokeh_jittered", False)
    _set_if_present(eevee, "motion_blur_steps", 1)
    _set_if_present(eevee, "use_overscan", motion_blur)
    # Legacy bloom (Blender <= 4.1); Eevee Next relies on emissive strength instead.
    _set_if_present(eevee, "use_bloom", True)

    image = render.image_settings
    _set_if_present(image, "media_type", "IMAGE")
    image.file_format = "PNG"
    image.color_mode = "RGB"
    image.color_depth = "8"
    image.compression = PNG_COMPRESSION
    render.use_file_extension = True
    render.use_overwrite = True
    render.use_placeholder = False
    render.filepath = os.path.join(frames_dir, "frame_####")

    _disable_viewport_only_objects(scene)
    return {
        "engine": render.engine,
        "resolution": f"{width}x{height}",
        "fps": fps,
        "frame_step": scene.frame_step,
        "samples": samples,
        "motion_blur": motion_blur,
        "raytracing": raytracing,
        "volumetrics": volumetrics,
    }


def _disable_viewport_only_objects(scene: bpy.types.Scene) -> None:
    """Make sure helper geometry (empties, lattices, bounding displays) never renders."""
    for obj in scene.objects:
        if obj.type in {"EMPTY", "LATTICE", "ARMATURE"}:
            obj.hide_render = True
        if obj.type == "MESH" and obj.display_type in {"BOUNDS", "WIRE"} and not obj.hide_render:
            # Debug display types indicate helper geometry; keep it out of the final frames.
            obj.hide_render = True
