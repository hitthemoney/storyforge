"""Synthetic FFmpeg renderer used only by the test suite.

The stub produces a real H.264 clip with the exact frame count of the shot: a
background color derived from the location and lighting mood, a floor band and
one moving box per actor in that character's shirt color (with a head box in
the skin color). It writes the same report, keyframes and cache stamp as the
production renderer so the rest of the pipeline is exercised end to end.

It refuses to run outside ``STORYFORGE_TESTING=1`` so production runs can never
silently fall back to it.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

from storyforge.config import find_tool, testing_mode
from storyforge.credentials import sanitize
from storyforge.models.blocking import STAGE_POSITIONS, character_height
from storyforge.models.enums import LightingMood, LocationKind
from storyforge.models.specs import ActorActionSpec, CharacterSpec, Transform
from storyforge.renderers.base import (
    ActorScreenBox,
    ProgressCallback,
    Renderer,
    RendererError,
    RendererStatus,
    ShotRenderJob,
    ShotRenderReport,
    ShotRenderResult,
)

STUB_RENDERER_VERSION = "1.0.0"

LOCATION_BASE_COLORS: dict[LocationKind, tuple[int, int, int]] = {
    LocationKind.CLASSROOM: (150, 170, 120),
    LocationKind.BEDROOM: (170, 140, 160),
    LocationKind.TOWN_STREET: (120, 140, 170),
    LocationKind.FOREST: (90, 150, 100),
    LocationKind.TOWN_PLAZA: (170, 160, 120),
    LocationKind.STORE: (180, 150, 110),
    LocationKind.HOSPITAL: (160, 185, 190),
    LocationKind.CUSTOM_ROOM: (140, 130, 170),
}

LIGHTING_FACTORS: dict[LightingMood, float] = {
    LightingMood.WARM_DAY: 1.1,
    LightingMood.COOL_DAY: 1.0,
    LightingMood.GOLDEN_HOUR: 1.05,
    LightingMood.NIGHT: 0.7,
    LightingMood.SUSPENSE: 0.75,
    LightingMood.DRAMATIC: 0.85,
    LightingMood.DREAMY: 1.15,
    LightingMood.CLINICAL: 1.2,
}

BOX_WIDTH_FRACTION = 0.13
FLOOR_TOP_FRACTION = 0.72


def _hex_from_rgb(red: int, green: int, blue: int) -> str:
    return f"{max(0, min(255, red)):02x}{max(0, min(255, green)):02x}{max(0, min(255, blue)):02x}"


def background_color(job: ShotRenderJob) -> str:
    """Background hex (without '#') derived from the location kind/color and the lighting mood."""
    if job.location.wall_color:
        value = job.location.wall_color.lstrip("#")
        base = (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))
    else:
        base = LOCATION_BASE_COLORS[job.location.kind]
    factor = LIGHTING_FACTORS.get(job.shot.lighting_mood, 1.0)
    # Keep the stub well above black-frame thresholds even for night scenes.
    channels = [max(60, int(channel * factor)) for channel in base]
    return _hex_from_rgb(*channels)


def floor_color(job: ShotRenderJob) -> str:
    if job.location.floor_color:
        return job.location.floor_color.lstrip("#")
    red, green, blue = LOCATION_BASE_COLORS[job.location.kind]
    return _hex_from_rgb(int(red * 0.6) + 20, int(green * 0.6) + 20, int(blue * 0.6) + 20)


def _action_transforms(action: ActorActionSpec) -> tuple[Transform, Transform]:
    if action.start is not None:
        start = action.start
    else:
        x, y = STAGE_POSITIONS[action.position]
        start = Transform(x=x, y=y)
    if action.end is not None:
        end = action.end
    elif action.end_position is not None:
        x, y = STAGE_POSITIONS[action.end_position]
        end = Transform(x=x, y=y)
    else:
        end = start
    return start, end


def _screen_x(world_x: float) -> float:
    """Normalized horizontal box center for a world x (stage spans roughly -3.5..3.5)."""
    return max(0.1, min(0.9, 0.5 + world_x / 8.0))


def _box_geometry(character: CharacterSpec, transform: Transform) -> tuple[float, float, float, float]:
    """Normalized (x_min, y_min, x_max, y_max) for a character at a transform."""
    depth_scale = max(0.6, min(1.3, 1.0 - transform.y * 0.12))
    height_fraction = 0.34 * (character_height(character) / 1.9) * depth_scale
    width_fraction = BOX_WIDTH_FRACTION * depth_scale * character.proportions.width
    center_x = _screen_x(transform.x)
    bottom = max(0.4, min(0.95, FLOOR_TOP_FRACTION + 0.08 - transform.y * 0.03))
    top = max(0.02, bottom - height_fraction)
    return (
        round(max(0.0, center_x - width_fraction / 2.0), 4),
        round(top, 4),
        round(min(1.0, center_x + width_fraction / 2.0), 4),
        round(bottom, 4),
    )


def _interpolate(
    start: tuple[float, float, float, float], end: tuple[float, float, float, float], fraction: float
) -> tuple[float, float, float, float]:
    return tuple(round(a + (b - a) * fraction, 4) for a, b in zip(start, end, strict=True))  # type: ignore[return-value]


def character_colors(character: CharacterSpec) -> dict[str, str]:
    colors = {
        "skin": character.skin_color.lower(),
        "shirt": character.clothing.shirt.lower(),
        "pants": character.clothing.pants.lower(),
        "shoes": character.clothing.shoes.lower(),
        "hair": character.hair.color.lower(),
    }
    if character.clothing.jacket:
        colors["jacket"] = character.clothing.jacket.lower()
    if character.clothing.accent:
        colors["accent"] = character.clothing.accent.lower()
    return colors


class StubRenderer(Renderer):
    name = "stub"
    version = STUB_RENDERER_VERSION
    production = False

    def __init__(self, ffmpeg_path: str | None = None) -> None:
        self.ffmpeg_path = ffmpeg_path or find_tool("ffmpeg")

    def status(self) -> RendererStatus:
        if not testing_mode():
            return RendererStatus(
                name=self.name,
                available=False,
                version=self.version,
                detail="the stub renderer is for tests only (set STORYFORGE_TESTING=1)",
            )
        if not self.ffmpeg_path:
            return RendererStatus(name=self.name, available=False, version=self.version, detail="ffmpeg not found")
        return RendererStatus(name=self.name, available=True, version=self.version, detail="synthetic FFmpeg clips")

    # ------------------------------------------------------------------
    def _filter_graph(self, job: ShotRenderJob) -> tuple[str, list[ActorScreenBox], dict[str, dict[str, str]]]:
        # Clips are stored at the render resolution (like the voxel renderer); compose upscales them.
        width = job.settings.frame_width
        height = job.settings.frame_height
        duration = max(job.shot.duration_s, 1.0 / job.settings.fps)
        frame_count = job.frame_count()
        characters = {character.id: character for character in job.characters}
        filters: list[str] = [
            f"drawbox=x=0:y={int(height * FLOOR_TOP_FRACTION)}:w={width}:h={height}:color=0x{floor_color(job)}@1:t=fill"
        ]
        boxes: list[ActorScreenBox] = []
        colors: dict[str, dict[str, str]] = {}
        sample_frames = sorted({0, frame_count // 2, frame_count - 1})
        for action in job.shot.actions:
            character = characters.get(action.actor_id)
            if character is None:
                raise RendererError(f"{job.shot.id}: no character spec for actor {action.actor_id}")
            colors[character.id] = character_colors(character)
            start_transform, end_transform = _action_transforms(action)
            start_box = _box_geometry(character, start_transform)
            end_box = _box_geometry(character, end_transform)
            box_w = int((start_box[2] - start_box[0]) * width)
            box_h = int((start_box[3] - start_box[1]) * height)
            x0 = int(start_box[0] * width)
            x1 = int(end_box[0] * width)
            y0 = int(start_box[1] * height)
            y1 = int(end_box[1] * height)
            # Gentle bob keeps even stationary actors moving (no frozen-frame false positives).
            bob = max(1, int(height * 0.006))
            x_expr = f"{x0}+({x1 - x0})*min(t/{duration:.4f}\\,1)"
            y_expr = f"{y0}+({y1 - y0})*min(t/{duration:.4f}\\,1)+{bob}*sin(6.2832*t*1.5)"
            filters.append(
                f"drawbox=x='{x_expr}':y='{y_expr}':w={box_w}:h={box_h}"
                f":color=0x{character.clothing.shirt.lstrip('#')}@1:t=fill"
            )
            head_size = max(2, int(box_w * 0.7))
            head_x = f"{x0}+({x1 - x0})*min(t/{duration:.4f}\\,1)+{(box_w - head_size) // 2}"
            head_y = f"{y_expr}-{head_size}"
            filters.append(
                f"drawbox=x='{head_x}':y='{head_y}':w={head_size}:h={head_size}"
                f":color=0x{character.skin_color.lstrip('#')}@1:t=fill"
            )
            for frame in sample_frames:
                fraction = min(1.0, (frame / job.settings.fps) / duration)
                x_min, y_min, x_max, y_max = _interpolate(start_box, end_box, fraction)
                head_fraction = head_size / height
                boxes.append(
                    ActorScreenBox(
                        actor_id=character.id,
                        frame=frame,
                        x_min=x_min,
                        y_min=round(max(0.0, y_min - head_fraction), 4),
                        x_max=x_max,
                        y_max=y_max,
                        visible=True,
                    )
                )
        for overlay_index, overlay in enumerate(job.shot.overlays):
            marker = max(4, int(width * 0.05))
            marker_x = int(width * (0.2 + 0.15 * (overlay_index % 5)))
            marker_y = int(height * 0.18)
            filters.append(
                f"drawbox=x={marker_x}:y='{marker_y}+{marker // 2}*sin(6.2832*t)':w={marker}:h={marker}"
                f":color=0x{overlay.color.lstrip('#')}@1:t=fill"
            )
        # A slowly sweeping light band gives every frame unique content.
        band_width = max(2, width // 24)
        filters.append(
            f"drawbox=x='mod(t*{max(1, width // 3)}\\,{width})':y=0:w={band_width}:h={int(height * 0.05)}"
            f":color=white@0.35:t=fill"
        )
        # A gentle frame-wide brightness drift: every frame differs from its neighbours, so QA's
        # freeze detection exercises real motion rather than flagging the synthetic clip as frozen.
        filters.append("eq=brightness='0.05*sin(6.2832*t*0.45)':eval=frame")
        filters.append("format=yuv420p")
        return ",".join(filters), boxes, colors

    def _run(self, argv: list[str], timeout_s: float = 300.0) -> None:
        try:
            completed = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, check=False)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RendererError(sanitize(f"stub renderer could not run ffmpeg: {error}")) from error
        if completed.returncode != 0:
            tail = "\n".join(completed.stderr.strip().splitlines()[-8:])
            raise RendererError(sanitize(f"stub renderer ffmpeg failed ({completed.returncode}): {tail}"))

    def _extract_keyframes(self, job: ShotRenderJob, frame_count: int) -> list[str]:
        frames_dir = Path(job.frames_dir)
        frames_dir.mkdir(parents=True, exist_ok=True)
        for stale in frames_dir.glob("*.png"):
            stale.unlink()
        keyframes: list[str] = []
        labels = (("first", 0), ("middle", frame_count // 2), ("last", frame_count - 1))
        for label, frame in labels:
            target = frames_dir / f"{job.shot.id}_{label}_{frame:04d}.png"
            assert self.ffmpeg_path is not None
            self._run(
                [
                    self.ffmpeg_path,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    job.output_path,
                    "-vf",
                    f"select=eq(n\\,{frame})",
                    "-frames:v",
                    "1",
                    "-fps_mode",
                    "passthrough",
                    str(target),
                ]
            )
            if not target.exists():
                raise RendererError(f"{job.shot.id}: keyframe {frame} was not produced")
            keyframes.append(str(target))
        return keyframes

    def render_shot(self, job: ShotRenderJob, on_progress: ProgressCallback | None = None) -> ShotRenderResult:
        if not testing_mode():
            raise RendererError("the stub renderer is for tests only; production runs require the voxel renderer")
        cached = self.cached_result(job)
        if cached is not None:
            if on_progress is not None:
                on_progress(cached.frame_count, cached.frame_count)
            return cached
        if not self.ffmpeg_path:
            raise RendererError("ffmpeg not found; the stub renderer needs ffmpeg")
        started = time.monotonic()
        output = Path(job.output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        Path(job.report_path).parent.mkdir(parents=True, exist_ok=True)
        frame_count = job.frame_count()
        fps = job.settings.fps
        if on_progress is not None:
            on_progress(0, frame_count)
        graph, boxes, colors = self._filter_graph(job)
        temp_output = output.with_name(f".{output.stem}.partial.mp4")
        self._run(
            [
                self.ffmpeg_path,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"color=c=0x{background_color(job)}:s={job.settings.frame_width}x{job.settings.frame_height}:r={fps}",
                "-vf",
                graph,
                "-frames:v",
                str(frame_count),
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-r",
                str(fps),
                "-threads",
                "1",
                "-map_metadata",
                "-1",
                "-fflags",
                "+bitexact",
                "-flags:v",
                "+bitexact",
                "-movflags",
                "+faststart",
                str(temp_output),
            ]
        )
        temp_output.replace(output)
        if on_progress is not None:
            on_progress(frame_count, frame_count)
        keyframes = self._extract_keyframes(job, frame_count)
        render_time = round(time.monotonic() - started, 3)
        report = ShotRenderReport(
            shot_id=job.shot.id,
            renderer=self.name,
            renderer_version=self.version,
            frame_count=frame_count,
            fps=fps,
            width=job.settings.frame_width,
            height=job.settings.frame_height,
            render_time_s=render_time,
            rendered_frames=job.rendered_frame_count(),
            rendered_fps=job.settings.rendered_fps,
            samples=job.settings.samples,
            motion_blur=job.settings.motion_blur,
            actor_boxes=boxes,
            character_colors=colors,
            missing_materials=[],
            warnings=[],
            keyframes=keyframes,
        )
        Path(job.report_path).write_text(report.model_dump_json(indent=2), encoding="utf-8")
        result = ShotRenderResult(
            shot_id=job.shot.id,
            video_path=str(output),
            report_path=job.report_path,
            frame_count=frame_count,
            duration_s=round(frame_count / fps, 4),
            render_time_s=render_time,
            cached=False,
            cache_key=self.cache_key(job),
            keyframes=keyframes,
        )
        self.write_cache_stamp(job, result)
        return result


__all__ = ["StubRenderer", "background_color", "character_colors"]
