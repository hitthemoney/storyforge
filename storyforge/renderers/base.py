"""Renderer adapter interface.

Implementations:
    * ``VoxelBlenderRenderer`` (``voxel``): production renderer driving Blender Eevee.
    * ``StubRenderer`` (``stub``): tests only; produces simple synthetic clips via FFmpeg.

Future engines (for example a ``RobloxRenderer`` that drives Roblox Studio through
its Open Cloud / plugin APIs) implement this same interface. See
``docs/engine-decision.md``. No Roblox renderer ships with StoryForge.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path

from pydantic import Field

from storyforge.models.enums import StoryMood
from storyforge.models.specs import CharacterSpec, LocationSpec, RenderSettings, ShotSpec, StrictModel

ProgressCallback = Callable[[int, int], None]
"""Called with (frames_done, frames_total) while a shot renders."""


class ShotRenderJob(StrictModel):
    """Everything needed to render one shot in isolation. Serialized to JSON for Blender."""

    job_id: str
    shot: ShotSpec
    characters: list[CharacterSpec] = Field(description="Only the characters that appear in this shot.")
    location: LocationSpec
    settings: RenderSettings
    seed: int
    story_mood: StoryMood
    is_final_shot: bool = False
    frames_dir: str = Field(description="Directory where frames are written (absolute path).")
    output_path: str = Field(description="Shot MP4 to produce (absolute path, video only).")
    report_path: str = Field(description="JSON render report written by the renderer (absolute path).")

    def frame_count(self) -> int:
        """Frames in the shot clip (output fps): ``round(duration * fps)``."""
        return self.settings.output_frames(self.shot.duration_s)

    def rendered_frame_count(self) -> int:
        """Frames Blender renders (``ceil(frame_count / frame_step)``; equal to ``frame_count`` at full fps)."""
        return self.settings.rendered_frames(self.shot.duration_s)


class ActorScreenBox(StrictModel):
    actor_id: str
    frame: int
    # Normalized [0, 1] image coordinates with origin top-left.
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    visible: bool = True


class ShotRenderReport(StrictModel):
    """Written by the renderer next to each shot; consumed by QA."""

    shot_id: str
    renderer: str
    renderer_version: str
    frame_count: int = Field(description="Frames in the encoded shot clip (output fps).")
    fps: int = Field(description="Frame rate of the encoded shot clip (output fps).")
    width: int = Field(description="Rendered (and stored) frame width.")
    height: int = Field(description="Rendered (and stored) frame height.")
    render_time_s: float
    rendered_frames: int = Field(0, description="Frames Blender rendered (0 = same as frame_count).")
    rendered_fps: int = Field(0, description="Frame rate Blender rendered at (0 = same as fps).")
    samples: int = 0
    motion_blur: bool | None = None
    actor_boxes: list[ActorScreenBox] = Field(default_factory=list)
    character_colors: dict[str, dict[str, str]] = Field(
        default_factory=dict,
        description="actor_id -> {part: hex color} exactly as applied to materials.",
    )
    missing_materials: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    keyframes: list[str] = Field(default_factory=list, description="Representative frame image paths.")


class ShotRenderResult(StrictModel):
    shot_id: str
    video_path: str
    report_path: str
    frame_count: int
    duration_s: float
    render_time_s: float
    cached: bool = False
    cache_key: str
    keyframes: list[str] = Field(default_factory=list)


class RendererStatus(StrictModel):
    name: str
    available: bool
    version: str
    detail: str = ""


class RendererError(RuntimeError):
    """Raised when a shot cannot be rendered. Messages must be sanitized."""


class Renderer(ABC):
    name: str = "base"
    version: str = "0"
    production: bool = False

    @abstractmethod
    def status(self) -> RendererStatus:
        """Report availability without side effects."""

    @abstractmethod
    def render_shot(self, job: ShotRenderJob, on_progress: ProgressCallback | None = None) -> ShotRenderResult:
        """Render one complete shot to ``job.output_path`` and write ``job.report_path``."""

    def cache_key(self, job: ShotRenderJob) -> str:
        """Hash of the validated shot, its assets, quality settings and renderer version.

        The settings dump already contains every render parameter; the resolved render resolution, rendered
        fps, samples and motion blur are added explicitly so switching between fast / native / full-fps modes
        can never reuse a shot rendered in another mode.
        """
        settings = job.settings
        payload = {
            "renderer": self.name,
            "renderer_version": self.version,
            "shot": job.shot.model_dump(mode="json"),
            "characters": [character.model_dump(mode="json") for character in job.characters],
            "location": job.location.model_dump(mode="json"),
            "settings": settings.model_dump(mode="json"),
            "render_mode": {
                "render_resolution": settings.render_resolution(),
                "output_resolution": settings.output_resolution(),
                "rendered_fps": settings.rendered_fps,
                "output_fps": settings.fps,
                "samples": settings.samples,
                "motion_blur": settings.motion_blur,
            },
            "seed": job.seed,
            "story_mood": job.story_mood.value,
            "is_final_shot": job.is_final_shot,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def cached_result(self, job: ShotRenderJob) -> ShotRenderResult | None:
        """Return a cached result when the shot MP4 and a matching cache stamp exist."""
        output = Path(job.output_path)
        stamp = output.with_suffix(".cache.json")
        if not output.exists() or not stamp.exists():
            return None
        try:
            data = json.loads(stamp.read_text(encoding="utf-8"))
            result = ShotRenderResult.model_validate(data)
        except (ValueError, OSError):
            return None
        if result.cache_key != self.cache_key(job) or not Path(result.report_path).exists():
            return None
        return result.model_copy(update={"cached": True})

    def write_cache_stamp(self, job: ShotRenderJob, result: ShotRenderResult) -> None:
        stamp = Path(job.output_path).with_suffix(".cache.json")
        stamp.write_text(result.model_dump_json(indent=2), encoding="utf-8")


def get_renderer(name: str) -> Renderer:
    """Factory used by the CLI and pipeline."""
    if name == "voxel":
        from storyforge.renderers.voxel_blender import VoxelBlenderRenderer

        return VoxelBlenderRenderer()
    if name == "stub":
        from storyforge.renderers.stub import StubRenderer

        return StubRenderer()
    raise ValueError(f"unknown renderer {name!r}; supported renderers: voxel, stub")
