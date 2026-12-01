"""Production renderer: procedural voxel scenes rendered with Blender Eevee.

For every shot the adapter writes a self-contained job JSON, launches Blender in
the background (argv list, never a shell), streams ``SF_PROGRESS`` lines to the
progress callback, encodes the PNG frames to a video-only H.264 MP4 with the
exact frame count, keeps three representative frames and writes the render
report and cache stamp.

Render modes (``RenderSettings``): Blender renders at ``frame_width x frame_height``
(720x1280 in the default fast final mode) and at ``rendered_fps`` (12 by default:
every other frame of the 24 fps timeline, "animated on twos"). The shot clip is
always encoded at the OUTPUT fps: each rendered frame is duplicated ``frame_step``
times with FFmpeg's ``fps`` filter (no interpolation), so the clip has exactly
``round(duration * fps)`` frames and downstream concatenation, A/V sync and QA
are identical in every mode. Upscaling to the output size happens once, in the
final composition, before captions are burned in.
"""

from __future__ import annotations

import collections
import hashlib
import os
import re
import subprocess
import threading
import time
from pathlib import Path

from storyforge.config import find_blender
from storyforge.credentials import project_root, sanitize
from storyforge.models.blocking import FACING_ROTATIONS, STAGE_POSITIONS, rotation_toward
from storyforge.models.enums import Facing, Quality
from storyforge.models.specs import ActorActionSpec, RenderSettings, ShotSpec, Transform
from storyforge.pipeline.camera_planner import plan_camera
from storyforge.pipeline.overlay_ledger import align_change_timing
from storyforge.renderers.base import (
    ProgressCallback,
    Renderer,
    RendererError,
    RendererStatus,
    ShotRenderJob,
    ShotRenderReport,
    ShotRenderResult,
)

# Must match ``RENDERER_VERSION`` in renderer/scripts/sf_blender/common.py.
VOXEL_RENDERER_VERSION = "1.0.0"
MIN_BLENDER_VERSION = (4, 2)
PROGRESS_PATTERN = re.compile(r"^SF_PROGRESS\s+(\d+)\s+(\d+)\s*$")
ERROR_PATTERN = re.compile(r"^SF_ERROR\s+(.*)$")
VERSION_PATTERN = re.compile(r"Blender\s+(\d+)\.(\d+)(?:\.(\d+))?")
OUTPUT_TAIL_LINES = 40
BASE_TIMEOUT_S = 240.0
SECONDS_PER_FRAME_BUDGET = {Quality.FINAL: 20.0, Quality.PREVIEW: 10.0}


def shot_encode_filter(settings: RenderSettings) -> str:
    """Video filter for a shot clip: duplicate rendered frames up to the output fps, keep the render size.

    ``fps=<output>:round=down`` repeats each rendered frame ``frame_step`` times (frame k of the clip shows
    rendered frame ``k // frame_step``), so motion stays on the 24 fps timeline without interpolation.
    """
    filters = []
    if settings.frame_step > 1:
        filters.append(f"fps={settings.fps}:round=down")
    filters.append(f"scale={settings.frame_width}:{settings.frame_height}:flags=lanczos")
    filters.append("format=yuv420p")
    return ",".join(filters)


def render_script_path() -> Path:
    return project_root() / "renderer" / "scripts" / "render_project.py"


def _blender_environment() -> dict[str, str]:
    """Environment for Blender: drop variables that would leak the venv into Blender's bundled Python."""
    environment = dict(os.environ)
    for name in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "VIRTUAL_ENV"):
        environment.pop(name, None)
    environment["PYTHONNOUSERSITE"] = "1"
    environment["PYTHONUNBUFFERED"] = "1"
    return environment


def _stage_transform(action: ActorActionSpec, position_xy: tuple[float, float], subject_xy: tuple[float, float] | None):
    if action.facing == Facing.TOWARD_SUBJECT and subject_xy is not None and subject_xy != position_xy:
        rotation = rotation_toward(position_xy, subject_xy)
    else:
        rotation = FACING_ROTATIONS.get(action.facing, 0.0)
    return Transform(x=position_xy[0], y=position_xy[1], rotation_deg=rotation)


def resolve_shot_blocking(job: ShotRenderJob) -> ShotSpec:
    """Return the shot with every actor transform and camera transform filled in deterministically.

    The planner normally provides all of these; this guarantees Blender never has to guess.
    """
    shot = job.shot
    subject_id = shot.camera.subject_actor_id or (shot.actor_ids[0] if shot.actor_ids else None)
    subject_action = next((action for action in shot.actions if action.actor_id == subject_id), None)
    subject_xy = None
    if subject_action is not None:
        subject_xy = (
            (subject_action.start.x, subject_action.start.y)
            if subject_action.start is not None
            else STAGE_POSITIONS[subject_action.position]
        )
    actions: list[ActorActionSpec] = []
    changed = False
    for action in shot.actions:
        start = action.start
        end = action.end
        if start is None:
            start = _stage_transform(action, STAGE_POSITIONS[action.position], subject_xy)
            changed = True
        if end is None:
            if action.end_position is not None:
                end_xy = STAGE_POSITIONS[action.end_position]
                rotation = (
                    rotation_toward((start.x, start.y), end_xy) if (start.x, start.y) != end_xy else start.rotation_deg
                )
                end = Transform(x=end_xy[0], y=end_xy[1], z=start.z, rotation_deg=rotation)
            else:
                end = start
            changed = True
        actions.append(action.model_copy(update={"start": start, "end": end}))
    if changed:
        shot = shot.model_copy(update={"actions": actions})
    if shot.camera.start is None or shot.camera.end is None:
        transforms = {action.actor_id: (action.start, action.end) for action in shot.actions}
        characters = {character.id: character for character in job.characters}
        start_camera, end_camera = plan_camera(  # type: ignore[arg-type]
            shot, transforms, characters, job.location.kind.value
        )
        camera = shot.camera.model_copy(
            update={"start": shot.camera.start or start_camera, "end": shot.camera.end or end_camera}
        )
        shot = shot.model_copy(update={"camera": camera})
    # Idempotent: a changing number shows its end value by the time a caption naming it appears.
    shot = align_change_timing(shot)
    return ShotSpec.model_validate(shot.model_dump(mode="json"))


def renderer_source_digest() -> str:
    """sha256 over every Blender-side renderer script, so editing the renderer invalidates cached shots."""
    digest = hashlib.sha256()
    scripts_dir = render_script_path().parent
    for path in sorted(scripts_dir.rglob("*.py")):
        if "__pycache__" in path.parts or path.name.startswith("dev_"):
            continue
        digest.update(path.relative_to(scripts_dir).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


class VoxelBlenderRenderer(Renderer):
    name = "voxel"
    version = VOXEL_RENDERER_VERSION
    production = True

    def __init__(self, blender_path: str | None = None) -> None:
        self.blender_path = blender_path or find_blender()
        self._source_digest: str | None = None

    def cache_key(self, job: ShotRenderJob) -> str:
        """Base cache key (shot, assets, settings, version) combined with the renderer script digest."""
        if self._source_digest is None:
            self._source_digest = renderer_source_digest()
        combined = f"{super().cache_key(job)}:{self._source_digest}"
        return hashlib.sha256(combined.encode("utf-8")).hexdigest()

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def status(self) -> RendererStatus:
        if not self.blender_path or not Path(self.blender_path).exists():
            return RendererStatus(
                name=self.name,
                available=False,
                version=self.version,
                detail="Blender not found. Install Blender 4.2+ or set BLENDER_PATH.",
            )
        if not render_script_path().is_file():
            return RendererStatus(
                name=self.name,
                available=False,
                version=self.version,
                detail="renderer/scripts/render_project.py missing",
            )
        try:
            completed = subprocess.run(
                [self.blender_path, "--background", "--factory-startup", "--version"],
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
                stdin=subprocess.DEVNULL,
                env=_blender_environment(),
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            return RendererStatus(
                name=self.name,
                available=False,
                version=self.version,
                detail=sanitize(f"Blender failed to start: {error}"),
            )
        match = VERSION_PATTERN.search(completed.stdout or "")
        if match is None:
            return RendererStatus(
                name=self.name, available=False, version=self.version, detail="could not read the Blender version"
            )
        major, minor = int(match.group(1)), int(match.group(2))
        blender_version = ".".join(part for part in match.groups() if part is not None)
        if (major, minor) < MIN_BLENDER_VERSION:
            return RendererStatus(
                name=self.name,
                available=False,
                version=self.version,
                detail=f"Blender {blender_version} is too old; 4.2 or newer is required",
            )
        return RendererStatus(
            name=self.name,
            available=True,
            version=self.version,
            detail=f"Blender {blender_version} at {self.blender_path}",
        )

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def render_shot(self, job: ShotRenderJob, on_progress: ProgressCallback | None = None) -> ShotRenderResult:
        cached = self.cached_result(job)
        if cached is not None:
            if on_progress is not None:
                on_progress(cached.frame_count, cached.frame_count)
            return cached
        if not self.blender_path or not Path(self.blender_path).exists():
            raise RendererError("Blender was not found. Install Blender 4.2+ or set BLENDER_PATH.")

        started = time.perf_counter()
        output_path = Path(job.output_path)
        report_path = Path(job.report_path)
        frames_dir = Path(job.frames_dir)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        frames_dir.mkdir(parents=True, exist_ok=True)
        for stale in frames_dir.glob("frame_*.png"):
            stale.unlink()

        frame_count = job.frame_count()
        rendered_count = job.rendered_frame_count()
        job_file = self._write_job_file(job)
        self._run_blender(job, job_file, rendered_count, on_progress)

        frames = sorted(frames_dir.glob("frame_*.png"))
        if len(frames) != rendered_count:
            raise RendererError(f"{job.shot.id}: Blender produced {len(frames)} of {rendered_count} frames")
        self._encode(job, frames_dir, output_path, frame_count)
        keyframes = self._keep_keyframes(frames)

        try:
            report = ShotRenderReport.model_validate_json(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise RendererError(sanitize(f"{job.shot.id}: render report is missing or invalid: {error}")) from None
        render_time_s = round(time.perf_counter() - started, 3)
        settings = job.settings
        report = report.model_copy(
            update={
                "keyframes": [str(path) for path in keyframes],
                "render_time_s": render_time_s,
                "frame_count": frame_count,
                "fps": settings.fps,
                "width": settings.frame_width,
                "height": settings.frame_height,
                "rendered_frames": rendered_count,
                "rendered_fps": settings.rendered_fps,
                "samples": settings.samples,
                "motion_blur": settings.motion_blur,
            }
        )
        report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

        result = ShotRenderResult(
            shot_id=job.shot.id,
            video_path=str(output_path),
            report_path=str(report_path),
            frame_count=frame_count,
            duration_s=round(frame_count / job.settings.fps, 4),
            render_time_s=render_time_s,
            cached=False,
            cache_key=self.cache_key(job),
            keyframes=[str(path) for path in keyframes],
        )
        self.write_cache_stamp(job, result)
        return result

    def _write_job_file(self, job: ShotRenderJob) -> Path:
        jobs_dir = Path(job.output_path).parent / "jobs"
        jobs_dir.mkdir(parents=True, exist_ok=True)
        resolved = job.model_copy(update={"shot": resolve_shot_blocking(job)})
        job_file = jobs_dir / f"{job.shot.id}.json"
        job_file.write_text(resolved.model_dump_json(indent=2), encoding="utf-8")
        return job_file

    def _timeout_for(self, job: ShotRenderJob, frame_count: int) -> float:
        settings = job.settings
        budget = SECONDS_PER_FRAME_BUDGET.get(settings.quality, 20.0)
        scale = (settings.frame_width * settings.frame_height) / (1080 * 1920)
        samples = max(0.5, settings.samples / 32.0)
        return BASE_TIMEOUT_S + frame_count * budget * max(0.4, scale) * samples

    def _run_blender(
        self, job: ShotRenderJob, job_file: Path, frame_count: int, on_progress: ProgressCallback | None
    ) -> None:
        argv = [
            str(self.blender_path),
            "--background",
            "--factory-startup",
            "--python",
            str(render_script_path()),
            "--",
            "--job",
            str(job_file),
        ]
        timeout_s = self._timeout_for(job, frame_count)
        tail: collections.deque[str] = collections.deque(maxlen=OUTPUT_TAIL_LINES)
        errors: list[str] = []
        try:
            process = subprocess.Popen(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                env=_blender_environment(),
                cwd=str(project_root()),
            )
        except OSError as error:
            raise RendererError(sanitize(f"could not start Blender: {error}")) from None
        timed_out = threading.Event()

        def kill_on_timeout() -> None:
            timed_out.set()
            process.kill()

        watchdog = threading.Timer(timeout_s, kill_on_timeout)
        watchdog.daemon = True
        watchdog.start()
        try:
            assert process.stdout is not None
            for raw_line in process.stdout:
                line = raw_line.rstrip()
                if not line:
                    continue
                progress = PROGRESS_PATTERN.match(line)
                if progress is not None:
                    if on_progress is not None:
                        on_progress(min(int(progress.group(1)), frame_count), frame_count)
                    continue
                error = ERROR_PATTERN.match(line)
                if error is not None:
                    errors.append(error.group(1))
                if not line.startswith("Fra:"):
                    tail.append(line)
            return_code = process.wait()
        finally:
            watchdog.cancel()
            if process.poll() is None:
                process.kill()
                process.wait()
        if timed_out.is_set():
            raise RendererError(f"{job.shot.id}: Blender timed out after {timeout_s:.0f}s")
        if return_code != 0:
            detail = errors[-1] if errors else "\n".join(list(tail)[-12:])
            raise RendererError(sanitize(f"{job.shot.id}: Blender failed (exit {return_code}): {detail}"))

    def _encode(self, job: ShotRenderJob, frames_dir: Path, output_path: Path, frame_count: int) -> None:
        from storyforge.video.ffmpeg import MediaError, run_ffmpeg
        from storyforge.video.probe import count_video_frames

        fps = str(job.settings.fps)
        args = [
            "-framerate",
            str(job.settings.rendered_fps),
            "-start_number",
            "1",
            "-i",
            str(frames_dir / "frame_%04d.png"),
            "-frames:v",
            str(frame_count),
            "-vf",
            shot_encode_filter(job.settings),
            "-c:v",
            "libx264",
            "-profile:v",
            "high",
            "-preset",
            "medium",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-r",
            fps,
            "-an",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        try:
            run_ffmpeg(args, timeout_s=max(120.0, frame_count * 2.0))
            encoded = count_video_frames(output_path)
        except MediaError as error:
            raise RendererError(sanitize(f"{job.shot.id}: encoding failed: {error}")) from None
        if encoded != frame_count:
            raise RendererError(f"{job.shot.id}: encoded {encoded} frames, expected {frame_count}")

    @staticmethod
    def _keep_keyframes(frames: list[Path]) -> list[Path]:
        """Keep first, middle and last frames (original names); delete the rest to save disk."""
        if not frames:
            return []
        keep_indices = sorted({0, (len(frames) - 1) // 2, len(frames) - 1})
        keep = [frames[index] for index in keep_indices]
        keep_set = set(keep)
        for frame in frames:
            if frame not in keep_set:
                frame.unlink(missing_ok=True)
        return keep
