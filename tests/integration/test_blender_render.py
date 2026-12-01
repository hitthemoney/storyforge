"""Voxel Blender renderer tests: adapter behavior (no Blender needed) and a real low-resolution render."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from storyforge.config import find_blender
from storyforge.models.enums import (
    AnimationClip,
    CameraPreset,
    CharacterRole,
    Expression,
    FaceStyle,
    Facing,
    HairStyle,
    LightingMood,
    LocationKind,
    OverlayAnimation,
    OverlayKind,
    Quality,
    StagePosition,
    StoryMood,
)
from storyforge.models.specs import (
    ActorActionSpec,
    BodyProportions,
    CameraSpec,
    CharacterSpec,
    ClothingPalette,
    HairSpec,
    LocationSpec,
    OverlaySpec,
    RenderSettings,
    ShotSpec,
)
from storyforge.renderers.base import RendererError, ShotRenderJob, ShotRenderReport
from storyforge.renderers.voxel_blender import (
    VOXEL_RENDERER_VERSION,
    VoxelBlenderRenderer,
    render_script_path,
    resolve_shot_blocking,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BLENDER = find_blender()
requires_blender = pytest.mark.skipif(BLENDER is None, reason="Blender is not installed")


def character(actor_id: str, role: CharacterRole, shirt: str) -> CharacterSpec:
    return CharacterSpec(
        id=actor_id,
        name=actor_id.title(),
        role=role,
        description="Test character.",
        proportions=BodyProportions(),
        skin_color="#d9a066",
        clothing=ClothingPalette(shirt=shirt, pants="#2d3142", shoes="#222222"),
        hair=HairSpec(style=HairStyle.SHORT, color="#3b2314"),
        face_style=FaceStyle.ROUND_EYES,
    )


def make_job(tmp_path: Path, *, duration_s: float = 1.5, with_transforms: bool = False) -> ShotRenderJob:
    actions = [
        ActorActionSpec(
            actor_id="ada",
            clip=AnimationClip.IDLE,
            expression=Expression.WORRIED,
            position=StagePosition.LEFT,
            facing=Facing.CAMERA,
        ),
        ActorActionSpec(
            actor_id="ben",
            clip=AnimationClip.POINT,
            expression=Expression.ANGRY,
            position=StagePosition.RIGHT,
            facing=Facing.TOWARD_SUBJECT,
        ),
    ]
    shot = ShotSpec(
        id="shot_01",
        sequence=1,
        beat="hook",
        description="Two classmates; a number floats above one.",
        duration_s=duration_s,
        location_id="room",
        actor_ids=["ada", "ben"],
        actions=actions,
        camera=CameraSpec(preset=CameraPreset.STATIC_MEDIUM, subject_actor_id="ada", secondary_actor_id="ben"),
        overlays=[
            OverlaySpec(
                kind=OverlayKind.FLOATING_NUMBER,
                actor_id="ben",
                text="7",
                end_text="8",
                animation=OverlayAnimation.COUNT_UP,
            )
        ],
        lighting_mood=LightingMood.WARM_DAY,
    )
    settings = RenderSettings(
        quality=Quality.PREVIEW, width=360, height=640, fps=12, samples=4, motion_blur=False, volumetrics=False
    )
    job = ShotRenderJob(
        job_id="blendertest",
        shot=shot,
        characters=[
            character("ada", CharacterRole.PROTAGONIST, "#4f86f7"),
            character("ben", CharacterRole.SUPPORTING, "#c0392b"),
        ],
        location=LocationSpec(id="room", kind=LocationKind.CLASSROOM, name="Room", description="A classroom."),
        settings=settings,
        seed=7,
        story_mood=StoryMood.EERIE,
        is_final_shot=True,
        frames_dir=str(tmp_path / "frames" / "shot_01"),
        output_path=str(tmp_path / "shots" / "shot_01.mp4"),
        report_path=str(tmp_path / "shots" / "shot_01.report.json"),
    )
    if with_transforms:
        job = job.model_copy(update={"shot": resolve_shot_blocking(job)})
    return job


def test_renderer_version_matches_blender_common() -> None:
    common = (PROJECT_ROOT / "renderer" / "scripts" / "sf_blender" / "common.py").read_text(encoding="utf-8")
    match = re.search(r'^RENDERER_VERSION = "([^"]+)"', common, re.MULTILINE)
    assert match is not None
    assert match.group(1) == VOXEL_RENDERER_VERSION == VoxelBlenderRenderer.version
    assert VoxelBlenderRenderer.name == "voxel"
    assert VoxelBlenderRenderer.production is True
    assert render_script_path().is_file()


def test_resolve_shot_blocking_fills_transforms_and_camera(tmp_path: Path) -> None:
    job = make_job(tmp_path)
    assert job.shot.camera.start is None
    resolved = resolve_shot_blocking(job)
    for action in resolved.actions:
        assert action.start is not None
        assert action.end is not None
    ben = next(action for action in resolved.actions if action.actor_id == "ben")
    assert ben.start is not None
    # Ben stands right of Ada and turns toward her (screen-left is -90 degrees).
    assert ben.start.rotation_deg == pytest.approx(-90.0, abs=1.0)
    assert resolved.camera.start is not None and resolved.camera.end is not None
    # Deterministic.
    assert resolve_shot_blocking(job) == resolved


def test_resolve_shot_blocking_keeps_planned_values(tmp_path: Path) -> None:
    planned = make_job(tmp_path, with_transforms=True)
    assert resolve_shot_blocking(planned) == planned.shot


def test_missing_blender_raises_clear_error(tmp_path: Path) -> None:
    renderer = VoxelBlenderRenderer(blender_path=str(tmp_path / "no-blender"))
    renderer.blender_path = None
    status = renderer.status()
    assert status.available is False
    assert "Blender" in status.detail
    with pytest.raises(RendererError, match="Blender"):
        renderer.render_shot(make_job(tmp_path))


@pytest.mark.blender
@requires_blender
def test_status_reports_blender_version() -> None:
    status = VoxelBlenderRenderer().status()
    assert status.available, status.detail
    assert status.detail.startswith("Blender ")


@pytest.mark.blender
@requires_blender
def test_render_shot_end_to_end(tmp_path: Path) -> None:
    from storyforge.video.probe import ffprobe_media

    job = make_job(tmp_path)
    progress: list[tuple[int, int]] = []
    renderer = VoxelBlenderRenderer()
    result = renderer.render_shot(job, lambda done, total: progress.append((done, total)))

    assert result.frame_count == job.frame_count() == 18
    assert not result.cached
    assert progress and progress[-1] == (18, 18)
    media = ffprobe_media(Path(result.video_path))
    assert (media.width, media.height) == (360, 640)
    assert media.frame_count == 18
    assert media.has_video and not media.has_audio
    assert media.pix_fmt == "yuv420p"

    report = ShotRenderReport.model_validate_json(Path(result.report_path).read_text(encoding="utf-8"))
    assert report.renderer == "voxel"
    assert report.renderer_version == VOXEL_RENDERER_VERSION
    assert report.missing_materials == []
    assert set(report.character_colors) == {"ada", "ben"}
    assert {box.actor_id for box in report.actor_boxes} == {"ada", "ben"}
    assert all(box.visible for box in report.actor_boxes)
    for box in report.actor_boxes:
        assert 0.0 <= (box.x_min + box.x_max) / 2.0 <= 1.0
    assert len(report.keyframes) == 3
    remaining = sorted(Path(job.frames_dir).glob("frame_*.png"))
    assert [path.name for path in remaining] == ["frame_0001.png", "frame_0009.png", "frame_0018.png"]

    job_file = Path(job.output_path).parent / "jobs" / "shot_01.json"
    written = json.loads(job_file.read_text(encoding="utf-8"))
    assert written["shot"]["camera"]["start"] is not None

    cached = renderer.render_shot(job)
    assert cached.cached
    assert cached.cache_key == result.cache_key


@pytest.mark.blender
@requires_blender
def test_blender_failure_is_reported(tmp_path: Path) -> None:
    job = make_job(tmp_path)
    broken = job.model_copy(update={"characters": job.characters[:1]})
    with pytest.raises(RendererError, match="ben"):
        VoxelBlenderRenderer().render_shot(broken)


@pytest.mark.blender
@requires_blender
def test_fast_mode_renders_on_twos_at_render_size_and_duplicates_to_output_fps(tmp_path: Path) -> None:
    """Fast mode: Blender renders every other 24 fps frame at the smaller render size; the clip has 24 fps frames."""
    import subprocess

    from storyforge.video.ffmpeg import resolve_tool
    from storyforge.video.probe import ffprobe_media

    base = make_job(tmp_path, duration_s=1.5)
    settings = RenderSettings(
        quality=Quality.FINAL,
        width=360,
        height=640,
        fps=24,
        render_width=270,
        render_height=480,
        render_fps=12,
        samples=4,
        motion_blur=True,
        volumetrics=False,
    )
    job = base.model_copy(update={"settings": settings})
    assert (job.frame_count(), job.rendered_frame_count()) == (36, 18)
    progress: list[tuple[int, int]] = []
    renderer = VoxelBlenderRenderer()
    result = renderer.render_shot(job, lambda done, total: progress.append((done, total)))

    assert result.frame_count == 36
    assert result.duration_s == pytest.approx(1.5)
    assert progress[-1] == (18, 18)
    media = ffprobe_media(Path(result.video_path))
    assert (media.width, media.height) == (270, 480)
    assert media.frame_count == 36
    assert media.fps == pytest.approx(24.0)
    report = ShotRenderReport.model_validate_json(Path(result.report_path).read_text(encoding="utf-8"))
    assert (report.frame_count, report.fps, report.rendered_frames, report.rendered_fps) == (36, 24, 18, 12)
    assert (report.width, report.height, report.samples, report.motion_blur) == (270, 480, 4, True)
    remaining = sorted(Path(job.frames_dir).glob("frame_*.png"))
    assert [path.name for path in remaining] == ["frame_0001.png", "frame_0009.png", "frame_0018.png"]

    # Each rendered frame is shown exactly twice, in order (no interpolation, no skipped frames): decoded pairs
    # (2k, 2k+1) are near-identical (only H.264 noise) while consecutive renders (2k+1, 2k+2) differ more.
    ffmpeg = resolve_tool("ffmpeg")
    width, height = 54, 96
    argv = [str(ffmpeg), "-loglevel", "error", "-i", result.video_path, "-vf", f"scale={width}:{height}"]
    completed = subprocess.run(
        [*argv, "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True,
        check=True,
        timeout=60,
    )
    size = width * height
    frames = [completed.stdout[index : index + size] for index in range(0, len(completed.stdout), size)]
    assert len(frames) == 36

    def difference(a: bytes, b: bytes) -> float:
        return sum(abs(x - y) for x, y in zip(a, b, strict=True)) / size

    within = max(difference(frames[index], frames[index + 1]) for index in range(0, 36, 2))
    across = [difference(frames[index], frames[index + 1]) for index in range(1, 35, 2)]
    assert within < 0.5, within
    assert max(across) > within

    # Switching to native/full-fps never reuses the fast-mode shot.
    native = job.model_copy(
        update={"settings": settings.model_copy(update={"render_width": None, "render_height": None})}
    )
    assert renderer.cached_result(native) is None
    assert renderer.cached_result(job) is not None
