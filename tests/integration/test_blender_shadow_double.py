"""Blender check: a shadow_double overlay renders a dark, translucent copy of its actor.

Renders the same low-resolution still twice (with and without the overlay) through ``render_project.py --still``
and compares the pixels: the frame must not be black, must differ around the actor, and the double must be darker
than the background it covers.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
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
from storyforge.qa.frames import decode_png
from storyforge.renderers.base import ShotRenderJob
from storyforge.renderers.voxel_blender import render_script_path, resolve_shot_blocking

BLENDER = find_blender()


def shadow_job(
    tmp_path: Path,
    overlays: list[OverlaySpec],
    *,
    clip: AnimationClip = AnimationClip.WAVE,
    width: int = 270,
    height: int = 480,
    samples: int = 4,
    location: LocationKind = LocationKind.TOWN_PLAZA,
    preset: CameraPreset = CameraPreset.STATIC_MEDIUM,
) -> ShotRenderJob:
    shot = ShotSpec(
        id="shot_01",
        sequence=1,
        beat="rule",
        description="A girl and her second shadow.",
        duration_s=2.0,
        location_id="place",
        actor_ids=["ada"],
        actions=[
            ActorActionSpec(
                actor_id="ada",
                clip=clip,
                expression=Expression.WORRIED,
                position=StagePosition.CENTER,
                facing=Facing.CAMERA,
            )
        ],
        camera=CameraSpec(preset=preset, subject_actor_id="ada", depth_of_field=False),
        overlays=overlays,
        lighting_mood=LightingMood.COOL_DAY,
    )
    settings = RenderSettings(
        quality=Quality.PREVIEW,
        width=width,
        height=height,
        fps=12,
        samples=samples,
        motion_blur=False,
        volumetrics=False,
    )
    ada = CharacterSpec(
        id="ada",
        name="Ada",
        role=CharacterRole.PROTAGONIST,
        description="Test character.",
        proportions=BodyProportions(),
        skin_color="#d9a066",
        clothing=ClothingPalette(shirt="#4f86f7", pants="#2d3142", shoes="#222222"),
        hair=HairSpec(style=HairStyle.SHORT, color="#3b2314"),
        face_style=FaceStyle.ROUND_EYES,
    )
    job = ShotRenderJob(
        job_id="shadowtest",
        shot=shot,
        characters=[ada],
        location=LocationSpec(id="place", kind=location, name="Place", description="A test place."),
        settings=settings,
        seed=7,
        story_mood=StoryMood.EERIE,
        is_final_shot=False,
        frames_dir=str(tmp_path / "frames"),
        output_path=str(tmp_path / "shot_01.mp4"),
        report_path=str(tmp_path / "shot_01.report.json"),
    )
    return job.model_copy(update={"shot": resolve_shot_blocking(job)})


def render_still(job: ShotRenderJob, frame: int, blender: str | None = None) -> Path:
    """Render one frame of ``job`` with render_project.py --still; returns the PNG path."""
    job_file = Path(job.frames_dir).parent / "job.json"
    job_file.parent.mkdir(parents=True, exist_ok=True)
    job_file.write_text(job.model_dump_json(indent=2), encoding="utf-8")
    completed = subprocess.run(
        [
            str(blender or BLENDER),
            "--background",
            "--factory-startup",
            "--python",
            str(render_script_path()),
            "--",
            "--job",
            str(job_file),
            "--still",
            str(frame),
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        stdin=subprocess.DEVNULL,
    )
    output = Path(job.frames_dir) / f"frame_{frame:04d}.png"
    assert completed.returncode == 0 and output.exists(), completed.stdout[-3000:] + completed.stderr[-3000:]
    return output


def _luma(path: Path, work_dir: Path) -> np.ndarray:
    rgb = decode_png(path, work_dir=work_dir, max_width=270)
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


@pytest.mark.blender
@pytest.mark.skipif(BLENDER is None, reason="Blender is not installed")
def test_shadow_double_renders_dark_translucent_copy(tmp_path: Path) -> None:
    frame = 14
    double_job = shadow_job(tmp_path / "double", [OverlaySpec(kind=OverlayKind.SHADOW_DOUBLE, actor_id="ada")])
    # Same planned camera for both renders (the planner frames a doubled actor wider), so only the double differs.
    plain_job = shadow_job(tmp_path / "plain", [])
    plain_job = plain_job.model_copy(update={"shot": double_job.shot.model_copy(update={"overlays": []})})
    plain = render_still(plain_job, frame)
    doubled = render_still(double_job, frame)
    before, after = _luma(plain, tmp_path), _luma(doubled, tmp_path)
    assert float(after.mean()) > 0.08, "frame with the shadow double is (nearly) black"

    delta = before - after
    changed = np.abs(delta) > 0.06
    # A body-sized region changed (an actor covers several percent of the frame) ...
    assert changed.mean() > 0.01, f"only {changed.mean():.2%} of the pixels changed"
    # ... and it got darker (a dark double) ...
    darkened = delta > 0.06
    assert darkened.sum() > 0.8 * changed.sum()
    # ... but it is not opaque black: the scene behind still shows through.
    ratio = float(after[darkened].mean() / max(1e-6, before[darkened].mean()))
    assert 0.15 < ratio < 0.85, f"darkened region keeps {ratio:.0%} of its brightness"
