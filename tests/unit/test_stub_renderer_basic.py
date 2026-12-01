"""StubRenderer: exact frame counts, reports, keyframes, cache stamps and the testing-only guard."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from storyforge.models.enums import (
    AnimationClip,
    BodyBuild,
    CameraPreset,
    CharacterRole,
    Expression,
    FaceStyle,
    HairStyle,
    LightingMood,
    LocationKind,
    OverlayKind,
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
from storyforge.renderers import get_renderer
from storyforge.renderers.base import RendererError, ShotRenderJob, ShotRenderReport
from storyforge.renderers.stub import StubRenderer

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required")


def _character(character_id: str, shirt: str, role: CharacterRole) -> CharacterSpec:
    return CharacterSpec(
        id=character_id,
        name=character_id.title(),
        role=role,
        description="A test character.",
        proportions=BodyProportions(build=BodyBuild.CHILD if role == CharacterRole.PROTAGONIST else BodyBuild.ADULT),
        skin_color="#d9a066",
        clothing=ClothingPalette(shirt=shirt, pants="#333355", shoes="#222222"),
        hair=HairSpec(style=HairStyle.SHORT, color="#3b2a1a"),
        face_style=FaceStyle.ROUND_EYES,
    )


def _job(tmp_path: Path, *, duration_s: float = 1.6, fps: int = 12) -> ShotRenderJob:
    mia = _character("mia", "#2a9df4", CharacterRole.PROTAGONIST)
    tom = _character("tom", "#e94f37", CharacterRole.SUPPORTING)
    shot = ShotSpec(
        id="shot_01",
        sequence=1,
        beat="hook",
        description="Mia walks past Tom.",
        duration_s=duration_s,
        location_id="street",
        actor_ids=["mia", "tom"],
        actions=[
            ActorActionSpec(
                actor_id="mia",
                clip=AnimationClip.WALK,
                expression=Expression.HAPPY,
                position=StagePosition.LEFT,
                end_position=StagePosition.RIGHT,
            ),
            ActorActionSpec(actor_id="tom", clip=AnimationClip.IDLE, expression=Expression.NEUTRAL),
        ],
        camera=CameraSpec(preset=CameraPreset.STATIC_MEDIUM, subject_actor_id="mia"),
        narration="Everyone in town wore a number.",
        overlays=[OverlaySpec(kind=OverlayKind.FLOATING_NUMBER, actor_id="tom", text="3")],
        lighting_mood=LightingMood.NIGHT,
    )
    location = LocationSpec(id="street", kind=LocationKind.TOWN_STREET, name="Main Street", description="A street.")
    settings = RenderSettings.for_quality(RenderSettings().quality, "stub").model_copy(
        update={
            "width": 180,
            "height": 320,
            "fps": fps,
            "render_width": None,
            "render_height": None,
            "render_fps": None,
        }
    )
    return ShotRenderJob(
        job_id="test-job",
        shot=shot,
        characters=[mia, tom],
        location=location,
        settings=settings,
        seed=42,
        story_mood=StoryMood.EERIE,
        frames_dir=str(tmp_path / "frames" / "shot_01"),
        output_path=str(tmp_path / "shots" / "shot_01.mp4"),
        report_path=str(tmp_path / "shots" / "shot_01.report.json"),
    )


def _frame_count(path: Path) -> int:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames,width,height",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    stream = json.loads(completed.stdout)["streams"][0]
    assert (stream["width"], stream["height"]) == (180, 320)
    return int(stream["nb_read_frames"])


def test_stub_renders_exact_frames_report_keyframes_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STORYFORGE_TESTING", "1")
    renderer = get_renderer("stub")
    assert isinstance(renderer, StubRenderer)
    assert renderer.status().available
    job = _job(tmp_path)
    progress: list[tuple[int, int]] = []
    result = renderer.render_shot(job, lambda done, total: progress.append((done, total)))

    assert not result.cached
    assert result.frame_count == job.frame_count() == 19
    assert _frame_count(Path(job.output_path)) == job.frame_count()
    assert progress[-1] == (job.frame_count(), job.frame_count())

    report = ShotRenderReport.model_validate_json(Path(job.report_path).read_text(encoding="utf-8"))
    assert report.renderer == "stub"
    assert report.character_colors["mia"]["shirt"] == "#2a9df4"
    assert report.character_colors["tom"]["shirt"] == "#e94f37"
    assert {box.actor_id for box in report.actor_boxes} == {"mia", "tom"}
    for box in report.actor_boxes:
        assert 0.0 <= box.x_min < box.x_max <= 1.0
        assert 0.0 <= box.y_min < box.y_max <= 1.0
    mia_boxes = sorted((box for box in report.actor_boxes if box.actor_id == "mia"), key=lambda box: box.frame)
    assert mia_boxes[-1].x_min > mia_boxes[0].x_min, "walking actor should move screen-right"

    keyframes = sorted(Path(job.frames_dir).glob("*.png"))
    assert len(keyframes) == 3
    assert len(result.keyframes) == 3

    stamp = Path(job.output_path).with_suffix(".cache.json")
    assert stamp.exists()
    cached = renderer.render_shot(job)
    assert cached.cached
    assert cached.cache_key == result.cache_key


def test_stub_output_is_deterministic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STORYFORGE_TESTING", "1")
    first = _job(tmp_path / "a")
    second = _job(tmp_path / "b")
    StubRenderer().render_shot(first)
    StubRenderer().render_shot(second)
    digest_a = hashlib.sha256(Path(first.output_path).read_bytes()).hexdigest()
    digest_b = hashlib.sha256(Path(second.output_path).read_bytes()).hexdigest()
    assert digest_a == digest_b


def test_stub_cache_invalidated_by_shot_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STORYFORGE_TESTING", "1")
    renderer = StubRenderer()
    job = _job(tmp_path)
    renderer.render_shot(job)
    changed = job.model_copy(update={"shot": job.shot.model_copy(update={"lighting_mood": LightingMood.WARM_DAY})})
    assert renderer.cached_result(changed) is None
    result = renderer.render_shot(changed)
    assert not result.cached


def test_stub_refuses_outside_testing_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STORYFORGE_TESTING", raising=False)
    renderer = StubRenderer()
    assert not renderer.status().available
    assert not renderer.production
    with pytest.raises(RendererError, match="tests only"):
        renderer.render_shot(_job(tmp_path))
    assert not Path(_job(tmp_path).output_path).exists()
