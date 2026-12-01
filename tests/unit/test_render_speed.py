"""Render speed modes (REVISE.md): fast 720p upscale, 12 rendered fps, samples/motion blur flags and cache keys."""

from __future__ import annotations

from pathlib import Path

import pytest

from storyforge.cli import build_parser
from storyforge.models.enums import (
    AnimationClip,
    CameraPreset,
    CharacterRole,
    Expression,
    FaceStyle,
    HairStyle,
    LocationKind,
    Quality,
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
    RenderSettings,
    ShotSpec,
)
from storyforge.pipeline.metrics import render_mode_metrics
from storyforge.pipeline.runner import GenerateOptions
from storyforge.renderers.base import ShotRenderJob
from storyforge.renderers.stub import StubRenderer
from storyforge.renderers.voxel_blender import shot_encode_filter
from storyforge.video.compose import final_video_filters

# ---------------------------------------------------------------------------
# RenderSettings
# ---------------------------------------------------------------------------


def test_final_default_is_fast_upscale_at_full_fps() -> None:
    settings = RenderSettings.for_quality(Quality.FINAL)
    assert (settings.output_width, settings.output_height, settings.output_fps) == (1080, 1920, 24)
    assert (settings.frame_width, settings.frame_height) == (720, 1280)
    assert settings.upscale is True
    assert settings.rendered_fps == 24 and settings.frame_step == 1
    assert settings.samples == 16
    assert settings.motion_blur is True


def test_half_fps_is_opt_in_on_twos() -> None:
    settings = RenderSettings.for_quality(Quality.FINAL, half_fps=True)
    assert settings.rendered_fps == 12 and settings.frame_step == 2 and settings.output_fps == 24


def test_native_res_samples_reproduce_old_full_quality() -> None:
    settings = RenderSettings.for_quality(Quality.FINAL, native_res=True, samples=32)
    assert (settings.frame_width, settings.frame_height) == (1080, 1920)
    assert settings.upscale is False
    assert settings.rendered_fps == 24 and settings.frame_step == 1
    assert settings.samples == 32
    assert settings.motion_blur is True


def test_preview_is_720_without_upscale_and_stays_fast() -> None:
    settings = RenderSettings.for_quality(Quality.PREVIEW)
    assert (settings.width, settings.height) == (720, 1280)
    assert settings.upscale is False
    assert settings.rendered_fps == 24
    assert settings.samples == 12
    assert settings.motion_blur is False


def test_motion_blur_can_be_turned_off() -> None:
    assert RenderSettings.for_quality(Quality.FINAL, motion_blur=False).motion_blur is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"render_width": 720},
        {"render_width": 1440, "render_height": 2560},
        {"render_width": 720, "render_height": 1000},
        {"render_fps": 10},
        {"render_fps": 48},
        {"samples": 0},
        {"samples": 257},
    ],
)
def test_invalid_render_settings_are_rejected(overrides: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        RenderSettings(**overrides)


@pytest.mark.parametrize(
    ("duration", "output", "rendered"),
    [(2.0, 48, 24), (2.0417, 49, 25), (1.5, 36, 18), (0.04, 1, 1)],
)
def test_rendered_frames_cover_every_output_frame(duration: float, output: int, rendered: int) -> None:
    settings = RenderSettings.for_quality(Quality.FINAL, half_fps=True)
    assert settings.output_frames(duration) == output
    assert settings.rendered_frames(duration) == rendered
    # Output frame k shows rendered frame k // step; the last one must exist.
    assert (output - 1) // settings.frame_step == rendered - 1
    full = RenderSettings.for_quality(Quality.FINAL)
    assert full.rendered_frames(duration) == full.output_frames(duration) == output


def test_summary_records_render_and_output_modes() -> None:
    assert RenderSettings.for_quality(Quality.FINAL).summary() == {
        "render_resolution": "720x1280",
        "output_resolution": "1080x1920",
        "upscale": True,
        "rendered_fps": 24,
        "output_fps": 24,
        "samples": 16,
        "motion_blur": True,
    }


def test_existing_specs_without_render_fields_still_load() -> None:
    legacy = {"quality": "final", "width": 1080, "height": 1920, "fps": 24, "samples": 32, "renderer": "voxel"}
    settings = RenderSettings.model_validate(legacy)
    assert settings.upscale is False and settings.rendered_fps == 24 and settings.samples == 32


# ---------------------------------------------------------------------------
# Cache key
# ---------------------------------------------------------------------------


def _job(tmp_path: Path, settings: RenderSettings) -> ShotRenderJob:
    character = CharacterSpec(
        id="mia",
        name="Mia",
        role=CharacterRole.PROTAGONIST,
        description="A test character.",
        proportions=BodyProportions(),
        skin_color="#d9a066",
        clothing=ClothingPalette(shirt="#2a9df4", pants="#333355", shoes="#222222"),
        hair=HairSpec(style=HairStyle.SHORT, color="#3b2a1a"),
        face_style=FaceStyle.ROUND_EYES,
    )
    shot = ShotSpec(
        id="shot_01",
        sequence=1,
        beat="hook",
        description="Mia waits.",
        duration_s=2.0,
        location_id="street",
        actor_ids=["mia"],
        actions=[ActorActionSpec(actor_id="mia", clip=AnimationClip.IDLE, expression=Expression.NEUTRAL)],
        camera=CameraSpec(preset=CameraPreset.STATIC_MEDIUM, subject_actor_id="mia"),
    )
    return ShotRenderJob(
        job_id="job_cache",
        shot=shot,
        characters=[character],
        location=LocationSpec(id="street", kind=LocationKind.TOWN_STREET, name="Street", description="A street."),
        settings=settings,
        seed=42,
        story_mood=StoryMood.EERIE,
        frames_dir=str(tmp_path / "frames"),
        output_path=str(tmp_path / "shot_01.mp4"),
        report_path=str(tmp_path / "shot_01.report.json"),
    )


def test_cache_key_changes_with_every_render_mode(tmp_path: Path) -> None:
    renderer = StubRenderer()
    modes = {
        "fast": RenderSettings.for_quality(Quality.FINAL),
        "native": RenderSettings.for_quality(Quality.FINAL, native_res=True),
        "half_fps": RenderSettings.for_quality(Quality.FINAL, half_fps=True),
        "samples": RenderSettings.for_quality(Quality.FINAL, samples=32),
        "no_blur": RenderSettings.for_quality(Quality.FINAL, motion_blur=False),
        "old_full": RenderSettings.for_quality(Quality.FINAL, native_res=True, samples=32),
        "preview": RenderSettings.for_quality(Quality.PREVIEW),
    }
    keys = {name: renderer.cache_key(_job(tmp_path, settings)) for name, settings in modes.items()}
    assert len(set(keys.values())) == len(keys), keys
    # Same mode, same key (the cache is still reused when nothing changed).
    assert renderer.cache_key(_job(tmp_path, RenderSettings.for_quality(Quality.FINAL))) == keys["fast"]


def test_job_frame_counts_split_output_and_rendered(tmp_path: Path) -> None:
    job = _job(tmp_path, RenderSettings.for_quality(Quality.FINAL, half_fps=True))
    assert job.frame_count() == 48
    assert job.rendered_frame_count() == 24
    assert _job(tmp_path, RenderSettings.for_quality(Quality.FINAL)).rendered_frame_count() == 48


# ---------------------------------------------------------------------------
# FFmpeg filter graphs
# ---------------------------------------------------------------------------


def test_shot_clip_duplicates_rendered_frames_to_output_fps_at_render_size() -> None:
    fast = shot_encode_filter(RenderSettings.for_quality(Quality.FINAL, half_fps=True))
    assert fast == "fps=24:round=down,scale=720:1280:flags=lanczos,format=yuv420p"
    default = shot_encode_filter(RenderSettings.for_quality(Quality.FINAL))
    assert default == "scale=720:1280:flags=lanczos,format=yuv420p"
    native = shot_encode_filter(RenderSettings.for_quality(Quality.FINAL, native_res=True))
    assert native == "scale=1080:1920:flags=lanczos,format=yuv420p"


def test_final_filter_upscales_before_burning_captions(tmp_path: Path) -> None:
    ass = tmp_path / "captions.ass"
    ass.write_text("[Script Info]\n", encoding="utf-8")
    filters = final_video_filters(
        width=1080, height=1920, fps=24, duration_s=10.0, ass_path=ass, fade_in=0.5, fade_out=1.0, source_fps=24.0
    )
    assert filters[0] == "scale=1080:1920:flags=lanczos"
    ass_index = next(index for index, item in enumerate(filters) if item.startswith("ass="))
    assert ass_index > 0, "captions must be burned in after the upscale so they render at full resolution"
    assert not any(item.startswith("fps=") for item in filters)
    assert filters[-1] == "format=yuv420p"


def test_final_filter_converts_a_lower_rate_source_by_duplication() -> None:
    filters = final_video_filters(
        width=1080, height=1920, fps=24, duration_s=4.0, ass_path=None, fade_in=0.0, fade_out=0.0, source_fps=12.0
    )
    assert filters[:2] == ["fps=24:round=down", "scale=1080:1920:flags=lanczos"]


# ---------------------------------------------------------------------------
# CLI, options and metrics plumbing
# ---------------------------------------------------------------------------


def test_cli_render_speed_flags_default_off() -> None:
    args = build_parser().parse_args(["generate", "--prompt", "A town of lies"])
    assert (args.native_res, args.half_fps, args.samples, args.motion_blur) == (False, False, None, True)


@pytest.mark.parametrize(
    "command", [["generate", "--prompt", "A town of lies"], ["render"], ["plan", "--prompt", "x y z"]]
)
def test_cli_render_speed_flags_parse(command: list[str]) -> None:
    args = build_parser().parse_args([*command, "--native-res", "--half-fps", "--samples", "32", "--no-motion-blur"])
    assert (args.native_res, args.half_fps, args.samples, args.motion_blur) == (True, True, 32, False)
    compat = build_parser().parse_args([*command, "--full-fps"])
    assert compat.half_fps is False


@pytest.mark.parametrize("samples", ["0", "257", "many"])
def test_cli_rejects_bad_samples(samples: str) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["generate", "--prompt", "A town of lies", "--samples", samples])


def test_options_round_trip_and_build_settings() -> None:
    options = GenerateOptions(prompt="A town of lies", native_res=True, samples=32, motion_blur=False)
    restored = GenerateOptions.from_dict(options.to_dict())
    settings = restored.render_settings()
    assert settings.summary() == {
        "render_resolution": "1080x1920",
        "output_resolution": "1080x1920",
        "upscale": False,
        "rendered_fps": 24,
        "output_fps": 24,
        "samples": 32,
        "motion_blur": False,
    }
    legacy = GenerateOptions.from_dict({"prompt": "A town of lies", "quality": "final"})
    assert legacy.render_settings().upscale is True


def test_metrics_record_render_mode_and_seconds_per_frame() -> None:
    from types import SimpleNamespace

    from storyforge.renderers.base import ShotRenderResult

    settings = RenderSettings.for_quality(Quality.FINAL, half_fps=True)
    shots = [SimpleNamespace(id="shot_01", duration_s=2.0), SimpleNamespace(id="shot_02", duration_s=1.0)]
    project = SimpleNamespace(render=settings, scene=SimpleNamespace(shots=shots))

    def result(shot_id: str, seconds: float, cached: bool) -> ShotRenderResult:
        return ShotRenderResult(
            shot_id=shot_id,
            video_path="x.mp4",
            report_path="x.json",
            frame_count=48,
            duration_s=2.0,
            render_time_s=seconds,
            cached=cached,
            cache_key="k",
        )

    fields = render_mode_metrics(
        project, {"shot_01": result("shot_01", 12.0, False), "shot_02": result("shot_02", 99.0, True)}
    )  # type: ignore[arg-type]
    assert fields["render_resolution"] == "720x1280"
    assert fields["upscale"] is True
    assert (fields["rendered_fps"], fields["output_fps"], fields["samples"]) == (12, 24, 16)
    assert fields["rendered_frames"] == 24 + 12
    assert fields["seconds_per_rendered_frame"] == 0.5  # cached shots do not count
    assert render_mode_metrics(None, {}) == {}


# ---------------------------------------------------------------------------
# Web API
# ---------------------------------------------------------------------------


def test_api_job_request_render_options_build_cli_flags(tmp_path: Path) -> None:
    from apps.api.db import JobDatabase
    from apps.api.jobs import build_command
    from apps.api.schemas import JobCreate

    default = JobCreate(prompt="A town of lies")
    assert default.render_options() == {
        "native_res": False,
        "half_fps": False,
        "motion_blur": True,
        "samples": None,
        "music": "auto",
    }
    with pytest.raises(ValueError):
        JobCreate(prompt="A town of lies", samples=0)

    database = JobDatabase(tmp_path / "jobs.sqlite3")
    body = JobCreate(
        prompt="A town of lies", quality="final", native_res=True, half_fps=True, samples=32, motion_blur=False
    )
    job = database.create_job(
        job_id="job_speed",
        prompt=body.prompt,
        duration=120.0,
        mood=None,
        seed=42,
        model=None,
        quality=body.quality,
        output_dir=tmp_path / "out",
        render_options=body.render_options(),
    )
    command = build_command(["sf"], job)
    assert command[command.index("--json-events") + 1 :][:5] == [
        "--native-res",
        "--half-fps",
        "--no-motion-blur",
        "--samples",
        "32",
    ]
    plain = database.create_job(
        job_id="job_plain",
        prompt="A town of lies",
        duration=120.0,
        mood=None,
        seed=42,
        model=None,
        quality="final",
        output_dir=tmp_path / "plain",
    )
    plain_command = build_command(["sf"], plain)
    flags = ("--native-res", "--half-fps", "--no-motion-blur", "--samples", "--music")
    assert not any(flag in plain_command for flag in flags)
    database.close()


def test_api_database_migrates_old_schema(tmp_path: Path) -> None:
    import sqlite3

    from apps.api.db import JobDatabase

    path = tmp_path / "old.sqlite3"
    connection = sqlite3.connect(str(path))
    connection.execute(
        "CREATE TABLE jobs (id TEXT PRIMARY KEY, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, started_at TEXT, "
        "finished_at TEXT, status TEXT NOT NULL, action TEXT NOT NULL, attempt INTEGER NOT NULL DEFAULT 1, "
        "prompt TEXT NOT NULL, duration REAL NOT NULL, mood TEXT, seed INTEGER NOT NULL, model TEXT, "
        "quality TEXT NOT NULL, output_dir TEXT NOT NULL, progress REAL NOT NULL DEFAULT 0, stage TEXT, "
        "message TEXT NOT NULL DEFAULT '', current_shot TEXT, shot_index INTEGER, total_shots INTEGER, error TEXT, "
        "exit_code INTEGER, stderr_tail TEXT NOT NULL DEFAULT '', stages_json TEXT NOT NULL DEFAULT '{}', "
        "queued_seq INTEGER NOT NULL DEFAULT 0)"
    )
    connection.execute(
        "INSERT INTO jobs (id, created_at, updated_at, status, action, prompt, duration, seed, quality, output_dir) "
        "VALUES ('old1', 'a', 'a', 'succeeded', 'generate', 'p', 120, 1, 'final', '/tmp/x')"
    )
    connection.commit()
    connection.close()
    database = JobDatabase(path)
    job = database.get_job("old1")
    assert job is not None and job.render_options == {}
    database.close()
