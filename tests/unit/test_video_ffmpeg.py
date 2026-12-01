"""FFmpeg wrapper behaviour: argv-only invocation, sanitized errors, filter path escaping, probing."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from storyforge.credentials import register_secret
from storyforge.video.ffmpeg import MediaError, escape_filter_path, run_ffmpeg, stderr_tail
from storyforge.video.probe import ffprobe_media

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs FFmpeg")


def test_escape_filter_path_special_characters() -> None:
    assert escape_filter_path("/tmp/plain/captions.ass") == "/tmp/plain/captions.ass"
    escaped = escape_filter_path("/tmp/a:b,c'd [e];f/x.ass")
    assert escaped == r"/tmp/a\\:b\,c\\\'d \[e\]\;f/x.ass"


def test_stderr_tail_is_bounded_and_sanitized() -> None:
    secret = "sk-test-secret-value-1234567890"
    register_secret(secret)
    noisy = "\n".join(f"line {index}" for index in range(200)) + f"\nfailed with key {secret}"
    tail = stderr_tail(noisy)
    assert secret not in tail
    assert "line 0\n" not in tail
    assert tail.count("\n") < 30


@needs_ffmpeg
def test_run_ffmpeg_failure_raises_media_error(tmp_path: Path) -> None:
    with pytest.raises(MediaError) as caught:
        run_ffmpeg(["-i", str(tmp_path / "missing.mp4"), str(tmp_path / "out.mp4")])
    assert "exit code" in str(caught.value)


def test_run_ffmpeg_rejects_non_string_arguments() -> None:
    with pytest.raises(MediaError):
        run_ffmpeg(["-i", Path("x.mp4")])  # type: ignore[list-item]


@needs_ffmpeg
def test_probe_synthetic_clip(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    run_ffmpeg(
        [
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=180x320:r=24",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000",
            "-t",
            "2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(clip),
        ]
    )
    info = ffprobe_media(clip)
    assert (info.width, info.height) == (180, 320)
    assert info.has_video and info.has_audio
    assert info.video_codec == "h264" and info.audio_codec == "aac" and info.pix_fmt == "yuv420p"
    assert info.fps == pytest.approx(24.0)
    assert info.frame_count == 48
    assert info.duration_s == pytest.approx(2.0, abs=0.1)


def test_probe_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(MediaError):
        ffprobe_media(tmp_path / "nope.mp4")
