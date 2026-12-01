"""ffprobe-based media inspection and loudness measurement."""

from __future__ import annotations

import json
import re
from fractions import Fraction
from pathlib import Path

from pydantic import BaseModel, Field

from storyforge.video.ffmpeg import MediaError, run_ffmpeg, run_ffprobe


class MediaInfo(BaseModel):
    """Summary of a media file's primary video and audio streams."""

    path: str
    width: int = 0
    height: int = 0
    duration_s: float = 0.0
    fps: float = 0.0
    has_video: bool = False
    has_audio: bool = False
    video_codec: str | None = None
    audio_codec: str | None = None
    pix_fmt: str | None = None
    frame_count: int = 0
    video_profile: str | None = None
    audio_sample_rate: int = 0
    audio_channels: int = 0
    video_duration_s: float = 0.0
    audio_duration_s: float = 0.0
    bit_rate: int = 0
    format_name: str = ""

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height if self.height else 0.0


class LoudnessInfo(BaseModel):
    integrated_lufs: float = Field(description="Integrated loudness (EBU R128).")
    true_peak_dbtp: float
    loudness_range_lu: float
    threshold_lufs: float


def _parse_rate(raw: str | None) -> float:
    if not raw or raw in ("0/0", "N/A"):
        return 0.0
    try:
        return float(Fraction(raw))
    except (ValueError, ZeroDivisionError):
        return 0.0


def _as_float(raw: object) -> float:
    try:
        return float(str(raw))
    except (TypeError, ValueError):
        return 0.0


def _as_int(raw: object) -> int:
    try:
        return int(str(raw))
    except (TypeError, ValueError):
        return 0


def ffprobe_media(path: Path) -> MediaInfo:
    """Probe ``path`` with ffprobe. Raises ``MediaError`` if the file is missing or unreadable."""
    media_path = Path(path)
    if not media_path.exists():
        raise MediaError(f"media file not found: {media_path.name}", tool="ffprobe")
    completed = run_ffprobe(
        [
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(media_path),
        ]
    )
    try:
        payload = json.loads(completed.stdout or "{}")
    except json.JSONDecodeError as error:
        raise MediaError(f"ffprobe returned invalid JSON for {media_path.name}: {error}", tool="ffprobe") from None
    streams = payload.get("streams", [])
    media_format = payload.get("format", {})
    video = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    audio = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
    info = MediaInfo(
        path=str(media_path),
        duration_s=_as_float(media_format.get("duration")),
        bit_rate=_as_int(media_format.get("bit_rate")),
        format_name=str(media_format.get("format_name", "")),
    )
    if video is not None:
        info.has_video = True
        info.width = _as_int(video.get("width"))
        info.height = _as_int(video.get("height"))
        info.video_codec = video.get("codec_name")
        info.pix_fmt = video.get("pix_fmt")
        info.video_profile = video.get("profile")
        info.fps = _parse_rate(video.get("avg_frame_rate")) or _parse_rate(video.get("r_frame_rate"))
        info.video_duration_s = _as_float(video.get("duration")) or info.duration_s
        frames = _as_int(video.get("nb_frames"))
        if frames <= 0 and info.fps > 0:
            frames = round(info.video_duration_s * info.fps)
        info.frame_count = frames
    if audio is not None:
        info.has_audio = True
        info.audio_codec = audio.get("codec_name")
        info.audio_sample_rate = _as_int(audio.get("sample_rate"))
        info.audio_channels = _as_int(audio.get("channels"))
        info.audio_duration_s = _as_float(audio.get("duration")) or info.duration_s
    if info.duration_s <= 0:
        info.duration_s = max(info.video_duration_s, info.audio_duration_s)
    return info


def count_video_frames(path: Path) -> int:
    """Exact decoded-packet count of the first video stream (slower than ``ffprobe_media``)."""
    completed = run_ffprobe(
        [
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_entries",
            "stream=nb_read_packets",
            "-of",
            "csv=p=0",
            str(path),
        ]
    )
    return _as_int((completed.stdout or "").strip().splitlines()[0] if completed.stdout.strip() else 0)


_LOUDNORM_JSON = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)


def measure_loudness(path: Path, *, start_s: float | None = None, duration_s: float | None = None) -> LoudnessInfo:
    """Measure EBU R128 loudness with FFmpeg's loudnorm analysis pass."""
    args: list[str] = []
    if start_s is not None:
        args += ["-ss", f"{start_s:.3f}"]
    if duration_s is not None:
        args += ["-t", f"{duration_s:.3f}"]
    args += [
        "-i",
        str(path),
        "-vn",
        "-af",
        "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
        "-f",
        "null",
        "-",
    ]
    completed = run_ffmpeg(args, timeout_s=600)
    match = _LOUDNORM_JSON.search(completed.stderr or "")
    if match is None:
        raise MediaError(f"loudness analysis produced no result for {Path(path).name}")
    data = json.loads(match.group(0))

    def number(key: str) -> float:
        value = _as_float(data.get(key))
        return value if value == value else -70.0

    return LoudnessInfo(
        integrated_lufs=number("input_i"),
        true_peak_dbtp=number("input_tp"),
        loudness_range_lu=number("input_lra"),
        threshold_lufs=number("input_thresh"),
    )
