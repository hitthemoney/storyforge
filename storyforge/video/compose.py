"""Shot concatenation, caption burn-in, final H.264 composition and preview generation."""

from __future__ import annotations

import tempfile
from pathlib import Path

from storyforge.timing import FADE_IN_S, FADE_OUT_S
from storyforge.video.ffmpeg import MediaError, escape_filter_path, run_ffmpeg
from storyforge.video.probe import count_video_frames, ffprobe_media

DEFAULT_FONTS_DIR = Path("/System/Library/Fonts/Supplemental")
AUDIO_SAMPLE_RATE = 48_000


def _seconds(value: float) -> str:
    return f"{value:.6f}"


def _concat_list_line(path: Path) -> str:
    escaped = str(path.resolve()).replace("'", "'\\''")
    return f"file '{escaped}'"


def fonts_dir() -> Path | None:
    return DEFAULT_FONTS_DIR if DEFAULT_FONTS_DIR.is_dir() else None


def encode_image_sequence(
    frame_pattern: str,
    out_path: Path,
    *,
    fps: int,
    width: int,
    height: int,
    start_number: int = 1,
    frame_count: int | None = None,
    crf: int = 15,
) -> Path:
    """Encode a numbered PNG sequence (e.g. ``frames/%04d.png``) to a video-only H.264 MP4."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    args = [
        "-loglevel",
        "error",
        "-framerate",
        str(fps),
        "-start_number",
        str(start_number),
        "-i",
        frame_pattern,
    ]
    if frame_count is not None:
        args += ["-frames:v", str(frame_count)]
    args += [
        "-vf",
        f"scale={width}:{height}:flags=lanczos,setsar=1,format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        "-an",
        "-movflags",
        "+faststart",
        str(out),
    ]
    run_ffmpeg(args)
    return out


def concat_shots(shot_paths: list[Path], out_path: Path, *, fps: int) -> Path:
    """Concatenate shot clips (concat demuxer) and re-encode with exact, continuous frame timing.

    Every input frame becomes exactly one output frame (``setpts=N/fps/TB``), so the
    total frame count equals the sum of the shots' frame counts.
    """
    if not shot_paths:
        raise MediaError("no shot clips to concatenate")
    missing = [path.name for path in shot_paths if not Path(path).exists()]
    if missing:
        raise MediaError(f"missing shot clips: {', '.join(missing)}")
    first = ffprobe_media(Path(shot_paths[0]))
    expected_frames = sum(ffprobe_media(Path(path)).frame_count for path in shot_paths)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sf_concat_", dir=out.parent) as temp_dir:
        list_path = Path(temp_dir) / "shots.txt"
        list_path.write_text("\n".join(_concat_list_line(Path(path)) for path in shot_paths) + "\n", encoding="utf-8")
        run_ffmpeg(
            [
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_path),
                "-an",
                "-vf",
                f"scale={first.width}:{first.height}:flags=lanczos,setsar=1,setpts=N/{fps}/TB,format=yuv420p",
                "-fps_mode",
                "cfr",
                "-video_track_timescale",
                str(fps * 1000),
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "14",
                "-pix_fmt",
                "yuv420p",
                "-r",
                str(fps),
                "-movflags",
                "+faststart",
                str(out),
            ]
        )
    actual_frames = count_video_frames(out)
    if expected_frames > 0 and actual_frames != expected_frames:
        raise MediaError(f"concatenated video has {actual_frames} frames, expected {expected_frames}")
    return out


def final_video_filters(
    *,
    width: int,
    height: int,
    fps: int,
    duration_s: float,
    ass_path: Path | None,
    fade_in: float,
    fade_out: float,
    source_fps: float | None = None,
) -> list[str]:
    """Filter chain for final.mp4, in order: (fps conversion), lanczos scale to the output size, captions, fades.

    Shot clips are stored at the render resolution (720x1280 in the default fast mode), so the scale step is the
    720 -> 1080 upscale; it runs BEFORE the ``ass`` filter so captions are rasterized at the full output
    resolution and stay sharp. Shot clips are already at the output fps (rendered frames are duplicated when the
    shot is encoded); a defensive ``fps`` duplication step is added only if the source rate differs.
    """
    filters: list[str] = []
    if source_fps is not None and source_fps > 0 and abs(source_fps - fps) > 0.01:
        filters.append(f"fps={fps}:round=down")
    filters += [f"scale={width}:{height}:flags=lanczos", "setsar=1"]
    if ass_path is not None and Path(ass_path).exists():
        ass_filter = f"ass=filename={escape_filter_path(Path(ass_path).resolve())}"
        font_dir = fonts_dir()
        if font_dir is not None:
            ass_filter += f":fontsdir={escape_filter_path(font_dir)}"
        filters.append(ass_filter)
    if fade_in > 0:
        filters.append(f"fade=t=in:st=0:d={fade_in:.3f}")
    if fade_out > 0:
        filters.append(f"fade=t=out:st={duration_s - fade_out:.3f}:d={fade_out:.3f}")
    filters.append("format=yuv420p")
    return filters


def compose_final(
    *,
    video_path: Path,
    audio_path: Path,
    ass_path: Path,
    out_path: Path,
    width: int,
    height: int,
    fps: int,
    fade_in_s: float = FADE_IN_S,
    fade_out_s: float = FADE_OUT_S,
) -> Path:
    """Upscale to the output size, burn captions, add fades, mux the mixed audio and encode final H.264/AAC.

    The output duration equals the video duration (frames / fps); audio is padded or
    trimmed to match exactly. See ``final_video_filters`` for the video chain.
    """
    video_info = ffprobe_media(Path(video_path))
    if not video_info.has_video:
        raise MediaError(f"{Path(video_path).name} has no video stream")
    frames = video_info.frame_count or round(video_info.duration_s * fps)
    if video_info.fps and video_info.frame_count and abs(video_info.fps - fps) > 0.01:
        # A lower-rate source is duplicated up to ``fps``: same duration, more frames.
        frames = round(video_info.frame_count * fps / video_info.fps)
    duration_s = frames / float(fps)
    fade_out = max(0.0, min(fade_out_s, duration_s / 4.0))
    fade_in = max(0.0, min(fade_in_s, duration_s / 4.0))
    filters = final_video_filters(
        width=width,
        height=height,
        fps=fps,
        duration_s=duration_s,
        ass_path=ass_path,
        fade_in=fade_in,
        fade_out=fade_out,
        source_fps=video_info.fps or None,
    )
    audio_filters = [
        f"aresample={AUDIO_SAMPLE_RATE}",
        "aformat=channel_layouts=stereo",
        f"apad=whole_dur={_seconds(duration_s)}",
        f"atrim=0:{_seconds(duration_s)}",
        "asetpts=N/SR/TB",
        "afade=t=in:st=0:d=0.05",
    ]
    if fade_out > 0:
        audio_filters.append(f"afade=t=out:st={duration_s - fade_out:.3f}:d={fade_out:.3f}")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-i",
            str(audio_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-vf",
            ",".join(filters),
            "-af",
            ",".join(audio_filters),
            "-frames:v",
            str(frames),
            "-c:v",
            "libx264",
            "-profile:v",
            "high",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(fps),
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            str(AUDIO_SAMPLE_RATE),
            "-ac",
            "2",
            "-t",
            _seconds(duration_s),
            "-shortest",
            "-movflags",
            "+faststart",
            str(out),
        ]
    )
    return out


def make_preview(final_path: Path, out_path: Path, *, width: int = 720, height: int = 1280) -> Path:
    """Smaller H.264/AAC preview of the final video."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-loglevel",
            "error",
            "-i",
            str(final_path),
            "-vf",
            f"scale={width}:{height}:flags=lanczos,setsar=1,format=yuv420p",
            "-c:v",
            "libx264",
            "-profile:v",
            "high",
            "-preset",
            "medium",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-ar",
            str(AUDIO_SAMPLE_RATE),
            "-movflags",
            "+faststart",
            str(out),
        ]
    )
    return out
