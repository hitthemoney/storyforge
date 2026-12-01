"""Media sampling and analysis helpers used by automated QA.

Everything here goes through FFmpeg (``storyforge.video.ffmpeg.run_ffmpeg``) and
NumPy. Pillow is not a dependency: images are decoded by asking FFmpeg to dump
raw ``rgb24`` pixels to a file which NumPy then reads.
"""

from __future__ import annotations

import json
import re
import shutil
import struct
import subprocess
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from storyforge.config import find_tool

# Characters that would need FFmpeg filtergraph escaping inside a ``file=`` option.
_FILTERGRAPH_UNSAFE = re.compile(r"[\\':,;\[\]=\s]")
_STDERR_TAIL_CHARS = 1200


class QAMediaError(RuntimeError):
    """Raised by the private fallbacks when FFmpeg/ffprobe fails."""


# ---------------------------------------------------------------------------
# Shared tool wrappers (prefer the teammate-owned shared API, fall back to argv subprocess)
# ---------------------------------------------------------------------------


def run_ffmpeg_tool(
    args: list[str], *, timeout_s: float = 600.0, tool: str = "ffmpeg"
) -> subprocess.CompletedProcess[str]:
    """Run FFmpeg/ffprobe with an argv list through the shared wrapper when available."""
    try:
        from storyforge.video.ffmpeg import run_ffmpeg
    except ImportError:
        return _fallback_run(args, timeout_s=timeout_s, tool=tool)
    return run_ffmpeg(args, timeout_s=timeout_s, tool=tool)


def _fallback_run(args: list[str], *, timeout_s: float, tool: str) -> subprocess.CompletedProcess[str]:
    binary = find_tool(tool) or shutil.which(tool)
    if binary is None:
        raise QAMediaError(f"{tool} was not found on PATH")
    completed = subprocess.run(
        [binary, *args],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if completed.returncode != 0:
        tail = (completed.stderr or "")[-_STDERR_TAIL_CHARS:]
        raise QAMediaError(f"{tool} exited with status {completed.returncode}: {tail}")
    return completed


@dataclass(frozen=True)
class ProbedMedia:
    """Subset of ``storyforge.video.probe.MediaInfo`` that QA relies on."""

    width: int
    height: int
    duration_s: float
    fps: float
    has_video: bool
    has_audio: bool
    video_codec: str | None
    audio_codec: str | None
    pix_fmt: str | None
    frame_count: int | None


def probe_media(path: Path) -> ProbedMedia:
    """Probe ``path`` with the shared ``ffprobe_media`` (or a private argv fallback)."""
    try:
        from storyforge.video.probe import ffprobe_media
    except ImportError:
        return _fallback_probe(path)
    info = ffprobe_media(path)
    return ProbedMedia(
        width=int(getattr(info, "width", 0) or 0),
        height=int(getattr(info, "height", 0) or 0),
        duration_s=float(getattr(info, "duration_s", 0.0) or 0.0),
        fps=float(getattr(info, "fps", 0.0) or 0.0),
        has_video=bool(getattr(info, "has_video", False)),
        has_audio=bool(getattr(info, "has_audio", False)),
        video_codec=getattr(info, "video_codec", None),
        audio_codec=getattr(info, "audio_codec", None),
        pix_fmt=getattr(info, "pix_fmt", None),
        frame_count=_optional_int(getattr(info, "frame_count", None)),
    )


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_rate(raw: str | None) -> float:
    if not raw or raw in ("0/0", "N/A"):
        return 0.0
    if "/" in raw:
        numerator, denominator = raw.split("/", 1)
        try:
            return float(numerator) / float(denominator) if float(denominator) else 0.0
        except ValueError:
            return 0.0
    try:
        return float(raw)
    except ValueError:
        return 0.0


def _fallback_probe(path: Path) -> ProbedMedia:
    completed = run_ffmpeg_tool(
        [
            "-v",
            "error",
            "-count_packets",
            "-show_entries",
            "format=duration:stream=codec_type,codec_name,width,height,pix_fmt,avg_frame_rate,r_frame_rate,nb_frames,nb_read_packets",
            "-of",
            "json",
            str(path),
        ],
        timeout_s=120.0,
        tool="ffprobe",
    )
    data = json.loads(completed.stdout or "{}")
    streams = data.get("streams", [])
    video = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    audio = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
    duration = float(data.get("format", {}).get("duration") or 0.0)
    frame_count: int | None = None
    fps = 0.0
    if video is not None:
        fps = _parse_rate(video.get("avg_frame_rate")) or _parse_rate(video.get("r_frame_rate"))
        frame_count = _optional_int(video.get("nb_read_packets")) or _optional_int(video.get("nb_frames"))
    return ProbedMedia(
        width=int(video.get("width", 0)) if video else 0,
        height=int(video.get("height", 0)) if video else 0,
        duration_s=duration,
        fps=fps,
        has_video=video is not None,
        has_audio=audio is not None,
        video_codec=video.get("codec_name") if video else None,
        audio_codec=audio.get("codec_name") if audio else None,
        pix_fmt=video.get("pix_fmt") if video else None,
        frame_count=frame_count,
    )


# ---------------------------------------------------------------------------
# Detection filters (black / freeze / silence) in a single decoding pass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Interval:
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)

    def clipped(self, low: float, high: float) -> Interval | None:
        start = max(self.start_s, low)
        end = min(self.end_s, high)
        if end <= start:
            return None
        return Interval(start, end)

    def to_json(self) -> dict[str, float]:
        return {
            "start_s": round(self.start_s, 3),
            "end_s": round(self.end_s, 3),
            "duration_s": round(self.duration_s, 3),
        }


@dataclass(frozen=True)
class DetectionResult:
    black: list[Interval]
    frozen: list[Interval]
    silent: list[Interval]


@dataclass(frozen=True)
class DetectionThresholds:
    black_min_s: float = 0.4
    black_pixel_threshold: float = 0.08
    freeze_noise: float = 0.0015
    freeze_min_s: float = 2.5
    silence_noise_db: float = -45.0
    silence_min_s: float = 2.0


def _parse_metadata_file(path: Path) -> list[tuple[str, float]]:
    """Return ``(key, value)`` pairs from an FFmpeg ``metadata=mode=print`` dump, in order."""
    if not path.exists():
        return []
    pairs: list[tuple[str, float]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("lavfi.") or "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        try:
            pairs.append((key, float(raw_value)))
        except ValueError:
            continue
    return pairs


def _pair_intervals(
    pairs: Iterable[tuple[str, float]], start_key: str, end_key: str, media_end_s: float
) -> list[Interval]:
    """Pair start/end metadata markers; an unterminated start runs to the end of the media."""
    intervals: list[Interval] = []
    open_start: float | None = None
    for key, value in pairs:
        if key == start_key or key.startswith(start_key + "."):
            if open_start is None:
                open_start = value
        elif (key == end_key or key.startswith(end_key + ".")) and open_start is not None:
            intervals.append(Interval(open_start, max(open_start, value)))
            open_start = None
    if open_start is not None and media_end_s > open_start:
        intervals.append(Interval(open_start, media_end_s))
    return intervals


def _scratch_dir_for(work_dir: Path) -> Path:
    """A directory whose path can be embedded in a filtergraph without escaping."""
    work_dir.mkdir(parents=True, exist_ok=True)
    if not _FILTERGRAPH_UNSAFE.search(str(work_dir.resolve())):
        return work_dir.resolve()
    fallback = Path(tempfile.mkdtemp(prefix="sf_qa_"))
    if _FILTERGRAPH_UNSAFE.search(str(fallback)):
        raise QAMediaError("no filtergraph-safe temporary directory is available")
    return fallback


def detect_media_events(
    video_path: Path,
    *,
    duration_s: float,
    has_audio: bool,
    work_dir: Path,
    thresholds: DetectionThresholds | None = None,
) -> DetectionResult:
    """Run blackdetect, freezedetect and silencedetect in one FFmpeg pass.

    Results are written by the ``metadata``/``ametadata`` print filters to files,
    so they do not depend on FFmpeg's log level.
    """
    limits = thresholds or DetectionThresholds()
    scratch = _scratch_dir_for(work_dir)
    video_meta = scratch / "detect_video.txt"
    audio_meta = scratch / "detect_audio.txt"
    for stale in (video_meta, audio_meta):
        stale.unlink(missing_ok=True)
    video_chain = (
        f"[0:v]blackdetect=d={limits.black_min_s}:pix_th={limits.black_pixel_threshold},"
        f"freezedetect=n={limits.freeze_noise}:d={limits.freeze_min_s},"
        f"metadata=mode=print:file={video_meta}[vdetect]"
    )
    graph = video_chain
    maps = ["-map", "[vdetect]"]
    if has_audio:
        graph += (
            f";[0:a]silencedetect=noise={limits.silence_noise_db}dB:d={limits.silence_min_s},"
            f"ametadata=mode=print:file={audio_meta}[adetect]"
        )
        maps += ["-map", "[adetect]"]
    run_ffmpeg_tool(
        ["-hide_banner", "-nostats", "-i", str(video_path), "-filter_complex", graph, *maps, "-f", "null", "-"],
        timeout_s=max(120.0, duration_s * 10.0),
    )
    video_pairs = _parse_metadata_file(video_meta)
    audio_pairs = _parse_metadata_file(audio_meta) if has_audio else []
    return DetectionResult(
        black=_pair_intervals(video_pairs, "lavfi.black_start", "lavfi.black_end", duration_s),
        frozen=_pair_intervals(
            video_pairs, "lavfi.freezedetect.freeze_start", "lavfi.freezedetect.freeze_end", duration_s
        ),
        silent=_pair_intervals(audio_pairs, "lavfi.silence_start", "lavfi.silence_end", duration_s),
    )


# ---------------------------------------------------------------------------
# Raw frame decoding
# ---------------------------------------------------------------------------


def png_dimensions(path: Path) -> tuple[int, int]:
    """Read width/height from a PNG IHDR chunk without decoding the image."""
    with path.open("rb") as handle:
        header = handle.read(24)
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise QAMediaError(f"{path.name} is not a PNG image")
    width, height = struct.unpack(">II", header[16:24])
    return int(width), int(height)


def _scaled_size(width: int, height: int, max_width: int) -> tuple[int, int]:
    if width <= max_width:
        return width, height
    scaled_height = max(2, round(height * max_width / width / 2.0) * 2)
    return max_width, scaled_height


def decode_rgb(
    source: Path,
    *,
    width: int,
    height: int,
    work_dir: Path,
    max_width: int = 270,
    seek_from_end_s: float | None = None,
    seek_s: float | None = None,
) -> np.ndarray:
    """Decode a single frame of ``source`` (image or video) into an ``(h, w, 3)`` float array in [0, 1]."""
    out_width, out_height = _scaled_size(width, height, max_width)
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_path = work_dir / f"{source.stem}_{out_width}x{out_height}.rgb"
    raw_path.unlink(missing_ok=True)
    args: list[str] = ["-hide_banner", "-nostats", "-y"]
    if seek_from_end_s is not None:
        args += ["-sseof", f"-{seek_from_end_s:.3f}"]
    if seek_s is not None:
        args += ["-ss", f"{seek_s:.3f}"]
    args += [
        "-i",
        str(source),
        "-frames:v",
        "1",
        "-vf",
        f"scale={out_width}:{out_height}:flags=area",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        str(raw_path),
    ]
    run_ffmpeg_tool(args, timeout_s=120.0)
    data = np.fromfile(raw_path, dtype=np.uint8)
    raw_path.unlink(missing_ok=True)
    expected = out_width * out_height * 3
    if data.size < expected:
        raise QAMediaError(f"decoded {data.size} bytes from {source.name}, expected {expected}")
    return data[:expected].reshape(out_height, out_width, 3).astype(np.float32) / 255.0


def decode_png(path: Path, *, work_dir: Path, max_width: int = 270) -> np.ndarray:
    width, height = png_dimensions(path)
    return decode_rgb(path, width=width, height=height, work_dir=work_dir, max_width=max_width)


# ---------------------------------------------------------------------------
# Pixel statistics
# ---------------------------------------------------------------------------


def mean_luma(rgb: np.ndarray) -> float:
    """Rec. 709 luma of gamma-encoded RGB, averaged over the image (0..1)."""
    luma = rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
    return float(luma.mean()) if luma.size else 0.0


def blown_out_fraction(rgb: np.ndarray, threshold: float = 0.97) -> float:
    if rgb.size == 0:
        return 0.0
    return float(np.mean(np.min(rgb, axis=-1) >= threshold))


def magenta_fraction(rgb: np.ndarray) -> float:
    """Fraction of pixels close to the missing-texture color #ff00ff."""
    if rgb.size == 0:
        return 0.0
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mask = (red > 0.78) & (blue > 0.78) & (green < 0.24)
    return float(mask.mean())


def hex_to_rgb(hex_color: str) -> tuple[float, float, float]:
    value = hex_color.lstrip("#")
    return (int(value[0:2], 16) / 255.0, int(value[2:4], 16) / 255.0, int(value[4:6], 16) / 255.0)


def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert gamma-encoded sRGB (..., 3) in [0, 1] to CIE Lab (D65)."""
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    matrix = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float64,
    )
    xyz = linear.astype(np.float64) @ matrix.T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    epsilon = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f_xyz = np.where(xyz > epsilon, np.cbrt(xyz), (kappa * xyz + 16.0) / 116.0)
    lightness = 116.0 * f_xyz[..., 1] - 16.0
    a_channel = 500.0 * (f_xyz[..., 0] - f_xyz[..., 1])
    b_channel = 200.0 * (f_xyz[..., 1] - f_xyz[..., 2])
    return np.stack([lightness, a_channel, b_channel], axis=-1)


def color_presence_fraction(region: np.ndarray, hex_color: str, *, chroma_tolerance: float = 22.0) -> float:
    """Fraction of ``region`` pixels whose color matches ``hex_color`` under lighting changes.

    Lighting moods scale and tint rendered colors, so the comparison is mostly on
    Lab chromaticity (a*, b*) after normalizing for lightness, plus a loose
    lightness band. Near-neutral targets (greys, black, white) are compared on
    lightness only with a tight chroma limit.
    """
    if region.size == 0:
        return 0.0
    target = np.array(hex_to_rgb(hex_color), dtype=np.float64).reshape(1, 3)
    target_lab = _srgb_to_lab(target)[0]
    pixels_lab = _srgb_to_lab(region.reshape(-1, 3).astype(np.float64))
    target_chroma = float(np.hypot(target_lab[1], target_lab[2]))
    pixel_lightness = pixels_lab[:, 0]
    lightness_ok = (pixel_lightness >= target_lab[0] * 0.3 - 4.0) & (pixel_lightness <= target_lab[0] * 1.6 + 12.0)
    if target_chroma < 12.0:
        pixel_chroma = np.hypot(pixels_lab[:, 1], pixels_lab[:, 2])
        mask = lightness_ok & (pixel_chroma < 16.0)
        return float(mask.mean())
    # Scale pixel chroma relative to how much darker/brighter the pixel is than the target.
    scale = np.clip((target_lab[0] + 1.0) / (pixel_lightness + 1.0), 0.6, 2.5)
    delta_a = pixels_lab[:, 1] * scale - target_lab[1]
    delta_b = pixels_lab[:, 2] * scale - target_lab[2]
    chroma_distance = np.hypot(delta_a, delta_b)
    mask = lightness_ok & (chroma_distance <= max(chroma_tolerance, target_chroma * 0.45))
    return float(mask.mean())


def crop_normalized(rgb: np.ndarray, x_min: float, y_min: float, x_max: float, y_max: float) -> np.ndarray:
    """Crop ``rgb`` to a normalized box (origin top-left); returns an empty array for degenerate boxes."""
    height, width = rgb.shape[0], rgb.shape[1]
    left = int(np.clip(np.floor(min(x_min, x_max) * width), 0, width))
    right = int(np.clip(np.ceil(max(x_min, x_max) * width), 0, width))
    top = int(np.clip(np.floor(min(y_min, y_max) * height), 0, height))
    bottom = int(np.clip(np.ceil(max(y_min, y_max) * height), 0, height))
    if right - left < 1 or bottom - top < 1:
        return np.zeros((0, 0, 3), dtype=rgb.dtype)
    return rgb[top:bottom, left:right]


_FRAME_NUMBER_RE = re.compile(r"(\d+)(?!.*\d)")


def frame_number_from_name(path: Path) -> int | None:
    """Extract the trailing frame number from names such as ``frame_0012.png``."""
    match = _FRAME_NUMBER_RE.search(path.stem)
    return int(match.group(1)) if match else None


def make_contact_sheet(
    video_path: Path,
    out_path: Path,
    *,
    duration_s: float,
    columns: int = 4,
    rows: int = 5,
    tile_width: int = 180,
) -> Path:
    """Tile evenly spaced frames of ``video_path`` into one PNG."""
    tiles = columns * rows
    interval = max(0.5, duration_s / tiles) if duration_s > 0 else 3.0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg_tool(
        [
            "-hide_banner",
            "-nostats",
            "-y",
            "-i",
            str(video_path),
            "-vf",
            f"fps=1/{interval:.4f},scale={tile_width}:-2,tile={columns}x{rows}:padding=4:margin=4",
            "-frames:v",
            "1",
            "-update",
            "1",
            str(out_path),
        ],
        timeout_s=max(120.0, duration_s * 4.0),
    )
    return out_path
