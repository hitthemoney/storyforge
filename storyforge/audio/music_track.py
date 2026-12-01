"""User-supplied background music track.

The default bed is the first track found in ``assets/music/`` (see ``DEFAULT_TRACK_NAMES``). It can be
overridden with ``--music PATH`` or ``STORYFORGE_MUSIC_TRACK=PATH``. ``procedural`` selects the built-in
procedural score (``audio/music.py``) and ``none`` produces a silent bed.

The track is prepared as a 48 kHz stereo WAV of exactly the story length: it is trimmed (or looped
when shorter than the story), with a short fade-in and a fade-out that ends on the last frame. Loudness
and ducking under the narration are handled by ``audio/mix.py`` like any other music bed.
"""

from __future__ import annotations

import os
from pathlib import Path

from storyforge.credentials import project_root
from storyforge.video.ffmpeg import run_ffmpeg
from storyforge.video.probe import ffprobe_media

MUSIC_DIR_NAME = "assets/music"
DEFAULT_TRACK_NAMES = ["numbers-instrumental-loop.mp3"]
TRACK_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}
PROCEDURAL = "procedural"
SILENT = "none"
SAMPLE_RATE = 48000
# Bump when the preparation (fades, intro emphasis, levels) changes so cached beds are rebuilt.
MUSIC_TRACK_VERSION = "5"
FADE_IN_S = 1.2
FADE_OUT_S = 3.0
# A user track sits louder under the narration than the procedural score and is ducked gently and slowly,
# so it does not audibly swell back up in every short pause between lines.
TRACK_BED_BOOST_DB = 8.6
TRACK_DUCK_RATIO = 2.0
TRACK_DUCK_ATTACK_MS = 120.0
TRACK_DUCK_RELEASE_MS = 2500.0
# With a music track the narration sits a little lower (relative to the bed) than with the procedural score.
TRACK_NARRATION_OFFSET_DB = -5.5
# The opening is music-forward: +INTRO_BOOST_DB for INTRO_HOLD_S, then easing to the bed level by INTRO_END_S.
INTRO_BOOST_DB = 3.0
INTRO_HOLD_S = 3.0
INTRO_END_S = 6.0


class MusicTrackError(RuntimeError):
    """The configured music track is missing or unreadable."""


def default_track(root: Path | None = None) -> Path | None:
    """Return the preferred track in ``assets/music`` (named defaults first, then any audio file)."""
    music_dir = (root or project_root()) / MUSIC_DIR_NAME
    for name in DEFAULT_TRACK_NAMES:
        candidate = music_dir / name
        if candidate.is_file():
            return candidate
    if music_dir.is_dir():
        others = sorted(path for path in music_dir.iterdir() if path.suffix.lower() in TRACK_EXTENSIONS)
        if others:
            return others[0]
    return None


def list_tracks(root: Path | None = None) -> list[Path]:
    """Every audio file in ``assets/music`` (sorted by name)."""
    music_dir = (root or project_root()) / MUSIC_DIR_NAME
    if not music_dir.is_dir():
        return []
    return sorted(path for path in music_dir.iterdir() if path.is_file() and path.suffix.lower() in TRACK_EXTENSIONS)


def resolve_music_choice(choice: str | None = None, root: Path | None = None) -> str:
    """Resolve the music selection to ``procedural``, ``none`` or an absolute track path.

    Order: explicit ``choice`` (CLI/API), then ``STORYFORGE_MUSIC_TRACK``, then the default track in
    ``assets/music``, then the procedural score.
    """
    raw = (choice or os.environ.get("STORYFORGE_MUSIC_TRACK", "")).strip()
    if raw.lower() in {PROCEDURAL, SILENT}:
        return raw.lower()
    if raw:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = (root or project_root()) / path
        if not path.is_file():
            raise MusicTrackError(f"music track not found: {raw}")
        return str(path.resolve())
    track = default_track(root)
    return str(track.resolve()) if track is not None else PROCEDURAL


def prepare_music_track(track: Path, duration_s: float, out_path: Path) -> Path:
    """Write ``track`` as a 48 kHz stereo WAV of exactly ``duration_s`` seconds with fades."""
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    if not track.is_file():
        raise MusicTrackError(f"music track not found: {track.name}")
    source_s = ffprobe_media(track).duration_s or 0.0
    fade_out = min(FADE_OUT_S, duration_s / 4.0)
    fade_start = max(0.0, duration_s - fade_out)
    boost = 10 ** (INTRO_BOOST_DB / 20.0)
    ramp = INTRO_END_S - INTRO_HOLD_S
    intro = (
        f"volume='if(lt(t,{INTRO_HOLD_S}),{boost:.4f},"
        f"if(lt(t,{INTRO_END_S}),{boost:.4f}-(t-{INTRO_HOLD_S})/{ramp}*{boost - 1.0:.4f},1))':eval=frame"
    )
    filters = (
        f"aresample={SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo,"
        f"atrim=0:{duration_s:.6f},asetpts=PTS-STARTPTS,{intro},"
        f"afade=t=in:st=0:d={min(FADE_IN_S, duration_s / 4.0):.6f},"
        f"afade=t=out:st={fade_start:.6f}:d={fade_out:.6f},"
        f"apad=whole_dur={duration_s:.6f}"
    )
    args: list[str] = []
    if 0.0 < source_s < duration_s:
        args += ["-stream_loop", "-1"]
    args += ["-i", str(track), "-vn", "-af", filters, "-t", f"{duration_s:.6f}", "-ar", str(SAMPLE_RATE)]
    args += ["-ac", "2", "-c:a", "pcm_s16le", str(out_path)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(args)
    return out_path
