"""FFmpeg-based final audio mix: narration bus, ducked music bed and sound effects.

Passes (all argv-only FFmpeg invocations):
    1. Narration bus: every shot WAV placed with ``adelay`` and summed with ``amix`` (normalize=0).
    2. Loudness analysis of narration and music (EBU R128 via ``loudnorm``).
    3. Mix: narration normalized to -16 LUFS, music gain-staged relative to the narration
       and ducked with ``sidechaincompress`` keyed by the narration, SFX added.
    4. Mastering: gain toward -14 LUFS integrated, ``alimiter``, exact length via
       ``apad``/``atrim``; 48 kHz stereo 16-bit WAV.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

from storyforge.models.specs import AudioSpec
from storyforge.video.ffmpeg import MediaError, run_ffmpeg
from storyforge.video.probe import measure_loudness

SAMPLE_RATE = 48_000
NARRATION_TARGET_LUFS = -16.0
NARRATION_TRUE_PEAK_DB = -1.5
FINAL_TARGET_LUFS = -14.0
FINAL_LIMIT_LINEAR = 0.89
MUSIC_BED_COMPENSATION_DB = 6.0
SFX_COMPENSATION_DB = 1.0
DUCK_THRESHOLD = 0.03
DUCK_RATIO = 6.0
DUCK_ATTACK_MS = 20.0
DUCK_RELEASE_MS = 400.0
SILENT_LUFS = -60.0


def _seconds(value: float) -> str:
    return f"{value:.6f}"


def _clamp_gain(gain_db: float, low: float = -30.0, high: float = 30.0) -> float:
    return max(low, min(high, gain_db))


def build_narration_bus(narration: list[tuple[Path, float]], duration_s: float, out_path: Path) -> Path:
    """Place every narration clip at its start time on a mono float WAV exactly ``duration_s`` long."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clips = [(Path(path), max(0.0, float(start))) for path, start in narration if Path(path).exists()]
    if not clips:
        run_ffmpeg(
            [
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"anullsrc=r={SAMPLE_RATE}:cl=mono",
                "-t",
                _seconds(duration_s),
                "-c:a",
                "pcm_f32le",
                str(out_path),
            ]
        )
        return out_path
    args: list[str] = ["-loglevel", "error"]
    for path, _start in clips:
        args += ["-i", str(path)]
    chains: list[str] = []
    labels: list[str] = []
    for index, (_path, start) in enumerate(clips):
        delay_ms = round(start * 1000.0)
        label = f"n{index}"
        chains.append(
            f"[{index}:a]aresample={SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=mono,"
            f"adelay=delays={delay_ms}:all=1[{label}]"
        )
        labels.append(f"[{label}]")
    chains.append(
        "".join(labels)
        + f"amix=inputs={len(labels)}:normalize=0:dropout_transition=0,"
        + f"apad=whole_dur={_seconds(duration_s)},atrim=0:{_seconds(duration_s)},asetpts=N/SR/TB[bus]"
    )
    args += [
        "-filter_complex",
        ";".join(chains),
        "-map",
        "[bus]",
        "-ar",
        str(SAMPLE_RATE),
        "-ac",
        "1",
        "-c:a",
        "pcm_f32le",
        str(out_path),
    ]
    run_ffmpeg(args)
    return out_path


def _integrated(path: Path) -> float:
    try:
        value = measure_loudness(path).integrated_lufs
    except MediaError:
        return SILENT_LUFS - 10.0
    return value if math.isfinite(value) else SILENT_LUFS - 10.0


def mix_audio(
    *,
    narration: list[tuple[Path, float]],
    music_path: Path,
    sfx_path: Path,
    duration_s: float,
    out_path: Path,
    audio_spec: AudioSpec,
    music_boost_db: float = 0.0,
    duck_ratio: float = DUCK_RATIO,
    duck_attack_ms: float = DUCK_ATTACK_MS,
    duck_release_ms: float = DUCK_RELEASE_MS,
    narration_offset_db: float = 0.0,
) -> Path:
    """Mix narration clips, music and SFX into a 48 kHz stereo WAV of exactly ``duration_s``.

    ``audio_spec.music_gain_db`` is the music bed level relative to the narration loudness
    target before ducking (plus a fixed bed compensation, because ducking removes a further
    ~8-10 dB underneath speech). ``audio_spec.sfx_gain_db`` scales the SFX track. ``music_boost_db`` raises
    the bed further (used for user-supplied tracks) and ``duck_ratio`` sets how hard speech ducks it.
    """
    if duration_s <= 0:
        raise MediaError("mix duration must be positive")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sf_mix_", dir=out_path.parent) as temp_name:
        temp_dir = Path(temp_name)
        bus_path = build_narration_bus(narration, duration_s, temp_dir / "narration_bus.wav")
        narration_lufs = _integrated(bus_path)
        has_narration = narration_lufs > SILENT_LUFS
        narration_gain_db = (
            _clamp_gain(NARRATION_TARGET_LUFS + narration_offset_db - narration_lufs) if has_narration else 0.0
        )
        music_lufs = _integrated(Path(music_path))
        music_target_lufs = (
            NARRATION_TARGET_LUFS + audio_spec.music_gain_db + MUSIC_BED_COMPENSATION_DB + music_boost_db
        )
        music_gain_db = _clamp_gain(music_target_lufs - music_lufs) if music_lufs > SILENT_LUFS else 0.0
        sfx_gain_db = audio_spec.sfx_gain_db + SFX_COMPENSATION_DB

        length = _seconds(duration_s)
        premix_path = temp_dir / "premix.wav"
        graph = ";".join(
            [
                f"[0:a]aresample={SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=mono,"
                f"volume={narration_gain_db:.3f}dB,"
                f"alimiter=limit={10 ** (NARRATION_TRUE_PEAK_DB / 20):.4f}:attack=3:release=60:level=false,"
                "pan=stereo|c0=c0|c1=c0,asplit=2[narr][key]",
                f"[1:a]aresample={SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"volume={music_gain_db:.3f}dB,apad=whole_dur={length},atrim=0:{length}[music]",
                f"[music][key]sidechaincompress=threshold={DUCK_THRESHOLD}:ratio={duck_ratio:.2f}:"
                f"attack={duck_attack_ms:.0f}:release={duck_release_ms:.0f}:makeup=1:knee=2.5[ducked]",
                f"[2:a]aresample={SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"volume={sfx_gain_db:.3f}dB,apad=whole_dur={length},atrim=0:{length}[sfx]",
                "[narr][ducked][sfx]amix=inputs=3:normalize=0:dropout_transition=0:duration=first,"
                f"atrim=0:{length},asetpts=N/SR/TB[premix]",
            ]
        )
        run_ffmpeg(
            [
                "-loglevel",
                "error",
                "-i",
                str(bus_path),
                "-i",
                str(music_path),
                "-i",
                str(sfx_path),
                "-filter_complex",
                graph,
                "-map",
                "[premix]",
                "-ar",
                str(SAMPLE_RATE),
                "-c:a",
                "pcm_f32le",
                str(premix_path),
            ]
        )
        premix_lufs = _integrated(premix_path)
        master_gain_db = _clamp_gain(FINAL_TARGET_LUFS - premix_lufs, -20.0, 12.0) if premix_lufs > SILENT_LUFS else 0.0
        run_ffmpeg(
            [
                "-loglevel",
                "error",
                "-i",
                str(premix_path),
                "-af",
                f"volume={master_gain_db:.3f}dB,"
                f"alimiter=limit={FINAL_LIMIT_LINEAR}:attack=4:release=80:level=false,"
                f"aresample={SAMPLE_RATE},apad=whole_dur={length},atrim=0:{length},asetpts=N/SR/TB",
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                str(out_path),
            ]
        )
    return out_path
