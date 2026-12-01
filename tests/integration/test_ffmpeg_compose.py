"""End-to-end FFmpeg composition with synthetic inputs: concat -> mix -> captions -> final -> preview."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from storyforge.audio.base import ShotAudio, SpokenSegment
from storyforge.audio.mix import mix_audio
from storyforge.audio.music import generate_music
from storyforge.audio.sfx import render_sfx_track
from storyforge.audio.tts import estimate_word_timings
from storyforge.audio.wav import SAMPLE_RATE, write_wav
from storyforge.captions.ass import build_caption_segments, write_ass
from storyforge.models.enums import CameraPreset, SoundCue, StoryMood
from storyforge.models.specs import AudioSpec, CameraSpec, MusicSpec, SceneSpec, ShotSpec, SoundCueSpec, count_words
from storyforge.video.compose import compose_final, concat_shots, make_preview
from storyforge.video.ffmpeg import run_ffmpeg
from storyforge.video.probe import count_video_frames, ffprobe_media, measure_loudness

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs FFmpeg"
)

WIDTH = 360
HEIGHT = 640
FPS = 24
SHOT_COUNT = 14
SHOT_FRAMES = [36 + (index % 3) * 6 for index in range(SHOT_COUNT)]
COLORS = ["0x2a4d69", "0x4b86b4", "0xadcbe3", "0x63ace5", "0x854442", "0x3c2f2f", "0xbe9b7b"]
LINE = "Every lie floats above your head as a glowing number tonight."


def _make_shot(path: Path, frames: int, color: str) -> Path:
    run_ffmpeg(
        [
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s={WIDTH}x{HEIGHT}:r={FPS}",
            "-vf",
            "drawbox=x=40:y=40:w=80:h=80:color=white@0.8:t=fill",
            "-frames:v",
            str(frames),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(path),
        ]
    )
    return path


def _scene() -> SceneSpec:
    shots = []
    for index in range(1, SHOT_COUNT + 1):
        cues = [SoundCueSpec(cue=list(SoundCue)[index % len(SoundCue)], offset_s=0.2, gain_db=-6.0).model_dump()]
        shots.append(
            ShotSpec.model_validate(
                {
                    "id": f"shot_{index:02d}",
                    "sequence": index,
                    "beat": "escalation",
                    "description": "Synthetic shot.",
                    "duration_s": SHOT_FRAMES[index - 1] / FPS,
                    "location_id": "street",
                    "camera": CameraSpec(preset=CameraPreset.STATIC_MEDIUM).model_dump(),
                    "narration": " ".join(LINE.split()[: 4 + index % 3]),
                    "emphasized_words": ["lie"],
                    "sound_cues": cues,
                }
            )
        )
    return SceneSpec(shots=shots, audio=AudioSpec(music=MusicSpec(mood=StoryMood.TENSE)))


def _speech_clip(path: Path, seconds: float) -> Path:
    times = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    voice = sum(np.sin(2 * np.pi * 140 * harmonic * times) / harmonic for harmonic in range(1, 10))
    syllables = np.abs(np.sin(2 * np.pi * 2.5 * times)) ** 0.5
    write_wav(path, 0.3 * voice / np.max(np.abs(voice)) * syllables)
    return path


@pytest.fixture(scope="module")
def composed(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path | float]:
    work = tmp_path_factory.mktemp("compose, with 'odd': chars")
    shots_dir = work / "shots"
    shots_dir.mkdir()
    shot_paths = [
        _make_shot(shots_dir / f"shot_{index + 1:02d}.mp4", frames, COLORS[index % len(COLORS)])
        for index, frames in enumerate(SHOT_FRAMES)
    ]
    scene = _scene()
    starts: dict[str, float] = {}
    cursor = 0.0
    for shot in scene.shots:
        starts[shot.id] = cursor
        cursor += shot.duration_s
    duration = cursor
    narration: list[tuple[Path, float]] = []
    shot_audio: dict[str, ShotAudio] = {}
    for shot in scene.shots:
        seconds = min(shot.duration_s - 0.6, count_words(shot.narration) / 3.2)
        clip = _speech_clip(work / f"{shot.id}.wav", seconds)
        narration.append((clip, starts[shot.id] + 0.25))
        shot_audio[shot.id] = ShotAudio(
            shot_id=shot.id,
            path=str(clip),
            duration_s=seconds,
            provider="fixture",
            segments=[SpokenSegment(speaker="narrator", text=shot.narration, start_s=0.0, end_s=seconds)],
            word_timings=estimate_word_timings(shot.narration, seconds),
        )
    scene = build_caption_segments(scene, shot_audio)
    concat = concat_shots(shot_paths, work / "concat.mp4", fps=FPS)
    music = generate_music(scene.audio.music, duration, 3, work / "music.wav", accent_times=[duration * 0.7])
    sfx = render_sfx_track(scene, starts, duration, 3, work / "sfx.wav")
    mix = mix_audio(
        narration=narration,
        music_path=music,
        sfx_path=sfx,
        duration_s=duration,
        out_path=work / "audio" / "mix.wav",
        audio_spec=scene.audio,
    )
    ass = write_ass(scene, starts, work / "captions.ass", width=WIDTH, height=HEIGHT)
    final = compose_final(
        video_path=concat,
        audio_path=mix,
        ass_path=ass,
        out_path=work / "final.mp4",
        width=WIDTH,
        height=HEIGHT,
        fps=FPS,
    )
    preview = make_preview(final, work / "preview.mp4", width=180, height=320)
    return {"concat": concat, "mix": mix, "final": final, "preview": preview, "duration": duration, "work": work}


def test_concat_preserves_exact_frames(composed: dict[str, Path | float]) -> None:
    assert count_video_frames(Path(composed["concat"])) == sum(SHOT_FRAMES)
    info = ffprobe_media(Path(composed["concat"]))
    assert info.fps == pytest.approx(FPS)
    assert not info.has_audio


def test_final_video_properties(composed: dict[str, Path | float]) -> None:
    info = ffprobe_media(Path(composed["final"]))
    duration = float(composed["duration"])
    assert info.has_video and info.has_audio
    assert (info.width, info.height) == (WIDTH, HEIGHT)
    assert info.video_codec == "h264" and info.audio_codec == "aac"
    assert info.pix_fmt == "yuv420p"
    assert info.video_profile == "High"
    assert info.audio_sample_rate == 48000 and info.audio_channels == 2
    assert info.fps == pytest.approx(FPS)
    assert info.frame_count == sum(SHOT_FRAMES)
    assert abs(info.duration_s - duration) < 0.1
    assert abs(info.audio_duration_s - info.video_duration_s) < 0.1
    assert info.aspect_ratio == pytest.approx(9 / 16, rel=0.01)


def test_final_audio_loudness(composed: dict[str, Path | float]) -> None:
    loudness = measure_loudness(Path(composed["final"]))
    assert -17.0 <= loudness.integrated_lufs <= -11.5
    assert loudness.true_peak_dbtp <= 0.0


def test_captions_burned_into_frames(composed: dict[str, Path | float], tmp_path: Path) -> None:
    final = Path(composed["final"])
    work = Path(composed["work"])
    frame_with = tmp_path / "with.png"
    run_ffmpeg(["-loglevel", "error", "-ss", "1.0", "-i", str(final), "-frames:v", "1", str(frame_with)])
    frame_without = tmp_path / "without.png"
    run_ffmpeg(
        ["-loglevel", "error", "-ss", "1.0", "-i", str(work / "concat.mp4"), "-frames:v", "1", str(frame_without)]
    )

    def rows(path: Path) -> np.ndarray:
        raw_path = path.with_suffix(".gray")
        run_ffmpeg(["-loglevel", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", str(raw_path)])
        data = np.fromfile(raw_path, dtype=np.uint8)
        return data[: WIDTH * HEIGHT].reshape(HEIGHT, WIDTH).astype(np.float64)

    captioned = rows(frame_with)
    plain = rows(frame_without)
    caption_band = slice(int(HEIGHT * 0.55), int(HEIGHT * 0.72))
    top_band = slice(int(HEIGHT * 0.2), int(HEIGHT * 0.45))
    band_difference = np.mean(np.abs(captioned[caption_band] - plain[caption_band]))
    top_difference = np.mean(np.abs(captioned[top_band] - plain[top_band]))
    assert band_difference > 4.0
    assert band_difference > 3 * top_difference


def test_preview_properties(composed: dict[str, Path | float]) -> None:
    info = ffprobe_media(Path(composed["preview"]))
    assert (info.width, info.height) == (180, 320)
    assert info.has_audio and info.video_codec == "h264" and info.pix_fmt == "yuv420p"


def test_fade_in_and_out(composed: dict[str, Path | float], tmp_path: Path) -> None:
    final = Path(composed["final"])
    duration = float(composed["duration"])
    first = tmp_path / "first.png"
    last = tmp_path / "last.png"
    run_ffmpeg(["-loglevel", "error", "-i", str(final), "-frames:v", "1", str(first)])
    run_ffmpeg(["-loglevel", "error", "-ss", f"{duration - 0.05:.3f}", "-i", str(final), "-frames:v", "1", str(last)])
    assert first.exists() and last.exists()
    stats = run_ffmpeg(
        [
            "-i",
            str(final),
            "-vf",
            "trim=end_frame=1,signalstats,metadata=print:key=lavfi.signalstats.YAVG",
            "-f",
            "null",
            "-",
        ]
    )
    first_luma = float(stats.stderr.split("lavfi.signalstats.YAVG=")[1].split()[0])
    assert first_luma < 30.0
