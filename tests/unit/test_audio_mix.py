"""FFmpeg mix: exact length, loudness target, ducking and intelligibility."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from storyforge.audio.mix import mix_audio
from storyforge.audio.wav import read_wav, write_wav
from storyforge.models.enums import StoryMood
from storyforge.models.specs import AudioSpec, MusicSpec
from storyforge.video.probe import measure_loudness

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs FFmpeg")

RATE = 48000
MUSIC_HZ = 220.0
VOICE_HZ = 1000.0


def band_level_db(samples: np.ndarray, frequency: float) -> float:
    window = np.hanning(samples.shape[0])
    spectrum = np.abs(np.fft.rfft(samples * window)) / np.sum(window)
    frequencies = np.fft.rfftfreq(samples.shape[0], 1 / RATE)
    return float(20 * np.log10(spectrum[np.abs(frequencies - frequency) < 4].max() + 1e-12))


@pytest.fixture()
def inputs(tmp_path: Path) -> dict[str, Path]:
    times = np.arange(int(20 * RATE)) / RATE
    music = np.stack([0.4 * np.sin(2 * np.pi * MUSIC_HZ * times)] * 2, axis=1)
    sfx = np.zeros((times.shape[0], 2))
    sfx[int(16 * RATE) : int(16.3 * RATE)] = 0.5 * np.sin(2 * np.pi * 3000 * times[: int(0.3 * RATE)])[:, None]
    clip_times = np.arange(int(3 * RATE)) / RATE
    voice = 0.3 * np.sin(2 * np.pi * VOICE_HZ * clip_times) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * clip_times))
    return {
        "music": write_wav(tmp_path / "music.wav", music),
        "sfx": write_wav(tmp_path / "sfx.wav", sfx),
        "voice": write_wav(tmp_path / "voice.wav", voice),
        "dir": tmp_path,
    }


def test_mix_length_format_loudness_and_ducking(inputs: dict[str, Path]) -> None:
    spec = AudioSpec(music=MusicSpec(mood=StoryMood.EERIE))
    out = mix_audio(
        narration=[(inputs["voice"], 2.0), (inputs["voice"], 9.0)],
        music_path=inputs["music"],
        sfx_path=inputs["sfx"],
        duration_s=18.5,
        out_path=inputs["dir"] / "audio" / "mix.wav",
        audio_spec=spec,
    )
    samples, rate = read_wav(out)
    assert rate == RATE and samples.shape == (int(18.5 * RATE), 2)
    assert np.max(np.abs(samples)) < 0.95
    loudness = measure_loudness(out)
    assert -15.5 <= loudness.integrated_lufs <= -12.5
    window = int(1.5 * RATE)
    narrated = samples[int(3.0 * RATE) : int(3.0 * RATE) + window, 0]
    unnarrated = samples[int(6.0 * RATE) : int(6.0 * RATE) + window, 0]
    ducking_db = band_level_db(unnarrated, MUSIC_HZ) - band_level_db(narrated, MUSIC_HZ)
    assert ducking_db > 6.0
    intelligibility_db = band_level_db(narrated, VOICE_HZ) - band_level_db(narrated, MUSIC_HZ)
    assert intelligibility_db > 12.0
    sfx_window = samples[int(16.0 * RATE) : int(16.3 * RATE), 0]
    assert band_level_db(sfx_window, 3000.0) > band_level_db(unnarrated, 3000.0) + 20


def test_mix_without_narration(inputs: dict[str, Path]) -> None:
    spec = AudioSpec(music=MusicSpec(mood=StoryMood.TENSE))
    out = mix_audio(
        narration=[],
        music_path=inputs["music"],
        sfx_path=inputs["sfx"],
        duration_s=10.0,
        out_path=inputs["dir"] / "quiet_mix.wav",
        audio_spec=spec,
    )
    samples, _rate = read_wav(out)
    assert samples.shape == (10 * RATE, 2)
    assert np.max(np.abs(samples)) > 0.01
