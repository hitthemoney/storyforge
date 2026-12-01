"""Procedural music: determinism, format and level sanity."""

from __future__ import annotations

import hashlib
import itertools
import wave
from pathlib import Path

import numpy as np
import pytest

from storyforge.audio.music import MOOD_PROFILES, SCALE_INTERVALS, chord_notes, generate_music, key_offset, plan_chords
from storyforge.audio.wav import read_wav, rms
from storyforge.models.enums import StoryMood
from storyforge.models.specs import MusicSpec

DURATION_S = 16.0


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_same_seed_same_bytes_different_seed_differs(tmp_path: Path) -> None:
    spec = MusicSpec(mood=StoryMood.EERIE)
    first = generate_music(spec, DURATION_S, 42, tmp_path / "a.wav", accent_times=[10.0])
    second = generate_music(spec, DURATION_S, 42, tmp_path / "b.wav", accent_times=[10.0])
    other = generate_music(spec, DURATION_S, 43, tmp_path / "c.wav", accent_times=[10.0])
    assert _digest(first) == _digest(second)
    assert _digest(first) != _digest(other)


@pytest.mark.parametrize("mood", list(StoryMood))
def test_format_and_levels(mood: StoryMood, tmp_path: Path) -> None:
    scale = "major" if mood in (StoryMood.HEARTWARMING, StoryMood.WHIMSICAL, StoryMood.TRIUMPHANT) else "minor"
    spec = MusicSpec(mood=mood, scale=scale, key_root="F#", tempo_bpm=96)
    path = generate_music(spec, DURATION_S, 7, tmp_path / f"{mood.value}.wav")
    with wave.open(str(path), "rb") as handle:
        assert handle.getframerate() == 48000
        assert handle.getnchannels() == 2
        assert handle.getsampwidth() == 2
        assert handle.getnframes() == int(DURATION_S * 48000)
    samples, _rate = read_wav(path)
    peak_db = 20 * np.log10(np.max(np.abs(samples)))
    assert -3.5 <= peak_db <= -2.5
    assert np.mean(np.abs(samples) > 0.999) < 1e-5
    assert abs(float(np.mean(samples))) < 0.002
    body_rms_db = 20 * np.log10(rms(samples[48000 : -48000 * 4]))
    assert -32.0 < body_rms_db < -12.0
    spectrum = np.abs(np.fft.rfft(samples[:, 0])) ** 2
    frequencies = np.fft.rfftfreq(samples.shape[0], 1 / 48000)
    assert spectrum[frequencies > 12000].sum() / spectrum.sum() < 0.002
    assert spectrum[frequencies < 20].sum() / spectrum.sum() < 0.01
    tail = rms(samples[-int(0.4 * 48000) :])
    middle = rms(samples[(10 * 48000) : (14 * 48000)])
    assert tail < middle * 0.25
    assert not np.array_equal(samples[:, 0], samples[:, 1])


def test_progression_resolves_to_tonic() -> None:
    spec = MusicSpec(mood=StoryMood.MELANCHOLY, key_root="D", scale="minor")
    events = plan_chords(spec, 60.0, MOOD_PROFILES[spec.mood], 48 + key_offset("D"))
    assert events[-1].is_final
    assert events[-1].end_s == pytest.approx(60.0)
    assert events[-1].root_midi == 48 + key_offset("D")
    for previous, current in itertools.pairwise(events):
        assert current.start_s == pytest.approx(previous.end_s)
    assert chord_notes(SCALE_INTERVALS["minor"], 0, add_ninth=False) == [0, 3, 7]
    assert chord_notes(SCALE_INTERVALS["major"], 4, add_ninth=True) == [7, 11, 14, 21]


def test_accents_add_energy(tmp_path: Path) -> None:
    spec = MusicSpec(mood=StoryMood.MYSTERIOUS)
    plain, _ = read_wav(generate_music(spec, DURATION_S, 5, tmp_path / "plain.wav"))
    accented, _ = read_wav(generate_music(spec, DURATION_S, 5, tmp_path / "accent.wav", accent_times=[8.0]))
    window = slice(int(8.0 * 48000), int(8.6 * 48000))
    assert not np.allclose(plain[window], accented[window])
