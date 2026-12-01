"""Procedural sound effects: every cue, placement, determinism."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from storyforge.audio.sfx import SFX_SYNTHS, render_sfx_track, synthesize_cue
from storyforge.audio.wav import read_wav, rms
from storyforge.models.enums import CameraPreset, SoundCue, StoryMood
from storyforge.models.specs import AudioSpec, CameraSpec, MusicSpec, SceneSpec, ShotSpec


def make_scene() -> SceneSpec:
    shots = []
    cues = list(SoundCue)
    for index in range(1, 16):
        shots.append(
            ShotSpec.model_validate(
                {
                    "id": f"shot_{index:02d}",
                    "sequence": index,
                    "beat": "escalation",
                    "description": "Test.",
                    "duration_s": 4.5,
                    "location_id": "street",
                    "camera": CameraSpec(preset=CameraPreset.STATIC_MEDIUM).model_dump(),
                    "narration": "Hello.",
                    "sound_cues": [{"cue": cues[index - 1].value, "offset_s": 0.5, "gain_db": -6.0}],
                }
            )
        )
    return SceneSpec(shots=shots, audio=AudioSpec(music=MusicSpec(mood=StoryMood.TENSE)))


def test_every_cue_has_a_synth() -> None:
    assert set(SFX_SYNTHS) == set(SoundCue)


@pytest.mark.parametrize("cue", list(SoundCue))
def test_cue_is_finite_audible_and_deterministic(cue: SoundCue) -> None:
    first = synthesize_cue(cue, 11)
    second = synthesize_cue(cue, 11)
    assert np.array_equal(first, second)
    assert first.ndim == 2 and first.shape[1] == 2
    assert np.isfinite(first).all()
    assert 0.05 < first.shape[0] / 48000 < 4.0
    assert np.max(np.abs(first)) == pytest.approx(0.9, abs=0.02)
    assert rms(first) > 0.01
    assert abs(float(np.mean(first))) < 0.01
    assert np.max(np.abs(first[:4])) < 0.05


def test_track_places_cues_and_is_deterministic(tmp_path: Path) -> None:
    scene = make_scene()
    starts = {shot.id: (shot.sequence - 1) * 4.5 for shot in scene.shots}
    duration = 68.0
    first = render_sfx_track(scene, starts, duration, 9, tmp_path / "a.wav")
    second = render_sfx_track(scene, starts, duration, 9, tmp_path / "b.wav")
    assert hashlib.sha256(first.read_bytes()).digest() == hashlib.sha256(second.read_bytes()).digest()
    samples, rate = read_wav(first)
    assert rate == 48000 and samples.shape == (int(duration * 48000), 2)
    assert np.max(np.abs(samples)) <= 0.98
    for shot in scene.shots:
        onset = int((starts[shot.id] + 0.5) * rate)
        before = rms(samples[max(0, onset - 2400) : onset - 240])
        after = rms(samples[onset : onset + int(0.5 * rate)])
        assert after > before * 3 + 1e-4, shot.sound_cues[0].cue
    assert rms(samples[: int(0.45 * rate)]) < 1e-4


def test_gain_db_scales_cue(tmp_path: Path) -> None:
    scene = make_scene()
    quiet_shots = []
    for shot in scene.shots:
        data = shot.model_dump()
        data["sound_cues"][0]["gain_db"] = -26.0
        quiet_shots.append(data)
    quiet_scene = SceneSpec.model_validate({**scene.model_dump(), "shots": quiet_shots})
    starts = {shot.id: (shot.sequence - 1) * 4.5 for shot in scene.shots}
    loud, _ = read_wav(render_sfx_track(scene, starts, 68.0, 1, tmp_path / "loud.wav"))
    quiet, _ = read_wav(render_sfx_track(quiet_scene, starts, 68.0, 1, tmp_path / "quiet.wav"))
    ratio_db = 20 * np.log10(rms(loud) / rms(quiet))
    assert 15.0 < ratio_db < 25.0
