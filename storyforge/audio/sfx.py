"""Procedural sound effects for every ``SoundCue`` and the full-length SFX track.

Each cue is synthesized from scratch with numpy (filtered noise, pitch-swept
sines, FM bells, envelopes) so no recorded or licensed audio is used. Rendering
is deterministic: each cue draws from a random generator seeded by the run seed,
the shot id and the cue index.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

import numpy as np

from storyforge.audio.wav import (
    SAMPLE_RATE,
    adsr,
    bandpass_noise,
    db_to_gain,
    exp_decay,
    fade_edges,
    fft_filter,
    mix_into,
    pan_stereo,
    peak,
    sweep_filter,
    write_wav,
)
from storyforge.models.enums import SoundCue
from storyforge.models.specs import SceneSpec

CUE_PEAK = 0.9
TRACK_CEILING = 0.97

SfxSynth = Callable[[np.random.Generator, int], np.ndarray]


def _times(length: int, sample_rate: int) -> np.ndarray:
    return np.arange(length) / sample_rate


def _glide_phase(start_hz: float, end_hz: float, length: int, sample_rate: int, tau_s: float) -> np.ndarray:
    times = _times(length, sample_rate)
    frequency = end_hz + (start_hz - end_hz) * np.exp(-times / tau_s)
    return 2.0 * np.pi * np.cumsum(frequency) / sample_rate


def _thump(sample_rate: int, *, start_hz: float, end_hz: float, decay_s: float, length_s: float) -> np.ndarray:
    length = int(length_s * sample_rate)
    tone = np.sin(_glide_phase(start_hz, end_hz, length, sample_rate, 0.03)) * exp_decay(length, sample_rate, decay_s)
    return fade_edges(tone, sample_rate, 0.002)


def _fm_bell(
    sample_rate: int, frequency: float, length_s: float, decay_s: float, ratio: float = 1.4, index: float = 3.0
) -> np.ndarray:
    length = int(length_s * sample_rate)
    times = _times(length, sample_rate)
    modulator = np.sin(2.0 * np.pi * frequency * ratio * times) * index * exp_decay(length, sample_rate, decay_s * 0.5)
    tone = np.sin(2.0 * np.pi * frequency * times + modulator) * exp_decay(length, sample_rate, decay_s)
    attack = int(0.003 * sample_rate)
    tone[:attack] *= np.linspace(0.0, 1.0, attack)
    return fade_edges(tone, sample_rate, 0.005)


def _stereo(mono: np.ndarray, pan: float = 0.0) -> np.ndarray:
    return pan_stereo(mono, pan)


def synth_whoosh(rng: np.random.Generator, sample_rate: int) -> np.ndarray:
    length = int(0.8 * sample_rate)
    noise = rng.standard_normal(length)
    swept = sweep_filter(noise, sample_rate, 350.0, 2800.0, bandwidth_octaves=1.6)
    progress = np.linspace(0.0, 1.0, length)
    envelope = np.sin(np.pi * progress) ** 2
    mono = swept * envelope
    pan_curve = np.linspace(-0.7, 0.7, length)
    angle = (pan_curve + 1.0) * np.pi / 4.0
    return np.stack([mono * np.cos(angle), mono * np.sin(angle)], axis=1)


def synth_pop(rng: np.random.Generator, sample_rate: int) -> np.ndarray:
    length = int(0.16 * sample_rate)
    tone = np.sin(_glide_phase(1100.0, 320.0, length, sample_rate, 0.02)) * exp_decay(length, sample_rate, 0.035)
    click = bandpass_noise(rng, length, sample_rate, 1500.0, 6000.0) * exp_decay(length, sample_rate, 0.004)
    return _stereo(fade_edges(tone + click * 0.6, sample_rate, 0.001))


def synth_chime(rng: np.random.Generator, sample_rate: int) -> np.ndarray:
    length = int(1.8 * sample_rate)
    out = np.zeros((length, 2))
    base = 1046.5 * float(rng.choice([1.0, 1.122, 1.335]))
    for index, multiplier in enumerate((1.0, 1.5, 2.0)):
        partial_tone = np.zeros(length - index * int(0.09 * sample_rate))
        times = _times(partial_tone.shape[0], sample_rate)
        for ratio, amplitude in ((1.0, 1.0), (2.76, 0.35), (5.4, 0.12)):
            partial_tone += (
                amplitude
                * np.sin(2.0 * np.pi * base * multiplier * ratio * times)
                * np.exp(-times * (1.0 + ratio) / 1.4)
            )
        mix_into(
            out,
            _stereo(fade_edges(partial_tone, sample_rate, 0.003), -0.3 + 0.3 * index),
            index * int(0.09 * sample_rate),
        )
    return out


def synth_heartbeat(rng: np.random.Generator, sample_rate: int) -> np.ndarray:
    length = int(1.9 * sample_rate)
    out = np.zeros(length)
    lub = _thump(sample_rate, start_hz=95.0, end_hz=48.0, decay_s=0.07, length_s=0.3)
    dub = _thump(sample_rate, start_hz=80.0, end_hz=42.0, decay_s=0.06, length_s=0.25)
    for beat in range(2):
        onset = beat * 0.85 + float(rng.uniform(0.0, 0.02))
        mix_into(out, lub, int(onset * sample_rate))
        mix_into(out, dub * 0.7, int((onset + 0.24) * sample_rate))
    out = fft_filter(out, sample_rate, lowpass_hz=400.0, order=2)
    return _stereo(out)


def synth_rumble(rng: np.random.Generator, sample_rate: int) -> np.ndarray:
    length = int(2.4 * sample_rate)
    envelope = adsr(length, sample_rate, attack_s=0.5, decay_s=0.3, sustain=0.8, release_s=1.2)
    channels = []
    times = _times(length, sample_rate)
    for _ in range(2):
        noise = fft_filter(rng.standard_normal(length), sample_rate, lowpass_hz=120.0, highpass_hz=25.0, order=3)
        noise /= np.sqrt(np.mean(noise**2)) + 1e-9
        tone = np.sin(2.0 * np.pi * 36.0 * times) * 0.6 + np.sin(2.0 * np.pi * 72.0 * times) * 0.2
        channels.append((noise * 0.5 + tone) * envelope)
    return np.stack(channels, axis=1)


def synth_footsteps(rng: np.random.Generator, sample_rate: int) -> np.ndarray:
    length = int(1.9 * sample_rate)
    out = np.zeros((length, 2))
    step_length = int(0.12 * sample_rate)
    for step in range(4):
        onset = step * 0.42 + float(rng.uniform(-0.03, 0.03))
        scuff = bandpass_noise(rng, step_length, sample_rate, 250.0, 2500.0) * exp_decay(
            step_length, sample_rate, 0.025
        )
        knock = _thump(sample_rate, start_hz=160.0, end_hz=90.0, decay_s=0.03, length_s=0.12)
        hit = fade_edges(scuff * 1.4 + knock * 0.8, sample_rate, 0.001) * float(rng.uniform(0.75, 1.0))
        mix_into(out, _stereo(hit, -0.25 if step % 2 == 0 else 0.25), max(0, int(onset * sample_rate)))
    return out


def synth_door(rng: np.random.Generator, sample_rate: int) -> np.ndarray:
    creak_length = int(0.7 * sample_rate)
    times = _times(creak_length, sample_rate)
    wobble = np.cumsum(rng.standard_normal(creak_length)) / sample_rate * 40.0
    frequency = 330.0 + 120.0 * np.sin(np.pi * times / times[-1]) + wobble
    phase = 2.0 * np.pi * np.cumsum(frequency) / sample_rate
    creak = np.zeros(creak_length)
    for harmonic in range(1, 8):
        creak += np.sin(phase * harmonic) / harmonic
    grain = 0.6 + 0.4 * np.sign(np.sin(2.0 * np.pi * 28.0 * times))
    creak = fft_filter(creak * grain, sample_rate, lowpass_hz=2500.0, highpass_hz=200.0, order=2)
    creak *= adsr(creak_length, sample_rate, attack_s=0.05, sustain=1.0, release_s=0.15) * 0.5
    thud = _thump(sample_rate, start_hz=140.0, end_hz=60.0, decay_s=0.08, length_s=0.4)
    latch = bandpass_noise(rng, int(0.05 * sample_rate), sample_rate, 2000.0, 7000.0) * exp_decay(
        int(0.05 * sample_rate), sample_rate, 0.006
    )
    out = np.zeros(int(1.3 * sample_rate))
    mix_into(out, creak, 0)
    mix_into(out, thud, int(0.72 * sample_rate))
    mix_into(out, latch * 0.8, int(0.74 * sample_rate))
    return _stereo(out, 0.15)


def synth_glitch(rng: np.random.Generator, sample_rate: int) -> np.ndarray:
    length = int(0.6 * sample_rate)
    out = np.zeros((length, 2))
    position = 0
    while position < length - int(0.02 * sample_rate):
        piece_length = int(float(rng.uniform(0.015, 0.06)) * sample_rate)
        times = _times(piece_length, sample_rate)
        choice = int(rng.integers(0, 3))
        if choice == 0:
            frequency = float(rng.uniform(300.0, 2400.0))
            piece = np.sign(np.sin(2.0 * np.pi * frequency * times)) * 0.5
            piece = fft_filter(piece, sample_rate, lowpass_hz=7000.0, order=2)
        elif choice == 1:
            piece = rng.standard_normal(piece_length) * 0.4
            step = int(rng.integers(4, 16))
            piece = np.repeat(piece[::step], step)[:piece_length]
            piece = fft_filter(piece, sample_rate, lowpass_hz=8000.0, order=2)
        else:
            piece = np.zeros(piece_length)
        mix_into(out, _stereo(fade_edges(piece, sample_rate, 0.001), float(rng.uniform(-0.8, 0.8))), position)
        position += piece_length
    return out


def synth_gasp_sting(rng: np.random.Generator, sample_rate: int) -> np.ndarray:
    length = int(1.6 * sample_rate)
    times = _times(length, sample_rate)
    cluster = np.zeros(length)
    for semitone in (0, 1, 6, 11, 13):
        frequency = 220.0 * 2.0 ** (semitone / 12.0)
        for harmonic in range(1, 9):
            if frequency * harmonic > 6000.0:
                break
            cluster += np.sin(2.0 * np.pi * frequency * harmonic * times + float(rng.uniform(0, 6.28))) / harmonic
    cluster = fft_filter(cluster, sample_rate, lowpass_hz=3000.0, order=2)
    envelope = adsr(length, sample_rate, attack_s=0.015, decay_s=0.4, sustain=0.35, release_s=0.9)
    breath_length = int(0.35 * sample_rate)
    breath = bandpass_noise(rng, breath_length, sample_rate, 800.0, 5000.0) * np.linspace(0.0, 1.0, breath_length) ** 2
    out = np.zeros(length + breath_length)
    mix_into(out, fade_edges(breath, sample_rate, 0.01) * 0.6, 0)
    mix_into(out, cluster / (np.max(np.abs(cluster)) + 1e-9) * envelope, breath_length)
    left = out
    right = np.concatenate([np.zeros(int(0.006 * sample_rate)), out])[: out.shape[0]]
    return np.stack([left, right], axis=1)


def synth_crowd_murmur(rng: np.random.Generator, sample_rate: int) -> np.ndarray:
    length = int(2.8 * sample_rate)
    times = _times(length, sample_rate)
    out = np.zeros((length, 2))
    for _voice in range(9):
        center = float(rng.uniform(350.0, 1400.0))
        band = bandpass_noise(rng, length, sample_rate, center * 0.7, center * 1.5)
        syllable_rate = float(rng.uniform(3.0, 6.0))
        modulation = (
            np.clip(np.sin(2.0 * np.pi * syllable_rate * times + float(rng.uniform(0, 6.28))), 0.0, None) ** 1.5
        )
        mix_into(out, _stereo(band * modulation, float(rng.uniform(-0.8, 0.8))), 0)
    envelope = adsr(length, sample_rate, attack_s=0.5, sustain=1.0, release_s=0.8)
    return out * envelope[:, np.newaxis]


def synth_bell(rng: np.random.Generator, sample_rate: int) -> np.ndarray:
    frequency = 196.0 * float(rng.choice([1.0, 1.06]))
    length_s = 3.0
    tone = _fm_bell(sample_rate, frequency, length_s, 1.3, ratio=1.41, index=4.0)
    tone += 0.4 * _fm_bell(sample_rate, frequency * 2.01, length_s, 0.9, ratio=1.0, index=1.5)
    tone += 0.25 * _fm_bell(sample_rate, frequency * 2.98, length_s, 0.6, ratio=1.2, index=1.0)
    strike = _thump(sample_rate, start_hz=300.0, end_hz=150.0, decay_s=0.02, length_s=0.1)
    mix_into(tone, strike * 0.4, 0)
    return np.stack([tone, np.concatenate([np.zeros(int(0.004 * sample_rate)), tone])[: tone.shape[0]]], axis=1)


def synth_wind(rng: np.random.Generator, sample_rate: int) -> np.ndarray:
    length = int(3.2 * sample_rate)
    channels = []
    for _ in range(2):
        noise = rng.standard_normal(length)
        low = float(rng.uniform(250.0, 450.0))
        high = float(rng.uniform(800.0, 1400.0))
        gust = sweep_filter(noise, sample_rate, low, high, bandwidth_octaves=1.8)
        gust += sweep_filter(rng.standard_normal(length), sample_rate, high, low, bandwidth_octaves=1.4) * 0.6
        channels.append(gust)
    stereo = np.stack(channels, axis=1)
    envelope = adsr(length, sample_rate, attack_s=0.9, sustain=0.9, release_s=1.3)
    return stereo * envelope[:, np.newaxis]


def synth_tick(rng: np.random.Generator, sample_rate: int) -> np.ndarray:
    length = int(2.1 * sample_rate)
    out = np.zeros((length, 2))
    click_length = int(0.03 * sample_rate)
    for tick in range(4):
        frequency = 2600.0 if tick % 2 == 0 else 2100.0
        click = np.sin(2.0 * np.pi * frequency * _times(click_length, sample_rate)) * exp_decay(
            click_length, sample_rate, 0.004
        )
        click += bandpass_noise(rng, click_length, sample_rate, 3000.0, 9000.0) * exp_decay(
            click_length, sample_rate, 0.002
        )
        mix_into(
            out,
            _stereo(fade_edges(click, sample_rate, 0.0005), -0.2 if tick % 2 == 0 else 0.2),
            int(tick * 0.5 * sample_rate),
        )
    return out


def synth_impact(rng: np.random.Generator, sample_rate: int) -> np.ndarray:
    length = int(1.8 * sample_rate)
    boom = _thump(sample_rate, start_hz=110.0, end_hz=38.0, decay_s=0.45, length_s=1.8)
    burst = fft_filter(rng.standard_normal(length), sample_rate, lowpass_hz=900.0, order=2)
    burst /= np.sqrt(np.mean(burst**2)) + 1e-9
    burst *= exp_decay(length, sample_rate, 0.12) * 0.35
    crack_length = int(0.06 * sample_rate)
    crack = bandpass_noise(rng, crack_length, sample_rate, 1500.0, 8000.0) * exp_decay(crack_length, sample_rate, 0.01)
    mono = boom + burst
    mix_into(mono, crack * 0.9, 0)
    tail = np.concatenate([np.zeros(int(0.01 * sample_rate)), mono])[:length]
    return np.stack([mono, tail * 0.9 + mono * 0.1], axis=1)


def synth_sparkle(rng: np.random.Generator, sample_rate: int) -> np.ndarray:
    length = int(1.6 * sample_rate)
    out = np.zeros((length, 2))
    ping_length = int(0.35 * sample_rate)
    times = _times(ping_length, sample_rate)
    for _ in range(16):
        onset = float(rng.uniform(0.0, 1.1))
        frequency = float(rng.uniform(2200.0, 6500.0))
        ping = np.sin(2.0 * np.pi * frequency * times) * exp_decay(ping_length, sample_rate, 0.06)
        ping += 0.3 * np.sin(2.0 * np.pi * frequency * 2.01 * times) * exp_decay(ping_length, sample_rate, 0.03)
        level = float(rng.uniform(0.4, 1.0)) * (1.0 - onset / 1.4)
        mix_into(
            out,
            _stereo(fade_edges(ping, sample_rate, 0.002) * level, float(rng.uniform(-0.9, 0.9))),
            int(onset * sample_rate),
        )
    return out


SFX_SYNTHS: dict[SoundCue, SfxSynth] = {
    SoundCue.WHOOSH: synth_whoosh,
    SoundCue.POP: synth_pop,
    SoundCue.CHIME: synth_chime,
    SoundCue.HEARTBEAT: synth_heartbeat,
    SoundCue.RUMBLE: synth_rumble,
    SoundCue.FOOTSTEPS: synth_footsteps,
    SoundCue.DOOR: synth_door,
    SoundCue.GLITCH: synth_glitch,
    SoundCue.GASP_STING: synth_gasp_sting,
    SoundCue.CROWD_MURMUR: synth_crowd_murmur,
    SoundCue.BELL: synth_bell,
    SoundCue.WIND: synth_wind,
    SoundCue.TICK: synth_tick,
    SoundCue.IMPACT: synth_impact,
    SoundCue.SPARKLE: synth_sparkle,
}


def cue_seed(seed: int, shot_id: str, index: int, cue: SoundCue) -> int:
    digest = hashlib.sha256(f"{seed}:{shot_id}:{index}:{cue.value}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def synthesize_cue(cue: SoundCue, seed: int, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Synthesize one cue as stereo float audio peak-normalized to ``CUE_PEAK``."""
    rng = np.random.default_rng(seed)
    stereo = SFX_SYNTHS[cue](rng, sample_rate)
    if stereo.ndim == 1:
        stereo = pan_stereo(stereo, 0.0)
    stereo = fade_edges(stereo, sample_rate, 0.002)
    level = peak(stereo)
    if level > 1e-9:
        stereo = stereo * (CUE_PEAK / level)
    return stereo


def render_sfx_track(
    scene: SceneSpec,
    shot_starts: dict[str, float],
    duration_s: float,
    seed: int,
    out_path: Path,
) -> Path:
    """Place every shot's sound cues on a full-length stereo timeline and write a 48 kHz WAV."""
    total = round(duration_s * SAMPLE_RATE)
    timeline = np.zeros((total, 2))
    for shot in scene.shots:
        shot_start = shot_starts.get(shot.id)
        if shot_start is None:
            continue
        for index, cue_spec in enumerate(shot.sound_cues):
            start_s = shot_start + cue_spec.offset_s
            if start_s >= duration_s:
                continue
            clip = synthesize_cue(cue_spec.cue, cue_seed(seed, shot.id, index, cue_spec.cue))
            mix_into(timeline, clip * db_to_gain(cue_spec.gain_db), round(start_s * SAMPLE_RATE))
    level = peak(timeline)
    if level > TRACK_CEILING:
        timeline = np.tanh(timeline / level * 1.2) / np.tanh(1.2) * TRACK_CEILING
    return write_wav(Path(out_path), timeline, SAMPLE_RATE)
