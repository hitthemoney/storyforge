"""Original procedural ambient score synthesized with numpy.

The score is built from a mood-specific diatonic chord progression in the
``MusicSpec`` key and scale: warm detuned pads, a soft sub bass, felt-piano-like
plucks whose density follows the intensity curve, a subtle pulse through the
escalation, a riser into the twist and a resolving tonic chord with a fade at
the end. Everything is deterministic for a given seed. No external audio is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from storyforge.audio.wav import (
    SAMPLE_RATE,
    adsr,
    exp_decay,
    fade_edges,
    fft_filter,
    mix_into,
    normalize_peak,
    pan_stereo,
    remove_dc,
    sweep_filter,
    synthetic_reverb,
    write_wav,
)
from storyforge.models.enums import StoryMood
from storyforge.models.specs import MusicSpec

SCALE_INTERVALS: dict[str, list[int]] = {
    "major": [0, 2, 4, 5, 7, 9, 11],
    "minor": [0, 2, 3, 5, 7, 8, 10],
    "dorian": [0, 2, 3, 5, 7, 9, 10],
    "lydian": [0, 2, 4, 6, 7, 9, 11],
    "phrygian": [0, 1, 3, 5, 7, 8, 10],
}

NOTE_OFFSETS: dict[str, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

TWIST_FRACTION = 0.75
PEAK_DBFS = -3.0


@dataclass(frozen=True)
class MoodProfile:
    progression: tuple[int, ...]
    pluck_density: float
    pluck_decay_s: float
    pluck_brightness: float
    pad_brightness_hz: tuple[float, float]
    pulse_level: float
    pulse_style: str
    dissonance: float
    add_ninth: bool
    reverb_wet: float
    pad_level: float
    tempo_scale: float


MOOD_PROFILES: dict[StoryMood, MoodProfile] = {
    StoryMood.EERIE: MoodProfile(
        (0, 5, 3, 4), 0.3, 2.4, 0.45, (700.0, 1900.0), 0.45, "heartbeat", 0.45, True, 0.42, 0.55, 0.9
    ),
    StoryMood.HEARTWARMING: MoodProfile(
        (0, 4, 5, 3), 0.55, 1.8, 0.6, (1100.0, 3000.0), 0.25, "soft", 0.0, True, 0.3, 0.5, 1.0
    ),
    StoryMood.TENSE: MoodProfile(
        (0, 5, 6, 0), 0.45, 1.2, 0.55, (800.0, 2600.0), 1.0, "ostinato", 0.2, False, 0.28, 0.48, 1.05
    ),
    StoryMood.WHIMSICAL: MoodProfile(
        (0, 3, 4, 0), 0.8, 0.6, 0.85, (1400.0, 3600.0), 0.4, "soft", 0.0, False, 0.22, 0.4, 1.1
    ),
    StoryMood.MELANCHOLY: MoodProfile(
        (0, 5, 2, 6), 0.35, 2.6, 0.45, (800.0, 2200.0), 0.2, "soft", 0.05, True, 0.4, 0.55, 0.85
    ),
    StoryMood.TRIUMPHANT: MoodProfile(
        (0, 4, 5, 3), 0.6, 1.4, 0.7, (1300.0, 3800.0), 0.7, "ostinato", 0.0, False, 0.3, 0.5, 1.05
    ),
    StoryMood.MYSTERIOUS: MoodProfile(
        (0, 6, 5, 6), 0.4, 2.0, 0.5, (800.0, 2300.0), 0.45, "heartbeat", 0.3, True, 0.38, 0.52, 0.95
    ),
    # Ominous: low dark drones, slow and sparse; degree 1 is the flat second in phrygian (diminished in minor).
    StoryMood.OMINOUS: MoodProfile(
        (0, 1, 0, 5), 0.15, 3.0, 0.3, (450.0, 1300.0), 0.35, "heartbeat", 0.5, False, 0.46, 0.62, 0.8
    ),
}


def midi_to_hz(midi: float) -> float:
    return float(440.0 * 2.0 ** ((midi - 69.0) / 12.0))


def key_offset(key_root: str) -> int:
    offset = NOTE_OFFSETS[key_root[0].upper()]
    if key_root.endswith("#"):
        offset += 1
    elif key_root.endswith("b"):
        offset -= 1
    return offset % 12


def scale_note(scale: list[int], degree: int) -> int:
    """Semitone offset of a (possibly >7) scale degree relative to the tonic."""
    return scale[degree % 7] + 12 * (degree // 7)


def chord_notes(scale: list[int], degree: int, *, add_ninth: bool) -> list[int]:
    """Diatonic triad (plus optional 9th) on ``degree``, as semitone offsets from the tonic."""
    notes = [scale_note(scale, degree + step) for step in (0, 2, 4)]
    if add_ninth:
        notes.append(scale_note(scale, degree + 8))
    return notes


@dataclass(frozen=True)
class ChordEvent:
    start_s: float
    end_s: float
    root_midi: int
    notes_midi: tuple[int, ...]
    is_final: bool


def plan_chords(music: MusicSpec, duration_s: float, profile: MoodProfile, base_midi: int) -> list[ChordEvent]:
    scale = SCALE_INTERVALS[music.scale]
    tempo = music.tempo_bpm * profile.tempo_scale
    bar_s = 4.0 * 60.0 / tempo
    chord_s = 2.0 * bar_s if bar_s < 2.6 else bar_s
    ending_s = min(max(chord_s, 4.5), duration_s * 0.3)
    body_end = duration_s - ending_s
    events: list[ChordEvent] = []
    start = 0.0
    index = 0
    while start < body_end - 0.25 * chord_s:
        end = min(start + chord_s, body_end)
        if body_end - end < 0.5 * chord_s:
            end = body_end
        degree = profile.progression[index % len(profile.progression)]
        offsets = chord_notes(scale, degree, add_ninth=profile.add_ninth and index % 2 == 1)
        root = base_midi + scale_note(scale, degree)
        if root - base_midi > 7:
            root -= 12
            offsets = [offset - 12 for offset in offsets]
        events.append(ChordEvent(start, end, root, tuple(base_midi + offset for offset in offsets), is_final=False))
        start = end
        index += 1
    tonic = chord_notes(scale, 0, add_ninth=profile.add_ninth)
    events.append(
        ChordEvent(body_end, duration_s, base_midi, tuple(base_midi + offset for offset in tonic), is_final=True)
    )
    return events


def intensity_at(curve: list[float], times_s: np.ndarray, duration_s: float) -> np.ndarray:
    positions = np.linspace(0.0, duration_s, len(curve))
    return np.interp(times_s, positions, np.asarray(curve, dtype=np.float64))


def additive_saw(
    frequency: float, times: np.ndarray, phase: float, max_harmonics: int, ceiling_hz: float
) -> np.ndarray:
    """Band-limited soft sawtooth: harmonics above ``ceiling_hz`` are omitted so nothing aliases."""
    wave = np.zeros_like(times)
    for harmonic in range(1, max_harmonics + 1):
        if frequency * harmonic >= ceiling_hz:
            break
        wave += np.sin(2.0 * np.pi * frequency * harmonic * times + phase * harmonic) / harmonic**1.2
    return wave


def render_pads(
    events: list[ChordEvent], total: int, sample_rate: int, profile: MoodProfile, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Return (dark, bright) low-passed versions of the pad layer for intensity-driven crossfading."""
    pad = np.zeros((total, 2))
    overlap_s = 1.2
    for event in events:
        start = int(event.start_s * sample_rate)
        end = min(total, int((event.end_s + overlap_s) * sample_rate))
        if event.is_final:
            end = total
        length = end - start
        if length <= 0:
            continue
        times = np.arange(length) / sample_rate
        attack = 1.4 if event.start_s > 0 else 0.6
        release = overlap_s + 0.4 if not event.is_final else min(3.5, length / sample_rate * 0.6)
        envelope = adsr(length, sample_rate, attack_s=attack, decay_s=0.8, sustain=0.85, release_s=release)
        voicing = sorted({*event.notes_midi, event.notes_midi[0] + 12})
        for note_index, note in enumerate(voicing):
            frequency = midi_to_hz(note)
            weight = 1.0 / (1.0 + 0.25 * note_index)
            for detune_cents, pan in ((-7.0, -0.7), (0.0, 0.0), (7.0, 0.7)):
                detuned = frequency * 2.0 ** (detune_cents / 1200.0)
                phase = float(rng.uniform(0.0, 2.0 * np.pi))
                tone = additive_saw(detuned, times, phase, 6, 3200.0) * 0.6
                tone += np.sin(2.0 * np.pi * detuned * times + phase) * 0.8
                mix_into(pad, pan_stereo(tone * envelope * weight, pan), start)
    dark = fft_filter(pad, sample_rate, lowpass_hz=profile.pad_brightness_hz[0], order=2)
    bright = fft_filter(pad, sample_rate, lowpass_hz=profile.pad_brightness_hz[1], order=2)
    return dark, bright


def render_sub_bass(events: list[ChordEvent], total: int, sample_rate: int) -> np.ndarray:
    bass = np.zeros(total)
    for event in events:
        start = int(event.start_s * sample_rate)
        end = total if event.is_final else min(total, int((event.end_s + 0.3) * sample_rate))
        length = end - start
        if length <= 0:
            continue
        times = np.arange(length) / sample_rate
        frequency = midi_to_hz(event.root_midi - 12)
        while frequency > 110.0:
            frequency /= 2.0
        tone = np.sin(2.0 * np.pi * frequency * times) + 0.28 * np.sin(4.0 * np.pi * frequency * times)
        release = 0.5 if not event.is_final else min(3.5, length / sample_rate * 0.6)
        mix_into(bass, tone * adsr(length, sample_rate, attack_s=0.35, sustain=0.9, release_s=release), start)
    return bass


def felt_pluck(frequency: float, length_s: float, sample_rate: int, decay_s: float, brightness: float) -> np.ndarray:
    """Soft piano/pluck tone: slightly inharmonic partials decaying faster as they rise."""
    length = int(length_s * sample_rate)
    times = np.arange(length) / sample_rate
    tone = np.zeros(length)
    for partial in range(1, 9):
        partial_hz = frequency * partial * (1.0 + 0.0004 * partial * partial)
        if partial_hz > 9000.0:
            break
        amplitude = (brightness ** (partial - 1)) / partial
        tone += (
            amplitude
            * np.sin(2.0 * np.pi * partial_hz * times)
            * np.exp(-times * (1.0 + 0.9 * (partial - 1)) / decay_s)
        )
    attack = max(1, int(0.006 * sample_rate))
    tone[:attack] *= np.linspace(0.0, 1.0, attack)
    return fade_edges(tone, sample_rate, 0.01)


def render_plucks(
    events: list[ChordEvent],
    total: int,
    sample_rate: int,
    music: MusicSpec,
    profile: MoodProfile,
    rng: np.random.Generator,
    duration_s: float,
    twist_s: float,
    beat_s: float,
) -> np.ndarray:
    plucks = np.zeros((total, 2))
    step_s = beat_s / 2.0
    pattern = [0, 2, 1, 3, 2, 1, 0, 3]
    breath_end = twist_s + 2.0 * beat_s
    for event in events:
        tones = sorted({note + 12 for note in event.notes_midi} | {event.root_midi + 24})
        step_count = int((event.end_s - event.start_s) / step_s)
        for step in range(step_count):
            onset = event.start_s + step * step_s
            if onset >= duration_s - 1.0 or twist_s <= onset < breath_end:
                continue
            intensity = float(intensity_at(music.intensity_curve, np.array([onset]), duration_s)[0])
            probability = profile.pluck_density * (0.2 + 0.9 * intensity)
            if step % 4 == 0:
                probability += 0.25
            if event.is_final:
                probability = 0.9 if step in (0, 2, 4) else 0.0
            if rng.random() >= min(0.95, probability):
                continue
            note = tones[pattern[(step + event.root_midi) % len(pattern)] % len(tones)]
            if profile.dissonance > 0.0 and rng.random() < profile.dissonance * 0.35:
                note = event.root_midi + 13 + 12
            velocity = float(rng.uniform(0.55, 1.0)) * (1.0 if step % 2 == 0 else 0.75)
            length_s = min(profile.pluck_decay_s * 2.2, 4.0)
            tone = felt_pluck(midi_to_hz(note), length_s, sample_rate, profile.pluck_decay_s, profile.pluck_brightness)
            pan = float(rng.uniform(-0.55, 0.55))
            mix_into(plucks, pan_stereo(tone * velocity, pan), int(onset * sample_rate))
    return plucks


def render_pulse(
    events: list[ChordEvent],
    total: int,
    sample_rate: int,
    music: MusicSpec,
    profile: MoodProfile,
    duration_s: float,
    twist_s: float,
    beat_s: float,
) -> np.ndarray:
    """Subtle rhythmic pulse through the escalation (between ~30% of the story and the twist)."""
    pulse = np.zeros(total)
    if profile.pulse_level <= 0.0:
        return pulse
    start_s = duration_s * 0.3
    thump_length = int(0.35 * sample_rate)
    thump_times = np.arange(thump_length) / sample_rate
    sweep = 2.0 * np.pi * np.cumsum(48.0 + 50.0 * np.exp(-thump_times / 0.03)) / sample_rate
    thump = np.sin(sweep) * exp_decay(thump_length, sample_rate, 0.09)
    thump = fade_edges(thump, sample_rate, 0.003)
    step_s = beat_s / 2.0 if profile.pulse_style == "ostinato" else beat_s
    onset = start_s
    step = 0
    while onset < twist_s - 0.05:
        intensity = float(intensity_at(music.intensity_curve, np.array([onset]), duration_s)[0])
        ramp = min(1.0, (onset - start_s) / max(1.0, twist_s - start_s) * 1.5)
        level = profile.pulse_level * (0.35 + 0.65 * intensity) * (0.3 + 0.7 * ramp)
        event = next((chord for chord in events if chord.start_s <= onset < chord.end_s), events[-1])
        if profile.pulse_style == "ostinato":
            note_length = int(step_s * 0.9 * sample_rate)
            times = np.arange(note_length) / sample_rate
            frequency = midi_to_hz(event.root_midi - 12)
            while frequency > 130.0:
                frequency /= 2.0
            tone = additive_saw(frequency, times, 0.0, 8, 1200.0) * exp_decay(note_length, sample_rate, 0.12)
            accent = 1.0 if step % 2 == 0 else 0.7
            mix_into(pulse, fade_edges(tone, sample_rate, 0.004) * level * accent * 0.6, int(onset * sample_rate))
        elif profile.pulse_style == "heartbeat":
            mix_into(pulse, thump * level, int(onset * sample_rate))
            mix_into(pulse, thump * level * 0.6, int((onset + 0.22) * sample_rate))
            onset += beat_s
        else:
            mix_into(pulse, thump * level * 0.7, int(onset * sample_rate))
        onset += step_s
        step += 1
    return fft_filter(pulse, sample_rate, lowpass_hz=1500.0, order=2)


def render_riser(total: int, sample_rate: int, rng: np.random.Generator, twist_s: float, length_s: float) -> np.ndarray:
    """Noise swell plus rising tone that crescendos into the twist, followed by a soft bloom."""
    riser = np.zeros((total, 2))
    start_s = max(0.0, twist_s - length_s)
    length = int((twist_s - start_s) * sample_rate)
    if length <= sample_rate // 2:
        return riser
    times = np.arange(length) / sample_rate
    progress = times / times[-1]
    swell = progress**2.2
    for channel in range(2):
        noise = rng.standard_normal(length)
        swept = sweep_filter(noise, sample_rate, 300.0, 4500.0, bandwidth_octaves=1.4)
        swept /= np.sqrt(np.mean(swept**2)) + 1e-9
        riser[int(start_s * sample_rate) : int(start_s * sample_rate) + length, channel] += swept * swell * 0.35
    glide = 2.0 * np.pi * np.cumsum(180.0 * 2.0 ** (progress * 1.6)) / sample_rate
    tone = (np.sin(glide) + 0.3 * np.sin(2.0 * glide)) * swell * 0.25
    riser[int(start_s * sample_rate) : int(start_s * sample_rate) + length] += tone[:, np.newaxis]
    bloom_length = min(total - int(twist_s * sample_rate), int(2.5 * sample_rate))
    if bloom_length > 0:
        bloom_times = np.arange(bloom_length) / sample_rate
        boom_phase = 2.0 * np.pi * np.cumsum(42.0 + 40.0 * np.exp(-bloom_times / 0.08)) / sample_rate
        boom = np.sin(boom_phase) * exp_decay(bloom_length, sample_rate, 0.6)
        mix_into(riser, pan_stereo(fade_edges(boom, sample_rate, 0.004) * 0.9, 0.0), int(twist_s * sample_rate))
    return fade_edges(riser, sample_rate, 0.01)


def render_accents(accent_times: list[float], total: int, sample_rate: int, base_midi: int) -> np.ndarray:
    accents = np.zeros((total, 2))
    length = int(2.0 * sample_rate)
    times = np.arange(length) / sample_rate
    boom_phase = 2.0 * np.pi * np.cumsum(50.0 + 45.0 * np.exp(-times / 0.05)) / sample_rate
    boom = np.sin(boom_phase) * exp_decay(length, sample_rate, 0.35)
    carrier = midi_to_hz(base_midi + 24)
    modulator = np.sin(2.0 * np.pi * carrier * 1.4 * times) * 2.0 * exp_decay(length, sample_rate, 0.4)
    bell = np.sin(2.0 * np.pi * carrier * times + modulator) * exp_decay(length, sample_rate, 0.8) * 0.25
    hit = fade_edges(boom * 0.8 + bell, sample_rate, 0.003)
    for accent in accent_times:
        if 0.0 <= accent < total / sample_rate:
            mix_into(accents, pan_stereo(hit, 0.0), int(accent * sample_rate))
    return accents


def synthesize_score(
    music: MusicSpec,
    duration_s: float,
    seed: int,
    *,
    accent_times: list[float] | None = None,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Return the complete stereo score as a float array shaped (samples, 2)."""
    if duration_s <= 0:
        raise ValueError("music duration must be positive")
    rng = np.random.default_rng(seed)
    profile = MOOD_PROFILES.get(music.mood, MOOD_PROFILES[StoryMood.MYSTERIOUS])
    total = round(duration_s * sample_rate)
    base_midi = 48 + key_offset(music.key_root)
    if base_midi > 53:
        base_midi -= 12
    beat_s = 60.0 / (music.tempo_bpm * profile.tempo_scale)
    events = plan_chords(music, duration_s, profile, base_midi)
    boundaries = [event.start_s for event in events if 0.5 * duration_s < event.start_s < 0.85 * duration_s]
    twist_s = min(
        boundaries, key=lambda value: abs(value - TWIST_FRACTION * duration_s), default=TWIST_FRACTION * duration_s
    )

    times = np.arange(total) / sample_rate
    intensity = intensity_at(music.intensity_curve, times, duration_s)
    dark_pad, bright_pad = render_pads(events, total, sample_rate, profile, rng)
    brightness = np.clip(intensity, 0.0, 1.0)[:, np.newaxis]
    pads = dark_pad * (1.0 - brightness) + bright_pad * brightness
    pads *= (0.5 + 0.7 * intensity)[:, np.newaxis]

    sub = render_sub_bass(events, total, sample_rate)
    plucks = render_plucks(events, total, sample_rate, music, profile, rng, duration_s, twist_s, beat_s)
    pulse = render_pulse(events, total, sample_rate, music, profile, duration_s, twist_s, beat_s)
    riser = render_riser(total, sample_rate, rng, twist_s, min(8.0, duration_s * 0.12))
    accents = render_accents(sorted(accent_times or []), total, sample_rate, base_midi)

    pad_peak = np.max(np.abs(pads)) + 1e-9
    pluck_peak = np.max(np.abs(plucks)) + 1e-9
    sub_peak = np.max(np.abs(sub)) + 1e-9
    pulse_peak = np.max(np.abs(pulse)) + 1e-9
    score = pads / pad_peak * profile.pad_level
    score += plucks / pluck_peak * 0.34
    score += pan_stereo(sub / sub_peak * 0.32, 0.0)
    score += pan_stereo(pulse / pulse_peak * 0.22 * profile.pulse_level, 0.0)
    score = synthetic_reverb(score, sample_rate, rng, decay_s=2.6, wet=profile.reverb_wet, damping_hz=4200.0)
    score += riser * 0.5 + accents * 0.45

    fade_in = min(total, int(0.4 * sample_rate))
    score[:fade_in] *= np.linspace(0.0, 1.0, fade_in)[:, np.newaxis] ** 2
    fade_out = min(total, int(min(3.5, duration_s * 0.08) * sample_rate))
    score[total - fade_out :] *= (np.linspace(1.0, 0.0, fade_out) ** 2)[:, np.newaxis]

    score = fft_filter(score, sample_rate, highpass_hz=28.0, lowpass_hz=14000.0, order=2)
    score = remove_dc(score)
    score = normalize_peak(score, PEAK_DBFS)
    tail = min(total, int(0.05 * sample_rate))
    score[total - tail :] *= np.linspace(1.0, 0.0, tail)[:, np.newaxis]
    return score


def generate_music(
    music: MusicSpec,
    duration_s: float,
    seed: int,
    out_path: Path,
    *,
    accent_times: list[float] | None = None,
) -> Path:
    """Synthesize the score and write a 48 kHz stereo 16-bit WAV to ``out_path``."""
    score = synthesize_score(music, duration_s, seed, accent_times=accent_times)
    return write_wav(Path(out_path), score, SAMPLE_RATE)
