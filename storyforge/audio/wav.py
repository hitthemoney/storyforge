"""Small numpy helpers for reading, writing and shaping PCM WAV audio.

All synthesis in StoryForge works on float64 arrays in the range [-1, 1] shaped
``(samples,)`` for mono or ``(samples, channels)`` for multichannel audio.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 48_000
INT16_MAX = 32767.0


def db_to_gain(decibels: float) -> float:
    return float(10.0 ** (decibels / 20.0))


def gain_to_db(gain: float) -> float:
    return float(20.0 * np.log10(max(gain, 1e-12)))


def ensure_2d(samples: np.ndarray) -> np.ndarray:
    return samples[:, np.newaxis] if samples.ndim == 1 else samples


def write_wav(path: Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Path:
    """Write float samples as 16-bit PCM (clipped to [-1, 1]) and return ``path``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = ensure_2d(np.asarray(samples, dtype=np.float64))
    clipped = np.clip(data, -1.0, 1.0)
    pcm = np.round(clipped * INT16_MAX).astype("<i2")
    temp_path = out_path.with_name(out_path.name + ".partial")
    with wave.open(str(temp_path), "wb") as handle:
        handle.setnchannels(pcm.shape[1])
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.tobytes())
    temp_path.replace(out_path)
    return out_path


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read a 16-bit (or 24/32-bit integer) PCM WAV into a float array shaped (samples, channels)."""
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        raw = handle.readframes(handle.getnframes())
    if width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    elif width == 3:
        bytes_view = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        as_int = (
            bytes_view[:, 0].astype(np.int32)
            | (bytes_view[:, 1].astype(np.int32) << 8)
            | (bytes_view[:, 2].astype(np.int32) << 16)
        )
        as_int = np.where(as_int >= 1 << 23, as_int - (1 << 24), as_int)
        data = as_int.astype(np.float64) / float(1 << 23)
    elif width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported WAV sample width {width}")
    return data.reshape(-1, channels), rate


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes() / float(handle.getframerate())


def peak(samples: np.ndarray) -> float:
    return float(np.max(np.abs(samples))) if samples.size else 0.0


def rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0


def rms_db(samples: np.ndarray) -> float:
    return gain_to_db(rms(samples))


def normalize_peak(samples: np.ndarray, target_dbfs: float = -3.0) -> np.ndarray:
    current = peak(samples)
    if current <= 1e-9:
        return samples
    return samples * (db_to_gain(target_dbfs) / current)


def remove_dc(samples: np.ndarray) -> np.ndarray:
    return samples - np.mean(samples, axis=0, keepdims=True)


def butterworth_response(
    frequencies: np.ndarray, cutoff_hz: float, order: int, *, highpass: bool = False
) -> np.ndarray:
    ratio = np.maximum(frequencies, 1e-6) / max(cutoff_hz, 1e-6)
    if highpass:
        ratio = 1.0 / ratio
    return 1.0 / np.sqrt(1.0 + ratio ** (2 * order))


def fft_filter(
    samples: np.ndarray,
    sample_rate: int,
    *,
    lowpass_hz: float | None = None,
    highpass_hz: float | None = None,
    order: int = 2,
) -> np.ndarray:
    """Zero-phase Butterworth-magnitude filter applied in the frequency domain along axis 0."""
    if samples.shape[0] == 0 or (lowpass_hz is None and highpass_hz is None):
        return samples
    length = samples.shape[0]
    padded = 1 << int(np.ceil(np.log2(length + 1024)))
    spectrum = np.fft.rfft(samples, n=padded, axis=0)
    frequencies = np.fft.rfftfreq(padded, 1.0 / sample_rate)
    response = np.ones_like(frequencies)
    if lowpass_hz is not None:
        response *= butterworth_response(frequencies, lowpass_hz, order)
    if highpass_hz is not None:
        response *= butterworth_response(frequencies, highpass_hz, order, highpass=True)
    if samples.ndim == 2:
        response = response[:, np.newaxis]
    return np.fft.irfft(spectrum * response, n=padded, axis=0)[:length]


def bandpass_noise(
    rng: np.random.Generator,
    length: int,
    sample_rate: int,
    low_hz: float,
    high_hz: float,
    order: int = 2,
) -> np.ndarray:
    noise = rng.standard_normal(length)
    filtered = fft_filter(noise, sample_rate, lowpass_hz=high_hz, highpass_hz=low_hz, order=order)
    level = rms(filtered)
    return filtered / level * 0.3 if level > 1e-9 else filtered


def adsr(
    length: int,
    sample_rate: int,
    *,
    attack_s: float,
    decay_s: float = 0.0,
    sustain: float = 1.0,
    release_s: float = 0.0,
) -> np.ndarray:
    """Linear-attack, exponential-ish decay/release envelope of exactly ``length`` samples."""
    envelope = np.full(length, sustain, dtype=np.float64)
    attack = min(length, max(1, int(attack_s * sample_rate)))
    envelope[:attack] = np.linspace(0.0, 1.0, attack, endpoint=False) ** 1.5
    decay = min(length - attack, int(decay_s * sample_rate))
    if decay > 0:
        curve = np.linspace(0.0, 1.0, decay)
        envelope[attack : attack + decay] = 1.0 - (1.0 - sustain) * (1.0 - (1.0 - curve) ** 2)
    release = min(length - attack - decay, int(release_s * sample_rate))
    if release > 0:
        start_level = envelope[length - release - 1] if length - release - 1 >= 0 else sustain
        envelope[length - release :] = start_level * np.linspace(1.0, 0.0, release) ** 2
    return envelope


def exp_decay(length: int, sample_rate: int, decay_s: float) -> np.ndarray:
    times = np.arange(length) / sample_rate
    return np.exp(-times / max(decay_s, 1e-4))


def fade_edges(samples: np.ndarray, sample_rate: int, fade_s: float = 0.005) -> np.ndarray:
    """Short raised-cosine fades at both ends to prevent clicks."""
    count = min(samples.shape[0] // 2, int(fade_s * sample_rate))
    if count <= 0:
        return samples
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, count))
    result = samples.copy()
    if result.ndim == 2:
        ramp = ramp[:, np.newaxis]
    result[:count] *= ramp
    result[-count:] *= ramp[::-1]
    return result


def pan_stereo(mono: np.ndarray, pan: float) -> np.ndarray:
    """Equal-power pan; ``pan`` is -1 (left) .. 1 (right)."""
    angle = (np.clip(pan, -1.0, 1.0) + 1.0) * np.pi / 4.0
    return np.stack([mono * np.cos(angle), mono * np.sin(angle)], axis=1)


def mix_into(timeline: np.ndarray, clip: np.ndarray, start_index: int) -> None:
    """Add ``clip`` into ``timeline`` at ``start_index`` in place, truncating at the end."""
    if start_index >= timeline.shape[0] or clip.shape[0] == 0:
        return
    if start_index < 0:
        clip = clip[-start_index:]
        start_index = 0
    end = min(timeline.shape[0], start_index + clip.shape[0])
    piece = clip[: end - start_index]
    if timeline.ndim == 2 and piece.ndim == 1:
        piece = piece[:, np.newaxis]
    timeline[start_index:end] += piece


def sweep_filter(
    samples: np.ndarray,
    sample_rate: int,
    center_start_hz: float,
    center_end_hz: float,
    *,
    bandwidth_octaves: float = 1.2,
    frame_size: int = 2048,
) -> np.ndarray:
    """Time-varying band-pass (log-sweep of the center frequency) via windowed overlap-add."""
    length = samples.shape[0]
    if length == 0:
        return samples
    hop = frame_size // 2
    frame_count = int(np.ceil(length / hop)) + 1
    padded = np.zeros((frame_count + 1) * hop + frame_size)
    padded[hop : hop + length] = samples
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(frame_size) / frame_size)
    indices = np.arange(frame_size)[np.newaxis, :] + hop * np.arange(frame_count)[:, np.newaxis]
    frames = padded[indices] * window
    spectrum = np.fft.rfft(frames, axis=1)
    frequencies = np.fft.rfftfreq(frame_size, 1.0 / sample_rate)
    progress = np.linspace(0.0, 1.0, frame_count)[:, np.newaxis]
    centers = center_start_hz * (center_end_hz / center_start_hz) ** progress
    distance = np.log2(np.maximum(frequencies[np.newaxis, :], 1.0) / centers)
    response = np.exp(-0.5 * (distance / (bandwidth_octaves / 2.0)) ** 2)
    filtered = np.fft.irfft(spectrum * response, n=frame_size, axis=1)
    output = np.zeros_like(padded)
    np.add.at(output, indices, filtered)
    return output[hop : hop + length]


def convolve_fft(signal: np.ndarray, impulse: np.ndarray) -> np.ndarray:
    """Linear convolution of a mono signal with a mono impulse response, truncated to the signal length."""
    total = signal.shape[0] + impulse.shape[0] - 1
    size = 1 << int(np.ceil(np.log2(max(total, 2))))
    result = np.fft.irfft(np.fft.rfft(signal, n=size) * np.fft.rfft(impulse, n=size), n=size)
    return result[: signal.shape[0]]


def synthetic_reverb(
    stereo: np.ndarray,
    sample_rate: int,
    rng: np.random.Generator,
    *,
    decay_s: float = 2.2,
    wet: float = 0.25,
    damping_hz: float = 5000.0,
    predelay_s: float = 0.02,
) -> np.ndarray:
    """Decorrelated stereo reverb from exponentially decaying filtered noise impulse responses."""
    length = int(decay_s * 1.6 * sample_rate)
    times = np.arange(length) / sample_rate
    envelope = np.exp(-6.9 * times / decay_s)
    predelay = int(predelay_s * sample_rate)
    channels = []
    for channel in range(stereo.shape[1]):
        impulse = rng.standard_normal(length) * envelope
        impulse = fft_filter(impulse, sample_rate, lowpass_hz=damping_hz, highpass_hz=120.0, order=1)
        impulse = np.concatenate([np.zeros(predelay), impulse])
        impulse /= np.sqrt(np.sum(impulse**2)) + 1e-12
        channels.append(convolve_fft(stereo[:, channel], impulse))
    wet_signal = np.stack(channels, axis=1)
    return stereo * (1.0 - wet) + wet_signal * wet * 1.4
