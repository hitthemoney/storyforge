"""Text-to-speech providers and per-shot narration synthesis.

Provider order (``select_tts_provider``):
    1. ElevenLabs (``ELEVENLABS_API_KEY``), stock voices, with word timestamps.
    2. An OpenAI-compatible ``/audio/speech`` endpoint (``STORYFORGE_TTS_URL``), e.g. a
       local Kokoro server (Kokoro-FastAPI or ``scripts/kokoro_server.py``).
    3. In-process Kokoro (``kokoro-onnx``) when installed and its model files are present.
    4. macOS ``say`` with installed stock English voices.
    5. ``FixtureTTS`` synthetic speech-like audio, only inside the test suite.

The narrator is a young, eerie voice: after synthesis it is pitch-shifted up with FFmpeg
(tempo preserved, so durations and word timings are unchanged). The shift comes from
``STORYFORGE_VOICE_PITCH`` (semitones) or the provider default: +2 for Kokoro, 0 for
ElevenLabs (its default stock voice is already young), +4 for macOS ``say`` and other
OpenAI-compatible voices. Character dialogue voices are not shifted by that narrator pitch.

Pace and tone (REVISE2): every voice speaks at ``STORYFORGE_TTS_SPEED`` (default 1.1). Each
utterance also carries a delivery (``storyforge.audio.delivery``): dialogue lines use their
``delivery`` tag at full strength and narration uses the shot's ``narration_delivery`` (or the
emotion of the shot's acting) at half strength. A delivery multiplies the synthesis speed,
adds a pitch offset (rubberband, tempo preserved) and applies gain plus light dynamics.
Durations always come from the processed audio, so retiming and captions stay valid.

StoryForge never clones voices. API keys are read from the environment, sent
only in request headers and never logged or persisted.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import httpx
import numpy as np

from storyforge.audio.base import (
    ShotAudio,
    SpokenSegment,
    SynthesisResult,
    TTSError,
    TTSProvider,
    VoiceProfile,
    WordTiming,
    effective_speed,
)
from storyforge.audio.delivery import (
    NARRATION_DELIVERY_STRENGTH,
    delivery_filters,
    delivery_params,
    delivery_text,
)
from storyforge.audio.kokoro import (
    KOKORO_DEFAULT_PITCH_SEMITONES,
    KOKORO_NARRATOR_VOICE,
    KokoroTTS,
    kokoro_narrator_for_protagonist,
    kokoro_voice_for,
)
from storyforge.audio.wav import SAMPLE_RATE, fade_edges, fft_filter, read_wav, wav_duration, write_wav
from storyforge.config import testing_mode
from storyforge.credentials import register_secret, sanitize
from storyforge.models.enums import CharacterRole, Delivery, Expression
from storyforge.models.specs import CharacterSpec, DialogueLine, SceneSpec, ShotSpec, tokenize_words
from storyforge.video.ffmpeg import MediaError, run_ffmpeg

SEGMENT_GAP_S = 0.15
NARRATION_TO_DIALOGUE_GAP_S = 0.22
TRIM_THRESHOLD_DBFS = -48.0
TRIM_KEEP_S = 0.04
CACHE_VERSION = "tts-cache-v4"
HTTP_TIMEOUT_S = 90.0
HTTP_ATTEMPTS = 4

_WORD_SPAN_RE = re.compile(r"[A-Za-z0-9']+(?:[-’][A-Za-z0-9']+)*")


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def convert_to_wav(source: Path, destination: Path, *, sample_rate: int = SAMPLE_RATE) -> Path:
    """Convert any audio file FFmpeg can read into mono 16-bit PCM WAV at ``sample_rate``."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(destination),
        ],
        timeout_s=300,
    )
    return destination


def estimate_word_timings(text: str, duration_s: float, *, lead_s: float = 0.0) -> list[WordTiming]:
    """Distribute ``duration_s`` over the words of ``text`` by character length plus punctuation pauses."""
    matches = list(_WORD_SPAN_RE.finditer(text))
    if not matches or duration_s <= 0:
        return []
    weights: list[float] = []
    pauses: list[float] = []
    for index, match in enumerate(matches):
        word = match.group(0)
        vowel_groups = len(re.findall(r"[aeiouy]+", word.lower()))
        weights.append(1.6 + len(word) * 0.75 + max(1, vowel_groups) * 0.6)
        following_end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        between = text[match.end() : following_end]
        if index + 1 == len(matches):
            pauses.append(0.0)
        elif any(mark in between for mark in ".!?…"):
            pauses.append(4.0)
        elif any(mark in between for mark in ",;:—–-"):
            pauses.append(2.2)
        else:
            pauses.append(0.0)
    total_units = sum(weights) + sum(pauses)
    scale = duration_s / total_units
    timings: list[WordTiming] = []
    cursor = lead_s
    for match, weight, pause in zip(matches, weights, pauses, strict=True):
        start = cursor
        end = start + weight * scale
        timings.append(WordTiming(word=match.group(0), start_s=round(start, 4), end_s=round(end, 4)))
        cursor = end + pause * scale
    return timings


def word_timings_from_alignment(characters: list[str], starts: list[float], ends: list[float]) -> list[WordTiming]:
    """Build word timings from per-character alignment (ElevenLabs ``with-timestamps``)."""
    if not characters or len(characters) != len(starts) or len(starts) != len(ends):
        return []
    joined = "".join(characters)
    if len(joined) != len(characters):
        return []
    timings: list[WordTiming] = []
    for match in _WORD_SPAN_RE.finditer(joined):
        start = float(starts[match.start()])
        end = float(ends[match.end() - 1])
        timings.append(WordTiming(word=match.group(0), start_s=round(start, 4), end_s=round(max(end, start + 0.02), 4)))
    return timings


def detect_pauses(samples: np.ndarray, sample_rate: int, *, min_pause_s: float = 0.07) -> list[tuple[float, float]]:
    """Return (start, end) seconds of quiet gaps inside speech (below -38 dB of the clip peak)."""
    mono = samples[:, 0] if samples.ndim == 2 else samples
    window = max(1, int(0.01 * sample_rate))
    count = mono.size // window
    if count < 3:
        return []
    frames = np.sqrt(np.mean(np.square(mono[: count * window].reshape(count, window)), axis=1))
    threshold = float(np.max(frames)) * 10.0 ** (-38.0 / 20.0)
    quiet = frames < threshold
    pauses: list[tuple[float, float]] = []
    index = 0
    while index < count:
        if quiet[index]:
            end = index
            while end < count and quiet[end]:
                end += 1
            if index > 0 and end < count and (end - index) * window / sample_rate >= min_pause_s:
                pauses.append((index * window / sample_rate, end * window / sample_rate))
            index = end
        else:
            index += 1
    return pauses


def aligned_word_timings(text: str, samples: np.ndarray, sample_rate: int, *, lead_s: float = 0.0) -> list[WordTiming]:
    """Estimate word timings, snapping clause boundaries (punctuation) to pauses detected in the audio."""
    duration = samples.shape[0] / sample_rate
    speech_start = TRIM_KEEP_S
    speech_end = max(speech_start + 0.05, duration - TRIM_KEEP_S)
    clauses = [clause for clause in re.split(r"(?<=[.,;:!?…—])\s+", text.strip()) if tokenize_words(clause)]
    pauses = detect_pauses(samples, sample_rate)
    if len(clauses) < 2 or len(pauses) < len(clauses) - 1:
        return estimate_word_timings(text, speech_end - speech_start, lead_s=lead_s + speech_start)
    weights = [sum(1.6 + len(word) * 0.75 for word in tokenize_words(clause)) for clause in clauses]
    total_weight = sum(weights)
    expected: list[float] = []
    running = 0.0
    for weight in weights[:-1]:
        running += weight
        expected.append(speech_start + (speech_end - speech_start) * running / total_weight)
    chosen: list[tuple[float, float]] = []
    available = sorted(pauses)
    for target in expected:
        candidates = [pause for pause in available if not chosen or pause[0] >= chosen[-1][1]]
        if not candidates:
            return estimate_word_timings(text, speech_end - speech_start, lead_s=lead_s + speech_start)
        best = min(candidates, key=lambda pause: abs((pause[0] + pause[1]) / 2.0 - target))
        if abs((best[0] + best[1]) / 2.0 - target) > 0.35 * (speech_end - speech_start):
            return estimate_word_timings(text, speech_end - speech_start, lead_s=lead_s + speech_start)
        chosen.append(best)
    boundaries = [speech_start] + [value for pause in chosen for value in pause] + [speech_end]
    timings: list[WordTiming] = []
    for clause_index, clause in enumerate(clauses):
        start = boundaries[2 * clause_index]
        end = boundaries[2 * clause_index + 1]
        timings.extend(estimate_word_timings(clause, max(0.05, end - start), lead_s=lead_s + start))
    return timings


def trim_silence(samples: np.ndarray, sample_rate: int) -> tuple[np.ndarray, float]:
    """Lightly trim leading/trailing silence; returns (trimmed, seconds removed from the start)."""
    mono = samples[:, 0] if samples.ndim == 2 else samples
    if mono.size == 0:
        return mono, 0.0
    window = max(1, int(0.01 * sample_rate))
    padded_length = int(np.ceil(mono.size / window)) * window
    blocks = np.zeros(padded_length)
    blocks[: mono.size] = np.abs(mono)
    block_peaks = blocks.reshape(-1, window).max(axis=1)
    threshold = 10.0 ** (TRIM_THRESHOLD_DBFS / 20.0)
    loud = np.nonzero(block_peaks > threshold)[0]
    if loud.size == 0:
        return mono, 0.0
    keep = int(TRIM_KEEP_S * sample_rate)
    start = max(0, loud[0] * window - keep)
    end = min(mono.size, (loud[-1] + 1) * window + keep * 2)
    return fade_edges(mono[start:end].copy(), sample_rate, 0.004), start / sample_rate


@lru_cache(maxsize=1)
def ffmpeg_has_rubberband() -> bool:
    """True when this FFmpeg build includes the ``rubberband`` filter (higher quality pitch shifting)."""
    try:
        completed = run_ffmpeg(["-filters"], timeout_s=30)
    except MediaError:
        return False
    return any(line.split()[1:2] == ["rubberband"] for line in completed.stdout.splitlines() if line.strip())


# "resample" (asetrate + atempo) sounded cleanest in listening tests: rubberband added rasp (default window) or a
# reverb-like smear (long window). Set to "rubberband" to switch back.
PITCH_METHOD = "resample"


def pitch_filter(semitones: float, sample_rate: int, *, rubberband: bool) -> str:
    """FFmpeg filter that shifts pitch by ``semitones`` while keeping the tempo (and so the duration) unchanged."""
    ratio = 2.0 ** (float(semitones) / 12.0)
    if rubberband and PITCH_METHOD == "rubberband":
        # Speech-friendly settings: smooth transients, soft onset detector and a long window avoid the
        # raspy/phasey artifacts of the default (percussive) settings.
        return (
            f"rubberband=pitch={ratio:.6f}:tempo=1:formant=shifted:pitchq=quality:"
            "transients=smooth:detector=soft:window=long"
        )
    return f"asetrate={sample_rate * ratio:.3f},aresample={int(sample_rate)},atempo={1.0 / ratio:.6f}"


def voice_filter_chain(semitones: float, sample_rate: int, extra: list[str] | None = None, *, rubberband: bool) -> str:
    """Comma-joined FFmpeg ``-af`` chain: pitch shift (when non-zero) then delivery dynamics; "" when neutral."""
    filters: list[str] = []
    if abs(semitones) >= 1e-3:
        filters.append(pitch_filter(semitones, sample_rate, rubberband=rubberband))
    filters.extend(extra or [])
    return ",".join(filters)


def apply_pitch_shift(source: Path, destination: Path, semitones: float, filters: list[str] | None = None) -> Path:
    """Pitch-shift a WAV by ``semitones`` (tempo preserved) and apply optional delivery ``filters``.

    The output always has exactly the input's sample count, so durations and word timings are unchanged.
    """
    samples, rate = read_wav(source)
    needs_processing = bool(filters) or abs(semitones) >= 1e-3
    chain = voice_filter_chain(semitones, rate, filters, rubberband=ffmpeg_has_rubberband()) if needs_processing else ""
    if not chain or samples.shape[0] == 0:
        write_wav(destination, samples[:, 0], rate)
        return destination
    shifted_path = destination.with_name(destination.stem + "_pitch.wav")
    run_ffmpeg(
        [
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-af",
            chain,
            "-ac",
            "1",
            "-ar",
            str(rate),
            "-c:a",
            "pcm_s16le",
            str(shifted_path),
        ],
        timeout_s=300,
    )
    shifted, shifted_rate = read_wav(shifted_path)
    shifted_path.unlink(missing_ok=True)
    mono = shifted[:, 0] if shifted.ndim == 2 else shifted
    length = samples.shape[0]
    if mono.shape[0] >= length:
        mono = mono[:length]
    else:
        mono = np.concatenate([mono, np.zeros(length - mono.shape[0])])
    write_wav(destination, mono, shifted_rate)
    return destination


def _post_with_retries(
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, object],
    provider: str,
    params: dict[str, str] | None = None,
) -> httpx.Response:
    last_error = ""
    for attempt in range(HTTP_ATTEMPTS):
        try:
            with httpx.Client(timeout=httpx.Timeout(HTTP_TIMEOUT_S, connect=15.0)) as client:
                response = client.post(url, headers=headers, json=payload, params=params)
        except httpx.HTTPError as error:
            last_error = f"{type(error).__name__}: {error}"
        else:
            if response.status_code < 400:
                return response
            body = response.text[:300] if response.content else ""
            last_error = f"HTTP {response.status_code}: {body}"
            if response.status_code not in (408, 409, 425, 429) and response.status_code < 500:
                break
        if attempt + 1 < HTTP_ATTEMPTS:
            time.sleep(min(8.0, 0.8 * 2**attempt))
    raise TTSError(sanitize(f"{provider} request failed: {last_error}"))


# ---------------------------------------------------------------------------
# ElevenLabs
# ---------------------------------------------------------------------------

# Stock "premade" ElevenLabs voices (never cloned voices). The narrator default is the
# young, soft American female stock voice "Jessica"; override with ELEVENLABS_VOICE_ID
# (for example another stock voice from your ElevenLabs voice library).
ELEVENLABS_NARRATOR_VOICE = "cgSgspJ2msm6clMCkdW9"
ELEVENLABS_FEMALE_VOICES = [
    "EXAVITQu4vr4xnSDxMaL",
    "XB0fDUnXU5powFXDhCwa",
    "pFZP5JQG7iQjIQuC4Bku",
    "Xb7hH8MSUJpSbSDYk0k2",
    "21m00Tcm4TlvDq8ikWAM",
]
ELEVENLABS_MALE_VOICES = [
    "TX3LPaxmHKxFdv7VOQHJ",
    "N2lVS1w4EtoT3dr4eOWO",
    "onwK4e9ZLuTAKqWW03F9",
    "pqHfZKP75CvOlQylNhV4",
    "nPczCjzI2devNBz1zQrb",
    "JBFqnCBsd6RMkjVDRZzb",
]


def _gender_hint(hint: str) -> str | None:
    lowered = f" {hint.lower()} "
    if any(
        word in lowered for word in (" female", " woman", " girl", " she ", " her ", " mother", " grandma", " lady")
    ):
        return "female"
    if any(word in lowered for word in (" male", " man", " boy", " he ", " his ", " father", " grandpa", " gruff")):
        return "male"
    return None


def _alternating_pool(female: list[str], male: list[str], hint: str) -> list[str]:
    gender = _gender_hint(hint)
    interleaved = [voice for pair in zip(female, male, strict=False) for voice in pair]
    interleaved += female[len(male) :] + male[len(female) :]
    if gender == "female":
        return female + male
    if gender == "male":
        return male + female
    return interleaved


class ElevenLabsTTS(TTSProvider):
    name = "elevenlabs"
    production = True
    # The default stock narrator already sounds young; set STORYFORGE_VOICE_PITCH to shift it.
    default_pitch_semitones = 0.0

    def __init__(self, api_key: str | None = None, *, base_url: str = "https://api.elevenlabs.io/v1") -> None:
        self._api_key = (api_key if api_key is not None else os.environ.get("ELEVENLABS_API_KEY", "")).strip()
        if self._api_key:
            register_secret(self._api_key)
        self.base_url = base_url.rstrip("/")
        self.model_id = os.environ.get("ELEVENLABS_MODEL", "").strip() or "eleven_multilingual_v2"
        self.narrator_voice_id = os.environ.get("ELEVENLABS_VOICE_ID", "").strip() or ELEVENLABS_NARRATOR_VOICE

    def available(self) -> bool:
        return bool(self._api_key)

    def voice_for(self, role: str, index: int, hint: str = "") -> VoiceProfile:
        if role == "narrator":
            return VoiceProfile(role=role, voice_id=self.narrator_voice_id)
        pool = [voice for voice in _alternating_pool(ELEVENLABS_FEMALE_VOICES, ELEVENLABS_MALE_VOICES, hint)]
        pool = [voice for voice in pool if voice != self.narrator_voice_id]
        return VoiceProfile(role=role, voice_id=pool[(max(index, 1) - 1) % len(pool)])

    def synthesize(self, text: str, voice: VoiceProfile, out_path: Path) -> SynthesisResult:
        if not self._api_key:
            raise TTSError("ElevenLabs is not configured: set ELEVENLABS_API_KEY.")
        speed = effective_speed(voice, 0.7, 1.2)
        payload: dict[str, object] = {
            "text": text,
            "model_id": self.model_id,
            "voice_settings": {"stability": 0.5, "similarity_boost": 0.75, "style": 0.15, "speed": speed},
        }
        response = _post_with_retries(
            f"{self.base_url}/text-to-speech/{voice.voice_id}/with-timestamps",
            headers={"xi-api-key": self._api_key, "Content-Type": "application/json", "Accept": "application/json"},
            payload=payload,
            params={"output_format": "mp3_44100_128"},
            provider="ElevenLabs",
        )
        try:
            data = response.json()
            audio_bytes = base64.b64decode(data["audio_base64"])
        except (ValueError, KeyError, TypeError) as error:
            raise TTSError(f"ElevenLabs returned an unexpected response: {type(error).__name__}") from None
        alignment = data.get("normalized_alignment") or data.get("alignment") or {}
        timings = word_timings_from_alignment(
            list(alignment.get("characters", [])),
            list(alignment.get("character_start_times_seconds", [])),
            list(alignment.get("character_end_times_seconds", [])),
        )
        with tempfile.TemporaryDirectory(prefix="sf_eleven_") as temp_dir:
            mp3_path = Path(temp_dir) / "speech.mp3"
            mp3_path.write_bytes(audio_bytes)
            convert_to_wav(mp3_path, out_path)
        return SynthesisResult(
            path=str(out_path),
            duration_s=wav_duration(out_path),
            provider=self.name,
            voice_id=voice.voice_id,
            sample_rate=SAMPLE_RATE,
            word_timings=timings or None,
        )


# ---------------------------------------------------------------------------
# OpenAI-compatible endpoint
# ---------------------------------------------------------------------------

OPENAI_STOCK_VOICES = ["alloy", "echo", "fable", "onyx", "nova", "shimmer"]


class OpenAICompatibleTTS(TTSProvider):
    """``POST {STORYFORGE_TTS_URL}/audio/speech``. Defaults target a local Kokoro server (model ``kokoro``)."""

    name = "openai_compatible"
    production = True

    def __init__(self) -> None:
        self.base_url = os.environ.get("STORYFORGE_TTS_URL", "").strip().rstrip("/")
        self._api_key = os.environ.get("STORYFORGE_TTS_API_KEY", "").strip()
        if self._api_key:
            register_secret(self._api_key)
        self.model = os.environ.get("STORYFORGE_TTS_MODEL", "").strip() or "kokoro"
        self.kokoro = "kokoro" in self.model.lower()
        default_voice = KOKORO_NARRATOR_VOICE if self.kokoro else "fable"
        self.narrator_voice = os.environ.get("STORYFORGE_TTS_VOICE", "").strip() or default_voice
        self.default_pitch_semitones = KOKORO_DEFAULT_PITCH_SEMITONES if self.kokoro else 4.0

    def available(self) -> bool:
        return self.base_url.startswith(("http://", "https://"))

    def reachable(self, timeout_s: float = 3.0) -> bool:
        """True when the server answers HTTP at all (used so a stopped local Kokoro server falls back)."""
        if not self.available():
            return False
        try:
            with httpx.Client(timeout=httpx.Timeout(timeout_s)) as client:
                client.get(f"{self.base_url}/models")
        except httpx.HTTPError:
            return False
        return True

    def narrator_for_protagonist(self, gender: str | None) -> tuple[str, float] | None:
        if not self.kokoro:
            return None
        return kokoro_narrator_for_protagonist(gender, explicit_voice_env="STORYFORGE_TTS_VOICE")

    def voice_for(self, role: str, index: int, hint: str = "") -> VoiceProfile:
        if role == "narrator":
            return VoiceProfile(role=role, voice_id=self.narrator_voice)
        if self.kokoro:
            return VoiceProfile(
                role=role, voice_id=kokoro_voice_for(role, index, hint, narrator_voice=self.narrator_voice)
            )
        female = [voice for voice in ("nova", "shimmer", "alloy") if voice != self.narrator_voice]
        male = [voice for voice in ("echo", "onyx", "fable") if voice != self.narrator_voice]
        pool = _alternating_pool(female, male, hint)
        return VoiceProfile(role=role, voice_id=pool[(max(index, 1) - 1) % len(pool)])

    def synthesize(self, text: str, voice: VoiceProfile, out_path: Path) -> SynthesisResult:
        if not self.available():
            raise TTSError("OpenAI-compatible TTS is not configured: set STORYFORGE_TTS_URL.")
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        response = _post_with_retries(
            f"{self.base_url}/audio/speech",
            headers=headers,
            payload={
                "model": self.model,
                "voice": voice.voice_id,
                "input": text,
                "response_format": "wav",
                "speed": round(effective_speed(voice, 0.25, 4.0), 4),
            },
            provider="OpenAI-compatible TTS",
        )
        if not response.content:
            raise TTSError("OpenAI-compatible TTS returned empty audio")
        with tempfile.TemporaryDirectory(prefix="sf_oaitts_") as temp_dir:
            raw_path = Path(temp_dir) / "speech.audio"
            raw_path.write_bytes(response.content)
            convert_to_wav(raw_path, out_path)
        return SynthesisResult(
            path=str(out_path),
            duration_s=wav_duration(out_path),
            provider=self.name,
            voice_id=voice.voice_id,
            sample_rate=SAMPLE_RATE,
            word_timings=None,
        )


# ---------------------------------------------------------------------------
# macOS say
# ---------------------------------------------------------------------------

# Youngest-sounding natural voices first (Premium/Enhanced when installed). The novelty
# "Junior" voice is deliberately not a narrator choice: it is a robotic formant synth, and a
# natural voice such as Samantha pitched up a few semitones sounds more like a calm, eerie kid.
SAY_NARRATOR_PREFERENCE = [
    "Zoe (Premium)",
    "Ava (Premium)",
    "Allison (Premium)",
    "Zoe (Enhanced)",
    "Ava (Enhanced)",
    "Allison (Enhanced)",
    "Samantha (Enhanced)",
    "Susan (Enhanced)",
    "Nicky (Enhanced)",
    "Samantha",
    "Flo (English (US))",
    "Shelley (English (US))",
    "Kathy",
    "Karen",
    "Moira",
    "Tessa",
    "Daniel",
    "Alex",
]
SAY_NOVELTY_VOICES = frozenset(
    [
        "Junior",
        "Albert",
        "Bad News",
        "Bahh",
        "Bells",
        "Boing",
        "Bubbles",
        "Cellos",
        "Good News",
        "Jester",
        "Organ",
        "Superstar",
        "Trinoids",
        "Whisper",
        "Wobble",
        "Zarvox",
    ]
)
SAY_MALE_NAMES = ("evan", "tom", "alex", "daniel", "fred", "ralph", "reed", "eddy", "rocko", "rishi", "grandpa", "lee")
SAY_FEMALE_VOICES = [
    "Zoe (Premium)",
    "Ava (Premium)",
    "Samantha",
    "Karen",
    "Moira",
    "Tessa",
    "Kathy",
    "Shelley (English (US))",
    "Sandy (English (US))",
    "Flo (English (US))",
]
SAY_MALE_VOICES = [
    "Evan (Premium)",
    "Daniel",
    "Rishi",
    "Fred",
    "Reed (English (US))",
    "Eddy (English (US))",
    "Alex",
    "Ralph",
    "Rocko (English (US))",
]
SAY_CHILD_VOICES = ["Junior", "Flo (English (US))", "Sandy (English (US))"]
SAY_ELDER_VOICES = [
    "Grandpa (English (US))",
    "Grandma (English (US))",
    "Grandpa (English (UK))",
    "Grandma (English (UK))",
]


@lru_cache(maxsize=4)
def installed_say_voices(say_binary: str) -> tuple[str, ...]:
    """English voices reported by ``say -v ?`` on this machine."""
    try:
        completed = subprocess.run([say_binary, "-v", "?"], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return ()
    voices: list[str] = []
    for line in completed.stdout.splitlines():
        match = re.match(r"^(.*?)\s+([a-z]{2}_[A-Z0-9]{2,3})\s+#", line)
        if match and match.group(2).startswith("en_"):
            voices.append(match.group(1).strip())
    return tuple(voices)


def pick_say_narrator(installed: tuple[str, ...] | list[str], override: str = "") -> str:
    """Youngest-sounding installed narrator: override, preference list, any Premium/Enhanced female-ish voice."""
    override = override.strip()
    if override and override in installed:
        return override
    preference = SAY_NARRATOR_PREFERENCE
    premium = [voice for voice in preference if "(Premium)" in voice or "(Enhanced)" in voice]
    for voice in premium:
        if voice in installed:
            return voice
    for voice in installed:
        lowered = voice.lower()
        if ("(premium)" in lowered or "(enhanced)" in lowered) and not lowered.startswith(SAY_MALE_NAMES):
            return voice
    for voice in preference:
        if voice in installed:
            return voice
    natural = [voice for voice in installed if voice not in SAY_NOVELTY_VOICES]
    return (natural or list(installed) or ["Samantha"])[0]


def say_rate_wpm(voice: VoiceProfile) -> int:
    """macOS ``say`` words-per-minute: ``rate_wpm`` scaled by the speed multiplier (TTS speed x delivery)."""
    return round(max(90.0, min(360.0, voice.rate_wpm * voice.speed)))


class MacSayTTS(TTSProvider):
    name = "macos_say"
    production = True

    def __init__(self) -> None:
        self.say_binary = shutil.which("say") or ("/usr/bin/say" if Path("/usr/bin/say").exists() else None)

    def available(self) -> bool:
        return sys.platform == "darwin" and self.say_binary is not None and bool(self.voices())

    def voices(self) -> tuple[str, ...]:
        if self.say_binary is None:
            return ()
        return installed_say_voices(self.say_binary)

    def narrator_voice(self) -> str:
        return pick_say_narrator(self.voices(), os.environ.get("STORYFORGE_SAY_VOICE", ""))

    def voice_for(self, role: str, index: int, hint: str = "") -> VoiceProfile:
        installed = set(self.voices())
        narrator = self.narrator_voice()
        if role == "narrator":
            return VoiceProfile(role=role, voice_id=narrator)
        lowered = hint.lower()
        preferred: list[str] = []
        if any(word in lowered for word in ("child", "kid", "young", "little")):
            child_voices = list(SAY_CHILD_VOICES)
            if _gender_hint(hint) == "female":
                child_voices = child_voices[1:] + child_voices[:1]
            preferred += child_voices
        if any(word in lowered for word in ("elder", "old", "grand", "aged")):
            preferred += SAY_ELDER_VOICES
        pool = preferred + _alternating_pool(SAY_FEMALE_VOICES, SAY_MALE_VOICES, hint)
        ordered: list[str] = []
        for voice in pool:
            if voice in installed and voice != narrator and voice not in ordered:
                ordered.append(voice)
        if not ordered:
            ordered = [voice for voice in sorted(installed) if voice != narrator] or [narrator]
        return VoiceProfile(role=role, voice_id=ordered[(max(index, 1) - 1) % len(ordered)])

    def synthesize(self, text: str, voice: VoiceProfile, out_path: Path) -> SynthesisResult:
        if self.say_binary is None:
            raise TTSError("macOS 'say' is not available on this system")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="sf_say_") as temp_dir:
            text_path = Path(temp_dir) / "line.txt"
            text_path.write_text(text, encoding="utf-8")
            aiff_path = Path(temp_dir) / "line.aiff"
            argv = [
                self.say_binary,
                "-v",
                voice.voice_id,
                "-r",
                str(say_rate_wpm(voice)),
                "-o",
                str(aiff_path),
                "-f",
                str(text_path),
            ]
            try:
                completed = subprocess.run(argv, capture_output=True, text=True, timeout=180, check=False)
            except subprocess.TimeoutExpired:
                raise TTSError("macOS 'say' timed out") from None
            if completed.returncode != 0 or not aiff_path.exists() or aiff_path.stat().st_size == 0:
                raise TTSError(sanitize(f"macOS 'say' failed: {completed.stderr.strip()[-300:]}"))
            try:
                convert_to_wav(aiff_path, out_path)
            except MediaError as error:
                raise TTSError(f"could not convert 'say' output: {error}") from None
        return SynthesisResult(
            path=str(out_path),
            duration_s=wav_duration(out_path),
            provider=self.name,
            voice_id=voice.voice_id,
            sample_rate=SAMPLE_RATE,
            word_timings=None,
        )


# ---------------------------------------------------------------------------
# Fixture (tests only)
# ---------------------------------------------------------------------------


class FixtureTTS(TTSProvider):
    """Deterministic speech-like synthetic audio for the test suite. Never used in production."""

    name = "fixture"
    production = False
    default_pitch_semitones = 0.0

    def available(self) -> bool:
        return testing_mode()

    def voice_for(self, role: str, index: int, hint: str = "") -> VoiceProfile:
        pitch = 0.0 if role == "narrator" else ((index * 0.13) % 0.6) - 0.3
        return VoiceProfile(
            role=role, voice_id=f"fixture_{'narrator' if role == 'narrator' else index}", pitch_shift=pitch
        )

    def synthesize(self, text: str, voice: VoiceProfile, out_path: Path) -> SynthesisResult:
        if not testing_mode():
            raise TTSError("FixtureTTS is only available when STORYFORGE_TESTING=1")
        words = tokenize_words(text)
        # Average word (about 4.5 letters + 1.5 units of onset) plus its gap lasts 60 / rate_wpm seconds.
        word_gap_s = 0.07
        rate_wpm = max(voice.rate_wpm * voice.speed, 60.0)
        seconds_per_unit = max(0.02, 60.0 / rate_wpm - word_gap_s) / 6.0
        digest = hashlib.sha256(f"{text}|{voice.voice_id}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        base_pitch = 150.0 * 2.0**voice.pitch_shift
        pieces: list[np.ndarray] = [np.zeros(int(0.05 * SAMPLE_RATE))]
        timings: list[WordTiming] = []
        cursor = 0.05
        for word in words:
            word_s = max(0.12, (len(word) + 1.5) * seconds_per_unit)
            length = int(word_s * SAMPLE_RATE)
            times = np.arange(length) / SAMPLE_RATE
            pitch = base_pitch * (1.0 + 0.08 * np.sin(2.0 * np.pi * 2.5 * times + float(rng.uniform(0, 6.28))))
            phase = 2.0 * np.pi * np.cumsum(pitch) / SAMPLE_RATE
            voiced = sum(np.sin(phase * harmonic) / harmonic for harmonic in range(1, 12))
            voiced = fft_filter(voiced, SAMPLE_RATE, lowpass_hz=3200.0, highpass_hz=90.0, order=2)
            syllables = max(1, len(re.findall(r"[aeiouy]+", word.lower())))
            envelope = np.abs(np.sin(np.pi * syllables * times / word_s)) ** 0.6
            sample = voiced * envelope
            sample = fade_edges(sample / (np.max(np.abs(sample)) + 1e-9) * 0.5, SAMPLE_RATE, 0.01)
            pieces.append(sample)
            timings.append(WordTiming(word=word, start_s=round(cursor, 4), end_s=round(cursor + word_s, 4)))
            gap_s = word_gap_s + (0.18 if word and text.find(word + ",") >= 0 else 0.0)
            pieces.append(np.zeros(int(gap_s * SAMPLE_RATE)))
            cursor += word_s + gap_s
        pieces.append(np.zeros(int(0.05 * SAMPLE_RATE)))
        write_wav(out_path, np.concatenate(pieces), SAMPLE_RATE)
        return SynthesisResult(
            path=str(out_path),
            duration_s=wav_duration(out_path),
            provider=self.name,
            voice_id=voice.voice_id,
            sample_rate=SAMPLE_RATE,
            word_timings=timings,
        )


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

PROVIDER_ALIASES: dict[str, str] = {
    "elevenlabs": "elevenlabs",
    "eleven": "elevenlabs",
    "openai": "openai_compatible",
    "openai_compatible": "openai_compatible",
    "kokoro": "kokoro",
    "kokoro_onnx": "kokoro",
    "local": "kokoro",
    "say": "macos_say",
    "macos_say": "macos_say",
    "mac": "macos_say",
    "fixture": "fixture",
}


PROVIDER_ORDER: tuple[str, ...] = ("elevenlabs", "openai_compatible", "kokoro", "macos_say")


def _build_provider(name: str) -> TTSProvider:
    if name == "elevenlabs":
        return ElevenLabsTTS()
    if name == "openai_compatible":
        return OpenAICompatibleTTS()
    if name == "kokoro":
        return KokoroTTS()
    if name == "macos_say":
        return MacSayTTS()
    return FixtureTTS()


def select_tts_provider(*, testing: bool = False, preferred: str | None = None) -> TTSProvider:
    """Pick the best available provider. FixtureTTS is only possible when testing inside the test suite."""
    fixture_allowed = testing and testing_mode()
    requested = (preferred or os.environ.get("STORYFORGE_TTS_PROVIDER", "")).strip().lower()
    if requested:
        canonical = PROVIDER_ALIASES.get(requested)
        if canonical is None:
            raise TTSError(f"unknown TTS provider '{requested}'; choose elevenlabs, openai, kokoro, say or fixture")
        if canonical == "fixture" and not fixture_allowed:
            raise TTSError("the fixture TTS provider is test-only and cannot be used for production renders")
        provider = _build_provider(canonical)
        if not provider.available():
            raise TTSError(f"requested TTS provider '{canonical}' is not available in this environment")
        return provider
    for name in PROVIDER_ORDER:
        provider = _build_provider(name)
        if not provider.available():
            continue
        if isinstance(provider, OpenAICompatibleTTS) and not provider.reachable():
            # A configured but stopped local server (e.g. Kokoro) falls back to the next provider.
            continue
        return provider
    if fixture_allowed:
        return FixtureTTS()
    raise TTSError(
        "no text-to-speech provider is available: set ELEVENLABS_API_KEY, configure STORYFORGE_TTS_URL, "
        "install local Kokoro ('make voice-setup'), or run on macOS with the 'say' command"
    )


# ---------------------------------------------------------------------------
# Per-shot synthesis
# ---------------------------------------------------------------------------


def character_voice_hint(character: CharacterSpec) -> str:
    return " ".join(
        part for part in (character.voice_hint, character.proportions.build.value, character.description) if part
    )


def protagonist_gender(characters: list[CharacterSpec]) -> str | None:
    """'female', 'male' or None for the story's protagonist (first PROTAGONIST role, else the first character)."""
    if not characters:
        return None
    protagonist = next(
        (character for character in characters if character.role == CharacterRole.PROTAGONIST), characters[0]
    )
    return _gender_hint(f"{character_voice_hint(protagonist)} {protagonist.name}")


def assign_voices(
    provider: TTSProvider,
    characters: list[CharacterSpec],
    *,
    narrator_hint: str = "narrator",
    rate_wpm: int = 170,
) -> dict[str, VoiceProfile]:
    """Deterministic stock-voice casting: narrator plus a distinct voice per character where possible.

    Only the narrator carries a pitch shift (``provider.narrator_pitch_semitones()``); dialogue voices
    are already distinct stock voices (child characters get child-like voices where available).
    """
    speed = provider.tts_speed()
    narrator = provider.voice_for("narrator", 0, narrator_hint).model_copy(
        update={"rate_wpm": rate_wpm, "pitch_semitones": provider.narrator_pitch_semitones(), "speed": speed}
    )
    matched = provider.narrator_for_protagonist(protagonist_gender(characters))
    if matched is not None:
        narrator = narrator.model_copy(update={"voice_id": matched[0], "pitch_semitones": matched[1]})
    assignments: dict[str, VoiceProfile] = {"narrator": narrator}
    used = {narrator.voice_id}
    for position, character in enumerate(characters, start=1):
        hint = character_voice_hint(character)
        chosen = provider.voice_for(character.id, position, hint)
        for offset in range(1, 12):
            if chosen.voice_id not in used:
                break
            chosen = provider.voice_for(character.id, position + offset, hint)
        used.add(chosen.voice_id)
        assignments[character.id] = chosen.model_copy(update={"rate_wpm": int(min(210, rate_wpm + 6)), "speed": speed})
    return assignments


def tts_signature(provider: TTSProvider) -> str:
    """Stable description of the narrator voice setup (provider, voice, pitch, speed) for checkpoint hashes."""
    narrator = provider.voice_for("narrator", 0, "narrator")
    matched = provider.narrator_for_protagonist(None) is not None
    return (
        f"{provider.name}|{narrator.voice_id}|pitch={provider.narrator_pitch_semitones():+.3f}"
        f"|speed={provider.tts_speed():.3f}" + ("|narrator=by-protagonist" if matched else "")
    )


_EXPRESSION_DELIVERY: dict[Expression, Delivery] = {
    Expression.SAD: Delivery.SAD,
    Expression.CRYING: Delivery.SAD,
    Expression.AFRAID: Delivery.AFRAID,
    Expression.ANGRY: Delivery.ANGRY,
}


def _expression_delivery(shot: ShotSpec, actor_id: str | None = None) -> Delivery:
    """Delivery implied by the acting: one actor's expression, or the shot's most common emotional expression."""
    counts: dict[Delivery, int] = {}
    for action in shot.actions:
        if actor_id is not None and action.actor_id != actor_id:
            continue
        mapped = _EXPRESSION_DELIVERY.get(action.expression)
        if mapped is not None:
            counts[mapped] = counts.get(mapped, 0) + 1
    if not counts:
        return Delivery.NEUTRAL
    return max(counts, key=lambda delivery: counts[delivery])


def narration_delivery(shot: ShotSpec) -> Delivery:
    """The shot's dominant emotion for the narrator: the explicit tag, else the emotion of the acting."""
    if shot.narration_delivery != Delivery.NEUTRAL:
        return shot.narration_delivery
    return _expression_delivery(shot)


def dialogue_delivery(shot: ShotSpec, line: DialogueLine) -> Delivery:
    """A line's delivery: its explicit tag, else the speaking actor's expression (older specs carry no tag)."""
    if line.delivery != Delivery.NEUTRAL:
        return line.delivery
    return _expression_delivery(shot, line.actor_id)


def with_delivery(voice: VoiceProfile, delivery: Delivery, strength: float = 1.0) -> VoiceProfile:
    """``voice`` adjusted for ``delivery``: speed multiplied, pitch offset added; neutral returns ``voice``."""
    params = delivery_params(delivery, strength)
    if params.neutral:
        return voice
    return voice.model_copy(
        update={
            "speed": round(max(0.5, min(2.0, voice.speed * params.speed)), 4),
            "pitch_semitones": round(max(-12.0, min(12.0, voice.pitch_semitones + params.pitch_semitones)), 4),
            "delivery": delivery,
            "delivery_strength": strength,
        }
    )


def _cache_key(utterances: list[tuple[str, str, VoiceProfile]], provider: TTSProvider) -> str:
    payload = {
        "version": CACHE_VERSION,
        "provider": provider.name,
        "utterances": [
            {
                "speaker": speaker,
                "text": text,
                "voice": voice.voice_id,
                "rate": voice.rate_wpm,
                "pitch": voice.pitch_shift,
                "pitch_semitones": round(voice.pitch_semitones, 3),
                "speed": round(voice.speed, 4),
                "delivery": voice.delivery.value,
                "delivery_strength": round(voice.delivery_strength, 3),
                "pitch_method": PITCH_METHOD if abs(voice.pitch_semitones) >= 1e-3 else None,
                "rubberband": ffmpeg_has_rubberband() if abs(voice.pitch_semitones) >= 1e-3 else None,
            }
            for speaker, text, voice in utterances
        ],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _load_cached(sidecar: Path, wav_path: Path, key: str) -> ShotAudio | None:
    if not sidecar.exists() or not wav_path.exists():
        return None
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if data.get("cache_key") != key:
        return None
    try:
        audio = ShotAudio.model_validate(data["shot_audio"])
    except (KeyError, ValueError):
        return None
    return audio.model_copy(update={"path": str(wav_path)})


def synthesize_shot(
    provider: TTSProvider,
    shot_id: str,
    utterances: list[tuple[str, str, VoiceProfile]],
    out_dir: Path,
) -> ShotAudio:
    """Synthesize, trim and join one shot's utterances into ``out_dir/<shot_id>.wav`` (cached)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_path = out_dir / f"{shot_id}.wav"
    sidecar = out_dir / f"{shot_id}.json"
    if not utterances:
        return ShotAudio(shot_id=shot_id, path=None, duration_s=0.0, provider=provider.name)
    key = _cache_key(utterances, provider)
    cached = _load_cached(sidecar, wav_path, key)
    if cached is not None:
        return cached
    pieces: list[np.ndarray] = []
    segments: list[SpokenSegment] = []
    word_timings: list[WordTiming] = []
    cursor = 0.0
    with tempfile.TemporaryDirectory(prefix=f"sf_{shot_id}_", dir=out_dir) as temp_dir:
        for index, (speaker, text, voice) in enumerate(utterances):
            if index > 0:
                gap = NARRATION_TO_DIALOGUE_GAP_S if utterances[index - 1][0] != speaker else SEGMENT_GAP_S
                pieces.append(np.zeros(round(gap * SAMPLE_RATE)))
                cursor += gap
            part_path = Path(temp_dir) / f"part_{index:02d}.wav"
            params = delivery_params(voice.delivery, voice.delivery_strength)
            result = provider.synthesize(delivery_text(text, params), voice, part_path)
            samples, rate = read_wav(Path(result.path))
            source_path = Path(result.path)
            if rate != SAMPLE_RATE:
                source_path = convert_to_wav(source_path, part_path.with_name(f"part_{index:02d}_48k.wav"))
                samples, rate = read_wav(source_path)
            filters = delivery_filters(params)
            if abs(voice.pitch_semitones) >= 1e-3 or filters:
                try:
                    shifted_path = apply_pitch_shift(
                        source_path,
                        part_path.with_name(f"part_{index:02d}_pitched.wav"),
                        voice.pitch_semitones,
                        filters,
                    )
                except MediaError as error:
                    raise TTSError(f"voice pitch/delivery processing failed: {error}") from None
                samples, rate = read_wav(shifted_path)
            trimmed, removed_s = trim_silence(samples, rate)
            part_duration = trimmed.shape[0] / SAMPLE_RATE
            if result.word_timings:
                timings = [
                    WordTiming(
                        word=timing.word,
                        start_s=round(cursor + max(0.0, timing.start_s - removed_s), 4),
                        end_s=round(cursor + min(part_duration, max(0.0, timing.end_s - removed_s)), 4),
                    )
                    for timing in result.word_timings
                ]
            else:
                timings = aligned_word_timings(text, trimmed, SAMPLE_RATE, lead_s=cursor)
            word_timings.extend(timings)
            segments.append(
                SpokenSegment(
                    speaker=speaker, text=text, start_s=round(cursor, 4), end_s=round(cursor + part_duration, 4)
                )
            )
            pieces.append(trimmed)
            cursor += part_duration
    write_wav(wav_path, np.concatenate(pieces), SAMPLE_RATE)
    audio = ShotAudio(
        shot_id=shot_id,
        path=str(wav_path),
        duration_s=round(wav_duration(wav_path), 4),
        provider=provider.name,
        segments=segments,
        word_timings=word_timings,
    )
    sidecar.write_text(
        json.dumps({"cache_key": key, "shot_audio": audio.model_dump(mode="json")}, indent=2), encoding="utf-8"
    )
    return audio


def synthesize_shot_audio(
    provider: TTSProvider,
    scene: SceneSpec,
    characters: list[CharacterSpec],
    out_dir: Path,
    *,
    narration_rate_wpm: int = 170,
) -> dict[str, ShotAudio]:
    """One WAV per shot (narration, then dialogue) in ``out_dir`` (normally ``audio/narration``)."""
    if provider.production is False and not testing_mode():
        raise TTSError(f"TTS provider '{provider.name}' is test-only and cannot be used for production renders")
    voices = assign_voices(provider, characters, narrator_hint=scene.audio.narrator_voice, rate_wpm=narration_rate_wpm)
    results: dict[str, ShotAudio] = {}
    for shot in scene.shots:
        utterances: list[tuple[str, str, VoiceProfile]] = []
        if shot.narration.strip():
            narrator = with_delivery(voices["narrator"], narration_delivery(shot), NARRATION_DELIVERY_STRENGTH)
            utterances.append(("narrator", shot.narration.strip(), narrator))
        for line in shot.dialogue:
            voice = with_delivery(voices.get(line.actor_id, voices["narrator"]), dialogue_delivery(shot, line))
            utterances.append((line.actor_id, line.text.strip(), voice))
        results[shot.id] = synthesize_shot(provider, shot.id, utterances, Path(out_dir))
    return results
