"""Text-to-speech provider interface.

Preferred order (see ``storyforge.audio.tts.select_tts_provider``):
    1. ElevenLabs when ``ELEVENLABS_API_KEY`` is set.
    2. An OpenAI-compatible TTS endpoint when ``STORYFORGE_TTS_URL`` is configured
       (for example a local Kokoro server).
    3. In-process Kokoro (``kokoro-onnx``) when installed and its model files exist.
    4. macOS ``say`` (local fallback).
    5. Synthetic fixture audio (tests only).
Voices are stock voices; StoryForge never clones voices.

The narrator is pitched up by ``STORYFORGE_VOICE_PITCH`` semitones (tempo preserved);
when unset each provider supplies its own default (``default_pitch_semitones``).

All speech is synthesized at ``STORYFORGE_TTS_SPEED`` (default 1.1, REVISE2's tighter pace;
pitch unchanged). Emotion-aware delivery (``storyforge.audio.delivery``) multiplies that speed
per line and adds a pitch offset, gain and light dynamics.
"""

from __future__ import annotations

import math
import os
from abc import ABC, abstractmethod
from pathlib import Path

from pydantic import Field

from storyforge.models.enums import Delivery
from storyforge.models.specs import StrictModel


class WordTiming(StrictModel):
    word: str
    start_s: float
    end_s: float


class VoiceProfile(StrictModel):
    role: str = Field("narrator", description="narrator or a character id")
    voice_id: str = Field("", description="Provider-specific stock voice identifier.")
    rate_wpm: int = 170
    pitch_shift: float = Field(0.0, ge=-0.5, le=0.5)
    pitch_semitones: float = Field(
        0.0, ge=-12.0, le=12.0, description="FFmpeg pitch shift applied after synthesis (tempo preserved)."
    )
    speed: float = Field(
        1.0,
        ge=0.5,
        le=2.0,
        description="Speaking-speed multiplier on top of rate_wpm: STORYFORGE_TTS_SPEED times the delivery's speed.",
    )
    delivery: Delivery = Field(Delivery.NEUTRAL, description="Emotion-aware delivery applied to this utterance.")
    delivery_strength: float = Field(1.0, ge=0.0, le=1.0, description="1.0 for dialogue; milder for narration.")


class SynthesisResult(StrictModel):
    path: str
    duration_s: float
    provider: str
    voice_id: str
    sample_rate: int
    word_timings: list[WordTiming] | None = None


class TTSError(RuntimeError):
    """Sanitized TTS failure."""


MAX_PITCH_SEMITONES = 12.0
DEFAULT_TTS_SPEED = 1.1
MIN_TTS_SPEED = 0.5
MAX_TTS_SPEED = 2.0


def parse_tts_speed(raw: str | None) -> float | None:
    """Parse a ``STORYFORGE_TTS_SPEED`` value (e.g. ``"1.1"``); None when unset, invalid or not positive."""
    text = (raw or "").strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    return max(MIN_TTS_SPEED, min(MAX_TTS_SPEED, value))


def effective_speed(voice: VoiceProfile, low: float = MIN_TTS_SPEED, high: float = MAX_TTS_SPEED) -> float:
    """Provider speed for ``voice``: ``rate_wpm`` relative to 170 wpm times the speed multiplier, clipped."""
    return max(low, min(high, voice.rate_wpm / 170.0 * voice.speed))


def parse_pitch_semitones(raw: str | None) -> float | None:
    """Parse a ``STORYFORGE_VOICE_PITCH`` value (semitones, e.g. ``"+3"``); None when unset or invalid."""
    text = (raw or "").strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return max(-MAX_PITCH_SEMITONES, min(MAX_PITCH_SEMITONES, value))


class TTSProvider(ABC):
    name: str = "base"
    production: bool = False
    default_pitch_semitones: float = 4.0
    default_speed: float = DEFAULT_TTS_SPEED

    def tts_speed(self) -> float:
        """Speaking speed for every voice: ``STORYFORGE_TTS_SPEED`` when set, else this provider's default."""
        override = parse_tts_speed(os.environ.get("STORYFORGE_TTS_SPEED"))
        return override if override is not None else float(self.default_speed)

    def narrator_pitch_semitones(self) -> float:
        """Narrator pitch shift: ``STORYFORGE_VOICE_PITCH`` when set, else this provider's default."""
        override = parse_pitch_semitones(os.environ.get("STORYFORGE_VOICE_PITCH"))
        return override if override is not None else float(self.default_pitch_semitones)

    def narrator_for_protagonist(self, gender: str | None) -> tuple[str, float] | None:
        """Optional (narrator voice id, pitch semitones) matched to the protagonist's gender; None keeps the default.

        One narrator is chosen per story, so the voice stays consistent from the first shot to the last.
        """
        return None

    @abstractmethod
    def available(self) -> bool:
        """True when the provider can be used in this environment."""

    @abstractmethod
    def voice_for(self, role: str, index: int, hint: str = "") -> VoiceProfile:
        """Deterministically pick a stock voice for a narrator or character."""

    @abstractmethod
    def synthesize(self, text: str, voice: VoiceProfile, out_path: Path) -> SynthesisResult:
        """Write a mono WAV (48 kHz preferred) to ``out_path`` and return its measured duration."""


class SpokenSegment(StrictModel):
    """One narration or dialogue utterance inside a shot's audio, timed relative to the shot start."""

    speaker: str = Field(description="'narrator' or a character id")
    text: str
    start_s: float
    end_s: float


class ShotAudio(StrictModel):
    """Spoken audio for one shot. ``path`` is a mono WAV containing narration then dialogue."""

    shot_id: str
    path: str | None = Field(None, description="None when the shot has no spoken text.")
    duration_s: float = 0.0
    provider: str = ""
    segments: list[SpokenSegment] = Field(default_factory=list)
    word_timings: list[WordTiming] = Field(
        default_factory=list,
        description=(
            "Per-word timings relative to the start of this shot's audio (estimated when the provider has none)."
        ),
    )
