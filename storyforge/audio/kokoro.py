"""Local Kokoro text-to-speech (in-process, via the optional ``kokoro-onnx`` package).

Kokoro is a small open-weight TTS model (Apache-2.0). StoryForge uses only its
stock voices; nothing is cloned. Install with ``pip install -e '.[kokoro]'`` and
download the model files with ``make voice-setup`` (``scripts/setup_kokoro.py``).

Model files live in ``$STORYFORGE_KOKORO_DIR`` (default ``~/.cache/storyforge/kokoro``):
``kokoro-v1.0.onnx`` and ``voices-v1.0.bin``. The model is loaded once per process.

The voice tables here are shared with the OpenAI-compatible provider when it talks
to a Kokoro server (Kokoro-FastAPI or ``scripts/kokoro_server.py``).
"""

from __future__ import annotations

import importlib.util
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

from storyforge.audio.base import SynthesisResult, TTSError, TTSProvider, VoiceProfile, effective_speed
from storyforge.audio.wav import wav_duration, write_wav

KOKORO_MODEL_FILE = "kokoro-v1.0.onnx"
KOKORO_VOICES_FILE = "voices-v1.0.bin"
KOKORO_SAMPLE_RATE = 24_000
KOKORO_LANG = "en-us"
# REVISE2 "the voice needs more enthusiasm": af_sarah had the most pitch movement of the
# young-pitched (mean F0 >= 220 Hz after +2 st) stock voices at speed 1.1 (F0 std 3.77 st,
# 5-95% range 12.1 st vs 3.03 / 10.3 for af_heart; docs/voice-and-pacing.md). af_heart (the
# previous default, Kokoro's highest-graded voice) stays one env var away:
# STORYFORGE_KOKORO_VOICE=af_heart (or STORYFORGE_TTS_VOICE for a Kokoro server).
KOKORO_NARRATOR_VOICE = "af_sarah"
# Narrator matched to the protagonist (user listening tests): a boy (or any non-female protagonist) gets the
# young male am_puck with no shift; a girl gets af_heart raised 1 semitone with the clean resample method.
KOKORO_MALE_NARRATOR = ("am_puck", 0.0)
KOKORO_FEMALE_NARRATOR = ("af_heart", 1.0)
# 0 by default: shifting Kokoro's voices up made them sound raspy/phasey. STORYFORGE_VOICE_PITCH still applies.
KOKORO_DEFAULT_PITCH_SEMITONES = 0.0

# Stock Kokoro v1.0 English voices (prefix: a=American, b=British; f=female, m=male).
KOKORO_FEMALE_VOICES = ["af_bella", "af_nicole", "bf_emma", "af_heart", "bf_isabella", "af_nova", "af_river", "bf_lily"]
KOKORO_MALE_VOICES = ["am_michael", "bm_george", "am_adam", "bm_lewis", "am_eric", "bm_daniel", "am_liam", "am_onyx"]
KOKORO_CHILD_FEMALE_VOICES = ["af_sky", "af_nicole"]
KOKORO_CHILD_MALE_VOICES = ["am_puck", "am_echo"]
KOKORO_ELDER_VOICES = ["bm_george", "bf_alice", "bm_lewis"]
KOKORO_ENGLISH_VOICES = frozenset(
    [
        KOKORO_NARRATOR_VOICE,
        *KOKORO_FEMALE_VOICES,
        *KOKORO_MALE_VOICES,
        *KOKORO_CHILD_FEMALE_VOICES,
        *KOKORO_CHILD_MALE_VOICES,
        *KOKORO_ELDER_VOICES,
        "af_sarah",
        "af_alloy",
        "af_aoede",
        "af_jessica",
        "af_kore",
        "am_fenrir",
        "am_santa",
        "bm_fable",
    ]
)

_CHILD_WORDS = ("child", "kid", "young", "little", "boy", "girl", "teen")
_ELDER_WORDS = ("elder", "old", "grand", "aged")


def kokoro_dir() -> Path:
    configured = os.environ.get("STORYFORGE_KOKORO_DIR", "").strip()
    return Path(configured).expanduser() if configured else Path.home() / ".cache" / "storyforge" / "kokoro"


def kokoro_model_paths() -> tuple[Path, Path]:
    directory = kokoro_dir()
    return directory / KOKORO_MODEL_FILE, directory / KOKORO_VOICES_FILE


def kokoro_package_installed() -> bool:
    try:
        return importlib.util.find_spec("kokoro_onnx") is not None
    except (ImportError, ValueError):
        return False


def kokoro_models_present() -> bool:
    model_path, voices_path = kokoro_model_paths()
    return model_path.is_file() and voices_path.is_file() and model_path.stat().st_size > 1_000_000


def kokoro_voice_for(role: str, index: int, hint: str = "", *, narrator_voice: str = KOKORO_NARRATOR_VOICE) -> str:
    """Deterministic stock Kokoro voice for a narrator or character (narrator excluded from character pools)."""
    from storyforge.audio.tts import _alternating_pool, _gender_hint

    if role == "narrator":
        return narrator_voice
    lowered = f" {hint.lower()} "
    gender = _gender_hint(hint)
    preferred: list[str] = []
    if any(word in lowered for word in _CHILD_WORDS):
        if gender == "male":
            preferred += KOKORO_CHILD_MALE_VOICES + KOKORO_CHILD_FEMALE_VOICES
        else:
            preferred += KOKORO_CHILD_FEMALE_VOICES + KOKORO_CHILD_MALE_VOICES
    if any(word in lowered for word in _ELDER_WORDS):
        preferred += KOKORO_ELDER_VOICES
    pool: list[str] = []
    for voice in preferred + _alternating_pool(KOKORO_FEMALE_VOICES, KOKORO_MALE_VOICES, hint):
        if voice != narrator_voice and voice not in pool:
            pool.append(voice)
    return pool[(max(index, 1) - 1) % len(pool)]


def kokoro_narrator_for_protagonist(gender: str | None, *, explicit_voice_env: str) -> tuple[str, float] | None:
    """Kokoro narrator for a story: female protagonist -> af_heart +1 st, anyone else -> am_puck.

    An explicit narrator voice (``explicit_voice_env``) disables the automatic choice; an explicit
    ``STORYFORGE_VOICE_PITCH`` replaces the pitch.
    """
    if os.environ.get(explicit_voice_env, "").strip():
        return None
    voice, pitch = KOKORO_FEMALE_NARRATOR if gender == "female" else KOKORO_MALE_NARRATOR
    from storyforge.audio.base import parse_pitch_semitones

    override = parse_pitch_semitones(os.environ.get("STORYFORGE_VOICE_PITCH"))
    return voice, override if override is not None else pitch


_MODEL_LOCK = threading.Lock()
_SYNTH_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def load_kokoro(model_path: Path | None = None, voices_path: Path | None = None) -> Any:
    """Load (once per process) and return a ``kokoro_onnx.Kokoro`` instance."""
    default_model, default_voices = kokoro_model_paths()
    model_path = model_path or default_model
    voices_path = voices_path or default_voices
    key = (str(model_path), str(voices_path))
    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            return cached
        if not model_path.is_file() or not voices_path.is_file():
            raise TTSError("Kokoro model files are missing: run 'make voice-setup' (scripts/setup_kokoro.py)")
        try:
            from kokoro_onnx import Kokoro
        except ImportError:
            raise TTSError("the kokoro-onnx package is not installed: pip install -e '.[kokoro]'") from None
        try:
            instance = Kokoro(str(model_path), str(voices_path))
        except Exception as error:
            raise TTSError(f"could not load the Kokoro model: {type(error).__name__}: {error}") from None
        _MODEL_CACHE[key] = instance
        return instance


def kokoro_synthesize_samples(text: str, voice: str, *, speed: float = 1.0) -> tuple[np.ndarray, int]:
    """Run Kokoro and return (float32 mono samples, sample rate). Serialized: ONNX sessions are reused."""
    model = load_kokoro()
    try:
        available = set(model.get_voices())
    except Exception:
        available = set()
    if available and voice not in available:
        voice = KOKORO_NARRATOR_VOICE
    try:
        with _SYNTH_LOCK:
            samples, sample_rate = model.create(text, voice=voice, speed=float(speed), lang=KOKORO_LANG)
    except Exception as error:
        raise TTSError(f"Kokoro synthesis failed: {type(error).__name__}: {error}") from None
    samples = np.asarray(samples, dtype=np.float64).reshape(-1)
    if samples.size == 0 or not np.isfinite(samples).all():
        raise TTSError("Kokoro returned empty or invalid audio")
    return samples, int(sample_rate)


class KokoroTTS(TTSProvider):
    """In-process Kokoro via ``kokoro-onnx``; writes 24 kHz WAV (resampled to 48 kHz by the shot pipeline)."""

    name = "kokoro"
    production = True
    default_pitch_semitones = KOKORO_DEFAULT_PITCH_SEMITONES

    def __init__(self) -> None:
        self.narrator_voice = os.environ.get("STORYFORGE_KOKORO_VOICE", "").strip() or KOKORO_NARRATOR_VOICE

    def available(self) -> bool:
        return kokoro_package_installed() and kokoro_models_present()

    def narrator_for_protagonist(self, gender: str | None) -> tuple[str, float] | None:
        return kokoro_narrator_for_protagonist(gender, explicit_voice_env="STORYFORGE_KOKORO_VOICE")

    def voice_for(self, role: str, index: int, hint: str = "") -> VoiceProfile:
        return VoiceProfile(role=role, voice_id=kokoro_voice_for(role, index, hint, narrator_voice=self.narrator_voice))

    def synthesize(self, text: str, voice: VoiceProfile, out_path: Path) -> SynthesisResult:
        speed = effective_speed(voice, 0.5, 2.0)
        samples, sample_rate = kokoro_synthesize_samples(text, voice.voice_id or self.narrator_voice, speed=speed)
        peak = float(np.max(np.abs(samples)))
        if peak > 0.98:
            samples = samples * (0.98 / peak)
        write_wav(out_path, samples, sample_rate)
        return SynthesisResult(
            path=str(out_path),
            duration_s=wav_duration(out_path),
            provider=self.name,
            voice_id=voice.voice_id,
            sample_rate=sample_rate,
            word_timings=None,
        )
