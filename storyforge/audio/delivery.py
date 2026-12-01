"""Emotion-aware delivery: how a line is spoken (REVISE2 "more TONE").

A ``Delivery`` tag on a dialogue line (or a shot's ``narration_delivery``) maps to concrete,
deterministic synthesis parameters:

* a TTS speed multiplier (Kokoro ``speed``, the OpenAI-compatible ``speed`` field, ElevenLabs
  ``speed`` or the macOS ``say`` rate),
* a pitch offset in semitones (FFmpeg ``rubberband``, tempo preserved, so durations and word
  timings come only from the synthesized audio),
* a gain in dB plus light dynamics (compression, soft saturation, filtering, tremolo), built
  as an FFmpeg ``-af`` chain that never changes the sample count.

Narration takes the shot's dominant emotion at ``NARRATION_DELIVERY_STRENGTH`` (milder than a
character's line). Everything here is pure data and string building, so it is unit tested
without FFmpeg.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from storyforge.models.enums import Delivery

NARRATION_DELIVERY_STRENGTH = 0.5
"""Narration voices the shot's dominant emotion at half the strength of a character line."""

LIMITER_CEILING = 0.89
"""Linear peak ceiling after a positive gain (about -1 dBFS)."""


@dataclass(frozen=True)
class DeliveryParams:
    """Synthesis parameters for one delivery at full strength (``scaled`` derives milder versions)."""

    speed: float = 1.0
    pitch_semitones: float = 0.0
    gain_db: float = 0.0
    highpass_hz: float = 0.0
    lowpass_hz: float = 0.0
    treble_db: float = 0.0
    tremolo_hz: float = 0.0
    tremolo_depth: float = 0.0
    compress: bool = False
    saturate: bool = False
    exclaim: bool = False

    def scaled(self, strength: float) -> DeliveryParams:
        """Interpolate toward neutral: ``strength`` 1.0 is the full delivery, 0.0 is neutral."""
        strength = max(0.0, min(1.0, float(strength)))
        if strength >= 1.0:
            return self
        return DeliveryParams(
            speed=round(1.0 + (self.speed - 1.0) * strength, 4),
            pitch_semitones=round(self.pitch_semitones * strength, 4),
            gain_db=round(self.gain_db * strength, 4),
            highpass_hz=self.highpass_hz * strength if strength >= 0.5 else 0.0,
            lowpass_hz=self.lowpass_hz if strength >= 0.5 else 0.0,
            treble_db=round(self.treble_db * strength, 4),
            tremolo_hz=self.tremolo_hz if strength >= 0.5 else 0.0,
            tremolo_depth=round(self.tremolo_depth * strength, 4) if strength >= 0.5 else 0.0,
            compress=self.compress and strength >= 0.5,
            saturate=self.saturate and strength >= 0.75,
            exclaim=self.exclaim and strength >= 0.75,
        )

    @property
    def neutral(self) -> bool:
        return self == NEUTRAL_PARAMS


NEUTRAL_PARAMS = DeliveryParams()

DELIVERY_PARAMS: dict[Delivery, DeliveryParams] = {
    Delivery.NEUTRAL: NEUTRAL_PARAMS,
    # Shouting: faster, higher, louder, compressed and gently saturated, always an exclamation.
    Delivery.YELL: DeliveryParams(
        speed=1.12, pitch_semitones=1.5, gain_db=5.0, compress=True, saturate=True, exclaim=True
    ),
    Delivery.ANGRY: DeliveryParams(speed=1.08, pitch_semitones=0.5, gain_db=3.0, compress=True),
    Delivery.EXCITED: DeliveryParams(speed=1.1, pitch_semitones=1.0, gain_db=2.0, treble_db=2.0),
    # Grief: slower, lower, quieter and a little darker.
    Delivery.SAD: DeliveryParams(speed=0.88, pitch_semitones=-1.0, gain_db=-3.0, lowpass_hz=5200.0),
    # Whisper: slower and quieter with the lows removed and a little air on top (no added noise).
    Delivery.WHISPER: DeliveryParams(speed=0.92, gain_db=-4.0, highpass_hz=320.0, treble_db=3.0),
    # Fear: slightly rushed and higher with a faint tremble.
    Delivery.AFRAID: DeliveryParams(speed=1.05, pitch_semitones=1.0, tremolo_hz=6.0, tremolo_depth=0.18),
    Delivery.COLD: DeliveryParams(speed=0.95, pitch_semitones=-0.5, gain_db=-1.0),
}


def coerce_delivery(value: Delivery | str | None) -> Delivery:
    """Parse a delivery tag leniently (unknown or empty values are neutral)."""
    if isinstance(value, Delivery):
        return value
    try:
        return Delivery(str(value or "neutral").strip().lower())
    except ValueError:
        return Delivery.NEUTRAL


def delivery_params(delivery: Delivery | str | None, strength: float = 1.0) -> DeliveryParams:
    """Synthesis parameters for ``delivery`` at ``strength`` (1.0 for dialogue, milder for narration)."""
    return DELIVERY_PARAMS[coerce_delivery(delivery)].scaled(strength)


def delivery_filters(params: DeliveryParams) -> list[str]:
    """FFmpeg audio filters (in order) for the gain/dynamics part of a delivery; empty when neutral.

    None of these filters changes the sample count, so the measured duration (and therefore word
    timings and shot retiming) is decided by synthesis alone.
    """
    filters: list[str] = []
    if params.highpass_hz > 0:
        filters.append(f"highpass=f={params.highpass_hz:.0f}:p=2")
    if params.lowpass_hz > 0:
        filters.append(f"lowpass=f={params.lowpass_hz:.0f}:p=2")
    if abs(params.treble_db) >= 0.05:
        filters.append(f"treble=g={params.treble_db:.2f}:f=4500")
    if params.tremolo_hz > 0 and params.tremolo_depth > 0:
        filters.append(f"tremolo=f={params.tremolo_hz:.2f}:d={params.tremolo_depth:.3f}")
    if params.compress:
        # Gentle peak control only (threshold about -12 dBFS), so the gain below still reads as louder.
        filters.append("acompressor=threshold=0.25:ratio=2.5:attack=5:release=80")
    if abs(params.gain_db) >= 0.05:
        filters.append(f"volume={params.gain_db:+.2f}dB")
    if params.saturate:
        filters.append("asoftclip=type=tanh:threshold=0.7")
    if params.gain_db > 0.05 or params.compress or params.saturate:
        filters.append(f"alimiter=limit={LIMITER_CEILING}:level=0:attack=3:release=60")
    return filters


_TRAILING_PUNCT_RE = re.compile(r"[.!?…,;:—–-]*([\"'”’)\]]*)\s*$")


def delivery_text(text: str, params: DeliveryParams) -> str:
    """Text sent to TTS: a yelled line always ends in "!" (Kokoro raises its prosody for it).

    All other punctuation ("?", em dashes, ellipses) is passed through untouched because it
    shapes Kokoro's prosody.
    """
    stripped = text.strip()
    if not params.exclaim or not stripped or stripped.rstrip("\"'”’)]").endswith(("!", "?")):
        return stripped
    match = _TRAILING_PUNCT_RE.search(stripped)
    closing = match.group(1) if match else ""
    body = stripped[: match.start()] if match else stripped
    return f"{body}!{closing}"


__all__ = [
    "DELIVERY_PARAMS",
    "LIMITER_CEILING",
    "NARRATION_DELIVERY_STRENGTH",
    "NEUTRAL_PARAMS",
    "DeliveryParams",
    "coerce_delivery",
    "delivery_filters",
    "delivery_params",
    "delivery_text",
]
