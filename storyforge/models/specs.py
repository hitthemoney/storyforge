"""Strict, validated story and scene specifications.

The language model only ever produces data that is parsed into these models.
Deterministic code (``storyforge.pipeline.planner``) converts them into the
transforms the renderer consumes. Nothing here is executed as code.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

from storyforge.models.enums import (
    Accessory,
    AnimationClip,
    BodyBuild,
    CameraPreset,
    CharacterRole,
    Delivery,
    Expression,
    FaceStyle,
    Facing,
    HairStyle,
    LightingMood,
    LocationKind,
    OverlayAnimation,
    OverlayIcon,
    OverlayKind,
    Quality,
    SoundCue,
    StagePosition,
    StoryMood,
    TimeOfDay,
)

# ---------------------------------------------------------------------------
# Limits shared by validation, prompts and QA.
# ---------------------------------------------------------------------------

MIN_DURATION_S = 90
MAX_DURATION_S = 150
DEFAULT_DURATION_S = 120
MIN_SHOTS = 14
MAX_SHOTS = 50
MIN_SHOT_DURATION_S = 1.5
# REVISE2 pace: cut every ~3-3.5 s and keep non-final shots at or under ~6 s. The final shot
# (narration + FINAL_HOLD_S) may run to MAX_FINAL_SHOT_DURATION_S, which is also the hard
# schema bound for any shot: measured speech is never cut, so a shot whose spoken audio cannot
# fit in 6 s is allowed to stretch (with a validation warning) instead of truncating the line.
MAX_SHOT_DURATION_S = 6.0
MAX_FINAL_SHOT_DURATION_S = 8.0
SECONDS_PER_SHOT_MIN = 3.0
SECONDS_PER_SHOT_MAX = 3.5
MAX_CAST_SIZE = 5
MAX_ACTORS_PER_SHOT = 4
MAX_LOCATIONS = 5
MAX_CAPTION_WORDS = 8
MIN_CAPTION_WORDS = 1
MAX_CAPTION_CHARS = 48
# Narration word band (STORYREVISOR.md IV): a 120 s story allows 280-360 spoken words and prefers
# 300-350; the band scales linearly with the requested duration. Expressed as words per second of
# *runtime* (not of speech). Calibrated for Kokoro at STORYFORGE_TTS_SPEED=1.1
# (docs/voice-and-pacing.md): a narration cut into ~10-word shots measures ~3.47 spoken words/s,
# i.e. ~3.0 words per second of natural runtime once each shot's NARRATION_LEAD_IN_S +
# NARRATION_TAIL_S and the final hold are added, so even the 3.0 ceiling keeps a 150 s request
# under the 150 s QA limit and retiming pads shorter stories toward the requested duration.
WORDS_PER_120S_MIN = 280
WORDS_PER_120S_PREFERRED_MIN = 300
WORDS_PER_120S_TARGET = 325
WORDS_PER_120S_PREFERRED_MAX = 350
WORDS_PER_120S_MAX = 360
WORDS_PER_SECOND_MIN = WORDS_PER_120S_MIN / 120  # ~2.333
WORDS_PER_SECOND_TARGET = WORDS_PER_120S_TARGET / 120  # ~2.708
WORDS_PER_SECOND_MAX = WORDS_PER_120S_MAX / 120  # 3.0
TRANSFORM_XY_LIMIT = 6.0
CAMERA_DISTANCE_LIMIT = 30.0
STAGE_LIMIT = 4.5

ID_PATTERN = r"^[a-z][a-z0-9_]{1,31}$"
HEX_COLOR_PATTERN = r"^#[0-9a-fA-F]{6}$"
SHOT_ID_PATTERN = r"^shot_[0-9]{2}$"

Identifier = Annotated[str, Field(pattern=ID_PATTERN)]
HexColor = Annotated[str, Field(pattern=HEX_COLOR_PATTERN)]
ShotId = Annotated[str, Field(pattern=SHOT_ID_PATTERN)]

_WORD_RE = re.compile(r"[A-Za-z0-9']+(?:[-’][A-Za-z0-9']+)*")


def count_words(text: str) -> int:
    """Count spoken words the same way everywhere (prompts, validation, QA)."""
    return len(_WORD_RE.findall(text))


def tokenize_words(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def word_target_range(duration_s: float) -> tuple[int, int]:
    """Inclusive allowed narration word-count range for a requested duration (280-360 for 120 s)."""
    return (
        round(duration_s * WORDS_PER_120S_MIN / 120),
        round(duration_s * WORDS_PER_120S_MAX / 120),
    )


def preferred_word_range(duration_s: float) -> tuple[int, int]:
    """Inclusive preferred narration word-count range for a requested duration (300-350 for 120 s)."""
    return (
        round(duration_s * WORDS_PER_120S_PREFERRED_MIN / 120),
        round(duration_s * WORDS_PER_120S_PREFERRED_MAX / 120),
    )


def word_target(duration_s: float) -> int:
    """The narration length to aim for (325 words for 120 s)."""
    return round(duration_s * WORDS_PER_120S_TARGET / 120)


def shot_target_range(duration_s: float) -> tuple[int, int]:
    """Inclusive shot-count range for a requested duration: roughly one shot per 3-3.5 s."""
    low = min(MAX_SHOTS, max(MIN_SHOTS, int(duration_s / SECONDS_PER_SHOT_MAX)))
    high = min(MAX_SHOTS, max(low, int(duration_s / SECONDS_PER_SHOT_MIN)))
    return low, high


class StrictModel(BaseModel):
    """Base for every spec: unknown fields are rejected, assignment is validated."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True, use_enum_values=False)

    def stable_hash(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Characters and locations
# ---------------------------------------------------------------------------


class BodyProportions(StrictModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    build: BodyBuild = BodyBuild.ADULT
    height: float = Field(1.0, ge=0.7, le=1.25, description="Relative height; 1.0 is an adult.")
    width: float = Field(1.0, ge=0.8, le=1.3, description="Relative shoulder width.")
    head_scale: float = Field(1.0, ge=0.85, le=1.25)


class ClothingPalette(StrictModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    shirt: HexColor
    pants: HexColor
    shoes: HexColor
    jacket: HexColor | None = None
    accent: HexColor | None = None


class HairSpec(StrictModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    style: HairStyle
    color: HexColor


class CharacterSpec(StrictModel):
    """Immutable appearance definition. Shots only reference characters by ``id``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: Identifier
    name: str = Field(min_length=1, max_length=40)
    role: CharacterRole
    description: str = Field(min_length=1, max_length=240)
    proportions: BodyProportions
    skin_color: HexColor
    clothing: ClothingPalette
    hair: HairSpec
    face_style: FaceStyle
    default_expression: Expression = Expression.NEUTRAL
    accessories: list[Accessory] = Field(default_factory=list, max_length=3)
    voice_hint: str = Field("", max_length=60, description="Optional description of the voice for dialogue.")

    @field_validator("accessories")
    @classmethod
    def _unique_accessories(cls, value: list[Accessory]) -> list[Accessory]:
        if len(set(value)) != len(value):
            raise ValueError("accessories must be unique")
        return value

    def appearance_fingerprint(self) -> str:
        """Hash of every visual attribute; used for cross-shot consistency checks."""
        visual = self.model_dump(mode="json", exclude={"description", "voice_hint", "role", "name"})
        payload = json.dumps(visual, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class LocationSpec(StrictModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: Identifier
    kind: LocationKind
    name: str = Field(min_length=1, max_length=60)
    description: str = Field(min_length=1, max_length=240)
    time_of_day: TimeOfDay = TimeOfDay.DAY
    wall_color: HexColor | None = None
    floor_color: HexColor | None = None
    accent_color: HexColor | None = None
    prop_density: float = Field(0.6, ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Shots
# ---------------------------------------------------------------------------


class Transform(StrictModel):
    """Actor root transform on the ground plane. ``rotation_deg`` 0 faces the default camera (-Y)."""

    x: float = Field(ge=-TRANSFORM_XY_LIMIT, le=TRANSFORM_XY_LIMIT)
    y: float = Field(ge=-TRANSFORM_XY_LIMIT, le=TRANSFORM_XY_LIMIT)
    z: float = Field(0.0, ge=-0.5, le=3.0)
    rotation_deg: float = Field(0.0, ge=-360.0, le=360.0)


class Vector3(StrictModel):
    x: float = Field(ge=-CAMERA_DISTANCE_LIMIT, le=CAMERA_DISTANCE_LIMIT)
    y: float = Field(ge=-CAMERA_DISTANCE_LIMIT, le=CAMERA_DISTANCE_LIMIT)
    z: float = Field(ge=-2.0, le=CAMERA_DISTANCE_LIMIT)

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)


class CameraTransform(StrictModel):
    position: Vector3
    target: Vector3
    lens_mm: float = Field(ge=14.0, le=135.0)


class ActorActionSpec(StrictModel):
    actor_id: Identifier
    clip: AnimationClip
    expression: Expression
    position: StagePosition = StagePosition.CENTER
    end_position: StagePosition | None = None
    facing: Facing = Facing.CAMERA
    intensity: float = Field(0.7, ge=0.0, le=1.0)
    start: Transform | None = None
    end: Transform | None = None
    look_at_actor_id: Identifier | None = None


class CameraSpec(StrictModel):
    preset: CameraPreset
    subject_actor_id: Identifier | None = None
    secondary_actor_id: Identifier | None = None
    lens_mm: float = Field(35.0, ge=14.0, le=135.0)
    depth_of_field: bool = True
    f_stop: float = Field(2.8, ge=1.2, le=22.0)
    shake: float = Field(0.0, ge=0.0, le=1.0)
    start: CameraTransform | None = None
    end: CameraTransform | None = None
    focus_actor_id: Identifier | None = None


class OverlaySpec(StrictModel):
    """Diegetic supernatural indicators rendered in 3D inside the scene."""

    kind: OverlayKind
    actor_id: Identifier | None = Field(None, description="Overlay anchors above this actor's head.")
    text: str = Field("", max_length=12, description="Number or very short word for floating overlays.")
    icon: OverlayIcon | None = None
    color: HexColor = "#ffd23f"
    animation: OverlayAnimation = OverlayAnimation.POP
    start_fraction: float = Field(0.0, ge=0.0, le=0.95)
    end_fraction: float = Field(1.0, ge=0.05, le=1.0)
    end_text: str | None = Field(None, max_length=12, description="Value to change to by the end (count_up/glitch).")
    # Shot fraction by which a count_up / glitch shows ``end_text``: set deterministically from the captions
    # (overlay_ledger.align_change_timing) so the number on screen matches the caption naming it. Hidden from the
    # LLM-facing schemas.
    change_at: SkipJsonSchema[float | None] = Field(None, ge=0.0, le=1.0)
    clip: AnimationClip | None = Field(
        None,
        description=(
            "shadow_double only (ignored by other kinds): the clip the dark double performs (e.g. fall, run). "
            "Omit to mirror the actor's own action played slightly ahead in time."
        ),
    )

    @model_validator(mode="after")
    def _check_overlay(self) -> OverlaySpec:
        if self.end_fraction <= self.start_fraction:
            raise ValueError("overlay end_fraction must be greater than start_fraction")
        if self.kind in (OverlayKind.FLOATING_NUMBER, OverlayKind.FLOATING_TEXT) and not self.text.strip():
            raise ValueError(f"{self.kind.value} overlay requires text")
        if self.kind == OverlayKind.ICON and self.icon is None:
            raise ValueError("icon overlay requires an icon")
        if self.kind == OverlayKind.SHADOW_DOUBLE and self.actor_id is None:
            raise ValueError("shadow_double overlay requires actor_id")
        return self


class DialogueLine(StrictModel):
    actor_id: Identifier
    text: str = Field(min_length=1, max_length=80)
    delivery: Delivery = Field(
        Delivery.NEUTRAL,
        description="How the line is spoken (yell, whisper, sad, afraid, angry, excited, cold or neutral).",
    )

    @field_validator("text")
    @classmethod
    def _short_dialogue(cls, value: str) -> str:
        if count_words(value) > 10:
            raise ValueError("dialogue lines must be 10 words or fewer")
        return value


class CaptionSegment(StrictModel):
    text: str = Field(min_length=1, max_length=MAX_CAPTION_CHARS)
    start_s: float = Field(ge=0.0)
    end_s: float = Field(gt=0.0)
    emphasized_words: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_segment(self) -> CaptionSegment:
        words = count_words(self.text)
        if not MIN_CAPTION_WORDS <= words <= MAX_CAPTION_WORDS:
            raise ValueError(f"caption segment must contain {MIN_CAPTION_WORDS}-{MAX_CAPTION_WORDS} words, got {words}")
        if self.end_s <= self.start_s:
            raise ValueError("caption segment end_s must be after start_s")
        return self


class CaptionSpec(StrictModel):
    style: str = Field("storyforge_bold", pattern=r"^[a-z_]{3,32}$")
    segments: list[CaptionSegment] = Field(default_factory=list)


class SoundCueSpec(StrictModel):
    cue: SoundCue
    offset_s: float = Field(0.0, ge=0.0, le=MAX_FINAL_SHOT_DURATION_S)
    gain_db: float = Field(-8.0, ge=-30.0, le=0.0)


class ShotSpec(StrictModel):
    id: ShotId
    sequence: int = Field(ge=1, le=MAX_SHOTS)
    beat: str = Field(
        min_length=1, max_length=24, description="hook | rule | setup | escalation | twist | climax | ending"
    )
    description: str = Field(min_length=1, max_length=300, description="What is visible in this shot.")
    duration_s: float = Field(ge=MIN_SHOT_DURATION_S, le=MAX_FINAL_SHOT_DURATION_S)
    location_id: Identifier
    actor_ids: list[Identifier] = Field(default_factory=list, max_length=MAX_ACTORS_PER_SHOT)
    actions: list[ActorActionSpec] = Field(default_factory=list, max_length=MAX_ACTORS_PER_SHOT)
    camera: CameraSpec
    narration: str = Field("", max_length=400)
    narration_delivery: Delivery = Field(
        Delivery.NEUTRAL, description="The shot's dominant emotion; the narrator voices it at a milder strength."
    )
    dialogue: list[DialogueLine] = Field(default_factory=list, max_length=2)
    captions: CaptionSpec = Field(default_factory=CaptionSpec)
    emphasized_words: list[str] = Field(default_factory=list, max_length=6)
    overlays: list[OverlaySpec] = Field(default_factory=list, max_length=6)
    sound_cues: list[SoundCueSpec] = Field(default_factory=list, max_length=4)
    lighting_mood: LightingMood = LightingMood.WARM_DAY

    @model_validator(mode="after")
    def _check_shot(self) -> ShotSpec:
        if len(set(self.actor_ids)) != len(self.actor_ids):
            raise ValueError(f"{self.id}: actor_ids must be unique")
        action_ids = [action.actor_id for action in self.actions]
        if len(set(action_ids)) != len(action_ids):
            raise ValueError(f"{self.id}: at most one action per actor")
        missing = set(action_ids) - set(self.actor_ids)
        if missing:
            raise ValueError(f"{self.id}: actions reference actors not in actor_ids: {sorted(missing)}")
        unacted = set(self.actor_ids) - set(action_ids)
        if unacted:
            raise ValueError(f"{self.id}: every actor needs an action, missing {sorted(unacted)}")
        for overlay in self.overlays:
            if overlay.actor_id is not None and overlay.actor_id not in self.actor_ids:
                raise ValueError(f"{self.id}: overlay references actor {overlay.actor_id} not in the shot")
        for line in self.dialogue:
            if line.actor_id not in self.actor_ids:
                raise ValueError(f"{self.id}: dialogue references actor {line.actor_id} not in the shot")
        for camera_actor in (
            self.camera.subject_actor_id,
            self.camera.secondary_actor_id,
            self.camera.focus_actor_id,
        ):
            if camera_actor is not None and camera_actor not in self.actor_ids:
                raise ValueError(f"{self.id}: camera references actor {camera_actor} not in the shot")
        for cue in self.sound_cues:
            if cue.offset_s >= self.duration_s:
                raise ValueError(f"{self.id}: sound cue offset {cue.offset_s} beyond shot duration")
        if self.id != f"shot_{self.sequence:02d}":
            raise ValueError(f"shot id {self.id} must match sequence {self.sequence}")
        return self

    def spoken_text(self) -> str:
        parts = [self.narration.strip()] + [line.text.strip() for line in self.dialogue]
        return " ".join(part for part in parts if part)


# ---------------------------------------------------------------------------
# Story, scene and project
# ---------------------------------------------------------------------------


NO_TWIST_MARKERS: frozenset[str] = frozenset({"", "none", "no twist", "n/a", "na", "-", "no"})


def story_has_twist(twist: str | None) -> bool:
    """True when a beats.twist summary describes a real twist (twists are optional)."""
    cleaned = " ".join((twist or "").lower().split()).strip(" .!-—–:;()")
    return cleaned not in NO_TWIST_MARKERS and not cleaned.startswith(("none ", "none,", "no twist"))


class StoryBeats(StrictModel):
    hook: str = Field(min_length=1, max_length=300)
    rule: str = Field(min_length=1, max_length=300)
    setup: str = Field(min_length=1, max_length=400)
    escalation: list[str] = Field(min_length=2, max_length=5)
    twist: str = Field(
        "",
        max_length=400,
        description='The twist in one sentence, or "none" when the story has no twist (STORYREVISOR.md V).',
    )
    ending: str = Field(min_length=1, max_length=400)

    @property
    def has_twist(self) -> bool:
        """False when the twist field is empty or says the story has no twist."""
        return story_has_twist(self.twist)


class StorySpec(StrictModel):
    title: str = Field(min_length=1, max_length=80)
    premise: str = Field(min_length=1, max_length=400)
    logline: str = Field(min_length=1, max_length=300)
    mood: StoryMood
    theme: str = Field(min_length=1, max_length=120)
    beats: StoryBeats
    protagonist_id: Identifier
    characters: list[CharacterSpec] = Field(min_length=1, max_length=MAX_CAST_SIZE)
    locations: list[LocationSpec] = Field(min_length=1, max_length=MAX_LOCATIONS)
    narration: str = Field(min_length=1, max_length=4000, description="Complete narration script.")
    target_duration_s: float = Field(ge=MIN_DURATION_S, le=MAX_DURATION_S)

    @model_validator(mode="after")
    def _check_story(self) -> StorySpec:
        character_ids = [character.id for character in self.characters]
        if len(set(character_ids)) != len(character_ids):
            raise ValueError("character ids must be unique")
        location_ids = [location.id for location in self.locations]
        if len(set(location_ids)) != len(location_ids):
            raise ValueError("location ids must be unique")
        if self.protagonist_id not in character_ids:
            raise ValueError(f"protagonist_id {self.protagonist_id} is not a defined character")
        protagonist = self.character(self.protagonist_id)
        if protagonist.role != CharacterRole.PROTAGONIST:
            raise ValueError("protagonist_id must reference a character with role protagonist")
        if len(self.characters) < 2:
            raise ValueError("a story needs a protagonist and at least one supporting character")
        return self

    def character(self, character_id: str) -> CharacterSpec:
        for character in self.characters:
            if character.id == character_id:
                return character
        raise KeyError(character_id)

    def location(self, location_id: str) -> LocationSpec:
        for location in self.locations:
            if location.id == location_id:
                return location
        raise KeyError(location_id)


class MusicSpec(StrictModel):
    mood: StoryMood
    tempo_bpm: int = Field(84, ge=50, le=140)
    key_root: str = Field("D", pattern=r"^[A-G](#|b)?$")
    scale: str = Field("minor", pattern=r"^(major|minor|dorian|lydian|phrygian)$")
    intensity_curve: list[float] = Field(
        default_factory=lambda: [0.3, 0.45, 0.6, 0.8, 1.0, 0.5],
        min_length=2,
        max_length=12,
        description="Relative intensity sampled evenly across the story.",
    )

    @field_validator("intensity_curve")
    @classmethod
    def _curve_range(cls, value: list[float]) -> list[float]:
        if any(point < 0.0 or point > 1.0 for point in value):
            raise ValueError("intensity_curve values must be within 0..1")
        return value


class AudioSpec(StrictModel):
    music: MusicSpec
    narrator_voice: str = Field("narrator", max_length=40)
    narration_rate_wpm: int = Field(170, ge=130, le=210)
    music_gain_db: float = Field(-18.0, ge=-40.0, le=-6.0)
    sfx_gain_db: float = Field(-10.0, ge=-30.0, le=0.0)


class SceneSpec(StrictModel):
    """The storyboard: every shot of the complete story plus the audio plan."""

    shots: list[ShotSpec] = Field(min_length=MIN_SHOTS, max_length=MAX_SHOTS)
    audio: AudioSpec

    def total_duration(self) -> float:
        return round(sum(shot.duration_s for shot in self.shots), 3)

    def shot(self, shot_id: str) -> ShotSpec:
        for shot in self.shots:
            if shot.id == shot_id:
                return shot
        raise KeyError(shot_id)


FINAL_OUTPUT_SIZE = (1080, 1920)
PREVIEW_OUTPUT_SIZE = (720, 1280)
# Default ("fast") final renders: Blender renders 720x1280 and FFmpeg upscales (lanczos) to 1080x1920.
FAST_RENDER_SIZE = (720, 1280)
OUTPUT_FPS = 24
# Default rendered frame rate: animation "on twos" (every other 24 fps frame), duplicated back to 24 fps.
FAST_RENDER_FPS = 12
DEFAULT_FINAL_SAMPLES = 16
DEFAULT_PREVIEW_SAMPLES = 12


class RenderSettings(StrictModel):
    """How shots are rendered and what the final video must be.

    ``width``/``height``/``fps`` describe the OUTPUT (final.mp4). ``render_width``/``render_height`` and
    ``render_fps`` describe what Blender renders; ``None`` means "same as the output" (native). Shot clips are
    stored at the render resolution and at the output fps (rendered frames are duplicated on encode, so every
    shot keeps exactly ``round(duration * fps)`` frames); the final composition upscales to the output size
    with lanczos before captions are burned in.
    """

    quality: Quality = Quality.FINAL
    width: int = Field(1080, ge=180, le=2160)
    height: int = Field(1920, ge=320, le=3840)
    fps: int = Field(OUTPUT_FPS, ge=12, le=60)
    render_width: int | None = Field(None, ge=180, le=2160)
    render_height: int | None = Field(None, ge=320, le=3840)
    render_fps: int | None = Field(None, ge=6, le=60)
    samples: int = Field(DEFAULT_FINAL_SAMPLES, ge=1, le=256)
    motion_blur: bool = True
    volumetrics: bool = True
    renderer: str = Field("voxel", pattern=r"^[a-z_]{2,24}$")

    @model_validator(mode="after")
    def _check_render_size(self) -> RenderSettings:
        if (self.render_width is None) != (self.render_height is None):
            raise ValueError("render_width and render_height must be set together")
        if self.render_width is not None and self.render_height is not None:
            if self.render_width > self.width or self.render_height > self.height:
                raise ValueError("the render resolution cannot exceed the output resolution")
            if abs(self.render_width * self.height - self.render_height * self.width) > self.width:
                raise ValueError("the render resolution must keep the output aspect ratio")
        if self.render_fps is not None and (self.render_fps > self.fps or self.fps % self.render_fps):
            raise ValueError(f"render_fps must divide the output fps ({self.fps})")
        return self

    # Output (final.mp4) -------------------------------------------------
    @property
    def output_width(self) -> int:
        return self.width

    @property
    def output_height(self) -> int:
        return self.height

    @property
    def output_fps(self) -> int:
        return self.fps

    # What Blender renders -----------------------------------------------
    @property
    def frame_width(self) -> int:
        """Width Blender renders (and shot clips are stored at)."""
        return self.render_width if self.render_width is not None else self.width

    @property
    def frame_height(self) -> int:
        return self.render_height if self.render_height is not None else self.height

    @property
    def rendered_fps(self) -> int:
        """Frames per second Blender actually renders."""
        return self.render_fps if self.render_fps is not None else self.fps

    @property
    def frame_step(self) -> int:
        """Every ``frame_step``-th output frame is rendered; the others duplicate the previous render."""
        return max(1, self.fps // self.rendered_fps)

    @property
    def upscale(self) -> bool:
        return (self.frame_width, self.frame_height) != (self.width, self.height)

    def render_resolution(self) -> str:
        return f"{self.frame_width}x{self.frame_height}"

    def output_resolution(self) -> str:
        return f"{self.width}x{self.height}"

    def output_frames(self, duration_s: float) -> int:
        """Frames a shot of ``duration_s`` has in its clip and in the final video."""
        return max(1, round(duration_s * self.fps))

    def rendered_frames(self, duration_s: float) -> int:
        """Frames Blender renders for a shot: enough to cover every output frame (ceil, never short)."""
        output = self.output_frames(duration_s)
        return max(1, -(-output // self.frame_step))

    def summary(self) -> dict[str, object]:
        """Facts recorded in manifest.json / metrics.json."""
        return {
            "render_resolution": self.render_resolution(),
            "output_resolution": self.output_resolution(),
            "upscale": self.upscale,
            "rendered_fps": self.rendered_fps,
            "output_fps": self.fps,
            "samples": self.samples,
            "motion_blur": self.motion_blur,
        }

    @classmethod
    def for_quality(
        cls,
        quality: Quality,
        renderer: str = "voxel",
        *,
        native_res: bool = False,
        half_fps: bool = False,
        samples: int | None = None,
        motion_blur: bool | None = None,
    ) -> RenderSettings:
        """Settings for a quality level.

        ``final`` defaults to the fast mode: 720x1280 rendered, upscaled to 1080x1920, 24 rendered fps,
        16 Eevee samples, motion blur on. ``native_res`` renders 1080x1920 directly. ``half_fps`` (opt-in)
        renders 12 fps, each frame shown twice in the 24 fps output; ``native_res + samples=32`` is the old
        full-quality mode.
        ``preview`` outputs 720x1280 (never upscaled), 24 fps, 12 samples, no motion blur.
        """
        render_fps = FAST_RENDER_FPS if half_fps else None
        if quality == Quality.FINAL:
            width, height = FINAL_OUTPUT_SIZE
            render_size: tuple[int, int] | None = None if native_res else FAST_RENDER_SIZE
            return cls(
                quality=quality,
                width=width,
                height=height,
                fps=OUTPUT_FPS,
                render_width=render_size[0] if render_size else None,
                render_height=render_size[1] if render_size else None,
                render_fps=render_fps,
                samples=samples if samples is not None else DEFAULT_FINAL_SAMPLES,
                motion_blur=True if motion_blur is None else motion_blur,
                renderer=renderer,
            )
        width, height = PREVIEW_OUTPUT_SIZE
        return cls(
            quality=quality,
            width=width,
            height=height,
            fps=OUTPUT_FPS,
            render_fps=render_fps,
            samples=samples if samples is not None else DEFAULT_PREVIEW_SAMPLES,
            motion_blur=False if motion_blur is None else motion_blur,
            volumetrics=True,
            renderer=renderer,
        )


class ProjectSpec(StrictModel):
    """The complete validated, deterministic plan for one story."""

    schema_version: str = "1.0"
    job_id: str = Field(pattern=r"^[A-Za-z0-9_-]{4,64}$")
    prompt: str = Field(min_length=3, max_length=600)
    seed: int = Field(ge=0, le=2**31 - 1)
    model: str = Field(min_length=1, max_length=120)
    story: StorySpec
    scene: SceneSpec
    render: RenderSettings

    @model_validator(mode="after")
    def _check_references(self) -> ProjectSpec:
        character_ids = {character.id for character in self.story.characters}
        location_ids = {location.id for location in self.story.locations}
        for index, shot in enumerate(self.scene.shots, start=1):
            if shot.sequence != index:
                raise ValueError(f"shot {shot.id} has sequence {shot.sequence}, expected {index}")
            if shot.location_id not in location_ids:
                raise ValueError(f"{shot.id}: unknown location_id {shot.location_id}")
            unknown = set(shot.actor_ids) - character_ids
            if unknown:
                raise ValueError(f"{shot.id}: unknown actor ids {sorted(unknown)}")
        return self

    def characters_by_id(self) -> dict[str, CharacterSpec]:
        return {character.id: character for character in self.story.characters}

    def locations_by_id(self) -> dict[str, LocationSpec]:
        return {location.id: location for location in self.story.locations}
