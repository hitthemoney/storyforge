"""Language-model-facing output models.

These are the only shapes the language model is ever asked to produce. They are
compact on purpose: the model chooses vocabulary (stage positions, facings,
camera presets, clips) and deterministic code in ``storyforge.pipeline.planner``
turns them into transforms and camera paths. Nothing here is executed.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from storyforge.models.enums import (
    AnimationClip,
    CameraPreset,
    Delivery,
    Expression,
    Facing,
    LightingMood,
    Severity,
    SoundCue,
    StagePosition,
    StoryMood,
)
from storyforge.models.specs import (
    ID_PATTERN,
    MAX_ACTORS_PER_SHOT,
    MAX_SHOTS,
    CharacterSpec,
    DialogueLine,
    LocationSpec,
    MusicSpec,
    OverlaySpec,
    StoryBeats,
)


class ShotBeat(StrEnum):
    HOOK = "hook"
    RULE = "rule"
    SETUP = "setup"
    ESCALATION = "escalation"
    TWIST = "twist"
    CLIMAX = "climax"
    ENDING = "ending"


BEAT_ORDER: tuple[ShotBeat, ...] = (
    ShotBeat.HOOK,
    ShotBeat.RULE,
    ShotBeat.SETUP,
    ShotBeat.ESCALATION,
    ShotBeat.TWIST,
    ShotBeat.ENDING,
)
"""Canonical beat order. ``climax`` shares the ``twist`` rank: the final-20% shots are "twist" when
the story has a twist and "climax" when it does not (STORYREVISOR.md V: a twist is optional)."""

LATE_BEATS: frozenset[ShotBeat] = frozenset({ShotBeat.TWIST, ShotBeat.CLIMAX})
"""Beats of the final 20% of the runtime, before the ending."""


def beat_rank(beat: ShotBeat) -> int:
    """Position of ``beat`` in ``BEAT_ORDER`` (climax ranks with twist)."""
    return BEAT_ORDER.index(ShotBeat.TWIST if beat == ShotBeat.CLIMAX else beat)


class DraftModel(BaseModel):
    """Strict base for model output: unknown fields are rejected so drift is caught and fed back."""

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------


class WriterOutput(DraftModel):
    """Structured adaptation of the storyteller's narration (the writer is the adapter).

    Converted to ``StorySpec`` by ``run_writer``; the narration stays the storyteller's, verbatim.
    """

    title: str = Field(min_length=1, max_length=80, description="Short, intriguing title.")
    logline: str = Field(min_length=1, max_length=300, description="One-sentence summary of the whole story.")
    mood: StoryMood
    theme: str = Field(min_length=1, max_length=120, description="The emotional idea underneath the story.")
    beats: StoryBeats
    protagonist_id: str = Field(pattern=ID_PATTERN)
    characters: list[CharacterSpec] = Field(min_length=2, max_length=5)
    locations: list[LocationSpec] = Field(min_length=1, max_length=4)
    narration: str = Field(min_length=1, max_length=4000, description="The complete narration script, read aloud.")


# ---------------------------------------------------------------------------
# Storyteller and story editor (STORYREVISOR.md)
# ---------------------------------------------------------------------------


class StoryDevelopment(DraftModel):
    """Internal development notes (STORYREVISOR.md XI). Saved to the run directory, never narrated or shown."""

    concepts: list[str] = Field(
        min_length=5, max_length=10, description="At least five distinct story directions, one short line each."
    )
    selected: str = Field(min_length=1, max_length=600, description="The chosen direction and why it is strongest.")
    ending_design: str = Field(
        min_length=1, max_length=800, description="Climax, final consequence and the clues it needs (ending first)."
    )
    causal_chain: list[str] = Field(
        min_length=8,
        max_length=12,
        description="Premise -> Problem -> Decision -> Consequence -> Complication -> Discovery -> "
        "Irreversible choice -> Outcome, one short line per link.",
    )
    critique: list[str] = Field(
        min_length=1, max_length=16, description="Honest adversarial critique of the first draft."
    )
    revisions: list[str] = Field(
        min_length=1, max_length=16, description="What the rewrite changed to answer the critique."
    )


class StorytellerOutput(DraftModel):
    """The storyteller's finished story: continuous narration plus internal development notes."""

    development: StoryDevelopment
    title: str = Field(min_length=1, max_length=80, description="Short, memorable story title.")
    mood: StoryMood
    narration: str = Field(
        min_length=1,
        max_length=4000,
        description='The complete story as continuous prose starting with "In this". No shots, camera or '
        "delivery tags.",
    )
    word_count: int = Field(ge=0, le=2000, description="The narration's actual word count.")


class StoryCheck(StrEnum):
    """Story-editor check codes, keyed to STORYREVISOR.md Phase 6."""

    HOOK_STRENGTH = "hook_strength"
    FAMILIAR_TROPE = "familiar_trope"
    PROTAGONIST_AGENCY = "protagonist_agency"
    SLOW_START = "slow_start"
    REPETITION = "repetition"
    CAUSAL_GAPS = "causal_gaps"
    RULE_CONSISTENCY = "rule_consistency"
    UNFAIR_WITHHOLDING = "unfair_withholding"
    OBVIOUS_TWIST = "obvious_twist"
    IMPOSSIBLE_TWIST = "impossible_twist"
    ENDING_EARNED = "ending_earned"
    PLOT_HOLES = "plot_holes"
    PADDING = "padding"
    COMFORTING_ENDING = "comforting_ending"
    CLARITY = "clarity"
    MEMORABILITY = "memorability"


class EditorVerdict(StrEnum):
    PASS = "pass"
    REVISE = "revise"


class StoryEditorIssue(DraftModel):
    check: StoryCheck
    severity: Severity = Field(description="error for a weakness that must be rewritten; warning for polish.")
    message: str = Field(min_length=1, max_length=800, description="The concrete weakness, quoting the narration.")
    suggestion: str = Field("", max_length=800, description="A concrete fix the storyteller can apply.")


class StoryEditorOutput(DraftModel):
    verdict: EditorVerdict
    issues: list[StoryEditorIssue] = Field(default_factory=list, max_length=20)
    summary: str = Field("", max_length=1200)


# ---------------------------------------------------------------------------
# Director
# ---------------------------------------------------------------------------


class ActionDraft(DraftModel):
    actor_id: str = Field(pattern=ID_PATTERN)
    clip: AnimationClip
    expression: Expression
    position: StagePosition = StagePosition.CENTER
    end_position: StagePosition | None = Field(None, description="Only for walk/run: where the actor ends up.")
    facing: Facing = Facing.CAMERA
    look_at_actor_id: str | None = Field(None, pattern=ID_PATTERN, description="Actor to face (toward_subject).")
    intensity: float = Field(0.7, ge=0.0, le=1.0)


class CameraDraft(DraftModel):
    preset: CameraPreset
    subject_actor_id: str | None = Field(None, pattern=ID_PATTERN)
    secondary_actor_id: str | None = Field(None, pattern=ID_PATTERN)
    lens_mm: float | None = Field(None, ge=14.0, le=135.0, description="Optional; planner picks a preset default.")
    shake: float = Field(0.0, ge=0.0, le=1.0)


class SoundCueDraft(DraftModel):
    cue: SoundCue
    at_fraction: float = Field(0.0, ge=0.0, le=0.9, description="When the cue plays, as a fraction of the shot.")
    gain_db: float = Field(-8.0, ge=-30.0, le=0.0)


class ShotDraft(DraftModel):
    """One storyboard shot without transforms. Ids and sequence numbers are assigned by the planner."""

    beat: ShotBeat
    description: str = Field(min_length=1, max_length=300, description="What the viewer sees.")
    location_id: str = Field(pattern=ID_PATTERN)
    narration: str = Field("", max_length=400, description="Exact contiguous slice of the story narration.")
    narration_delivery: Delivery = Field(
        Delivery.NEUTRAL, description="The shot's dominant emotion, voiced by the narrator at a milder strength."
    )
    actions: list[ActionDraft] = Field(default_factory=list, max_length=MAX_ACTORS_PER_SHOT)
    camera: CameraDraft
    dialogue: list[DialogueLine] = Field(default_factory=list, max_length=2)
    emphasized_words: list[str] = Field(default_factory=list, max_length=6)
    overlays: list[OverlaySpec] = Field(default_factory=list, max_length=6)
    sound_cues: list[SoundCueDraft] = Field(default_factory=list, max_length=4)
    lighting_mood: LightingMood = LightingMood.WARM_DAY

    @field_validator("actions")
    @classmethod
    def _one_action_per_actor(cls, value: list[ActionDraft]) -> list[ActionDraft]:
        actor_ids = [action.actor_id for action in value]
        if len(set(actor_ids)) != len(actor_ids):
            raise ValueError("each actor may appear only once in a shot's actions")
        return value

    def actor_ids(self) -> list[str]:
        return [action.actor_id for action in self.actions]


class StoryboardDraft(DraftModel):
    shots: list[ShotDraft] = Field(min_length=1, max_length=MAX_SHOTS + 8)
    music: MusicSpec
    narrator_voice: str = Field("warm_storyteller", min_length=1, max_length=40)


# ---------------------------------------------------------------------------
# Critic
# ---------------------------------------------------------------------------


class CriticIssue(DraftModel):
    code: str = Field(min_length=2, max_length=64, description="snake_case issue code.")
    severity: Severity
    message: str = Field(min_length=1, max_length=1200)
    shot_ids: list[str] = Field(default_factory=list)
    field_path: str | None = Field(None, max_length=200)
    suggestion: str | None = Field(None, max_length=1200)


class CriticScores(DraftModel):
    coherence: float = Field(ge=0.0, le=10.0)
    character_consistency: float = Field(ge=0.0, le=10.0)
    visual_coverage: float = Field(ge=0.0, le=10.0)
    ending_resolution: float = Field(ge=0.0, le=10.0)
    hook_strength: float = Field(ge=0.0, le=10.0)
    twist_strength: float = Field(ge=0.0, le=10.0, description="How earned, late and recontextualizing the twist is.")


class CriticOutput(DraftModel):
    issues: list[CriticIssue] = Field(default_factory=list, max_length=40)
    scores: CriticScores
    passed: bool
    summary: str = Field("", max_length=1200)


# ---------------------------------------------------------------------------
# Repair
# ---------------------------------------------------------------------------


class ShotPatch(DraftModel):
    """Field-level patch for one shot. Omitted (null) fields stay exactly as they are."""

    shot_id: str = Field(pattern=r"^shot_[0-9]{2}$")
    beat: ShotBeat | None = None
    description: str | None = Field(None, min_length=1, max_length=300)
    location_id: str | None = Field(None, pattern=ID_PATTERN)
    narration: str | None = Field(None, max_length=400)
    narration_delivery: Delivery | None = None
    actions: list[ActionDraft] | None = Field(None, max_length=MAX_ACTORS_PER_SHOT)
    camera: CameraDraft | None = None
    dialogue: list[DialogueLine] | None = Field(None, max_length=2)
    emphasized_words: list[str] | None = Field(None, max_length=6)
    overlays: list[OverlaySpec] | None = Field(None, max_length=6)
    sound_cues: list[SoundCueDraft] | None = Field(None, max_length=4)
    lighting_mood: LightingMood | None = None

    def changed_fields(self) -> dict[str, object]:
        return {name: value for name, value in self if name != "shot_id" and value is not None}


class StoryFieldPatch(DraftModel):
    field_path: str = Field(min_length=1, max_length=64, description="Dotted story path, e.g. beats.twist.")
    value: str | list[str]

    @model_validator(mode="after")
    def _non_empty(self) -> StoryFieldPatch:
        if isinstance(self.value, str) and not self.value.strip():
            raise ValueError("story field patches must not be empty")
        if isinstance(self.value, list) and not self.value:
            raise ValueError("story field patches must not be empty")
        return self


class RepairOutput(DraftModel):
    shot_patches: list[ShotPatch] = Field(default_factory=list)
    story_patches: list[StoryFieldPatch] = Field(default_factory=list)
    notes: str = Field("", max_length=1200)
