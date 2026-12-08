"""Deterministic scene planning: storyboard drafts -> renderable ``SceneSpec``.

Everything here is a pure function of its inputs: the same story, storyboard,
duration and seed always produce an identical scene (``stable_hash`` equal).
Per-shot randomness (blocking jitter) is seeded by ``(seed, shot_id, actor_id)``
so re-planning one shot never changes another.
"""

from __future__ import annotations

import hashlib
import logging
import math
import random
import re

from storyforge.agents.drafts import ActionDraft, CameraDraft, ShotBeat, ShotDraft, SoundCueDraft, StoryboardDraft
from storyforge.models.blocking import (
    FACING_ROTATIONS,
    STAGE_HALF_WIDTH,
    STAGE_MAX_Y,
    STAGE_MIN_Y,
    STAGE_POSITIONS,
    rotation_toward,
)
from storyforge.models.enums import LOCOMOTION_CLIPS, CameraPreset, Facing, OverlayKind, StagePosition
from storyforge.models.specs import (
    MAX_CAPTION_CHARS,
    MAX_CAPTION_WORDS,
    MAX_FINAL_SHOT_DURATION_S,
    MAX_SHOT_DURATION_S,
    MIN_SHOT_DURATION_S,
    WORDS_PER_SECOND_TARGET,
    ActorActionSpec,
    AudioSpec,
    CameraSpec,
    CaptionSegment,
    CaptionSpec,
    CharacterSpec,
    SceneSpec,
    ShotSpec,
    SoundCueSpec,
    StorySpec,
    Transform,
    count_words,
    tokenize_words,
)
from storyforge.timing import FINAL_HOLD_S, NARRATION_LEAD_IN_S, NARRATION_TAIL_S

logger = logging.getLogger(__name__)

DEFAULT_FPS = 24
SHOT_PADDING_S = 0.6
JITTER_LIMIT = 0.08
MIN_ACTOR_SEPARATION = 0.75
WALK_DISTANCE = 1.2
PROVISIONAL_LEAD_IN_S = NARRATION_LEAD_IN_S
PROVISIONAL_TAIL_S = NARRATION_TAIL_S
MIN_SCALE = 0.85
MAX_SCALE = 1.25
MAX_PAD_SCALE = 1.15
CAPTION_TARGET_WORDS = 5
CAPTION_MIN_WORDS = 3

PRESET_LENS_MM: dict[CameraPreset, float] = {
    CameraPreset.ESTABLISHING_WIDE: 24.0,
    CameraPreset.STATIC_MEDIUM: 35.0,
    CameraPreset.CLOSE_UP: 50.0,
    CameraPreset.REACTION_CLOSE_UP: 55.0,
    CameraPreset.SLOW_PUSH_IN: 35.0,
    CameraPreset.PULL_BACK: 32.0,
    CameraPreset.TRACKING: 35.0,
    CameraPreset.ORBIT: 30.0,
    CameraPreset.OVERHEAD: 24.0,
    CameraPreset.LOW_ANGLE_REVEAL: 24.0,
    CameraPreset.OVER_THE_SHOULDER: 40.0,
    CameraPreset.FAST_DRAMATIC_REVEAL: 28.0,
}

PRESET_F_STOP: dict[CameraPreset, float] = {
    CameraPreset.ESTABLISHING_WIDE: 8.0,
    CameraPreset.OVERHEAD: 8.0,
    CameraPreset.CLOSE_UP: 2.0,
    CameraPreset.REACTION_CLOSE_UP: 2.0,
    CameraPreset.OVER_THE_SHOULDER: 2.4,
}

PRESET_MIN_SHAKE: dict[CameraPreset, float] = {
    CameraPreset.FAST_DRAMATIC_REVEAL: 0.15,
    CameraPreset.TRACKING: 0.04,
}

_CLAUSE_BREAK_RE = re.compile(r"[.!?,;:…—–][\"'”’)\]]*$")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _shot_id(index: int) -> str:
    return f"shot_{index:02d}"


def _round(value: float, digits: int = 4) -> float:
    return round(value + 0.0, digits)


def _seeded_rng(seed: int, *parts: str) -> random.Random:
    digest = hashlib.sha256("|".join([str(seed), *parts]).encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def frame_round(duration_s: float, fps: int = DEFAULT_FPS) -> float:
    """Round a duration to a whole number of frames, staying within the supported (hard) shot range."""
    frames = max(1, round(duration_s * fps))
    value = frames / fps
    while value < MIN_SHOT_DURATION_S - 1e-9:
        frames += 1
        value = frames / fps
    while value > MAX_FINAL_SHOT_DURATION_S + 1e-9:
        frames -= 1
        value = frames / fps
    return round(value, 4)


def _frame_ceil(duration_s: float, fps: int = DEFAULT_FPS) -> float:
    """Round a duration up to a whole frame so retiming never trims the spoken requirement."""
    frames = max(1, math.ceil(duration_s * fps - 1e-6))
    return frame_round(frames / fps, fps)


def spoken_word_count(draft: ShotDraft) -> int:
    return count_words(draft.narration) + sum(count_words(line.text) for line in draft.dialogue)


def estimate_duration(draft: ShotDraft) -> float:
    words = spoken_word_count(draft)
    raw = words / WORDS_PER_SECOND_TARGET + SHOT_PADDING_S if words else 2.0
    return _clamp(raw, MIN_SHOT_DURATION_S, MAX_SHOT_DURATION_S)


def provisional_durations(drafts: list[ShotDraft], duration_s: float, fps: int = DEFAULT_FPS) -> list[float]:
    """Estimated durations scaled toward the target runtime (bounded), clamped and frame-rounded."""
    raw = [estimate_duration(draft) for draft in drafts]
    total = sum(raw)
    scale = _clamp(duration_s / total, MIN_SCALE, MAX_SCALE) if total > 0 else 1.0
    return [frame_round(_clamp(value * scale, MIN_SHOT_DURATION_S, MAX_SHOT_DURATION_S), fps) for value in raw]


# ---------------------------------------------------------------------------
# Blocking
# ---------------------------------------------------------------------------


def _clamp_stage(x: float, y: float) -> tuple[float, float]:
    return _clamp(x, -STAGE_HALF_WIDTH, STAGE_HALF_WIDTH), _clamp(y, STAGE_MIN_Y, STAGE_MAX_Y)


def _jittered(position: StagePosition, rng: random.Random) -> tuple[float, float]:
    base_x, base_y = STAGE_POSITIONS[position]
    return _clamp_stage(
        base_x + rng.uniform(-JITTER_LIMIT, JITTER_LIMIT),
        base_y + rng.uniform(-JITTER_LIMIT, JITTER_LIMIT),
    )


def _nudge(point: tuple[float, float], occupied: list[tuple[float, float]]) -> tuple[float, float]:
    """Move ``point`` sideways until it is at least MIN_ACTOR_SEPARATION from every occupied point."""

    def clear(candidate: tuple[float, float]) -> bool:
        return all(math.dist(candidate, other) >= MIN_ACTOR_SEPARATION for other in occupied)

    if clear(point):
        return point
    for step in range(1, 9):
        offset = 0.8 * ((step + 1) // 2)
        direction = 1.0 if step % 2 == 1 else -1.0
        if point[0] > 0:
            direction = -direction
        candidate = _clamp_stage(point[0] + direction * offset, point[1])
        if clear(candidate):
            return candidate
    for depth in (0.9, -0.9, 1.8):
        candidate = _clamp_stage(point[0], point[1] + depth)
        if clear(candidate):
            return candidate
    return point


def _walk_target(start: tuple[float, float], facing: Facing) -> tuple[float, float]:
    if facing == Facing.LEFT:
        return _clamp_stage(start[0] - WALK_DISTANCE * 1.5, start[1])
    if facing == Facing.RIGHT:
        return _clamp_stage(start[0] + WALK_DISTANCE * 1.5, start[1])
    if facing == Facing.AWAY:
        return _clamp_stage(start[0], start[1] + WALK_DISTANCE)
    if facing == Facing.CAMERA:
        return _clamp_stage(start[0], start[1] - WALK_DISTANCE)
    toward_center = -1.0 if start[0] > 0 else 1.0
    return _clamp_stage(start[0] + toward_center * WALK_DISTANCE, start[1])


def plan_blocking(
    shot_id: str,
    actions: list[ActionDraft],
    camera: CameraDraft,
    *,
    seed: int,
) -> dict[str, tuple[Transform, Transform]]:
    """Convert stage positions and facings into (start, end) transforms for each actor."""
    starts: dict[str, tuple[float, float]] = {}
    occupied: list[tuple[float, float]] = []
    for action in actions:
        rng = _seeded_rng(seed, shot_id, action.actor_id, "start")
        point = _nudge(_jittered(action.position, rng), occupied)
        starts[action.actor_id] = point
        occupied.append(point)
    ends: dict[str, tuple[float, float]] = {}
    end_occupied: list[tuple[float, float]] = []
    for action in actions:
        start = starts[action.actor_id]
        if action.clip in LOCOMOTION_CLIPS:
            if action.end_position is not None and action.end_position != action.position:
                rng = _seeded_rng(seed, shot_id, action.actor_id, "end")
                target = _jittered(action.end_position, rng)
            else:
                target = _walk_target(start, action.facing)
            target = _nudge(target, end_occupied)
        else:
            target = start
        ends[action.actor_id] = target
        end_occupied.append(target)

    def look_target(action: ActionDraft, at_end: bool) -> tuple[float, float] | None:
        positions = ends if at_end else starts
        candidates = [action.look_at_actor_id, camera.subject_actor_id, camera.secondary_actor_id]
        for candidate in candidates:
            if candidate and candidate != action.actor_id and candidate in positions:
                return positions[candidate]
        own = positions[action.actor_id]
        others = sorted(
            (math.dist(own, point), actor_id) for actor_id, point in positions.items() if actor_id != action.actor_id
        )
        return positions[others[0][1]] if others else None

    def faces_subject(action: ActionDraft) -> bool:
        return action.facing == Facing.TOWARD_SUBJECT or (
            action.look_at_actor_id is not None and action.facing == Facing.CAMERA
        )

    transforms: dict[str, tuple[Transform, Transform]] = {}
    for action in actions:
        start = starts[action.actor_id]
        end = ends[action.actor_id]
        moving = math.dist(start, end) > 1e-3
        if moving:
            start_rotation = rotation_toward(start, end)
            end_rotation = start_rotation
        elif faces_subject(action):
            target = look_target(action, at_end=False)
            start_rotation = rotation_toward(start, target) if target is not None else 0.0
            end_rotation = start_rotation
        else:
            start_rotation = FACING_ROTATIONS[action.facing]
            end_rotation = start_rotation
        if moving and faces_subject(action):
            target = look_target(action, at_end=True)
            if target is not None:
                end_rotation = rotation_toward(end, target)
        transforms[action.actor_id] = (
            Transform(x=_round(start[0]), y=_round(start[1]), z=0.0, rotation_deg=_round(start_rotation, 3)),
            Transform(x=_round(end[0]), y=_round(end[1]), z=0.0, rotation_deg=_round(end_rotation, 3)),
        )
    return transforms


# ---------------------------------------------------------------------------
# Captions (provisional; replaced by word-timed segments after narration TTS)
# ---------------------------------------------------------------------------


def chunk_caption_text(text: str) -> list[str]:
    """Split spoken text into caption chunks of 3-8 words and at most MAX_CAPTION_CHARS characters."""
    tokens = text.split()
    chunks: list[list[str]] = []
    current: list[str] = []

    def length(parts: list[str]) -> int:
        return len(" ".join(parts))

    for token in tokens:
        if count_words(token) == 0:
            if current:
                current.append(token)
            elif chunks:
                chunks[-1].append(token)
            continue
        candidate = [*current, token]
        if current and (count_words(" ".join(candidate)) > MAX_CAPTION_WORDS or length(candidate) > MAX_CAPTION_CHARS):
            chunks.append(current)
            current = [token]
            continue
        current = candidate
        words = count_words(" ".join(current))
        if words >= CAPTION_TARGET_WORDS + 1 or (words >= CAPTION_MIN_WORDS and _CLAUSE_BREAK_RE.search(token)):
            chunks.append(current)
            current = []
    if current:
        if chunks and count_words(" ".join(current)) < CAPTION_MIN_WORDS:
            merged = [*chunks[-1], *current]
            if count_words(" ".join(merged)) <= MAX_CAPTION_WORDS and length(merged) <= MAX_CAPTION_CHARS:
                chunks[-1] = merged
            else:
                chunks.append(current)
        else:
            chunks.append(current)
    result: list[str] = []
    for chunk in chunks:
        joined = " ".join(chunk)
        while len(joined) > MAX_CAPTION_CHARS:
            cut = joined.rfind(" ", 0, MAX_CAPTION_CHARS)
            if cut <= 0:
                cut = MAX_CAPTION_CHARS
            head, joined = joined[:cut].strip(), joined[cut:].strip()
            if count_words(head):
                result.append(head)
        if joined and count_words(joined):
            result.append(joined)
    return result


def _emphasis_for(text: str, emphasized: list[str]) -> list[str]:
    words = {word.lower() for word in tokenize_words(text)}
    return [
        phrase
        for phrase in emphasized
        if tokenize_words(phrase) and all(part.lower() in words for part in tokenize_words(phrase))
    ]


def provisional_captions(
    spoken_text: str,
    duration_s: float,
    emphasized: list[str],
    *,
    lead_in_s: float = PROVISIONAL_LEAD_IN_S,
    tail_s: float = PROVISIONAL_TAIL_S,
) -> CaptionSpec:
    """Caption segments spaced in proportion to their word counts across the shot."""
    chunks = chunk_caption_text(spoken_text)
    if not chunks:
        return CaptionSpec()
    start = min(lead_in_s, duration_s * 0.1)
    end = max(start + 0.2, duration_s - min(tail_s, duration_s * 0.1))
    weights = [max(1, count_words(chunk)) for chunk in chunks]
    total = sum(weights)
    segments: list[CaptionSegment] = []
    cursor = start
    for chunk, weight in zip(chunks, weights, strict=True):
        span = (end - start) * weight / total
        segment_end = min(end, cursor + span)
        segments.append(
            CaptionSegment(
                text=chunk,
                start_s=round(cursor, 3),
                end_s=round(max(segment_end, cursor + 0.05), 3),
                emphasized_words=_emphasis_for(chunk, emphasized),
            )
        )
        cursor = segment_end
    return CaptionSpec(segments=segments)


# ---------------------------------------------------------------------------
# Shots
# ---------------------------------------------------------------------------


def camera_spec_for(draft: CameraDraft, actor_ids: list[str], protagonist_id: str) -> CameraSpec:
    subject = draft.subject_actor_id if draft.subject_actor_id in actor_ids else None
    if subject is None and actor_ids:
        subject = protagonist_id if protagonist_id in actor_ids else actor_ids[0]
    secondary = draft.secondary_actor_id
    if secondary not in actor_ids or secondary == subject:
        secondary = None
    preset = draft.preset
    lens = draft.lens_mm if draft.lens_mm is not None else PRESET_LENS_MM[preset]
    wide = preset in (CameraPreset.ESTABLISHING_WIDE, CameraPreset.OVERHEAD)
    return CameraSpec(
        preset=preset,
        subject_actor_id=subject,
        secondary_actor_id=secondary,
        lens_mm=lens,
        depth_of_field=not wide,
        f_stop=PRESET_F_STOP.get(preset, 2.8),
        shake=round(max(draft.shake, PRESET_MIN_SHAKE.get(preset, 0.0)), 3),
        focus_actor_id=subject,
    )


def _plan_camera(
    shot: ShotSpec,
    transforms: dict[str, tuple[Transform, Transform]],
    characters: dict[str, CharacterSpec],
    location_kind: str | None = None,
) -> ShotSpec:
    from storyforge.pipeline.camera_planner import plan_shot_camera

    # plan_shot_camera may turn a face-preset subject toward the camera (a close-up never shows the back of a
    # head), so the actions take the transforms it returns.
    transforms, start, end = plan_shot_camera(shot, transforms, characters, location_kind)
    shot = with_actor_transforms(shot, transforms)
    camera = CameraSpec.model_validate({**shot.camera.model_dump(mode="json"), "start": start, "end": end})
    return ShotSpec.model_validate({**shot.model_dump(mode="json"), "camera": camera.model_dump(mode="json")})


def with_actor_transforms(shot: ShotSpec, transforms: dict[str, tuple[Transform, Transform]]) -> ShotSpec:
    """Copy ``shot`` with each action's start/end replaced by ``transforms`` (unchanged actions are kept)."""
    actions = []
    for action in shot.actions:
        pair = transforms.get(action.actor_id)
        if pair is None or (action.start, action.end) == pair:
            actions.append(action)
        else:
            actions.append(action.model_copy(update={"start": pair[0], "end": pair[1]}))
    return shot.model_copy(update={"actions": actions})


def sound_cues_for(cues: list[SoundCueDraft], duration_s: float) -> list[SoundCueSpec]:
    result: list[SoundCueSpec] = []
    for cue in cues:
        offset = round(min(cue.at_fraction * duration_s, duration_s - 0.05, MAX_FINAL_SHOT_DURATION_S), 3)
        result.append(SoundCueSpec(cue=cue.cue, offset_s=max(0.0, offset), gain_db=cue.gain_db))
    return result


def plan_shot(
    story: StorySpec,
    draft: ShotDraft,
    *,
    index: int,
    duration_s: float,
    seed: int,
    captions: CaptionSpec | None = None,
) -> ShotSpec:
    """Build one fully planned ``ShotSpec`` (transforms, camera path, provisional captions)."""
    shot_id = _shot_id(index)
    characters = {character.id: character for character in story.characters}
    actions = [action for action in draft.actions if action.actor_id in characters]
    actor_ids = [action.actor_id for action in actions]
    transforms = plan_blocking(shot_id, actions, draft.camera, seed=seed)
    action_specs = [
        ActorActionSpec(
            actor_id=action.actor_id,
            clip=action.clip,
            expression=action.expression,
            position=action.position,
            end_position=action.end_position if action.clip in LOCOMOTION_CLIPS else None,
            facing=action.facing,
            intensity=action.intensity,
            start=transforms[action.actor_id][0],
            end=transforms[action.actor_id][1],
            look_at_actor_id=action.look_at_actor_id if action.look_at_actor_id in actor_ids else None,
        )
        for action in actions
    ]
    dialogue = [line for line in draft.dialogue if line.actor_id in actor_ids][:2]
    # An overlay on an absent actor floats free in frame; a shadow double without its actor has nothing to copy.
    overlays = [
        overlay
        if overlay.actor_id is None or overlay.actor_id in actor_ids
        else overlay.model_copy(update={"actor_id": None})
        for overlay in draft.overlays
        if overlay.kind != OverlayKind.SHADOW_DOUBLE or overlay.actor_id in actor_ids
    ]
    narration = " ".join(draft.narration.split())
    spoken = " ".join(part for part in [narration, *(line.text.strip() for line in dialogue)] if part)
    emphasized = _emphasis_for(spoken, list(dict.fromkeys(word.strip() for word in draft.emphasized_words)))[:6]
    shot = ShotSpec(
        id=shot_id,
        sequence=index,
        beat=draft.beat.value,
        description=draft.description.strip(),
        duration_s=duration_s,
        location_id=draft.location_id,
        actor_ids=actor_ids,
        actions=action_specs,
        camera=camera_spec_for(draft.camera, actor_ids, story.protagonist_id),
        narration=narration,
        narration_delivery=draft.narration_delivery,
        dialogue=dialogue,
        captions=captions if captions is not None else provisional_captions(spoken, duration_s, emphasized),
        emphasized_words=emphasized,
        overlays=overlays,
        sound_cues=sound_cues_for(draft.sound_cues, duration_s),
        lighting_mood=draft.lighting_mood,
    )
    location_kind = next((location.kind.value for location in story.locations if location.id == shot.location_id), None)
    return _plan_camera(shot, transforms, characters, location_kind)


def draft_from_shot(shot: ShotSpec) -> ShotDraft:
    """Inverse of ``plan_shot`` for the fields the language model controls (used by repair)."""
    try:
        beat = ShotBeat(shot.beat)
    except ValueError:
        beat = ShotBeat.ESCALATION
    return ShotDraft(
        beat=beat,
        description=shot.description,
        location_id=shot.location_id,
        narration=shot.narration,
        narration_delivery=shot.narration_delivery,
        actions=[
            ActionDraft(
                actor_id=action.actor_id,
                clip=action.clip,
                expression=action.expression,
                position=action.position,
                end_position=action.end_position,
                facing=action.facing,
                look_at_actor_id=action.look_at_actor_id,
                intensity=action.intensity,
            )
            for action in shot.actions
        ],
        camera=CameraDraft(
            preset=shot.camera.preset,
            subject_actor_id=shot.camera.subject_actor_id,
            secondary_actor_id=shot.camera.secondary_actor_id,
            lens_mm=shot.camera.lens_mm,
            shake=shot.camera.shake,
        ),
        dialogue=list(shot.dialogue),
        emphasized_words=list(shot.emphasized_words),
        overlays=list(shot.overlays),
        sound_cues=[
            SoundCueDraft(
                cue=cue.cue,
                at_fraction=round(min(0.9, cue.offset_s / shot.duration_s), 4),
                gain_db=cue.gain_db,
            )
            for cue in shot.sound_cues
        ],
        lighting_mood=shot.lighting_mood,
    )


def build_scene(story: StorySpec, draft: StoryboardDraft, *, duration_s: float, seed: int) -> SceneSpec:
    """Deterministically convert a storyboard draft into a fully planned ``SceneSpec``."""
    durations = provisional_durations(draft.shots, duration_s)
    shots = [
        plan_shot(story, shot_draft, index=index, duration_s=durations[index - 1], seed=seed)
        for index, shot_draft in enumerate(draft.shots, start=1)
    ]
    audio = AudioSpec(music=draft.music, narrator_voice=(draft.narrator_voice.strip() or "narrator")[:40])
    return SceneSpec(shots=shots, audio=audio)


# ---------------------------------------------------------------------------
# Retiming to measured narration
# ---------------------------------------------------------------------------


SENTENCE_BOUNDARY = "sentence"
CLAUSE_BOUNDARY = "clause"
MID_BOUNDARY = "mid"
BOUNDARY_TAIL_FACTOR = {SENTENCE_BOUNDARY: 1.0, CLAUSE_BOUNDARY: 0.5, MID_BOUNDARY: 0.0}
_SENTENCE_TAIL_RE = re.compile(r"[.!?…][\"'”’)\]]*$")
_CLAUSE_TAIL_RE = re.compile(r"[,;:—–-][\"'”’)\]]*$")


def narration_boundary(narration: str) -> str:
    """How a shot's narration ends: a full sentence, a clause (comma, dash, colon) or mid-phrase."""
    text = narration.strip()
    if not text or _SENTENCE_TAIL_RE.search(text):
        return SENTENCE_BOUNDARY
    if _CLAUSE_TAIL_RE.search(text):
        return CLAUSE_BOUNDARY
    return MID_BOUNDARY


def _distribute_padding(
    durations: list[float], target: float, max_scale: float, growable: list[bool] | None = None
) -> list[float]:
    """Grow durations proportionally toward ``target`` without exceeding the shot cap or ``max_scale``.

    Non-final shots never grow past MAX_SHOT_DURATION_S (the ~3-3.5 s cut rhythm); the final shot
    may grow to MAX_FINAL_SHOT_DURATION_S. A shot already longer than its cap is left as is. Shots
    whose ``growable`` flag is False (they end mid-sentence) never grow, so no silence is added
    inside a sentence.
    """
    result = list(durations)
    last = len(durations) - 1
    caps = [
        value
        if growable is not None and not growable[index]
        else max(value, min(MAX_FINAL_SHOT_DURATION_S if index == last else MAX_SHOT_DURATION_S, value * max_scale))
        for index, value in enumerate(durations)
    ]
    for _ in range(8):
        deficit = target - sum(result)
        if deficit <= 1e-6:
            break
        growable = [index for index, value in enumerate(result) if caps[index] - value > 1e-6]
        if not growable:
            break
        weight = sum(result[index] for index in growable)
        for index in growable:
            result[index] = min(caps[index], result[index] + deficit * result[index] / weight)
    return result


def retime_scene(
    scene: SceneSpec,
    spoken_durations: dict[str, float],
    *,
    target_duration_s: float,
    lead_in_s: float = NARRATION_LEAD_IN_S,
    tail_s: float = NARRATION_TAIL_S,
    final_hold_s: float = FINAL_HOLD_S,
    fps: int = DEFAULT_FPS,
) -> SceneSpec:
    """Fit every shot to its measured spoken audio, add a final hold and pad toward the target runtime.

    Each shot lasts at least ``spoken + lead_in + tail`` (and at least the minimum shot
    duration) and the last shot always keeps its full ``final_hold_s``. The target runtime is
    only a soft goal: a story whose natural-pace narration runs long is never compressed or
    truncated to hit it, and padding only ever grows shots (non-final shots up to
    MAX_SHOT_DURATION_S). A non-final shot whose speech needs more than MAX_SHOT_DURATION_S
    stretches up to MAX_FINAL_SHOT_DURATION_S (logged) rather than cutting the line; only speech
    beyond that hard limit is clamped (QA then splits that shot). The ending is never cut.
    Durations are rounded to whole frames (never below the spoken requirement); sound-cue
    offsets and provisional caption times are scaled with their shot. Deterministic.
    """
    base: list[float] = []
    growable: list[bool] = []
    for index, shot in enumerate(scene.shots):
        spoken = max(0.0, spoken_durations.get(shot.id, 0.0))
        is_final = index == len(scene.shots) - 1
        boundary = SENTENCE_BOUNDARY if is_final else narration_boundary(shot.narration)
        growable.append(boundary == SENTENCE_BOUNDARY)
        if spoken > 0:
            # Only a sentence end pauses: a cut inside a sentence carries straight into the next shot.
            required = spoken + lead_in_s + BOUNDARY_TAIL_FACTOR[boundary] * tail_s
        else:
            required = min(shot.duration_s, 3.0)
        if is_final:
            required += final_hold_s
        elif required > MAX_SHOT_DURATION_S:
            logger.info(
                "%s: spoken audio %.2fs needs %.2fs, over the %.1fs cut target; the shot stretches",
                shot.id,
                spoken,
                required,
                MAX_SHOT_DURATION_S,
            )
        if required > MAX_FINAL_SHOT_DURATION_S:
            logger.warning(
                "%s: spoken audio %.2fs needs %.2fs, longer than the %.1fs hard shot maximum; clamped",
                shot.id,
                spoken,
                required,
                MAX_FINAL_SHOT_DURATION_S,
            )
        base.append(_clamp(required, MIN_SHOT_DURATION_S, MAX_FINAL_SHOT_DURATION_S))
    padded = _distribute_padding(base, target_duration_s, MAX_PAD_SCALE, growable)
    shots: list[ShotSpec] = []
    for shot, value in zip(scene.shots, padded, strict=True):
        new_duration = _frame_ceil(value, fps)
        ratio = new_duration / shot.duration_s
        cues = [
            {
                **cue.model_dump(mode="json"),
                "offset_s": round(
                    max(0.0, min(cue.offset_s * ratio, new_duration - 0.05, MAX_FINAL_SHOT_DURATION_S)), 3
                ),
            }
            for cue in shot.sound_cues
        ]
        segments = []
        for segment in shot.captions.segments:
            start = round(min(segment.start_s * ratio, new_duration - 0.1), 3)
            end = round(min(max(segment.end_s * ratio, start + 0.05), new_duration), 3)
            segments.append({**segment.model_dump(mode="json"), "start_s": max(0.0, start), "end_s": end})
        data = shot.model_dump(mode="json")
        data["duration_s"] = new_duration
        data["sound_cues"] = cues
        data["captions"] = {**data["captions"], "segments": segments}
        shots.append(ShotSpec.model_validate(data))
    return SceneSpec(shots=shots, audio=scene.audio)


__all__ = [
    "PRESET_LENS_MM",
    "build_scene",
    "camera_spec_for",
    "chunk_caption_text",
    "draft_from_shot",
    "frame_round",
    "plan_blocking",
    "plan_shot",
    "provisional_captions",
    "provisional_durations",
    "retime_scene",
]
