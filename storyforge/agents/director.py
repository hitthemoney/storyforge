"""Storyboard director: ``StorySpec`` -> ``StoryboardDraft`` covering the entire narration.

The model chooses the shot list; deterministic code then enforces the hard
constraints so the plan is always complete and renderable:

* the concatenation of every shot's narration equals the story narration
  (drifted slices are re-aligned to the exact story text),
* the shot count lies in ``shot_target_range(duration)`` (merging/splitting shots),
* every reference points at a defined character or location,
* beats run hook -> rule -> setup/escalation -> twist (final 20% of the runtime) -> ending.
"""

from __future__ import annotations

import difflib
import json
import logging
import math
import re

from storyforge.agents import merge_call_records
from storyforge.agents.drafts import (
    BEAT_ORDER,
    LATE_BEATS,
    ActionDraft,
    CameraDraft,
    ShotBeat,
    ShotDraft,
    SoundCueDraft,
    StoryboardDraft,
    beat_rank,
)
from storyforge.agents.prompts import (
    PROMPT_VERSION,
    correction_block,
    render_template,
    shot_vocabulary,
)
from storyforge.models.enums import AnimationClip, CameraPreset, OverlayAnimation, OverlayKind, StagePosition
from storyforge.models.reports import ModelCallRecord
from storyforge.models.specs import (
    MAX_ACTORS_PER_SHOT,
    MAX_SHOT_DURATION_S,
    MIN_SHOT_DURATION_S,
    SECONDS_PER_SHOT_MAX,
    SECONDS_PER_SHOT_MIN,
    WORDS_PER_SECOND_TARGET,
    OverlaySpec,
    StorySpec,
    count_words,
    shot_target_range,
    tokenize_words,
)
from storyforge.pipeline.overlay_ledger import (
    LedgerShot,
    narration_describes_number,
    protagonist_number_is_fixed,
    reconcile_overlays,
    thin_overlays,
)
from storyforge.pipeline.validation import (
    CHANGING_OVERLAY_ANIMATIONS,
    MIN_PROTAGONIST_SHARE,
    TWIST_TIMING_SLACK_S,
    TWIST_WINDOW_FRACTION,
    character_name_tokens,
    characters_named_in,
    description_explains_absence,
    increment_number_text,
    narration_color,
    narration_mentions_number_change,
    normalized_description,
    overlay_end_state,
    overlays_show_change,
)
from storyforge.providers.base import LLMProvider, ProviderError
from storyforge.timing import MAX_NARRATION_WORDS_PER_SHOT
from storyforge.tone import mood_lighting_hint, resolve_music_mood

logger = logging.getLogger(__name__)

DIRECTOR_TEMPERATURE = 0.6
DIRECTOR_MAX_TOKENS = 40000
SHOT_PADDING_S = 0.6
MIN_SHOT_WORDS_FACTOR = 0.6
MAX_SHOT_WORDS_FACTOR = 1.5
MIN_NARRATION_SIMILARITY_FOR_REPAIR = 0.9
MAX_UNKNOWN_REFERENCES_FOR_REPAIR = 3

SENTENCE_BOUNDARY_PENALTY = 0.0
CLAUSE_BOUNDARY_PENALTY = 3.0
PHRASE_BOUNDARY_PENALTY = 14.0
DANGLING_BOUNDARY_PENALTY = 60.0
SIZE_DEVIATION_WEIGHT = 0.5
OVER_CAP_PENALTY = 60.0
BOUNDARY_SNAP_WINDOW = 4
MICRO_SHOT_WORDS = 3

DANGLING_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "at",
        "and",
        "of",
        "to",
        "in",
        "on",
        "for",
        "with",
        "but",
        "or",
        "nor",
        "from",
        "into",
        "onto",
        "by",
        "than",
        "as",
        "every",
        "its",
        "their",
        "his",
        "my",
        "your",
        "our",
        "that",
        "if",
        "because",
        "so",
    }
)
"""Words a narration slice must not end on: they leave the phrase hanging into the next shot."""

_SENTENCE_END_RE = re.compile(r"[.!?…][\"'”’)\]]*$")
_CLAUSE_END_RE = re.compile(r"[,;:—–-][\"'”’)\]]*$")
_NORMALIZE_TOKEN_RE = re.compile(r"[^a-z0-9]+")


# ---------------------------------------------------------------------------
# Durations and narration slicing
# ---------------------------------------------------------------------------


def estimate_shot_duration(narration: str, dialogue_words: int = 0) -> float:
    """Provisional duration: words / 2.6 + padding, clamped to the supported shot range."""
    words = count_words(narration) + dialogue_words
    raw = words / WORDS_PER_SECOND_TARGET + SHOT_PADDING_S if words else 2.0
    return round(min(MAX_SHOT_DURATION_S, max(MIN_SHOT_DURATION_S, raw)), 3)


def draft_durations(shots: list[ShotDraft]) -> list[float]:
    return [
        estimate_shot_duration(shot.narration, sum(count_words(line.text) for line in shot.dialogue)) for shot in shots
    ]


def _bare_word(token: str) -> str:
    return _NORMALIZE_TOKEN_RE.sub("", token.lower().replace("’", "'").replace("'", ""))


def is_dangling_token(token: str) -> bool:
    """True when a slice ending on ``token`` would leave a phrase hanging ("one digit at")."""
    if _SENTENCE_END_RE.search(token) or _CLAUSE_END_RE.search(token):
        return False
    # "moved—a" is one whitespace token; the words after an attached dash are what the slice ends on.
    tail = re.split(r"[—–]", token)[-1]
    return _bare_word(tail) in DANGLING_WORDS


def boundary_penalty(token: str) -> float:
    """Cost of ending a narration slice after ``token``: sentence < clause < phrase < dangling word."""
    if _SENTENCE_END_RE.search(token):
        return SENTENCE_BOUNDARY_PENALTY
    if _CLAUSE_END_RE.search(token):
        return CLAUSE_BOUNDARY_PENALTY
    if is_dangling_token(token):
        return DANGLING_BOUNDARY_PENALTY
    return PHRASE_BOUNDARY_PENALTY


def split_tokens(
    tokens: list[str], ideals: list[float], max_words: int = MAX_NARRATION_WORDS_PER_SHOT
) -> list[list[str]]:
    """Split ``tokens`` into ``len(ideals)`` contiguous non-empty chunks close to the ideal word counts.

    Dynamic programming over boundaries: cost is a soft squared deviation from each chunk's
    ideal size (in spoken words) plus a boundary penalty that prefers sentence ends, then
    clause ends (commas, dashes, semicolons), and strongly avoids leaving a dangling
    preposition, article or conjunction at the end of a slice. Chunks above ``max_words``
    are heavily penalized. Deterministic: ties resolve to the earliest boundary.
    """
    count = len(ideals)
    total = len(tokens)
    if count <= 0:
        raise ValueError("need at least one chunk")
    if total < count:
        raise ValueError(f"cannot split {total} tokens into {count} non-empty chunks")
    prefix = [0]
    for token in tokens:
        prefix.append(prefix[-1] + count_words(token))
    penalties = [boundary_penalty(token) for token in tokens]
    infinity = float("inf")
    cost = [[infinity] * (total + 1) for _ in range(count + 1)]
    choice = [[0] * (total + 1) for _ in range(count + 1)]
    cost[0][0] = 0.0
    for chunk in range(1, count + 1):
        ideal = max(1.0, ideals[chunk - 1])
        remaining = count - chunk
        for end in range(chunk, total - remaining + 1):
            boundary = 0.0 if end == total else penalties[end - 1]
            best = infinity
            best_start = chunk - 1
            for start in range(chunk - 1, end):
                previous = cost[chunk - 1][start]
                if previous == infinity:
                    continue
                size = prefix[end] - prefix[start]
                over = max(0, size - max_words)
                value = previous + SIZE_DEVIATION_WEIGHT * (size - ideal) ** 2 + OVER_CAP_PENALTY * over + boundary
                if value < best:
                    best = value
                    best_start = start
            cost[chunk][end] = best
            choice[chunk][end] = best_start
    chunks: list[list[str]] = []
    end = total
    for chunk in range(count, 0, -1):
        start = choice[chunk][end]
        chunks.append(tokens[start:end])
        end = start
    chunks.reverse()
    return chunks


def split_narration(narration: str, shot_count: int) -> list[str]:
    """Evenly split narration into ``shot_count`` contiguous slices on natural boundaries."""
    tokens = narration.split()
    ideal = count_words(narration) / shot_count
    return [" ".join(chunk) for chunk in split_tokens(tokens, [ideal] * shot_count)]


def normalize_space(text: str) -> str:
    return " ".join(text.split())


def joined_narration(shots: list[ShotDraft]) -> str:
    return " ".join(normalize_space(shot.narration) for shot in shots if shot.narration.strip())


def _normalize_token(token: str) -> str:
    return _NORMALIZE_TOKEN_RE.sub("", token.lower().replace("’", "'"))


def narration_similarity(story_narration: str, shots: list[ShotDraft]) -> float:
    story_words = [word.lower() for word in tokenize_words(story_narration)]
    shot_words = [word.lower() for word in tokenize_words(joined_narration(shots))]
    if not story_words:
        return 1.0 if not shot_words else 0.0
    return difflib.SequenceMatcher(None, shot_words, story_words, autojunk=False).ratio()


def _map_position(position: int, opcodes: list[tuple[str, int, int, int, int]], source_length: int, target: int) -> int:
    if position >= source_length:
        return target
    for tag, i1, i2, j1, j2 in opcodes:
        if i1 <= position < i2:
            if tag == "equal":
                return j1 + (position - i1)
            if tag == "replace":
                return j1 + round((position - i1) * (j2 - j1) / (i2 - i1))
            return j1
    return target


def reconcile_narration(story_narration: str, shots: list[ShotDraft]) -> tuple[list[ShotDraft], bool]:
    """Make the shots' narration an exact partition of ``story_narration``.

    Returns (shots, changed). Model slices that drifted (reworded, skipped or repeated
    words) are mapped onto the story text with a token alignment so each shot keeps
    the part of the story it was meant to show.
    """
    story_tokens = story_narration.split()
    if joined_narration(shots) == " ".join(story_tokens):
        return shots, False
    model_tokens: list[str] = []
    boundaries: list[int] = []
    for shot in shots:
        model_tokens.extend(shot.narration.split())
        boundaries.append(len(model_tokens))
    source = [_normalize_token(token) for token in model_tokens]
    target = [_normalize_token(token) for token in story_tokens]
    opcodes = difflib.SequenceMatcher(None, source, target, autojunk=False).get_opcodes()
    mapped: list[int] = []
    previous = 0
    for index, boundary in enumerate(boundaries):
        position = (
            len(story_tokens)
            if index == len(boundaries) - 1
            else _map_position(boundary, opcodes, len(source), len(story_tokens))
        )
        position = max(previous, min(len(story_tokens), position))
        mapped.append(position)
        previous = position
    start = 0
    result: list[ShotDraft] = []
    for shot, end in zip(shots, mapped, strict=True):
        text = " ".join(story_tokens[start:end])
        result.append(shot.model_copy(update={"narration": text}))
        start = end
    if any(not shot.narration for shot in result) and len(story_tokens) >= len(result):
        ideals = [max(1.0, float(count_words(shot.narration))) for shot in shots]
        chunks = split_tokens(story_tokens, ideals)
        result = [
            shot.model_copy(update={"narration": " ".join(chunk)}) for shot, chunk in zip(shots, chunks, strict=True)
        ]
    return result, True


# ---------------------------------------------------------------------------
# Shot count
# ---------------------------------------------------------------------------


def _beat_rank(beat: ShotBeat) -> int:
    return beat_rank(beat)


def merge_shots(first: ShotDraft, second: ShotDraft, *, second_is_last: bool, base_second: bool = False) -> ShotDraft:
    """Merge two adjacent shots; narration stays in order.

    The visual base (description, camera, location, lighting, first actions) comes from
    ``first`` unless ``base_second`` is set, in which case the second shot's visuals win.
    """
    base, other = (second, first) if base_second else (first, second)
    actions = list(base.actions)
    present = {action.actor_id for action in actions}
    for action in other.actions:
        if action.actor_id not in present and len(actions) < MAX_ACTORS_PER_SHOT:
            actions.append(action)
            present.add(action.actor_id)
    if base_second:
        cues = [cue.model_copy(update={"at_fraction": round(cue.at_fraction / 2, 3)}) for cue in first.sound_cues]
        cues = cues[:4]
        tail = second.sound_cues
    else:
        cues = list(first.sound_cues)
        tail = second.sound_cues
    for cue in tail:
        if len(cues) < 4:
            cues.append(cue.model_copy(update={"at_fraction": round(min(0.9, 0.5 + cue.at_fraction / 2), 3)}))
    overlays = list(base.overlays)
    for overlay in other.overlays:
        same = [
            position
            for position, kept in enumerate(overlays)
            if kept.kind == overlay.kind
            and kept.actor_id == overlay.actor_id
            and (overlay.actor_id is not None or kept.text == overlay.text)
        ]
        if same:
            # One overlay per actor and kind: a change animation wins over a steady copy of the same sign.
            kept = overlays[same[0]]
            changing = overlay.animation in CHANGING_OVERLAY_ANIMATIONS and bool(overlay.end_text)
            kept_changing = kept.animation in CHANGING_OVERLAY_ANIMATIONS and bool(kept.end_text)
            if changing and not kept_changing:
                overlays[same[0]] = overlay
            continue
        if len(overlays) < 6 and (overlay.actor_id is None or overlay.actor_id in present):
            overlays.append(overlay)
    emphasized = list(dict.fromkeys([*first.emphasized_words, *second.emphasized_words]))[:6]
    dialogue = [line for line in [*first.dialogue, *second.dialogue] if line.actor_id in present][:2]
    beat = ShotBeat.ENDING if second_is_last else max(first.beat, second.beat, key=_beat_rank)
    narration = " ".join(part for part in (first.narration.strip(), second.narration.strip()) if part)
    return ShotDraft.model_validate(
        {
            **base.model_dump(mode="json"),
            "beat": beat.value,
            "narration": narration,
            "actions": [action.model_dump(mode="json") for action in actions],
            "sound_cues": [cue.model_dump(mode="json") for cue in cues],
            "overlays": [overlay.model_dump(mode="json") for overlay in overlays],
            "emphasized_words": emphasized,
            "dialogue": [line.model_dump(mode="json") for line in dialogue],
        }
    )


def split_shot(shot: ShotDraft) -> tuple[ShotDraft, ShotDraft]:
    tokens = shot.narration.split()
    if len(tokens) < 2:
        raise ValueError("cannot split a shot with fewer than two narration words")
    half = count_words(shot.narration) / 2
    first_tokens, second_tokens = split_tokens(tokens, [half, half])
    preset = shot.camera.preset
    follow_preset = (
        CameraPreset.STATIC_MEDIUM
        if preset in (CameraPreset.CLOSE_UP, CameraPreset.REACTION_CLOSE_UP)
        else CameraPreset.REACTION_CLOSE_UP
    )
    first = shot.model_copy(update={"narration": " ".join(first_tokens)})
    second = shot.model_copy(
        update={
            "narration": " ".join(second_tokens),
            "camera": CameraDraft(
                preset=follow_preset,
                subject_actor_id=shot.camera.subject_actor_id,
                secondary_actor_id=shot.camera.secondary_actor_id,
            ),
            "sound_cues": [],
            "dialogue": [],
        }
    )
    return first, second


def fit_shot_count(shots: list[ShotDraft], low: int, high: int) -> list[ShotDraft]:
    """Merge the lightest adjacent pairs or split the heaviest shots until the count is within range."""
    result = list(shots)
    while len(result) > high:
        best_index = 0
        best_words = None
        for index in range(len(result) - 1):
            words = count_words(result[index].narration) + count_words(result[index + 1].narration)
            if best_words is None or words < best_words:
                best_words = words
                best_index = index
        merged = merge_shots(
            result[best_index], result[best_index + 1], second_is_last=best_index + 1 == len(result) - 1
        )
        result[best_index : best_index + 2] = [merged]
    while len(result) < low:
        candidates = [
            index
            for index in range(len(result))
            if len(result[index].narration.split()) >= 2 and index < len(result) - 1
        ] or [index for index in range(len(result)) if len(result[index].narration.split()) >= 2]
        if not candidates:
            raise ProviderError(f"storyboard has only {len(result)} shots and not enough narration to split")
        index = max(candidates, key=lambda candidate: count_words(result[candidate].narration))
        first, second = split_shot(result[index])
        result[index : index + 1] = [first, second]
    return result


def _shot_words(shot: ShotDraft) -> int:
    return count_words(shot.narration) + sum(count_words(line.text) for line in shot.dialogue)


def limit_shot_words(
    shots: list[ShotDraft], high: int, max_words: int = MAX_NARRATION_WORDS_PER_SHOT
) -> tuple[list[ShotDraft], list[str]]:
    """Ensure no shot carries more than ``max_words`` spoken words, so its audio fits one shot.

    Overloaded shots are split while the shot count allows it; otherwise the lightest
    adjacent pair elsewhere is merged to make room, and as a last resort the narration is
    spread across the smallest window of neighbouring shots that can hold it. Narration order
    and text are preserved exactly.
    """
    result = list(shots)
    notes: list[str] = []
    for _ in range(4 * len(result) + 8):
        heavy = next((index for index, shot in enumerate(result) if _shot_words(shot) > max_words), None)
        if heavy is None:
            break
        if len(result) < high and len(result[heavy].narration.split()) >= 2:
            first, second = split_shot(result[heavy])
            result[heavy : heavy + 1] = [first, second]
            notes.append(f"split shot {heavy + 1} ({_shot_words(first) + _shot_words(second)} words)")
            continue
        pairs = [
            index
            for index in range(len(result) - 1)
            if heavy not in (index, index + 1)
            and _shot_words(result[index]) + _shot_words(result[index + 1]) <= max_words
        ]
        if pairs and len(result[heavy].narration.split()) >= 2:
            index = min(
                pairs, key=lambda candidate: _shot_words(result[candidate]) + _shot_words(result[candidate + 1])
            )
            merged = merge_shots(result[index], result[index + 1], second_is_last=index + 1 == len(result) - 1)
            result[index : index + 2] = [merged]
            notes.append(f"merged shots {index + 1}-{index + 2} to make room for a split")
            continue
        window = _rebalance_window(result, heavy, max_words)
        if window is None:
            break
        low_index, high_index = window
        notes.append(f"spread narration from shot {heavy + 1} across shots {low_index + 1}-{high_index + 1}")
    return result, notes


def _rebalance_window(result: list[ShotDraft], heavy: int, max_words: int) -> tuple[int, int] | None:
    """Re-split the narration of the smallest window of shots around ``heavy`` that can hold it.

    The window grows one neighbour at a time (lighter side first) until its spoken words fit
    ``max_words`` per shot, then its narration is re-cut on natural boundaries across the same
    shots (text and order preserved). Mutates ``result``; returns the window or None when no
    window helps (the heavy shot keeps its words).
    """
    low, high = heavy, heavy
    while True:
        size = high - low + 1
        words = sum(_shot_words(result[index]) for index in range(low, high + 1))
        tokens = [token for index in range(low, high + 1) for token in result[index].narration.split()]
        if size > 1 and words <= max_words * size and len(tokens) >= size:
            break
        left = _shot_words(result[low - 1]) if low > 0 else None
        right = _shot_words(result[high + 1]) if high + 1 < len(result) else None
        if left is None and right is None:
            return None
        if right is None or (left is not None and left <= right):
            low -= 1
        else:
            high += 1
    dialogue = [sum(count_words(line.text) for line in result[index].dialogue) for index in range(low, high + 1)]
    ideals = [max(1.0, words / size - extra) for extra in dialogue]
    before = _shot_words(result[heavy])
    chunks = split_tokens(tokens, ideals, max_words)
    updated = [
        result[index].model_copy(update={"narration": " ".join(chunk)})
        for index, chunk in zip(range(low, high + 1), chunks, strict=True)
    ]
    if max(_shot_words(shot) for shot in updated) >= before:
        return None
    result[low : high + 1] = updated
    return low, high


def _dialogue_repeats_narration(text: str, narration: str) -> bool:
    line = [token for token in (_normalize_token(part) for part in text.split()) if token]
    spoken = [token for token in (_normalize_token(part) for part in narration.split()) if token]
    if not line or len(line) > len(spoken):
        return False
    return any(spoken[index : index + len(line)] == line for index in range(len(spoken) - len(line) + 1))


def drop_repeated_dialogue(shots: list[ShotDraft]) -> tuple[list[ShotDraft], list[str]]:
    """Remove dialogue lines that the shot's narration already speaks (quoted speech is narrated once)."""
    result: list[ShotDraft] = []
    notes: list[str] = []
    for index, shot in enumerate(shots, start=1):
        kept = [line for line in shot.dialogue if not _dialogue_repeats_narration(line.text, shot.narration)]
        if len(kept) != len(shot.dialogue):
            notes.append(f"shot {index}: dropped dialogue already spoken by the narration")
            shot = shot.model_copy(update={"dialogue": kept})
        result.append(shot)
    return result, notes


def preferred_shot_range(duration_s: float) -> tuple[int, int]:
    """Comfortable shot count (one shot per ``SECONDS_PER_SHOT_MIN``-``SECONDS_PER_SHOT_MAX`` seconds,
    34-40 for 120 s) inside the hard ``shot_target_range``."""
    low, high = shot_target_range(duration_s)
    preferred_low = min(high, max(low, round(duration_s / SECONDS_PER_SHOT_MAX)))
    preferred_high = min(high, max(preferred_low, round(duration_s / SECONDS_PER_SHOT_MIN)))
    return preferred_low, preferred_high


def shot_count_target(duration_s: float) -> int:
    """The shot count to aim for: one shot per mean ``SECONDS_PER_SHOT`` second span (37 for 120 s)."""
    preferred_low, preferred_high = preferred_shot_range(duration_s)
    seconds_per_shot = (SECONDS_PER_SHOT_MIN + SECONDS_PER_SHOT_MAX) / 2.0
    return min(preferred_high, max(preferred_low, round(duration_s / seconds_per_shot)))


def shot_word_range(duration_s: float) -> tuple[int, int]:
    """Comfortable narration words per shot for the target shot count, capped by the per-shot limit."""
    words = duration_s * WORDS_PER_SECOND_TARGET
    typical = words / max(1, shot_count_target(duration_s))
    high = min(MAX_NARRATION_WORDS_PER_SHOT, max(MICRO_SHOT_WORDS + 2, round(typical * MAX_SHOT_WORDS_FACTOR)))
    low = min(high, max(MICRO_SHOT_WORDS + 1, round(typical * MIN_SHOT_WORDS_FACTOR)))
    return low, high


def twist_window_s(total_s: float) -> float:
    """Seconds before the end inside which the twist or climax must begin (the final 20%)."""
    return TWIST_WINDOW_FRACTION * total_s


def _merge_pair(result: list[ShotDraft], index: int) -> None:
    first, second = result[index], result[index + 1]
    merged = merge_shots(
        first,
        second,
        second_is_last=index + 1 == len(result) - 1,
        base_second=_shot_words(second) > _shot_words(first),
    )
    result[index : index + 2] = [merged]


def merge_micro_shots(
    shots: list[ShotDraft],
    floor_count: int,
    ceiling_count: int,
    max_words: int = MAX_NARRATION_WORDS_PER_SHOT,
) -> tuple[list[ShotDraft], list[str]]:
    """Fold 1-3 word micro-shots into a neighbour, then trim the count to ``ceiling_count``.

    Only merges neighbours at the same location whose combined speech stays within
    ``max_words``, and never drops below ``floor_count`` shots. The heavier shot keeps its
    visuals. Deterministic: ties resolve to the earliest pair.
    """
    result = list(shots)
    notes: list[str] = []

    def mergeable(index: int) -> bool:
        first, second = result[index], result[index + 1]
        return (
            first.location_id == second.location_id
            and bool(first.narration.strip())
            and bool(second.narration.strip())
            and _shot_words(first) + _shot_words(second) <= max_words
        )

    while len(result) > floor_count:
        pairs = [
            index
            for index in range(len(result) - 1)
            if mergeable(index) and min(_shot_words(result[index]), _shot_words(result[index + 1])) <= MICRO_SHOT_WORDS
        ]
        if not pairs:
            break
        index = min(pairs, key=lambda item: _shot_words(result[item]) + _shot_words(result[item + 1]))
        notes.append(f"merged micro-shot pair {index + 1}-{index + 2}")
        _merge_pair(result, index)
    while len(result) > max(floor_count, ceiling_count):
        pairs = [index for index in range(len(result) - 1) if mergeable(index)]
        if not pairs:
            break
        index = min(pairs, key=lambda item: _shot_words(result[item]) + _shot_words(result[item + 1]))
        notes.append(f"merged light shots {index + 1}-{index + 2} toward the preferred shot count")
        _merge_pair(result, index)
    return result, notes


def smooth_boundaries(
    shots: list[ShotDraft], max_words: int = MAX_NARRATION_WORDS_PER_SHOT
) -> tuple[list[ShotDraft], list[str]]:
    """Move each cut to a nearby sentence/clause boundary when it falls mid-phrase or on a dangling word.

    Narration text and order are preserved exactly; a cut moves at most
    ``BOUNDARY_SNAP_WINDOW`` tokens and never pushes a shot over ``max_words``.
    """
    result = list(shots)
    notes: list[str] = []
    for index in range(len(result) - 1):
        first, second = result[index], result[index + 1]
        first_tokens = first.narration.split()
        second_tokens = second.narration.split()
        if not first_tokens or not second_tokens:
            continue
        tokens = [*first_tokens, *second_tokens]
        current = len(first_tokens)
        current_cost = boundary_penalty(tokens[current - 1])
        if current_cost <= CLAUSE_BOUNDARY_PENALTY:
            continue
        first_dialogue = _shot_words(first) - count_words(first.narration)
        second_dialogue = _shot_words(second) - count_words(second.narration)
        best = current
        best_cost = current_cost
        for position in range(
            max(1, current - BOUNDARY_SNAP_WINDOW), min(len(tokens), current + BOUNDARY_SNAP_WINDOW + 1)
        ):
            if position == current:
                continue
            if count_words(" ".join(tokens[:position])) + first_dialogue > max_words:
                continue
            if count_words(" ".join(tokens[position:])) + second_dialogue > max_words:
                continue
            cost = boundary_penalty(tokens[position - 1]) + 1.5 * abs(position - current)
            if cost < best_cost:
                best, best_cost = position, cost
        if best != current:
            result[index] = first.model_copy(update={"narration": " ".join(tokens[:best])})
            result[index + 1] = second.model_copy(update={"narration": " ".join(tokens[best:])})
            notes.append(f"moved the cut between shots {index + 1}-{index + 2} to a phrase boundary")
    return result, notes


MID_SENTENCE_MERGE_MAX_WORDS = 16
"""Two shots split mid-phrase merge when together they carry at most this many spoken words (~6 s)."""


def merge_mid_sentence_cuts(
    shots: list[ShotDraft], low: int, max_words: int = MID_SENTENCE_MERGE_MAX_WORDS
) -> tuple[list[ShotDraft], list[str]]:
    """Merge a shot into the next one when it still ends mid-phrase after ``smooth_boundaries``.

    Each shot's narration is voiced as its own clip, so a cut inside a phrase ("a person has
    left | to take before they die") sounds like a sentence cut off. Merging keeps the phrase in
    one clip. Never drops below ``low`` shots or past ``max_words``; narration stays exact.
    """
    result = list(shots)
    notes: list[str] = []
    index = 0
    while index < len(result) - 1 and len(result) > low:
        first, second = result[index], result[index + 1]
        tokens = first.narration.split()
        if (
            tokens
            and second.narration.split()
            and boundary_penalty(tokens[-1]) > CLAUSE_BOUNDARY_PENALTY
            and _shot_words(first) + _shot_words(second) <= max_words
        ):
            result[index : index + 2] = [merge_shots(first, second, second_is_last=index + 1 == len(result) - 1)]
            notes.append(f"merged shots {index + 1}-{index + 2} so a phrase is not cut mid-sentence")
            continue
        index += 1
    return result, notes


# ---------------------------------------------------------------------------
# References and beats
# ---------------------------------------------------------------------------


def _free_position(used: set[StagePosition]) -> StagePosition:
    for position in (
        StagePosition.RIGHT,
        StagePosition.LEFT,
        StagePosition.FAR_RIGHT,
        StagePosition.FAR_LEFT,
        StagePosition.BACKGROUND_CENTER,
        StagePosition.CENTER,
    ):
        if position not in used:
            return position
    return StagePosition.BACKGROUND_RIGHT


def fix_references(story: StorySpec, shot: ShotDraft, previous_location: str | None) -> tuple[ShotDraft, list[str]]:
    """Repair dangling ids deterministically. Returns the fixed shot and notes describing each fix."""
    notes: list[str] = []
    character_ids = {character.id for character in story.characters}
    location_ids = [location.id for location in story.locations]
    data = shot.model_dump(mode="json")
    if data["location_id"] not in location_ids:
        replacement = previous_location if previous_location in location_ids else location_ids[0]
        notes.append(f"unknown location {data['location_id']!r} replaced with {replacement!r}")
        data["location_id"] = replacement
    actions = [action for action in data["actions"] if action["actor_id"] in character_ids]
    if len(actions) != len(data["actions"]):
        dropped = sorted({action["actor_id"] for action in data["actions"]} - character_ids)
        notes.append(f"dropped unknown actors {dropped}")
    actions = actions[:MAX_ACTORS_PER_SHOT]
    present = [action["actor_id"] for action in actions]

    def ensure_actor(actor_id: str) -> bool:
        if actor_id in present:
            return True
        if actor_id not in character_ids or len(present) >= MAX_ACTORS_PER_SHOT:
            return False
        used = {StagePosition(action["position"]) for action in actions}
        character = story.character(actor_id)
        actions.append(
            ActionDraft(
                actor_id=actor_id,
                clip=AnimationClip.IDLE,
                expression=character.default_expression,
                position=_free_position(used),
            ).model_dump(mode="json")
        )
        present.append(actor_id)
        notes.append(f"added referenced actor {actor_id!r}")
        return True

    for overlay in data["overlays"]:
        if overlay["actor_id"] is not None and not ensure_actor(overlay["actor_id"]):
            overlay["actor_id"] = None
    data["dialogue"] = [line for line in data["dialogue"] if ensure_actor(line["actor_id"])]
    for action in actions:
        if action["look_at_actor_id"] is not None and action["look_at_actor_id"] not in present:
            action["look_at_actor_id"] = None
        if action["look_at_actor_id"] == action["actor_id"]:
            action["look_at_actor_id"] = None
    camera = data["camera"]
    subject = camera["subject_actor_id"]
    if subject is not None and subject not in present and not ensure_actor(subject):
        camera["subject_actor_id"] = None
    if camera["subject_actor_id"] is None and present:
        camera["subject_actor_id"] = story.protagonist_id if story.protagonist_id in present else present[0]
    if camera["secondary_actor_id"] is not None and (
        camera["secondary_actor_id"] not in present or camera["secondary_actor_id"] == camera["subject_actor_id"]
    ):
        camera["secondary_actor_id"] = None
    data["actions"] = actions
    spoken_text = " ".join([shot.narration, *(line["text"] for line in data["dialogue"])])
    spoken = {word.lower() for word in tokenize_words(spoken_text)}
    emphasized: list[str] = []
    for phrase in data["emphasized_words"]:
        parts = tokenize_words(phrase)
        if parts and all(part.lower() in spoken for part in parts) and phrase not in emphasized:
            emphasized.append(phrase.strip())
    data["emphasized_words"] = emphasized[:6]
    return ShotDraft.model_validate(data), notes


def late_beat_for(shots: list[ShotDraft], has_twist: bool | None) -> ShotBeat:
    """The beat of the final-20% shots: "twist" when the story has a twist, otherwise "climax".

    ``has_twist`` None (no story context) infers it from the draft: "climax" only when the
    director used "climax" and never "twist".
    """
    if has_twist is not None:
        return ShotBeat.TWIST if has_twist else ShotBeat.CLIMAX
    beats = {shot.beat for shot in shots}
    return ShotBeat.CLIMAX if ShotBeat.CLIMAX in beats and ShotBeat.TWIST not in beats else ShotBeat.TWIST


def normalize_beats(shots: list[ShotDraft], has_twist: bool | None = None) -> list[ShotDraft]:
    """Enforce hook first, ending last, rule/escalation present, monotonic order and a late twist or climax.

    The shots of the final 20% (before the ending) all carry one late beat: "twist" when the story
    has a twist, "climax" when it does not (STORYREVISOR.md V: a twist is optional).
    """
    count = len(shots)
    late = late_beat_for(shots, has_twist)
    beats = [ShotBeat.TWIST if shot.beat in LATE_BEATS else shot.beat for shot in shots]
    beats[0] = ShotBeat.HOOK
    beats[-1] = ShotBeat.ENDING
    for index in range(1, count - 1):
        if beats[index] == ShotBeat.ENDING:
            beats[index] = ShotBeat.TWIST
        if beats[index] == ShotBeat.HOOK and index > 1:
            beats[index] = ShotBeat.SETUP
    durations = draft_durations(shots)
    total = sum(durations)
    starts = [sum(durations[:index]) for index in range(count)]
    accept_window = twist_window_s(total) + TWIST_TIMING_SLACK_S
    accepted = [
        index
        for index in range(1, count - 1)
        if beats[index] == ShotBeat.TWIST and total - starts[index] <= accept_window
    ]
    if accepted:
        first_twist = accepted[0]
    else:
        window = [index for index in range(1, count - 1) if total - starts[index] <= twist_window_s(total)]
        first_twist = window[0] if window else max(1, count - 2)
    if count > 2:
        beats[first_twist] = ShotBeat.TWIST
    for index in range(1, count - 1):
        if beats[index] == ShotBeat.TWIST and index < first_twist:
            beats[index] = ShotBeat.ESCALATION
    for index in range(first_twist + 1, count - 1):
        beats[index] = ShotBeat.TWIST
    running = _beat_rank(ShotBeat.HOOK)
    for index in range(1, first_twist):
        rank = max(_beat_rank(beats[index]), running)
        rank = min(rank, _beat_rank(ShotBeat.ESCALATION))
        beats[index] = BEAT_ORDER[rank]
        running = rank
    middle = list(range(1, first_twist))
    if middle and ShotBeat.RULE not in beats:
        beats[middle[0]] = ShotBeat.RULE
    if len(middle) > 1 and ShotBeat.ESCALATION not in beats:
        for index in middle[len(middle) // 2 :]:
            if beats[index] != ShotBeat.RULE:
                beats[index] = ShotBeat.ESCALATION
    beats = [late if beat == ShotBeat.TWIST else beat for beat in beats]
    return [
        shot if shot.beat == beat else shot.model_copy(update={"beat": beat})
        for shot, beat in zip(shots, beats, strict=True)
    ]


# ---------------------------------------------------------------------------
# Visual storytelling: hook, cast presence, rule overlays, shot variety
# ---------------------------------------------------------------------------

DEFAULT_RULE_COLOR = "#ff3b3b"
_NUMBER_ABSENCE_RE = re.compile(
    r"\b(?:no number|unmarked|blank|nothing above|empty space|vanish\w*|disappear\w*|fad(?:e|es|ed|ing) away|"
    r"number (?:is |was )?gone)\b"
)

ALTERNATE_PRESET: dict[CameraPreset, CameraPreset] = {
    CameraPreset.CLOSE_UP: CameraPreset.REACTION_CLOSE_UP,
    CameraPreset.REACTION_CLOSE_UP: CameraPreset.STATIC_MEDIUM,
    CameraPreset.STATIC_MEDIUM: CameraPreset.SLOW_PUSH_IN,
    CameraPreset.SLOW_PUSH_IN: CameraPreset.STATIC_MEDIUM,
    CameraPreset.ESTABLISHING_WIDE: CameraPreset.STATIC_MEDIUM,
    CameraPreset.PULL_BACK: CameraPreset.SLOW_PUSH_IN,
    CameraPreset.TRACKING: CameraPreset.STATIC_MEDIUM,
    CameraPreset.ORBIT: CameraPreset.CLOSE_UP,
    CameraPreset.OVERHEAD: CameraPreset.STATIC_MEDIUM,
    CameraPreset.LOW_ANGLE_REVEAL: CameraPreset.REACTION_CLOSE_UP,
    CameraPreset.OVER_THE_SHOULDER: CameraPreset.REACTION_CLOSE_UP,
    CameraPreset.FAST_DRAMATIC_REVEAL: CameraPreset.REACTION_CLOSE_UP,
}

_FRAMING_PHRASE: dict[CameraPreset, str] = {
    CameraPreset.CLOSE_UP: "Close on",
    CameraPreset.REACTION_CLOSE_UP: "Reaction close-up on",
    CameraPreset.STATIC_MEDIUM: "Medium shot of",
    CameraPreset.SLOW_PUSH_IN: "Slow push in on",
    CameraPreset.PULL_BACK: "Pulling back from",
}


def _add_actor(story: StorySpec, shot: ShotDraft, actor_id: str, position: StagePosition | None = None) -> ShotDraft:
    if actor_id in shot.actor_ids() or len(shot.actions) >= MAX_ACTORS_PER_SHOT:
        return shot
    used = {action.position for action in shot.actions}
    if position is None or position in used:
        position = _free_position(used)
    character = story.character(actor_id)
    action = ActionDraft(
        actor_id=actor_id, clip=AnimationClip.IDLE, expression=character.default_expression, position=position
    )
    return shot.model_copy(update={"actions": [*shot.actions, action]})


def _with_sentence(description: str, sentence: str) -> str:
    combined = f"{description.rstrip()} {sentence}".strip()
    return combined if len(combined) <= 300 else description


def ensure_hook_character(story: StorySpec, shots: list[ShotDraft]) -> tuple[list[ShotDraft], list[str]]:
    """The hook shot must show a person: add the protagonist to an empty opening shot."""
    if not shots or shots[0].actions:
        return shots, []
    protagonist = story.character(story.protagonist_id)
    first = _add_actor(story, shots[0], protagonist.id, StagePosition.CENTER)
    first = first.model_copy(
        update={
            "description": _with_sentence(first.description, f"{protagonist.name} stands at the center of it all."),
            "camera": first.camera.model_copy(update={"subject_actor_id": protagonist.id}),
        }
    )
    return [first, *shots[1:]], [f"shot 1: added the protagonist {protagonist.id!r} to the empty hook shot"]


def ensure_named_characters(story: StorySpec, shots: list[ShotDraft]) -> tuple[list[ShotDraft], list[str]]:
    """Add characters named in a shot's narration unless the description explains their absence."""
    result: list[ShotDraft] = []
    notes: list[str] = []
    for index, shot in enumerate(shots, start=1):
        if not description_explains_absence(shot.description):
            for actor_id in characters_named_in(shot.narration, story.characters):
                updated = _add_actor(story, shot, actor_id)
                if updated is not shot:
                    notes.append(f"shot {index}: added {actor_id!r}, who is named in the narration")
                    shot = updated
        result.append(shot)
    return result, notes


def ensure_protagonist_presence(
    story: StorySpec, shots: list[ShotDraft], min_share: float = MIN_PROTAGONIST_SHARE
) -> tuple[list[ShotDraft], list[str]]:
    """Add the protagonist where the shot already refers to her until she is in ``min_share`` of shots."""
    protagonist = story.character(story.protagonist_id)
    tokens = character_name_tokens(protagonist)
    result = list(shots)
    notes: list[str] = []
    needed = math.ceil(min_share * len(result)) - sum(protagonist.id in shot.actor_ids() for shot in result)
    if needed <= 0:
        return result, notes
    pronouns = {"she", "her", "hers", "herself", "he", "him", "his", "himself"}
    ranked: list[tuple[int, int]] = []
    for index, shot in enumerate(result):
        if protagonist.id in shot.actor_ids() or len(shot.actions) >= MAX_ACTORS_PER_SHOT:
            continue
        words = {word.lower().removesuffix("'s") for word in tokenize_words(f"{shot.narration} {shot.description}")}
        if words & tokens:
            ranked.append((0, index))
        elif not shot.actions:
            ranked.append((1, index))
        elif words & pronouns and shot.beat not in LATE_BEATS:
            ranked.append((2, index))
    for _, index in sorted(ranked)[:needed]:
        result[index] = _add_actor(story, result[index], protagonist.id)
        notes.append(f"shot {index + 1}: added the protagonist to keep her on screen")
    return result, notes


def _last_overlay(shots: list[ShotDraft], actor_id: str) -> OverlaySpec | None:
    for shot in reversed(shots):
        for overlay in reversed(shot.overlays):
            if overlay.kind == OverlayKind.FLOATING_NUMBER and overlay.actor_id == actor_id:
                return overlay
    return None


def _change_overlay(overlay: OverlaySpec, color: str | None) -> OverlaySpec:
    end_text = increment_number_text(overlay.text)
    update: dict[str, object] = (
        {"animation": OverlayAnimation.COUNT_UP, "end_text": end_text}
        if end_text is not None
        else {"animation": OverlayAnimation.GLITCH}
    )
    if color:
        update["color"] = color
    return overlay.model_copy(update=update)


def show_number_changes(story: StorySpec, shots: list[ShotDraft]) -> tuple[list[ShotDraft], list[str]]:
    """When narration says a number rises/changes, animate it on screen (count_up text -> end_text).

    The protagonist's special number is never auto-animated once it has been shown (the story
    decides whether it changes); the only exception is a "rule" shot that demonstrates the rule
    on the protagonist before her number is established, unless the story says her number never
    changes: then a rule shot with no other candidate demonstrates the rule with a free-floating
    count_up instead of changing her number. Otherwise a shot whose only candidate is the
    protagonist keeps its validator warning so the critic and repair editor can decide. A rule
    shot pins the change only on a character its narration names; otherwise it demonstrates the
    rule with a free-floating count_up rather than giving a bystander a lie they never told.
    """
    result: list[ShotDraft] = []
    notes: list[str] = []
    protagonist_shown = False
    fixed = protagonist_number_is_fixed(story)
    for index, shot in enumerate(shots, start=1):
        protected = {story.protagonist_id} if fixed or protagonist_shown or shot.beat != ShotBeat.RULE else set()
        protagonist_shown = protagonist_shown or any(
            overlay.kind == OverlayKind.FLOATING_NUMBER and overlay.actor_id == story.protagonist_id
            for overlay in shot.overlays
        )
        if not narration_mentions_number_change(shot.narration) or overlays_show_change(shot.overlays):
            result.append(shot)
            continue
        color = narration_color(shot.narration)
        overlays = list(shot.overlays)
        numbers = [
            position
            for position, overlay in enumerate(overlays)
            if overlay.kind == OverlayKind.FLOATING_NUMBER and overlay.actor_id not in protected
        ]
        if numbers:
            position = numbers[0]
            overlays[position] = _change_overlay(overlays[position], color)
            notes.append(f"shot {index}: animated the number overlay to match the narration")
            result.append(shot.model_copy(update={"overlays": overlays}))
            continue
        candidates = [actor_id for actor_id in shot.actor_ids() if actor_id not in protected]
        if shot.beat == ShotBeat.RULE:
            # A rule shot states the mechanic in the abstract ("each lie adds 1"): pin the change on a
            # character only when the narration names them, never on a bystander who told no lie.
            named = set(characters_named_in(shot.narration, story.characters))
            candidates = [actor_id for actor_id in candidates if actor_id in named]
        if not candidates and shot.beat == ShotBeat.RULE and len(overlays) < 6:
            demo = OverlaySpec(
                kind=OverlayKind.FLOATING_NUMBER,
                actor_id=None,
                text="0",
                end_text="1",
                animation=OverlayAnimation.COUNT_UP,
                color=color or DEFAULT_RULE_COLOR,
            )
            notes.append(f"shot {index}: demonstrated the rule with a free-floating count_up")
            result.append(shot.model_copy(update={"overlays": [*overlays, demo]}))
            continue
        if not candidates or len(overlays) >= 6:
            result.append(shot)
            continue
        subject = shot.camera.subject_actor_id
        anchor = subject if subject in candidates else candidates[0]
        previous = _last_overlay(result, anchor)
        start = overlay_end_state(previous) if previous is not None else "0"
        end_text = increment_number_text(start)
        if end_text is None:
            start, end_text = "0", "1"
        overlay = OverlaySpec(
            kind=OverlayKind.FLOATING_NUMBER,
            actor_id=anchor,
            text=start,
            end_text=end_text,
            animation=OverlayAnimation.COUNT_UP,
            color=color or (previous.color if previous is not None else DEFAULT_RULE_COLOR),
        )
        notes.append(f"shot {index}: added a count_up number above {anchor!r} to match the narration")
        result.append(shot.model_copy(update={"overlays": [*overlays, overlay]}))
    return result, notes


def keep_protagonist_number(story: StorySpec, shots: list[ShotDraft]) -> tuple[list[ShotDraft], list[str]]:
    """Keep the protagonist's number the same text and color wherever it is shown.

    Before the first twist/ending beat, mismatching protagonist number overlays are corrected
    to the established number and color. From the twist on, the story may change the number,
    so overlays are left alone. Numbers are not needed in every shot: a shot that shows her
    without a number only gains the latest one when the shot is about it (the narration talks
    about the number, a rule shot, or the final shot that echoes the opening).
    """
    protagonist_id = story.protagonist_id
    result: list[ShotDraft] = []
    notes: list[str] = []
    state: str | None = None
    color: str | None = None
    frozen = False
    for index, shot in enumerate(shots, start=1):
        frozen = frozen or shot.beat in LATE_BEATS or shot.beat == ShotBeat.ENDING
        overlays = list(shot.overlays)
        found = False
        for position, overlay in enumerate(overlays):
            if overlay.kind != OverlayKind.FLOATING_NUMBER or overlay.actor_id != protagonist_id:
                continue
            found = True
            if state is None or color is None or frozen:
                state, color = overlay.text, overlay.color
            elif overlay.text != state or overlay.color.lower() != color.lower():
                overlays[position] = overlay.model_copy(update={"text": state, "color": color})
                notes.append(f"shot {index}: kept the protagonist's number at {state!r}")
            if overlay.animation in CHANGING_OVERLAY_ANIMATIONS and overlay.end_text:
                state = overlay.end_text
        if (
            not found
            and state is not None
            and color is not None
            and protagonist_id in shot.actor_ids()
            and len(overlays) < 6
            and not _NUMBER_ABSENCE_RE.search(f"{shot.narration} {shot.description}".lower())
            and (shot.beat == ShotBeat.RULE or index == len(shots) or narration_describes_number(_ledger_view(shot)))
        ):
            overlays.append(
                OverlaySpec(
                    kind=OverlayKind.FLOATING_NUMBER,
                    actor_id=protagonist_id,
                    text=state,
                    color=color,
                    animation=OverlayAnimation.STEADY,
                )
            )
            notes.append(f"shot {index}: showed the protagonist's number {state!r}")
        result.append(shot.model_copy(update={"overlays": overlays}) if overlays != list(shot.overlays) else shot)
    return result, notes


def _ledger_view(shot: ShotDraft) -> LedgerShot:
    return LedgerShot(
        beat=shot.beat.value,
        narration=shot.narration,
        description=shot.description,
        actor_ids=tuple(shot.actor_ids()),
        overlays=tuple(shot.overlays),
        subject_actor_id=shot.camera.subject_actor_id,
        dialogue=tuple(shot.dialogue),
    )


def _with_overlays(shots: list[ShotDraft], overlays_per_shot: list[list[OverlaySpec]]) -> list[ShotDraft]:
    return [
        shot if overlays == list(shot.overlays) else shot.model_copy(update={"overlays": overlays})
        for shot, overlays in zip(shots, overlays_per_shot, strict=True)
    ]


def apply_overlay_ledger(story: StorySpec, shots: list[ShotDraft]) -> tuple[list[ShotDraft], list[str]]:
    """Per-character overlay ledger: no unexplained jumps, count_ups start at the shown value, the
    rule's direction is respected, narration-stated numbers win, and a fixed number stays fixed."""
    overlays, ledger_notes = reconcile_overlays(story, [_ledger_view(shot) for shot in shots])
    return _with_overlays(shots, overlays), [note.message for note in ledger_notes]


def thin_number_overlays(story: StorySpec, shots: list[ShotDraft]) -> tuple[list[ShotDraft], list[str]]:
    """Numbers only where they matter: drop ambient value overlays from shots that ignore the mechanic."""
    overlays, thin_notes = thin_overlays(story, [_ledger_view(shot) for shot in shots])
    return _with_overlays(shots, overlays), [note.message for note in thin_notes]


_CLIP_PHRASE: dict[AnimationClip, str] = {
    AnimationClip.WALK: "walking on",
    AnimationClip.RUN: "running",
    AnimationClip.TURN: "turning away",
    AnimationClip.LOOK_LEFT: "glancing aside",
    AnimationClip.LOOK_RIGHT: "glancing aside",
    AnimationClip.POINT: "pointing",
    AnimationClip.SURPRISE: "startled",
    AnimationClip.AFRAID: "shrinking back",
    AnimationClip.ANGRY: "rigid with anger",
    AnimationClip.SAD: "head bowed",
    AnimationClip.CRY: "crying",
    AnimationClip.RECOIL: "recoiling",
    AnimationClip.FALL: "falling",
    AnimationClip.SIT: "sitting",
    AnimationClip.REACH: "reaching out",
    AnimationClip.HUG: "holding on",
}


def _varied_description(story: StorySpec, shot: ShotDraft) -> str:
    """A fresh description for a shot that copied its predecessor: a new framing of the visible action.

    It describes the picture (framing, subject, expression, movement) and keeps any detail
    sentences of the copied description after its first (framing) sentence; it never quotes the
    narration, which reads as a prompt rather than a picture.
    """
    subject = shot.camera.subject_actor_id or (shot.actions[0].actor_id if shot.actions else None)
    framing = _FRAMING_PHRASE.get(shot.camera.preset, "A new angle on")
    if subject is None:
        lead = f"{framing} the scene, holding on the same moment."
    else:
        name = story.character(subject).name
        action = next((item for item in shot.actions if item.actor_id == subject), None)
        details = [] if action is None else [action.expression.value]
        if action is not None and action.clip in _CLIP_PHRASE:
            details.append(_CLIP_PHRASE[action.clip])
        lead = f"{framing} {name}{', ' + ', '.join(details) if details else ''}."
    sentences = re.split(r"(?<=[.!?])\s+", normalize_space(shot.description))
    rest = " ".join(sentences[1:]).strip()
    combined = f"{lead} {rest}".strip()
    if len(combined) <= 300:
        return combined
    return combined[:300].rsplit(" ", 1)[0].rstrip(",;:") or lead


def vary_consecutive_shots(story: StorySpec, shots: list[ShotDraft]) -> tuple[list[ShotDraft], list[str]]:
    """Consecutive shots never repeat a description or the same camera preset on the same subject."""
    result = list(shots[:1])
    notes: list[str] = []
    for index, shot in enumerate(shots[1:], start=2):
        previous = result[-1]
        if (
            shot.camera.preset == previous.camera.preset
            and shot.camera.subject_actor_id == previous.camera.subject_actor_id
            and shot.location_id == previous.location_id
        ):
            preset = ALTERNATE_PRESET[shot.camera.preset]
            shot = shot.model_copy(update={"camera": shot.camera.model_copy(update={"preset": preset})})
            notes.append(f"shot {index}: changed camera to {preset.value} to vary consecutive shots")
        if normalized_description(shot.description) == normalized_description(previous.description):
            shot = shot.model_copy(update={"description": _varied_description(story, shot)})
            notes.append(f"shot {index}: rewrote a description identical to the previous shot")
        result.append(shot)
    return result, notes


def normalize_storyboard(
    story: StorySpec, draft: StoryboardDraft, duration_s: float
) -> tuple[StoryboardDraft, list[str]]:
    """Apply every deterministic fix. Pure: same inputs give the same storyboard."""
    notes: list[str] = []
    shots, changed = reconcile_narration(story.narration, list(draft.shots))
    if changed:
        notes.append("re-aligned shot narration to the exact story narration")
    low, high = shot_target_range(duration_s)
    if not low <= len(shots) <= high:
        notes.append(f"adjusted shot count from {len(shots)} into {low}-{high}")
        shots = fit_shot_count(shots, low, high)
    preferred_low, preferred_high = preferred_shot_range(duration_s)
    for step in (
        drop_repeated_dialogue,
        lambda items: merge_micro_shots(items, preferred_low, preferred_high),
        lambda items: limit_shot_words(items, high),
        smooth_boundaries,
        lambda items: merge_mid_sentence_cuts(items, low),
        lambda items: ensure_hook_character(story, items),
        lambda items: ensure_named_characters(story, items),
        lambda items: ensure_protagonist_presence(story, items),
    ):
        shots, step_notes = step(shots)
        notes.extend(step_notes)
    fixed: list[ShotDraft] = []
    previous_location: str | None = None
    for index, shot in enumerate(shots, start=1):
        repaired, shot_notes = fix_references(story, shot, previous_location)
        notes.extend(f"shot {index}: {note}" for note in shot_notes)
        previous_location = repaired.location_id
        fixed.append(repaired)
    fixed = normalize_beats(fixed, story.beats.has_twist)
    for visual_step in (
        show_number_changes,
        apply_overlay_ledger,
        keep_protagonist_number,
        apply_overlay_ledger,
        thin_number_overlays,
        vary_consecutive_shots,
    ):
        fixed, step_notes = visual_step(story, fixed)
        notes.extend(step_notes)
    music_mood, music_note = resolve_music_mood(story.mood, draft.music.mood)
    if music_note:
        notes.append(music_note)
    music = draft.music.model_copy(update={"mood": music_mood})
    return draft.model_copy(update={"shots": fixed, "music": music}), notes


def storyboard_problems(story: StorySpec, draft: StoryboardDraft, duration_s: float) -> tuple[list[str], bool]:
    """Problems worth a corrective model retry. Returns (problems, needs_retry)."""
    problems: list[str] = []
    needs_retry = False
    low, high = shot_target_range(duration_s)
    if not low <= len(draft.shots) <= high:
        problems.append(f"There are {len(draft.shots)} shots; there must be {low}-{high}.")
        needs_retry = True
    similarity = narration_similarity(story.narration, draft.shots)
    if joined_narration(draft.shots) != normalize_space(story.narration):
        problems.append(
            "Joining the shots' narration does not reproduce the story narration exactly "
            f"(similarity {similarity:.2f}). Copy the narration verbatim, in order, with nothing skipped or repeated."
        )
        if similarity < MIN_NARRATION_SIMILARITY_FOR_REPAIR:
            needs_retry = True
    character_ids = {character.id for character in story.characters}
    location_ids = {location.id for location in story.locations}
    unknown: list[str] = []
    for index, shot in enumerate(draft.shots, start=1):
        if shot.location_id not in location_ids:
            unknown.append(f"shot {index} location {shot.location_id!r}")
        for actor_id in shot.actor_ids():
            if actor_id not in character_ids:
                unknown.append(f"shot {index} actor {actor_id!r}")
    if unknown:
        problems.append("Unknown ids (use only the given character and location ids): " + ", ".join(unknown[:10]))
        if len(unknown) > MAX_UNKNOWN_REFERENCES_FOR_REPAIR:
            needs_retry = True
    return problems, needs_retry


# ---------------------------------------------------------------------------
# Prompting
# ---------------------------------------------------------------------------


def _sentences(narration: str) -> list[str]:
    sentences: list[str] = []
    current: list[str] = []
    for token in narration.split():
        current.append(token)
        if _SENTENCE_END_RE.search(token):
            sentences.append(" ".join(current))
            current = []
    if current:
        sentences.append(" ".join(current))
    return sentences


def story_context_json(story: StorySpec) -> str:
    payload = {
        "title": story.title,
        "logline": story.logline,
        "mood": story.mood.value,
        "mood_lighting": mood_lighting_hint(story.mood),
        "theme": story.theme,
        "target_duration_s": story.target_duration_s,
        "beats": story.beats.model_dump(mode="json"),
        "has_twist": story.beats.has_twist,
        "protagonist_id": story.protagonist_id,
        "characters": [
            {
                "id": character.id,
                "name": character.name,
                "role": character.role.value,
                "build": character.proportions.build.value,
                "description": character.description,
                "default_expression": character.default_expression.value,
            }
            for character in story.characters
        ],
        "locations": [
            {
                "id": location.id,
                "kind": location.kind.value,
                "name": location.name,
                "time_of_day": location.time_of_day.value,
                "description": location.description,
            }
            for location in story.locations
        ],
        "narration": normalize_space(story.narration),
        "narration_sentences": _sentences(story.narration),
        "narration_word_count": count_words(story.narration),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def build_director_prompts(story: StorySpec, duration_s: float, feedback: str = "") -> tuple[str, str]:
    low, high = shot_target_range(duration_s)
    preferred_low, preferred_high = preferred_shot_range(duration_s)
    shot_words_min, shot_words_max = shot_word_range(duration_s)
    system_prompt = render_template(f"director.system.{PROMPT_VERSION}")
    user_prompt = render_template(
        f"director.user.{PROMPT_VERSION}",
        story_json=story_context_json(story),
        shot_min=low,
        shot_max=high,
        shot_target=shot_count_target(duration_s),
        shot_pref_min=preferred_low,
        shot_pref_max=preferred_high,
        shot_words_min=shot_words_min,
        shot_words_max=shot_words_max,
        shot_words_cap=MAX_NARRATION_WORDS_PER_SHOT,
        duration_s=f"{duration_s:g}",
        words_per_second=f"{WORDS_PER_SECOND_TARGET:g}",
        padding_s=f"{SHOT_PADDING_S:g}",
        twist_start_s=f"{duration_s - twist_window_s(duration_s):.0f}",
        character_ids=", ".join(character.id for character in story.characters),
        location_ids=", ".join(location.id for location in story.locations),
        vocabulary=shot_vocabulary(),
        feedback=feedback,
    )
    return system_prompt, user_prompt


def run_director(
    provider: LLMProvider,
    *,
    story: StorySpec,
    duration_s: float,
    seed: int,
) -> tuple[StoryboardDraft, ModelCallRecord]:
    """Storyboard the full narration; retry once with feedback on large drift, then fix deterministically."""
    records: list[ModelCallRecord] = []
    feedback = ""
    draft: StoryboardDraft | None = None
    for attempt in range(2):
        system_prompt, user_prompt = build_director_prompts(story, duration_s, feedback)
        result = provider.generate_structured(
            stage="director",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            output_model=StoryboardDraft,
            seed=seed + attempt,
            temperature=DIRECTOR_TEMPERATURE,
            max_tokens=DIRECTOR_MAX_TOKENS,
        )
        records.append(result.call)
        draft = result.value
        problems, needs_retry = storyboard_problems(story, draft, duration_s)
        if not needs_retry:
            break
        logger.info("director attempt %d needs correction: %s", attempt + 1, "; ".join(problems))
        feedback = correction_block(problems)
    if draft is None:
        raise ProviderError("director produced no storyboard")
    normalized, notes = normalize_storyboard(story, draft, duration_s)
    for note in notes:
        logger.info("director normalization: %s", note)
    return normalized, merge_call_records(records)


__all__ = [
    "SoundCueDraft",
    "apply_overlay_ledger",
    "boundary_penalty",
    "build_director_prompts",
    "draft_durations",
    "drop_repeated_dialogue",
    "ensure_hook_character",
    "ensure_named_characters",
    "ensure_protagonist_presence",
    "estimate_shot_duration",
    "fit_shot_count",
    "is_dangling_token",
    "keep_protagonist_number",
    "late_beat_for",
    "merge_micro_shots",
    "normalize_beats",
    "normalize_storyboard",
    "preferred_shot_range",
    "reconcile_narration",
    "run_director",
    "shot_count_target",
    "shot_word_range",
    "show_number_changes",
    "smooth_boundaries",
    "split_narration",
    "split_tokens",
    "story_context_json",
    "thin_number_overlays",
    "twist_window_s",
    "vary_consecutive_shots",
]
