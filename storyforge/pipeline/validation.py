"""Deterministic validation of a complete ``ProjectSpec``.

``validate_project`` never calls a model. It returns a ``QualityReport`` with
``source="validator"``; ``passed`` is False whenever an error or critical issue exists.
Issue codes are stable so the repair planner and QA can act on them.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Sequence
from enum import StrEnum
from typing import Any

from storyforge.agents.drafts import ShotBeat, beat_rank
from storyforge.models.blocking import STAGE_HALF_WIDTH, STAGE_MAX_Y, STAGE_MIN_Y
from storyforge.models.enums import (
    Accessory,
    AnimationClip,
    CameraPreset,
    Expression,
    Facing,
    LightingMood,
    LocationKind,
    OverlayAnimation,
    OverlayIcon,
    OverlayKind,
    Severity,
    SoundCue,
    StagePosition,
)
from storyforge.models.reports import QualityIssue, QualityReport
from storyforge.models.specs import (
    MAX_ACTORS_PER_SHOT,
    MAX_CAPTION_CHARS,
    MAX_CAPTION_WORDS,
    MAX_CAST_SIZE,
    MAX_DURATION_S,
    MAX_FINAL_SHOT_DURATION_S,
    MAX_SHOT_DURATION_S,
    MIN_DURATION_S,
    MIN_SHOT_DURATION_S,
    CharacterSpec,
    OverlaySpec,
    ProjectSpec,
    ShotSpec,
    count_words,
    shot_target_range,
    tokenize_words,
    word_target_range,
)
from storyforge.tone import is_uplifting, uplifting_phrases

RUNTIME_LOW_FRACTION = 0.85
RUNTIME_HIGH_FRACTION = 1.25
ABSOLUTE_RUNTIME_SLACK = 0.1
TRANSFORM_SLACK = 0.35
TWIST_WINDOW_FRACTION = 0.2
"""The twist (or, without a twist, the climax) lands in the final 20% of the runtime."""
TWIST_TIMING_SLACK_S = 1.5
"""Tolerance on the twist window for frame rounding and retimed shots."""
TWIST_EARLIEST_FROM_END_S = 4.0
MAX_NAME_MENTIONS = 3
"""Narration mentions of one character's name above which roles should replace names."""
MIN_ECHO_SHARED_WORDS = 2
HOOK_DEADLINE_S = 2.0
MIN_PROTAGONIST_SHARE = 0.4
CAPTION_TIME_SLACK_S = 0.05

REQUIRED_BEATS: tuple[ShotBeat, ...] = (
    ShotBeat.HOOK,
    ShotBeat.RULE,
    ShotBeat.ESCALATION,
    ShotBeat.ENDING,
)
"""Beats every storyboard needs. A twist is optional (STORYREVISOR.md V); without one the final-20% shots
are "climax"."""

# ---------------------------------------------------------------------------
# Shared story-visual heuristics (also used by the director's normalizer)
# ---------------------------------------------------------------------------

CHANGING_OVERLAY_ANIMATIONS: frozenset[OverlayAnimation] = frozenset(
    {OverlayAnimation.COUNT_UP, OverlayAnimation.GLITCH}
)
"""Overlay animations that visibly change a number on screen."""

NUMBER_FREEZE_BEATS: frozenset[str] = frozenset({ShotBeat.TWIST.value, ShotBeat.CLIMAX.value, ShotBeat.ENDING.value})
"""Beats where the story may legitimately change the protagonist's number."""

_NUMBER_CONTEXT_RE = re.compile(r"\b(?:numbers?|digits?|count(?:er)?|tally|score|[0-9]+)\b")
_NUMBER_MOTION_RE = re.compile(
    r"\b(?:climb(?:s|ed|ing)?|ris(?:e|es|en|ing)|rose|jump(?:s|ed|ing)?|tick(?:s|ed|ing)?\s+up|"
    r"go(?:es)?\s+up|went\s+up|grow(?:s|n|ing)?|grew|increas(?:e|es|ed|ing)|count(?:s|ed|ing)?\s+up|"
    r"chang(?:e|es|ed|ing)|spik(?:e|es|ed|ing)|doubl(?:e|es|ed|ing)|soar(?:s|ed|ing)?|"
    r"shoots?\s+up|shot\s+up|blink(?:s|ed|ing)?\s+(?:up|upward)|add(?:s|ed)\s+(?:one|a\s+digit))\b"
)
_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|nor|didn't|doesn't|don't|won't|wouldn't|couldn't|can't|cannot|refus\w*|without|"
    r"stayed|stays|nothing)\b|n't\b"
)
_NEGATION_WINDOW_CHARS = 32
_TRAILING_NEGATION_RE = re.compile(r"^\s+(?:nothing|not\b|no\s+(?:one|number|count)\b|none\b)")
"""A motion verb negated after it ("Truth changes nothing"): no visible change is narrated."""
_HYPOTHETICAL_RE = re.compile(
    r"(?:\bto|\b(?:watch|see|let|will|would|could|might|may|should|must|can)\s+(?:it|them|the\s+\w+|\w+)?)"
    r"\s*$|\b(?:beg\w*|wish\w*|hop(?:e|ed|es|ing)|pray\w*|want\w*|wait\w*|dar(?:e|ed|es|ing)|if)\b"
)
_ONSET_RE = re.compile(r"\b(?:began|begins|begin|started|starts|start|kept|keeps|continued|continues)\s+to\s*$")

COLOR_WORDS: dict[str, str] = {
    "red": "#ff3b3b",
    "crimson": "#dc143c",
    "scarlet": "#ff2400",
    "green": "#50c878",
    "blue": "#3a8dff",
    "gold": "#ffd23f",
    "golden": "#ffd23f",
    "yellow": "#ffd23f",
    "orange": "#ff8c1a",
    "purple": "#9b59b6",
    "violet": "#9b59b6",
    "pink": "#ff6fb5",
    "white": "#f5f5f5",
    "silver": "#c0c0c0",
    "gray": "#9a9a9a",
    "grey": "#9a9a9a",
}

NAME_TITLE_WORDS: frozenset[str] = frozenset(
    {
        "old",
        "young",
        "little",
        "big",
        "mr",
        "mrs",
        "ms",
        "miss",
        "dr",
        "doctor",
        "mayor",
        "constable",
        "captain",
        "officer",
        "sheriff",
        "grandma",
        "grandpa",
        "granny",
        "aunt",
        "uncle",
        "sir",
        "lady",
        "lord",
        "king",
        "queen",
        "prince",
        "princess",
        "the",
        "sister",
        "brother",
        "mother",
        "father",
        "mom",
        "dad",
        "teacher",
        "professor",
        "baker",
        "elder",
    }
)

_ABSENCE_HINT_RE = re.compile(
    r"\b(?:memory|memories|remember\w*|recall\w*|absent|missing|gone|away|portrait|photo\w*|flashback|"
    r"imagin\w*|thinks?\s+of|thought\s+of|off-screen|offscreen|empty|letter|grave)\b"
)


def narration_mentions_number_change(text: str) -> bool:
    """True when the narration says a visible number rises/climbs/changes (and does not negate it)."""
    lowered = text.lower().replace("’", "'")
    if not _NUMBER_CONTEXT_RE.search(lowered):
        return False
    for match in _NUMBER_MOTION_RE.finditer(lowered):
        window = lowered[max(0, match.start() - _NEGATION_WINDOW_CHARS) : match.start()]
        clause = re.split(r"[.!?;,—–]", window)[-1]
        if _NEGATION_RE.search(clause) or _TRAILING_NEGATION_RE.match(lowered[match.end() :]):
            continue
        if _HYPOTHETICAL_RE.search(clause) and not _ONSET_RE.search(clause):
            continue
        return True
    return False


def overlays_show_change(overlays: Sequence[OverlaySpec]) -> bool:
    return any(OverlayAnimation(overlay.animation) in CHANGING_OVERLAY_ANIMATIONS for overlay in overlays)


def narration_color(text: str) -> str | None:
    """Hex color of the first color word in the narration, if any."""
    for word in tokenize_words(text.lower()):
        if word in COLOR_WORDS:
            return COLOR_WORDS[word]
    return None


def overlay_end_state(overlay: OverlaySpec) -> str:
    """The value an overlay shows once its animation has finished."""
    if OverlayAnimation(overlay.animation) in CHANGING_OVERLAY_ANIMATIONS and overlay.end_text:
        return overlay.end_text
    return overlay.text


def increment_number_text(text: str) -> str | None:
    """'0' -> '1', 'x9' -> 'x10'; None when the text has no trailing number."""
    match = re.search(r"([0-9]+)$", text.strip())
    if not match:
        return None
    result = text.strip()[: match.start()] + str(int(match.group(1)) + 1)
    return result if len(result) <= 12 else None


# ---------------------------------------------------------------------------
# Writing-style heuristics (also used by the writer's deterministic checks)
# ---------------------------------------------------------------------------

PLACE_WORDS: frozenset[str] = frozenset(
    {
        "street",
        "road",
        "lane",
        "avenue",
        "boulevard",
        "town",
        "city",
        "village",
        "river",
        "lake",
        "hill",
        "hills",
        "school",
        "academy",
        "bridge",
        "park",
        "falls",
        "creek",
        "valley",
        "forest",
        "woods",
        "wood",
        "mountain",
        "county",
        "harbor",
        "harbour",
        "bay",
        "square",
        "hollow",
        "ridge",
        "island",
        "heights",
        "springs",
        "grove",
        "station",
        "church",
        "chapel",
        "hospital",
        "mill",
        "manor",
        "farm",
        "pond",
        "marsh",
        "cove",
        "point",
        "crossing",
        "district",
        "plaza",
        "market",
        "tower",
        "cemetery",
    }
)
"""Words that turn a preceding capitalized word into an invented place name ("Millbrook River")."""

PLACE_PREPOSITIONS: frozenset[str] = frozenset(
    {
        "in",
        "at",
        "from",
        "near",
        "outside",
        "inside",
        "across",
        "toward",
        "towards",
        "through",
        "beyond",
        "into",
        "past",
        "around",
        "of",
    }
)
"""Lowercase prepositions after which a capitalized non-name word is probably an invented place ("in Millbrook")."""

COMMON_CAPITALIZED: frozenset[str] = frozenset(
    {
        "i",
        "god",
        "heaven",
        "hell",
        "mom",
        "dad",
        "mama",
        "papa",
        "mum",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "christmas",
        "easter",
        "halloween",
        "ok",
        "okay",
    }
)
"""Capitalized words that are never invented place names."""

_LEADING_FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "this",
        "that",
        "these",
        "those",
        "every",
        "each",
        "our",
        "his",
        "her",
        "their",
        "my",
        "your",
        "its",
        "no",
        "one",
        "some",
        "in",
        "at",
        "on",
        "by",
        "to",
        "from",
        "and",
        "but",
        "then",
        "when",
        "so",
    }
)

ECHO_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "but",
        "for",
        "nor",
        "yet",
        "with",
        "from",
        "into",
        "onto",
        "upon",
        "over",
        "under",
        "this",
        "that",
        "these",
        "those",
        "there",
        "their",
        "they",
        "them",
        "then",
        "than",
        "his",
        "her",
        "hers",
        "him",
        "she",
        "you",
        "your",
        "our",
        "its",
        "was",
        "were",
        "are",
        "been",
        "being",
        "have",
        "has",
        "had",
        "did",
        "does",
        "not",
        "never",
        "every",
        "each",
        "all",
        "who",
        "what",
        "when",
        "where",
        "which",
        "while",
        "will",
        "would",
        "could",
        "should",
        "can",
        "just",
        "only",
        "one",
        "out",
        "off",
        "about",
        "above",
        "again",
        "still",
        "now",
        "once",
        "because",
        "very",
        "too",
        "also",
        "here",
        "how",
        "why",
        "any",
        "some",
        "more",
        "most",
        "own",
        "same",
        "such",
    }
)

_STYLE_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'’-]*|[.!?…:;\"“”(]")
_SENTENCE_BREAK_TOKENS = frozenset({".", "!", "?", "…", ":", ";", '"', "“", "”", "("})


def _style_tokens(text: str) -> list[tuple[str, bool]]:
    """(word, sentence_initial) pairs; words after sentence ends, colons and quotes count as initial."""
    tokens: list[tuple[str, bool]] = []
    initial = True
    for match in _STYLE_TOKEN_RE.finditer(text):
        token = match.group(0)
        if token in _SENTENCE_BREAK_TOKENS:
            initial = True
            continue
        word = token.replace("’", "'").removesuffix("'s").removesuffix("'")
        if word:
            tokens.append((word, initial))
        initial = False
    return tokens


def _is_capitalized(word: str) -> bool:
    return word[:1].isupper() and word != "I"


def _cast_tokens(characters: Sequence[CharacterSpec]) -> set[str]:
    return {token.lower() for character in characters for token in tokenize_words(character.name)}


def invented_place_names(text: str, characters: Sequence[CharacterSpec] = ()) -> list[str]:
    """Capitalized phrases in ``text`` that look like invented place proper nouns, in order of appearance.

    Two patterns: a capitalized word followed by a capitalized place word ("Millbrook River", "Elm Street"),
    and a capitalized non-sentence-initial word right after a place preposition ("in Millbrook"). Cast name
    tokens, "I", days, months and other common capitalized words are ignored.
    """
    tokens = _style_tokens(text)
    cast = _cast_tokens(characters)
    ignored = cast | COMMON_CAPITALIZED | NAME_TITLE_WORDS
    found: list[str] = []

    def capitalized_run_end(start: int) -> int:
        end = start
        while end + 1 < len(tokens) and not tokens[end + 1][1] and _is_capitalized(tokens[end + 1][0]):
            end += 1
        return end

    index = 0
    while index < len(tokens):
        word, initial = tokens[index]
        lowered = word.lower()
        if not _is_capitalized(word) or lowered in ignored:
            index += 1
            continue
        end = capitalized_run_end(index)
        run = [token for token, _ in tokens[index : end + 1]]
        place_ends = [offset for offset in range(1, len(run)) if run[offset].lower() in PLACE_WORDS]
        if place_ends and lowered not in _LEADING_FUNCTION_WORDS:
            found.append(" ".join(run[: place_ends[-1] + 1]))
            index = index + place_ends[-1] + 1
            continue
        previous = tokens[index - 1][0] if index > 0 else ""
        if not initial and previous.lower() in PLACE_PREPOSITIONS:
            found.append(" ".join(run))
            index = end + 1
            continue
        index += 1
    return list(dict.fromkeys(found))


def name_mention_counts(text: str, characters: Sequence[CharacterSpec]) -> dict[str, int]:
    """Character id -> number of capitalized mentions of that character's distinctive name in ``text``."""
    words = [word for word, _ in _style_tokens(text) if _is_capitalized(word)]
    lowered = [word.lower() for word in words]
    counts: dict[str, int] = {}
    for character in characters:
        tokens = character_name_tokens(character)
        counts[character.id] = max((lowered.count(token) for token in tokens), default=0)
    return counts


def proper_name_counts(text: str) -> dict[str, int]:
    """Capitalized words that look like character names -> number of capitalized uses, without a cast list.

    A word qualifies when it appears capitalized at least once in mid-sentence and is not a common
    capitalized word, title or place word ("I", "God", "Mr", "River"); every capitalized use counts,
    sentence-initial ones included. Used before a cast exists (the storyteller's name check).
    """
    tokens = _style_tokens(text)
    ignored = COMMON_CAPITALIZED | NAME_TITLE_WORDS | PLACE_WORDS | _LEADING_FUNCTION_WORDS
    candidates = {
        word for word, initial in tokens if not initial and _is_capitalized(word) and word.lower() not in ignored
    }
    counts: dict[str, int] = {}
    for word, _ in tokens:
        if word in candidates:
            counts[word] = counts.get(word, 0) + 1
    return counts


def _echo_words(sentence: str) -> set[str]:
    words: set[str] = set()
    for word in tokenize_words(sentence.lower().replace("’", "'")):
        word = word.removesuffix("'s").removesuffix("'")
        if len(word) < 3 or word in ECHO_STOPWORDS:
            continue
        if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.add(word)
    return words


def narration_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?…])[\"”’')\]]*\s+", " ".join(text.split()))
    return [part for part in parts if part.strip()]


def echo_shared_words(text: str) -> set[str]:
    """Content words shared by the first and last sentences of ``text``."""
    sentences = narration_sentences(text)
    if len(sentences) < 2:
        return set()
    return _echo_words(sentences[0]) & _echo_words(sentences[-1])


def last_line_echoes_first(text: str) -> bool:
    """Heuristic: the last sentence repeats key content words of the first one."""
    sentences = narration_sentences(text)
    if len(sentences) < 2:
        return True
    first, last = _echo_words(sentences[0]), _echo_words(sentences[-1])
    shared = first & last
    needed = 1 if min(len(first), len(last)) <= 3 else MIN_ECHO_SHARED_WORDS
    return len(shared) >= needed


def character_name_tokens(character: CharacterSpec) -> set[str]:
    """Distinctive lowercase name tokens used to spot a character named in narration."""
    tokens = {token.lower() for token in tokenize_words(character.name)}
    distinctive = {token for token in tokens if len(token) >= 3 and token not in NAME_TITLE_WORDS}
    return distinctive or {token for token in tokens if len(token) >= 3}


def characters_named_in(text: str, characters: Sequence[CharacterSpec]) -> list[str]:
    """Ids of characters whose name appears in ``text`` (possessives included), in cast order."""
    words = set()
    for word in tokenize_words(text.lower().replace("’", "'")):
        words.add(word.removesuffix("'s").removesuffix("'"))
    return [character.id for character in characters if character_name_tokens(character) & words]


def description_explains_absence(description: str) -> bool:
    return bool(_ABSENCE_HINT_RE.search(description.lower()))


def normalized_description(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", text.lower()).split())


def protagonist_number_mismatches(
    beats: Sequence[str], overlays_per_shot: Sequence[Sequence[OverlaySpec]], protagonist_id: str
) -> list[tuple[int, int, str, str]]:
    """Protagonist number overlays that disagree with the number already established.

    Walks the shots before the first twist/ending beat. The first floating_number anchored
    on the protagonist sets the number and color; later overlays must start from the current
    number (count_up/glitch advance it) in the same color. Returns
    (shot_index, overlay_index, expected_text, expected_color) for each mismatch.
    """
    mismatches: list[tuple[int, int, str, str]] = []
    state: str | None = None
    color: str | None = None
    for shot_index, (beat, overlays) in enumerate(zip(beats, overlays_per_shot, strict=True)):
        if str(beat) in NUMBER_FREEZE_BEATS:
            break
        for overlay_index, overlay in enumerate(overlays):
            if OverlayKind(overlay.kind) != OverlayKind.FLOATING_NUMBER or overlay.actor_id != protagonist_id:
                continue
            if state is None or color is None:
                state, color = overlay.text, overlay.color
            elif overlay.text != state or overlay.color.lower() != color.lower():
                mismatches.append((shot_index, overlay_index, state, color))
            if OverlayAnimation(overlay.animation) in CHANGING_OVERLAY_ANIMATIONS and overlay.end_text:
                state = overlay.end_text
    return mismatches


class _Collector:
    def __init__(self) -> None:
        self.issues: list[QualityIssue] = []
        self.checks: dict[str, bool] = {}

    def check(self, name: str) -> None:
        self.checks.setdefault(name, True)

    def add(
        self,
        check: str,
        code: str,
        severity: Severity,
        message: str,
        *,
        shot_ids: list[str] | None = None,
        field_path: str | None = None,
        repairable: bool = True,
        suggestion: str | None = None,
    ) -> None:
        if severity in (Severity.ERROR, Severity.CRITICAL):
            self.checks[check] = False
        else:
            self.checks.setdefault(check, True)
        self.issues.append(
            QualityIssue(
                code=code,
                severity=severity,
                message=message[:600],
                shot_ids=shot_ids or [],
                field_path=field_path,
                repairable=repairable,
                suggestion=suggestion[:600] if suggestion else None,
            )
        )


def _is_member(value: Any, enum_type: type[StrEnum]) -> bool:
    if isinstance(value, enum_type):
        return True
    try:
        enum_type(value)
    except ValueError:
        return False
    return True


def _normalize(text: str) -> str:
    return " ".join(text.split())


def _check_runtime(project: ProjectSpec, out: _Collector) -> float:
    out.check("runtime")
    target = project.story.target_duration_s
    total = project.scene.total_duration()
    low_abs = MIN_DURATION_S * (1 - ABSOLUTE_RUNTIME_SLACK)
    high_abs = MAX_DURATION_S * (1 + ABSOLUTE_RUNTIME_SLACK)
    if not low_abs <= total <= high_abs:
        out.add(
            "runtime",
            "runtime_out_of_range",
            Severity.ERROR,
            f"Total runtime {total:.1f}s is outside the supported {low_abs:.0f}-{high_abs:.0f}s range.",
            field_path="scene.shots.duration_s",
        )
    elif not target * RUNTIME_LOW_FRACTION <= total <= target * RUNTIME_HIGH_FRACTION:
        out.add(
            "runtime",
            "runtime_out_of_range",
            Severity.WARNING,
            f"Total runtime {total:.1f}s differs from the {target:.0f}s target by more than the tolerance "
            f"({RUNTIME_LOW_FRACTION:.0%}-{RUNTIME_HIGH_FRACTION:.0%}).",
            field_path="scene.shots.duration_s",
        )
    return total


def _check_shot_count(project: ProjectSpec, out: _Collector) -> None:
    out.check("shot_count")
    low, high = shot_target_range(project.story.target_duration_s)
    count = len(project.scene.shots)
    if not low <= count <= high:
        out.add(
            "shot_count",
            "shot_count",
            Severity.ERROR,
            f"The storyboard has {count} shots; {low}-{high} are required for {project.story.target_duration_s:.0f}s.",
            field_path="scene.shots",
        )


def _check_timeline(project: ProjectSpec, out: _Collector) -> None:
    out.check("timeline_continuity")
    for index, shot in enumerate(project.scene.shots, start=1):
        if shot.sequence != index or shot.id != f"shot_{index:02d}":
            out.add(
                "timeline_continuity",
                "timeline_gap",
                Severity.ERROR,
                f"Shot {shot.id} has sequence {shot.sequence}; expected shot_{index:02d} / {index}.",
                shot_ids=[shot.id],
                field_path=f"scene.shots.{shot.id}.sequence",
                repairable=False,
            )
    for shot in project.scene.shots:
        if shot.duration_s < MIN_SHOT_DURATION_S - 1e-6:
            out.add(
                "min_shot_duration",
                "shot_too_short",
                Severity.ERROR,
                f"{shot.id} lasts {shot.duration_s:.2f}s, shorter than the {MIN_SHOT_DURATION_S}s minimum.",
                shot_ids=[shot.id],
                field_path=f"scene.shots.{shot.id}.duration_s",
            )
        else:
            out.check("min_shot_duration")
        is_final = shot.sequence == len(project.scene.shots)
        if shot.duration_s > MAX_FINAL_SHOT_DURATION_S + 1e-6:
            out.add(
                "min_shot_duration",
                "shot_too_long",
                Severity.ERROR,
                f"{shot.id} lasts {shot.duration_s:.2f}s, longer than the {MAX_FINAL_SHOT_DURATION_S}s hard maximum.",
                shot_ids=[shot.id],
                field_path=f"scene.shots.{shot.id}.duration_s",
            )
        elif not is_final and shot.duration_s > MAX_SHOT_DURATION_S + 1e-6:
            # REVISE2 pace: only the final beat may hold past ~6 s. Longer speech is never cut,
            # so this is a pacing warning that asks for a split rather than a blocking error.
            out.add(
                "min_shot_duration",
                "shot_long_for_pace",
                Severity.WARNING,
                f"{shot.id} lasts {shot.duration_s:.2f}s; non-final shots should cut by {MAX_SHOT_DURATION_S:.0f}s.",
                shot_ids=[shot.id],
                field_path=f"scene.shots.{shot.id}.duration_s",
                suggestion="Split the shot's narration across two shots.",
            )
    if project.scene.shots and not project.scene.shots[0].narration.strip():
        out.add(
            "opening_line",
            "opening_line_late",
            Severity.WARNING,
            "The first shot has no narration, so the opening line cannot play within the first second.",
            shot_ids=[project.scene.shots[0].id],
            field_path=f"scene.shots.{project.scene.shots[0].id}.narration",
            suggestion="Start the narration in the first shot.",
        )
    else:
        out.check("opening_line")


def _check_cast(project: ProjectSpec, out: _Collector) -> None:
    out.check("cast_size")
    out.check("character_consistency")
    characters = project.story.characters
    if not 2 <= len(characters) <= MAX_CAST_SIZE:
        out.add(
            "cast_size",
            "cast_size",
            Severity.ERROR,
            f"The cast has {len(characters)} characters; 2-{MAX_CAST_SIZE} are supported.",
            field_path="story.characters",
        )
    for shot in project.scene.shots:
        if len(shot.actor_ids) > MAX_ACTORS_PER_SHOT:
            out.add(
                "cast_size",
                "cast_size",
                Severity.ERROR,
                f"{shot.id} has {len(shot.actor_ids)} actors; at most {MAX_ACTORS_PER_SHOT} are supported.",
                shot_ids=[shot.id],
                field_path=f"scene.shots.{shot.id}.actor_ids",
            )
    ids = [character.id for character in characters]
    duplicates = sorted({character_id for character_id in ids if ids.count(character_id) > 1})
    if duplicates:
        out.add(
            "character_consistency",
            "character_redefined",
            Severity.ERROR,
            f"Characters are defined more than once: {duplicates}.",
            field_path="story.characters",
            repairable=False,
        )
    fingerprints: dict[str, str] = {}
    for character in characters:
        fingerprint = character.appearance_fingerprint()
        if fingerprint in fingerprints and fingerprints[fingerprint] != character.id:
            out.add(
                "character_consistency",
                "identical_appearance",
                Severity.WARNING,
                f"{character.id} and {fingerprints[fingerprint]} have identical appearances.",
                field_path="story.characters",
            )
        fingerprints.setdefault(fingerprint, character.id)
    shots = project.scene.shots
    protagonist_shots = [shot.id for shot in shots if project.story.protagonist_id in shot.actor_ids]
    if shots and len(protagonist_shots) < MIN_PROTAGONIST_SHARE * len(shots):
        out.add(
            "character_consistency",
            "protagonist_underused",
            Severity.WARNING,
            f"The protagonist appears in only {len(protagonist_shots)} of {len(shots)} shots.",
            field_path="scene.shots.actor_ids",
        )


def _check_references(project: ProjectSpec, out: _Collector) -> None:
    out.check("references")
    character_ids = {character.id for character in project.story.characters}
    location_ids = {location.id for location in project.story.locations}
    if project.story.protagonist_id not in character_ids:
        out.add(
            "references",
            "unknown_reference",
            Severity.CRITICAL,
            f"protagonist_id {project.story.protagonist_id!r} is not a defined character.",
            field_path="story.protagonist_id",
            repairable=False,
        )
    for shot in project.scene.shots:
        problems: list[tuple[str, str]] = []
        if shot.location_id not in location_ids:
            problems.append(("location_id", f"unknown location {shot.location_id!r}"))
        in_shot = set(shot.actor_ids)
        for actor_id in shot.actor_ids:
            if actor_id not in character_ids:
                problems.append(("actor_ids", f"unknown actor {actor_id!r}"))
        for action in shot.actions:
            if action.actor_id not in in_shot:
                problems.append(("actions", f"action for actor {action.actor_id!r} not in the shot"))
            if action.look_at_actor_id is not None and action.look_at_actor_id not in in_shot:
                problems.append(("actions.look_at_actor_id", f"looks at absent actor {action.look_at_actor_id!r}"))
        for name in ("subject_actor_id", "secondary_actor_id", "focus_actor_id"):
            value = getattr(shot.camera, name)
            if value is not None and value not in in_shot:
                problems.append((f"camera.{name}", f"camera references absent actor {value!r}"))
        for overlay in shot.overlays:
            if overlay.actor_id is not None and overlay.actor_id not in in_shot:
                problems.append(("overlays", f"overlay anchored to absent actor {overlay.actor_id!r}"))
        for line in shot.dialogue:
            if line.actor_id not in in_shot:
                problems.append(("dialogue", f"dialogue by absent actor {line.actor_id!r}"))
        for field_name, message in problems:
            out.add(
                "references",
                "unknown_reference",
                Severity.ERROR,
                f"{shot.id}: {message}.",
                shot_ids=[shot.id],
                field_path=f"scene.shots.{shot.id}.{field_name}",
            )


def _check_vocabulary(project: ProjectSpec, out: _Collector) -> None:
    out.check("supported_values")
    out.check("supported_assets")
    for location in project.story.locations:
        if not _is_member(location.kind, LocationKind):
            out.add(
                "supported_assets",
                "unsupported_asset",
                Severity.ERROR,
                f"Location {location.id} uses unsupported kind {location.kind!r}.",
                field_path=f"story.locations.{location.id}.kind",
            )
    for character in project.story.characters:
        for accessory in character.accessories:
            if not _is_member(accessory, Accessory):
                out.add(
                    "supported_assets",
                    "unsupported_asset",
                    Severity.ERROR,
                    f"{character.id} uses unsupported accessory {accessory!r}.",
                    field_path=f"story.characters.{character.id}.accessories",
                )
    checks: list[tuple[str, type[StrEnum]]] = [
        ("clip", AnimationClip),
        ("expression", Expression),
        ("position", StagePosition),
        ("facing", Facing),
    ]
    for shot in project.scene.shots:
        bad: list[tuple[str, Any]] = []
        for action in shot.actions:
            for attribute, enum_type in checks:
                value = getattr(action, attribute)
                if not _is_member(value, enum_type):
                    bad.append((f"actions.{attribute}", value))
            if action.end_position is not None and not _is_member(action.end_position, StagePosition):
                bad.append(("actions.end_position", action.end_position))
        if not _is_member(shot.camera.preset, CameraPreset):
            bad.append(("camera.preset", shot.camera.preset))
        if not _is_member(shot.lighting_mood, LightingMood):
            bad.append(("lighting_mood", shot.lighting_mood))
        for overlay in shot.overlays:
            if not _is_member(overlay.kind, OverlayKind):
                bad.append(("overlays.kind", overlay.kind))
            if not _is_member(overlay.animation, OverlayAnimation):
                bad.append(("overlays.animation", overlay.animation))
            if overlay.icon is not None and not _is_member(overlay.icon, OverlayIcon):
                bad.append(("overlays.icon", overlay.icon))
            if overlay.clip is not None and not _is_member(overlay.clip, AnimationClip):
                bad.append(("overlays.clip", overlay.clip))
        for cue in shot.sound_cues:
            if not _is_member(cue.cue, SoundCue):
                bad.append(("sound_cues.cue", cue.cue))
        for field_name, value in bad:
            out.add(
                "supported_values",
                "unsupported_value",
                Severity.ERROR,
                f"{shot.id}: unsupported {field_name} value {value!r}.",
                shot_ids=[shot.id],
                field_path=f"scene.shots.{shot.id}.{field_name}",
            )


def _check_transforms(project: ProjectSpec, out: _Collector) -> None:
    out.check("transform_ranges")
    x_limit = STAGE_HALF_WIDTH + TRANSFORM_SLACK
    for shot in project.scene.shots:
        for action in shot.actions:
            if action.start is None or action.end is None:
                out.add(
                    "transform_ranges",
                    "missing_transform",
                    Severity.ERROR,
                    f"{shot.id}: actor {action.actor_id} has no planned start/end transform.",
                    shot_ids=[shot.id],
                    field_path=f"scene.shots.{shot.id}.actions",
                )
                continue
            for label, transform in (("start", action.start), ("end", action.end)):
                inside = abs(transform.x) <= x_limit and (
                    STAGE_MIN_Y - TRANSFORM_SLACK <= transform.y <= STAGE_MAX_Y + TRANSFORM_SLACK
                )
                if not inside:
                    out.add(
                        "transform_ranges",
                        "transform_out_of_range",
                        Severity.ERROR,
                        f"{shot.id}: {action.actor_id} {label} position ({transform.x:.2f}, {transform.y:.2f}) "
                        "is outside the acting area.",
                        shot_ids=[shot.id],
                        field_path=f"scene.shots.{shot.id}.actions",
                    )
        camera = shot.camera
        if camera.start is None or camera.end is None:
            out.add(
                "transform_ranges",
                "missing_camera_transform",
                Severity.ERROR,
                f"{shot.id}: the camera path has not been planned.",
                shot_ids=[shot.id],
                field_path=f"scene.shots.{shot.id}.camera",
            )
            continue
        for label, transform in (("start", camera.start), ("end", camera.end)):
            distance = (
                sum(
                    (a - b) ** 2
                    for a, b in zip(transform.position.as_tuple(), transform.target.as_tuple(), strict=True)
                )
                ** 0.5
            )
            if distance < 0.3:
                out.add(
                    "transform_ranges",
                    "camera_degenerate",
                    Severity.ERROR,
                    f"{shot.id}: camera {label} position is too close to its target.",
                    shot_ids=[shot.id],
                    field_path=f"scene.shots.{shot.id}.camera",
                )


def _check_captions(project: ProjectSpec, out: _Collector) -> None:
    out.check("caption_length")
    out.check("caption_timing")
    for shot in project.scene.shots:
        for index, segment in enumerate(shot.captions.segments):
            words = count_words(segment.text)
            if len(segment.text) > MAX_CAPTION_CHARS or words > MAX_CAPTION_WORDS:
                out.add(
                    "caption_length",
                    "caption_too_long",
                    Severity.ERROR,
                    f"{shot.id} caption {index + 1} has {words} words / {len(segment.text)} characters "
                    f"(max {MAX_CAPTION_WORDS} words, {MAX_CAPTION_CHARS} characters).",
                    shot_ids=[shot.id],
                    field_path=f"scene.shots.{shot.id}.captions",
                )
            if segment.end_s > shot.duration_s + CAPTION_TIME_SLACK_S:
                out.add(
                    "caption_timing",
                    "caption_timing",
                    Severity.ERROR,
                    f"{shot.id} caption {index + 1} ends at {segment.end_s:.2f}s, after the shot ends.",
                    shot_ids=[shot.id],
                    field_path=f"scene.shots.{shot.id}.captions",
                )
        segments = shot.captions.segments
        for previous, current in itertools.pairwise(segments):
            if current.start_s < previous.end_s - CAPTION_TIME_SLACK_S:
                out.add(
                    "caption_timing",
                    "caption_overlap",
                    Severity.WARNING,
                    f"{shot.id}: caption segments overlap.",
                    shot_ids=[shot.id],
                    field_path=f"scene.shots.{shot.id}.captions",
                )
                break
        if shot.spoken_text() and not segments:
            out.add(
                "caption_timing",
                "missing_captions",
                Severity.WARNING,
                f"{shot.id} has spoken text but no caption segments yet.",
                shot_ids=[shot.id],
                field_path=f"scene.shots.{shot.id}.captions",
            )


NARRATION_OPENING = "In this "
"""Every generated narration starts with these exact words (STORYREVISOR.md II)."""


def _check_narration(project: ProjectSpec, out: _Collector) -> None:
    out.check("narration_word_count")
    out.check("narration_coverage")
    out.check("narration_opening")
    story = project.story
    word_min, word_max = word_target_range(story.target_duration_s)
    words = count_words(story.narration)
    if not word_min <= words <= word_max:
        # The storyteller stage owns the word band (STORYREVISOR.md); the storyboard repair agent must not
        # lengthen or shorten the reviewed narration, so this error is reported but never sent to repair.
        out.add(
            "narration_word_count",
            "word_count",
            Severity.ERROR,
            f"The narration has {words} words; {word_min}-{word_max} are required for {story.target_duration_s:.0f}s.",
            field_path="story.narration",
            repairable=False,
        )
    if not " ".join(story.narration.split()).startswith(NARRATION_OPENING):
        # Generated stories always open with "In this" (the storyteller enforces it and repair refuses to break
        # it); a hand-written spec loaded with --from-spec may not, so this is a warning, not a blocker.
        first = project.scene.shots[0].id if project.scene.shots else None
        out.add(
            "narration_opening",
            "missing_in_this_opening",
            Severity.WARNING,
            'The narration does not begin with the exact words "In this" (STORYREVISOR.md II).',
            shot_ids=[first] if first else None,
            field_path=f"scene.shots.{first}.narration" if first else "story.narration",
            repairable=False,
        )
    joined = " ".join(_normalize(shot.narration) for shot in project.scene.shots if shot.narration.strip())
    if joined != _normalize(story.narration):
        out.add(
            "narration_coverage",
            "narration_mismatch",
            Severity.ERROR,
            "The shots' narration does not reproduce the complete story narration in order.",
            field_path="scene.shots.narration",
        )
    silent = [shot.id for shot in project.scene.shots if not shot.narration.strip()]
    if silent:
        out.add(
            "narration_coverage",
            "empty_narration",
            Severity.INFO,
            f"Shots without narration: {', '.join(silent)}.",
            shot_ids=silent,
        )


def _check_story(project: ProjectSpec, out: _Collector) -> None:
    out.check("story_completeness")
    out.check("ending")
    shots = project.scene.shots
    beats = project.story.beats
    for name in ("hook", "rule", "setup", "ending"):
        if not str(getattr(beats, name)).strip():
            out.add(
                "story_completeness",
                "missing_beat",
                Severity.ERROR,
                f"The story has no {name} beat.",
                field_path=f"story.beats.{name}",
            )
    if len(beats.escalation) < 2:
        out.add(
            "story_completeness",
            "missing_beat",
            Severity.ERROR,
            "The story needs at least two escalation steps.",
            field_path="story.beats.escalation",
        )
    if not shots:
        return
    shot_beats: list[ShotBeat | None] = []
    for shot in shots:
        try:
            shot_beats.append(ShotBeat(shot.beat))
        except ValueError:
            shot_beats.append(None)
            out.add(
                "story_completeness",
                "unknown_beat",
                Severity.WARNING,
                f"{shot.id} has unrecognized beat {shot.beat!r}.",
                shot_ids=[shot.id],
                field_path=f"scene.shots.{shot.id}.beat",
            )
    for beat in REQUIRED_BEATS:
        if beat not in shot_beats:
            code = "missing_ending" if beat == ShotBeat.ENDING else "missing_beat"
            out.add(
                "ending" if beat == ShotBeat.ENDING else "story_completeness",
                code,
                Severity.ERROR,
                f"No shot is tagged {beat.value!r}.",
                field_path="scene.shots.beat",
            )
    if shot_beats[0] != ShotBeat.HOOK:
        out.add(
            "story_completeness",
            "missing_beat",
            Severity.ERROR,
            "The first shot must be the hook.",
            shot_ids=[shots[0].id],
            field_path=f"scene.shots.{shots[0].id}.beat",
        )
    if shot_beats[-1] != ShotBeat.ENDING:
        out.add(
            "ending",
            "missing_ending",
            Severity.ERROR,
            "The last shot must be the ending.",
            shot_ids=[shots[-1].id],
            field_path=f"scene.shots.{shots[-1].id}.beat",
        )
    if not shots[-1].narration.strip() and not shots[-1].dialogue:
        out.add(
            "ending",
            "silent_ending",
            Severity.WARNING,
            "The final shot has no narration or dialogue to land the ending.",
            shot_ids=[shots[-1].id],
        )
    ranks = [beat_rank(beat) for beat in shot_beats if beat is not None]
    if any(later < earlier for earlier, later in itertools.pairwise(ranks)):
        out.add(
            "story_completeness",
            "beat_order",
            Severity.WARNING,
            "Shot beats are not in hook -> rule -> setup -> escalation -> twist/climax -> ending order.",
            field_path="scene.shots.beat",
        )
    total = project.scene.total_duration()
    start = 0.0
    twist_start: float | None = None
    for shot, beat in zip(shots, shot_beats, strict=True):
        if beat == ShotBeat.TWIST:
            twist_start = start
            break
        start += shot.duration_s
    if twist_start is not None:
        from_end = total - twist_start
        latest = TWIST_WINDOW_FRACTION * total + TWIST_TIMING_SLACK_S
        if not TWIST_EARLIEST_FROM_END_S <= from_end <= latest:
            out.add(
                "story_completeness",
                "twist_timing",
                Severity.WARNING,
                f"The twist starts {from_end:.1f}s before the end; it should land in the final "
                f"{TWIST_WINDOW_FRACTION:.0%} of the runtime (the last {TWIST_WINDOW_FRACTION * total:.0f}s).",
                field_path="scene.shots.beat",
            )
    first = shots[0]
    if not first.narration.strip():
        out.add(
            "story_completeness",
            "late_hook",
            Severity.WARNING,
            "The first shot has no narration, so the hook does not start immediately.",
            shot_ids=[first.id],
        )
    elif first.captions.segments and first.captions.segments[0].start_s > HOOK_DEADLINE_S:
        out.add(
            "story_completeness",
            "late_hook",
            Severity.WARNING,
            f"The hook starts after {HOOK_DEADLINE_S:.0f}s.",
            shot_ids=[first.id],
        )
    if not any(shot.overlays for shot in shots):
        out.add(
            "story_completeness",
            "rule_not_visualized",
            Severity.WARNING,
            "No shot shows an overlay, so the rule may not be visible on screen.",
            field_path="scene.shots.overlays",
        )


OVERLAY_OVERUSE_SLACK = 0.15
"""How far above the thinning target the share of shots with overlays may go before a warning."""


def _check_overlay_ledger(project: ProjectSpec, already_flagged: set[str], out: _Collector) -> None:
    """Overlay values that break the per-character ledger, and overlays on too many shots."""
    from storyforge.pipeline.overlay_ledger import (
        MAX_OVERLAY_SHOT_FRACTION,
        LedgerShot,
        overlay_shot_fraction,
        reconcile_overlays,
    )

    shots = project.scene.shots
    views = [
        LedgerShot(
            beat=shot.beat,
            narration=shot.narration,
            description=shot.description,
            actor_ids=tuple(shot.actor_ids),
            overlays=tuple(shot.overlays),
            subject_actor_id=shot.camera.subject_actor_id,
            dialogue=tuple(shot.dialogue),
        )
        for shot in shots
    ]
    _, notes = reconcile_overlays(project.story, views)
    by_shot: dict[int, list[str]] = {}
    for note in notes:
        by_shot.setdefault(note.shot_index, []).append(note.message.split(": ", 1)[-1])
    for index, messages in sorted(by_shot.items()):
        shot = shots[index]
        if shot.id in already_flagged:
            continue
        detail = "; ".join(messages)[:400]
        out.add(
            "rule_visibility",
            "overlay_value_inconsistent",
            Severity.WARNING,
            f"{shot.id}: an overlay value is inconsistent with earlier shots or the narration ({detail}).",
            shot_ids=[shot.id],
            field_path=f"scene.shots.{shot.id}.overlays",
            suggestion=(
                "Keep each character's number as last shown unless this shot animates the change (count_up from "
                "the shown value), and show exactly the number the narration states."
            ),
        )
    fraction = overlay_shot_fraction([shot.overlays for shot in shots])
    if len(shots) >= 6 and fraction > MAX_OVERLAY_SHOT_FRACTION + OVERLAY_OVERUSE_SLACK:
        out.add(
            "rule_visibility",
            "overlay_overuse",
            Severity.WARNING,
            f"{fraction:.0%} of shots carry an overlay; numbers should appear only where they matter "
            f"(about {MAX_OVERLAY_SHOT_FRACTION:.0%} of shots or fewer).",
            field_path="scene.shots.overlays",
            suggestion="Remove ambient numbers from shots whose narration does not involve the rule.",
        )


def _check_story_visuals(project: ProjectSpec, out: _Collector) -> None:
    """Does the storyboard visibly show what the narration says (rule, hook, cast, variety)?"""
    out.check("hook_character")
    out.check("rule_visibility")
    out.check("shot_variety")
    story = project.story
    shots = project.scene.shots
    if not shots:
        return
    first = shots[0]
    if not first.actor_ids:
        out.add(
            "hook_character",
            "hook_without_character",
            Severity.ERROR,
            f"{first.id} (the hook) shows no character; the opening must put a person on screen.",
            shot_ids=[first.id],
            field_path=f"scene.shots.{first.id}.actions",
            suggestion=(
                f"Add the protagonist ({story.protagonist_id}) to the hook shot, ideally with the rule's overlay "
                "visible above them."
            ),
        )
    for shot in shots:
        if narration_mentions_number_change(shot.narration) and not overlays_show_change(shot.overlays):
            out.add(
                "rule_visibility",
                "overlay_narration_mismatch",
                Severity.WARNING,
                f"{shot.id}: the narration says a number changes, but no overlay animates a change "
                "(count_up or glitch).",
                shot_ids=[shot.id],
                field_path=f"scene.shots.{shot.id}.overlays",
                suggestion=(
                    "Anchor a floating_number on the character whose number changes with animation 'count_up', "
                    "text = the value before and end_text = the value after, in the color the narration names."
                ),
            )
    mismatches = protagonist_number_mismatches(
        [shot.beat for shot in shots], [shot.overlays for shot in shots], story.protagonist_id
    )
    for shot_index, _, expected_text, expected_color in mismatches:
        shot = shots[shot_index]
        out.add(
            "rule_visibility",
            "protagonist_number_inconsistent",
            Severity.WARNING,
            f"{shot.id}: the protagonist's number overlay differs from the established {expected_text!r} "
            f"({expected_color}).",
            shot_ids=[shot.id],
            field_path=f"scene.shots.{shot.id}.overlays",
            suggestion=f"Show {expected_text!r} in {expected_color} unless the story changes the number here.",
        )
    _check_overlay_ledger(project, {shots[index].id for index, *_ in mismatches}, out)
    for shot in shots:
        named = characters_named_in(shot.narration, story.characters)
        missing = [actor_id for actor_id in named if actor_id not in shot.actor_ids]
        if missing and not description_explains_absence(shot.description):
            out.add(
                "rule_visibility",
                "character_named_but_absent",
                Severity.WARNING,
                f"{shot.id}: the narration names {', '.join(missing)} but they are not in the shot.",
                shot_ids=[shot.id],
                field_path=f"scene.shots.{shot.id}.actions",
                suggestion="Add them to the shot, or make the description explain why they are not visible.",
            )
    for previous, current in itertools.pairwise(shots):
        same_description = normalized_description(previous.description) == normalized_description(current.description)
        same_camera = (
            previous.camera.preset == current.camera.preset
            and previous.camera.subject_actor_id == current.camera.subject_actor_id
            and previous.location_id == current.location_id
            and set(previous.actor_ids) == set(current.actor_ids)
        )
        if same_description or same_camera:
            reason = "the same description" if same_description else "the same camera preset and subject"
            out.add(
                "shot_variety",
                "duplicate_consecutive_shot",
                Severity.WARNING,
                f"{previous.id} and {current.id} have {reason}; consecutive shots should look different.",
                shot_ids=[current.id],
                field_path=f"scene.shots.{current.id}.{'description' if same_description else 'camera'}",
                suggestion="Describe the new moment and change the camera preset (e.g. a reaction close-up).",
            )


MAX_LOCATION_SHARE = 0.6
MAX_IDLE_SHARE = 0.35
IDLE_CLIPS = frozenset({AnimationClip.IDLE, AnimationClip.BREATHE})
MAX_PRESENTER_SHARE = 0.3
VARIETY_MIN_SHOTS = 8


def _spread_pick(items: Sequence[ShotSpec], count: int) -> list[ShotSpec]:
    """``count`` items spread evenly through ``items`` (so a repair changes the whole video, not one stretch)."""
    if count <= 0 or not items:
        return []
    if count >= len(items):
        return list(items)
    step = len(items) / count
    return [items[int(index * step + step / 2)] for index in range(count)]


def is_idle_shot(shot: ShotSpec) -> bool:
    """True when every actor in the shot only stands idle or breathes (nothing happens on screen)."""
    return bool(shot.actions) and all(action.clip in IDLE_CLIPS for action in shot.actions)


def is_presenter_shot(shot: ShotSpec) -> bool:
    """True when every actor faces the camera: the shot reads as someone addressing the viewer, not a scene."""
    return bool(shot.actions) and all(action.facing == Facing.CAMERA for action in shot.actions)


def _check_location_and_motion_variety(project: ProjectSpec, out: _Collector) -> None:
    """Flag a storyboard that keeps almost every shot in one place or has people standing still in most shots."""
    out.check("location_variety")
    out.check("motion_variety")
    shots = project.scene.shots
    if len(shots) < VARIETY_MIN_SHOTS:
        return
    locations = [location.id for location in project.story.locations]
    if len(locations) >= 2:
        counts: dict[str, list[ShotSpec]] = {location_id: [] for location_id in locations}
        for shot in shots:
            counts.setdefault(shot.location_id, []).append(shot)
        busiest, busiest_shots = max(counts.items(), key=lambda item: len(item[1]))
        allowed = int(MAX_LOCATION_SHARE * len(shots))
        if len(busiest_shots) > allowed:
            # Keep the hook and the final shot where they are (openings and mirrored endings rely on them).
            movable = [shot for shot in busiest_shots if shot.id not in (shots[0].id, shots[-1].id)]
            to_move = _spread_pick(movable, len(busiest_shots) - allowed)
            others = [location_id for location_id in locations if location_id != busiest]
            unused = [location_id for location_id in others if not counts.get(location_id)]
            out.add(
                "location_variety",
                "location_overuse",
                Severity.ERROR,
                f"{len(busiest_shots)} of {len(shots)} shots are in {busiest}; no location should hold more than "
                f"{MAX_LOCATION_SHARE:.0%} of the video when the story has other places"
                + (f" ({', '.join(unused)} is never shown)." if unused else "."),
                shot_ids=[shot.id for shot in to_move],
                field_path="scene.shots.location_id",
                suggestion=(
                    f"Move these shots to {', '.join(others)} where the narration allows it (the moment the "
                    "story happens there, a memory, the place a character goes next), updating the camera and "
                    "description to match the new place."
                ),
            )
    elif len(shots) >= 20:
        out.add(
            "location_variety",
            "single_location_story",
            Severity.WARNING,
            f"All {len(shots)} shots happen in one location; the video will look like a single static set.",
            field_path="story.locations",
            repairable=False,
            suggestion="Give the story 2-4 places the camera can visit.",
        )
    idle_shots = [shot for shot in shots if is_idle_shot(shot)]
    allowed_idle = int(MAX_IDLE_SHARE * len(shots))
    if len(idle_shots) > allowed_idle:
        to_fix = _spread_pick(idle_shots, len(idle_shots) - allowed_idle)
        out.add(
            "motion_variety",
            "idle_overuse",
            Severity.ERROR,
            f"{len(idle_shots)} of {len(shots)} shots only show people standing idle or breathing; at most "
            f"{MAX_IDLE_SHARE:.0%} may be static.",
            shot_ids=[shot.id for shot in to_fix],
            field_path="scene.shots.actions",
            suggestion=(
                "Give each listed shot an action that acts out its narration: walk or run to somewhere, turn, "
                "look_left/look_right, point, reach, recoil, surprise, afraid, sad, cry, hug, sit or stand."
            ),
        )
    presenter_shots = [shot for shot in shots if is_presenter_shot(shot)]
    allowed_presenter = int(MAX_PRESENTER_SHARE * len(shots))
    if len(presenter_shots) > allowed_presenter:
        to_fix = _spread_pick(presenter_shots, len(presenter_shots) - allowed_presenter)
        out.add(
            "motion_variety",
            "presenter_overuse",
            Severity.ERROR,
            f"{len(presenter_shots)} of {len(shots)} shots have every actor facing the camera, so the film plays "
            f"like someone talking to the viewer; at most {MAX_PRESENTER_SHARE:.0%} may. The narration is a "
            "voice-over: stage the scene it describes.",
            shot_ids=[shot.id for shot in to_fix],
            field_path="scene.shots.actions.facing",
            suggestion=(
                "Stage each listed shot third-person, as a film scene: the actors face each other "
                "(toward_subject with look_at_actor_id), the place or thing they react to (left, right, away) or "
                "move through it (walk/run with an end_position), while the narration plays over the action."
            ),
        )


def _shots_containing(shots: Sequence[ShotSpec], phrase: str, *, descriptions: bool = False) -> list[str]:
    return [shot.id for shot in shots if phrase in shot.narration or (descriptions and phrase in shot.description)]


def _check_style(project: ProjectSpec, out: _Collector) -> None:
    """Cheap writing-style heuristics: invented place names and name overuse.

    A mirrored last line is encouraged but optional (STORYREVISOR.md VIII), so a missing echo is not flagged.
    """
    out.check("narration_style")
    story = project.story
    shots = project.scene.shots
    narration = story.narration
    description_text = " . ".join(shot.description for shot in shots)
    for phrase in invented_place_names(narration + " . " + description_text, story.characters):
        shot_ids = _shots_containing(shots, phrase, descriptions=True)
        out.add(
            "narration_style",
            "invented_place_name",
            Severity.WARNING,
            f"{phrase!r} looks like an invented place name; places should stay generic.",
            shot_ids=shot_ids,
            field_path=f"scene.shots.{shot_ids[0]}.narration" if len(shot_ids) == 1 else "story.narration",
            suggestion=f"Replace {phrase!r} with a generic place noun such as 'the town', 'the river' or 'the school'.",
        )
    counts = name_mention_counts(narration, story.characters)
    for character in story.characters:
        count = counts.get(character.id, 0)
        if count <= MAX_NAME_MENTIONS:
            continue
        shot_ids = [shot.id for shot in shots if name_mention_counts(shot.narration, [character])[character.id]]
        out.add(
            "narration_style",
            "name_overuse",
            Severity.WARNING,
            f"The narration names {character.name} {count} times; use a role such as 'the child' or "
            f"'her mother' for most mentions (at most {MAX_NAME_MENTIONS}).",
            shot_ids=shot_ids,
            field_path="story.narration",
            suggestion=f"Replace most mentions of {character.name} with their role.",
        )
    _check_repeated_lines(project, out)
    _check_dark_ending(project, out)


REPEATED_LINE_MIN_WORDS = 4
"""Sentences this long or longer that recur verbatim in another shot are flagged (short refrains are fine)."""
REPEATED_LINE_WINDOW_SHOTS = 5
"""A verbatim repeat within this many shots stalls the story; a later one reads as a deliberate callback."""


def _line_key(sentence: str) -> str:
    return " ".join(tokenize_words(sentence.lower()))


def _check_repeated_lines(project: ProjectSpec, out: _Collector) -> None:
    """Warn when a whole narration sentence is spoken twice (usually a repair duplicating a beat).

    Short refrains ("Not yet.") and the deliberate echo of the opening line in the closing sentence
    (even when that sentence is split across the last shots) are allowed, and so is a callback more
    than ``REPEATED_LINE_WINDOW_SHOTS`` shots after the line was last spoken; any other verbatim
    repeat of a sentence of four or more words stalls the story.
    """
    out.check("narration_style")
    shots = project.scene.shots
    sentences = narration_sentences(project.story.narration)
    first_key = _line_key(sentences[0]) if sentences else ""
    last_key = f" {_line_key(sentences[-1])} " if sentences else ""
    seen: dict[str, int] = {}
    for index, shot in enumerate(shots):
        for sentence in narration_sentences(shot.narration):
            key = _line_key(sentence)
            if len(key.split()) < REPEATED_LINE_MIN_WORDS:
                continue
            earlier_index = seen.get(key)
            seen[key] = index
            if earlier_index is None or earlier_index == index:
                continue
            closing_echo = key == first_key and (index == len(shots) - 1 or f" {key} " in last_key)
            if closing_echo or index - earlier_index > REPEATED_LINE_WINDOW_SHOTS:
                continue
            earlier = shots[earlier_index].id
            out.add(
                "narration_style",
                "repeated_narration_line",
                Severity.WARNING,
                f"{shot.id}: the line {sentence.strip()!r} was already spoken in {earlier}.",
                shot_ids=[earlier, shot.id],
                field_path=f"scene.shots.{shot.id}.narration",
                suggestion="Replace the repeated line with the next new beat, or cut it from one of the shots.",
            )


ENDING_TONE_SENTENCES = 2
"""How many closing narration sentences the uplifting-ending keyword heuristic reads."""


def _check_dark_ending(project: ProjectSpec, out: _Collector) -> None:
    """Warn (never block) when the closing lines read as comforting, unless the user asked for uplift."""
    story = project.story
    shots = project.scene.shots
    if not shots or is_uplifting(story.mood):
        return
    closing = " ".join(narration_sentences(story.narration)[-ENDING_TONE_SENTENCES:])
    phrases = uplifting_phrases(closing)
    if not phrases:
        return
    tail = shots[-ENDING_TONE_SENTENCES:]
    shot_ids = [shot.id for shot in tail if uplifting_phrases(shot.narration)] or [shots[-1].id]
    out.add(
        "narration_style",
        "uplifting_ending",
        Severity.WARNING,
        f"The closing lines read as comforting ({', '.join(repr(phrase) for phrase in phrases)}); "
        "StoryForge endings leave a chill or an ache.",
        shot_ids=shot_ids,
        field_path=f"scene.shots.{shot_ids[-1]}.narration",
        suggestion="Replace the comfort with the cost that remains, keeping the echo of the opening line.",
    )


def _sound_cue_bounds(shot: ShotSpec, out: _Collector) -> None:
    for cue in shot.sound_cues:
        if cue.offset_s >= shot.duration_s:
            out.add(
                "timeline_continuity",
                "sound_cue_timing",
                Severity.WARNING,
                f"{shot.id}: sound cue {cue.cue} at {cue.offset_s:.2f}s is beyond the shot.",
                shot_ids=[shot.id],
                field_path=f"scene.shots.{shot.id}.sound_cues",
            )


def validate_project(project: ProjectSpec) -> QualityReport:
    """Run every deterministic check and summarize the result."""
    out = _Collector()
    total = _check_runtime(project, out)
    _check_shot_count(project, out)
    _check_timeline(project, out)
    _check_cast(project, out)
    _check_references(project, out)
    _check_vocabulary(project, out)
    _check_transforms(project, out)
    _check_captions(project, out)
    _check_narration(project, out)
    _check_story(project, out)
    _check_story_visuals(project, out)
    _check_location_and_motion_variety(project, out)
    _check_style(project, out)
    for shot in project.scene.shots:
        _sound_cue_bounds(shot, out)
    blocking = [issue for issue in out.issues if issue.severity in (Severity.ERROR, Severity.CRITICAL)]
    warnings = [issue for issue in out.issues if issue.severity == Severity.WARNING]
    passed = not blocking
    summary = (
        f"{len(out.checks) - sum(not ok for ok in out.checks.values())}/{len(out.checks)} checks passed; "
        f"{len(blocking)} blocking issue(s), {len(warnings)} warning(s)."
    )
    return QualityReport(
        source="validator",
        passed=passed,
        issues=out.issues,
        checks=dict(sorted(out.checks.items())),
        scores={"checks_passed_fraction": round(sum(out.checks.values()) / max(1, len(out.checks)), 4)},
        details={
            "total_duration_s": total,
            "target_duration_s": project.story.target_duration_s,
            "shot_count": len(project.scene.shots),
            "narration_words": count_words(project.story.narration),
            "word_target_range": list(word_target_range(project.story.target_duration_s)),
            "shot_target_range": list(shot_target_range(project.story.target_duration_s)),
        },
        summary=summary,
    )


__all__ = [
    "CHANGING_OVERLAY_ANIMATIONS",
    "REQUIRED_BEATS",
    "characters_named_in",
    "description_explains_absence",
    "echo_shared_words",
    "increment_number_text",
    "invented_place_names",
    "is_idle_shot",
    "last_line_echoes_first",
    "name_mention_counts",
    "narration_color",
    "narration_mentions_number_change",
    "narration_sentences",
    "normalized_description",
    "overlays_show_change",
    "proper_name_counts",
    "protagonist_number_mismatches",
    "validate_project",
]
