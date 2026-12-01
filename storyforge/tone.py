"""Story tone policy (REVISE2.md "Tone and pace").

StoryForge stories are dark by default: tragedy, dread, loss or moral horror, with an ending
that leaves a chill or an ache rather than comfort. The writer may choose only one of
``AUTO_MOODS`` on its own (default ``eerie``). The uplifting moods in ``EXPLICIT_ONLY_MOODS``
are kept for users who explicitly ask for them (``--mood`` / the web picker, or a premise
that plainly asks for warmth), and even then the story must carry tragedy, a paradox or an
uncanny loop. Everything here is deterministic and model-free.
"""

from __future__ import annotations

import re

from storyforge.models.enums import LightingMood, StoryMood

DEFAULT_MOOD = StoryMood.EERIE

# Moods the writer may pick by itself (no explicit user request).
AUTO_MOODS: tuple[StoryMood, ...] = (
    StoryMood.EERIE,
    StoryMood.TENSE,
    StoryMood.MELANCHOLY,
    StoryMood.MYSTERIOUS,
    StoryMood.OMINOUS,
)

# Moods that are only used when the user explicitly asks for them.
EXPLICIT_ONLY_MOODS: tuple[StoryMood, ...] = (
    StoryMood.HEARTWARMING,
    StoryMood.WHIMSICAL,
    StoryMood.TRIUMPHANT,
)

# Critic issue codes for a softened tone. They always block (are raised to ``error``) so repair runs.
DARKNESS_CODES: frozenset[str] = frozenset({"comforting_ending", "softened_twist", "redemptive_arc", "missing_tragedy"})

# Lighting each story mood leans on (guidance for the director; shot lighting stays a LightingMood).
MOOD_LIGHTING: dict[StoryMood, tuple[LightingMood, ...]] = {
    StoryMood.EERIE: (LightingMood.COOL_DAY, LightingMood.NIGHT, LightingMood.SUSPENSE),
    StoryMood.HEARTWARMING: (LightingMood.GOLDEN_HOUR, LightingMood.DREAMY, LightingMood.COOL_DAY),
    StoryMood.TENSE: (LightingMood.SUSPENSE, LightingMood.DRAMATIC, LightingMood.NIGHT),
    StoryMood.WHIMSICAL: (LightingMood.DREAMY, LightingMood.GOLDEN_HOUR, LightingMood.COOL_DAY),
    StoryMood.MELANCHOLY: (LightingMood.COOL_DAY, LightingMood.GOLDEN_HOUR, LightingMood.NIGHT),
    StoryMood.TRIUMPHANT: (LightingMood.GOLDEN_HOUR, LightingMood.DRAMATIC, LightingMood.COOL_DAY),
    StoryMood.MYSTERIOUS: (LightingMood.NIGHT, LightingMood.COOL_DAY, LightingMood.SUSPENSE),
    # Ominous: dark and cold with a hard key light.
    StoryMood.OMINOUS: (LightingMood.NIGHT, LightingMood.DRAMATIC, LightingMood.SUSPENSE),
}

# A premise that plainly asks for warmth may unlock an uplifting mood chosen by the writer.
_UPLIFT_REQUEST_RE = re.compile(
    r"\b(?:heart[- ]?warming|wholesome|uplifting|feel[- ]good|happy ending|whimsical|triumphant|"
    r"cheerful|light[- ]hearted|cozy|cosy)\b",
    re.IGNORECASE,
)

# Phrases that mark an obviously comforting or uplifting final line (storyteller ERROR / validator WARNING heuristic).
_UPLIFTING_PATTERNS: tuple[tuple[str, str], ...] = (
    ("smiled", r"\bsmil(?:ed|es|ing)\b"),
    ("hope", r"\bhope(?:d|s|ful|fully)?\b"),
    ("finally free", r"\bfinally free\b"),
    ("happily", r"\bhappily\b"),
    ("happy", r"\bhappy\b"),
    ("love wins", r"\blove (?:wins|won|conquers)\b"),
    ("everything was okay", r"\beverything (?:was|is|would be|will be) (?:okay|ok|fine|all right|alright)\b"),
    ("all was well", r"\ball (?:was|is) well\b"),
    ("safe at last", r"\bsafe at last\b"),
    ("at peace", r"\bat peace\b"),
    ("forgiven", r"\bforg(?:ave|iven)\b"),
    ("together again", r"\btogether again\b"),
    ("laughed", r"\blaugh(?:ed|ing)\b"),
    ("joy", r"\bjoy(?:ful)?\b"),
    ("healed", r"\bheal(?:ed|s)\b"),
)
_NEGATION_RE = re.compile(r"\b(?:no|not|never|without|nobody|none|nothing|stopped|lost|gave up)\b[\w\s',]{0,16}$")


def is_uplifting(mood: StoryMood | str | None) -> bool:
    """True for the explicit-only (heartwarming, whimsical, triumphant) moods."""
    return mood is not None and StoryMood(mood) in EXPLICIT_ONLY_MOODS


def premise_requests_uplift(premise: str) -> bool:
    """True when the premise text itself plainly asks for a warm or uplifting story."""
    return bool(_UPLIFT_REQUEST_RE.search(premise or ""))


def resolve_story_mood(
    *, requested: StoryMood | None, drafted: StoryMood, premise: str = ""
) -> tuple[StoryMood, str | None]:
    """Final story mood plus a note when the writer's own choice was coerced.

    An explicit user request always wins. Otherwise the writer's uplifting choice is replaced by
    ``DEFAULT_MOOD`` unless the premise plainly asks for warmth.
    """
    if requested is not None:
        return StoryMood(requested), None
    mood = StoryMood(drafted)
    if mood in AUTO_MOODS:
        return mood, None
    if premise_requests_uplift(premise):
        return mood, None
    return DEFAULT_MOOD, (
        f"writer chose the uplifting mood {mood.value!r} without a user request; coerced to {DEFAULT_MOOD.value!r}"
    )


def resolve_music_mood(story_mood: StoryMood, music_mood: StoryMood) -> tuple[StoryMood, str | None]:
    """Keep the score dark when the story is dark: an uplifting music mood falls back to the story mood."""
    if is_uplifting(music_mood) and not is_uplifting(story_mood):
        return story_mood, f"music mood {music_mood.value!r} replaced by the story mood {story_mood.value!r}"
    return music_mood, None


def mood_lighting_hint(mood: StoryMood) -> str:
    """Short director guidance naming the lighting moods that suit ``mood``."""
    names = ", ".join(lighting.value for lighting in MOOD_LIGHTING[StoryMood(mood)])
    return f"lean on {names}"


def tone_contract(mood: StoryMood) -> str:
    """One-sentence tone requirement for the critic and repair editor, keyed on the story mood."""
    if is_uplifting(mood):
        return (
            f"The user explicitly requested a {StoryMood(mood).value} story: warmth is allowed, but the story must "
            "still carry tragedy, a paradox or an uncanny loop (flag its absence as missing_tragedy)."
        )
    return (
        "Dark by contract: tragedy, dread, loss or moral horror. The ending leaves a chill or an ache, never "
        "comfort; no redemption arc, no hopeful resolution, no softened twist, no lesson."
    )


def uplifting_phrases(text: str) -> list[str]:
    """Uplifting markers found in ``text`` (negated uses such as "no hope" are ignored)."""
    found: list[str] = []
    lowered = text.lower()
    for label, pattern in _UPLIFTING_PATTERNS:
        for match in re.finditer(pattern, lowered):
            if _NEGATION_RE.search(lowered[: match.start()]):
                continue
            found.append(label)
            break
    return found


__all__ = [
    "AUTO_MOODS",
    "DARKNESS_CODES",
    "DEFAULT_MOOD",
    "EXPLICIT_ONLY_MOODS",
    "MOOD_LIGHTING",
    "is_uplifting",
    "mood_lighting_hint",
    "premise_requests_uplift",
    "resolve_music_mood",
    "resolve_story_mood",
    "tone_contract",
    "uplifting_phrases",
]
