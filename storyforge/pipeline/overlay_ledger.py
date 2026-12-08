"""Deterministic per-character overlay ledger and overlay thinning.

The director (an LLM) often gets the numbers above people's heads wrong: a value jumps between
shots with nothing happening on screen, a ``count_up`` starts from a value that was never shown,
a "never changes" number drifts, or the narration says "zero" while the overlay shows "1". It also
tends to put a number above every character in every shot.

Two pure passes fix that:

* :func:`reconcile_overlays` walks the shots in order and keeps a ledger of each character's
  current overlay value and color (one channel for numbers, one for words). Values only change
  through an on-screen change event (``count_up`` / ``glitch``); numbers the narration states
  ("stayed at zero", "a seven flickered ... then grew to forty") are authoritative; a count only
  moves in the direction the story's rule allows; and a protagonist whose number the story says
  never changes keeps it until the twist. Every correction is returned as a :class:`LedgerNote`,
  so the same pass doubles as a validator (``overlay_value_inconsistent``).
* :func:`thin_overlays` keeps number/word overlays only where the mechanic matters (rule shots,
  narration about the number, change events, the twist and the ending) and drops ambient ones
  until at most :data:`MAX_OVERLAY_SHOT_FRACTION` of the shots carry an overlay.

Once the captions are timed, :func:`align_change_timing` makes sure a changing number already shows its
end value when a caption naming that value appears ("The 14 glowed." never sits under a 13).

Nothing here is specific to one premise (lies, kindness, shadows): the rule direction, the fixed
number and the mechanic keywords are all read from the story itself.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from storyforge.models.enums import OverlayAnimation, OverlayKind
from storyforge.models.specs import (
    CaptionSegment,
    CharacterSpec,
    DialogueLine,
    OverlaySpec,
    SceneSpec,
    ShotSpec,
    StorySpec,
    tokenize_words,
)
from storyforge.pipeline.validation import (
    CHANGING_OVERLAY_ANIMATIONS,
    NAME_TITLE_WORDS,
    NUMBER_FREEZE_BEATS,
    character_name_tokens,
    narration_color,
    narration_mentions_number_change,
)

MAX_OVERLAY_SHOT_FRACTION = 0.55
"""Target upper bound on the share of shots that carry any overlay after thinning."""

MAX_OVERLAYS_PER_SHOT = 6
DEFAULT_LEDGER_COLOR = "#ff3b3b"
STATED_CONTEXT_SHOTS = 2
"""How many previous shots' narration count as context for a weakly phrased stated value."""

VALUE_KINDS: frozenset[OverlayKind] = frozenset({OverlayKind.FLOATING_NUMBER, OverlayKind.FLOATING_TEXT})
"""Overlay kinds that show a value above a character (the ones the ledger tracks and thinning drops)."""
EMPHASIS_KINDS: frozenset[OverlayKind] = frozenset({OverlayKind.ICON, OverlayKind.RULE_GLOW, OverlayKind.SPARKLES})
"""Emphasis overlays the share cap may also drop on ordinary beats (shatter is always an event, and a
shadow_double is the rule's own visual, so neither is ever dropped)."""
KEY_BEATS: frozenset[str] = frozenset({"hook", "rule", "twist", "climax", "ending"})
"""Beats whose overlays the share cap never removes."""

NUMBER_WORDS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
    "hundred": 100,
}
_WORD_FOR_NUMBER: dict[int, str] = {value: word for word, value in NUMBER_WORDS.items()}

_NUM = r"(\d{1,6}|" + "|".join(sorted(NUMBER_WORDS, key=len, reverse=True)) + r")"
_NOT_A_COUNT = (
    r"(?!\s*(?:years?|days?|hours?|minutes?|seconds?|times?|weeks?|months?|o'clock|people|of\b|by\b|at\s+a\b|"
    r"more\b|another\b))"
)
_CHANGE_TO_RE = re.compile(
    r"\b(?:climb\w*|ris(?:e|es|en|ing)|rose|grew|grow\w*|jump\w*|tick\w*|went|go(?:es)?|soar\w*|shot|spik\w*|"
    r"doubl\w*|increas\w*|count\w*|turn\w*|became|becomes|chang\w*|flick\w*|fell|fall\w*|drop\w*|sank|sink\w*|"
    r"shr[ai]nk\w*|decreas\w*|crept|creep\w*|leap\w*|leapt|swell\w*|swoll\w*)"
    r"\s+(?:(?:up|down|all\s+the\s+way|straight)\s+)?to\s+(?:a\s+|an\s+)?" + _NUM + r"\b" + _NOT_A_COUNT
)
_PAIR_VERB = (
    r"(?:became|becomes|turned\s+(?:in)?to|turns\s+(?:in)?to|chang(?:ed|es)\s+(?:in)?to|went\s+to|goes\s+to|"
    r"(?:climb|jump|grow|fall|drop|tick|flick)\w*\s+(?:up\s+|down\s+)?to|rose\s+to|rises\s+to|grew\s+to|fell\s+to)"
)
_PAIR_RE = re.compile(r"\b" + _NUM + r"\s+" + _PAIR_VERB + r"\s+(?:a\s+|an\s+)?" + _NUM + r"\b" + _NOT_A_COUNT)
"""Both ends of a narrated change: "the old man's 11 became 12", "her 3 climbed to 4"."""
_FROM_TO_RE = re.compile(r"\bfrom\s+(?:a\s+|an\s+)?" + _NUM + r"\s+to\s+(?:a\s+|an\s+)?" + _NUM + r"\b" + _NOT_A_COUNT)
"""Both ends of a narrated change: "it counted from 3 to 9"."""
_BECAME_DIGIT_RE = re.compile(
    r"\b(?:became|becomes|turned\s+into|turns\s+into)\s+(?:a\s+|an\s+)?(\d{1,6})\b" + _NOT_A_COUNT
)
"""The end of a narrated change written with digits ("The 7 flickered. Became 8.")."""
_APPEAR_RES: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:a|an|the)\s+(?:(?:red|green|gold|golden|blue|new)\s+)?"
        + _NUM
        + r"\s+(?:appear\w*|flicker\w*|blink\w*|flash\w*|bloom\w*|sprang|spring\w*|pop\w*|lit)\b"
    ),
    re.compile(r"(?:^|[.!?…][\"'”’)]*\s+)(?:a|an)\s+(\d{1,6})[.!?…]"),
    re.compile(r"(?:^|[.!?…,][\"'”’)]*\s+)(?:and\s+)?(?:then|now)\s+(?:a\s+|an\s+)?(\d{1,6})[.!?…]"),
)
"""A number that newly appears ("a red 1 flickered above her", a bare "A 2." or "Then 4."): the value shown
after a change."""
_STRONG_STATE_RES: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:a|an)\s+" + _NUM + r"\s+(?:glow\w*|float\w*|blaz\w*|burn\w*|hover\w*|"
        r"shone|shin\w*|hung|hang\w*|rose|sat)\b"
    ),
    re.compile(r"\bborn\s+with\s+(?:a|an|the)\s+" + _NUM + r"\b" + _NOT_A_COUNT),
    re.compile(
        r"\b(?:numbers?|count|digits?|tally|score)\s+(?:of|was|is|at|reads?|read|said|says|showed|shows|"
        r"stayed\s+at|stays\s+at|remained\s+at|remains\s+at|stuck\s+at|froze\s+at|frozen\s+at)\s+"
        r"(?:a\s+|an\s+|only\s+|just\s+)?" + _NUM + r"\b" + _NOT_A_COUNT
    ),
    re.compile(
        r"\b(?:stay\w*|stood|remain\w*|stuck|froze|frozen|held)\s+at\s+(?:a\s+|an\s+)?" + _NUM + r"\b" + _NOT_A_COUNT
    ),
)
_WEAK_STATE_RES: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:read|reads|reading|showed|shows|showing|said|says|blazing|glowing|burning|display\w*)\s+"
        r"(?:a\s+|an\s+|only\s+|just\s+)?" + _NUM + r"\b" + _NOT_A_COUNT
    ),
    re.compile(r"\bas\s+(?:a|an)\s+" + _NUM + r"\b" + _NOT_A_COUNT),
    re.compile(r"\b(?:was|is)\s+(?:a|an)\s+(\d{1,6})\b" + _NOT_A_COUNT),
    re.compile(r"\bthe\s+(\d{1,6})\b" + _NOT_A_COUNT),
)
_NUMBER_CONTEXT_RE = re.compile(r"\b(?:numbers?|digits?|count(?:er)?|tally|score|\d+)\b")
_CLOCK_TIME_RE = re.compile(r"\b\d{1,2}:\d{2}\b")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")

_FIXED_RE = re.compile(
    r"\b(?:never\s+(?:changes?|changed|changing|moves?|moved|moving|rises?|rose|climbs?|climbed|budges?|budged|"
    r"goes\s+up|went\s+up|grows?|grew|falls?|fell|shifts?|shifted|flickers?)|frozen|unchanging|unchanged\s+since|"
    r"fixed|stays?\s+(?:the\s+same|at)|stayed\s+(?:the\s+same|at)|always\s+(?:shows?|reads?|the\s+same))\b"
)
_FIXED_HINT_RE = re.compile(r"\b(?:born|except|only|one|child|special|whose|own)\b")
_UP_RE = re.compile(
    r"\b(?:climb\w*|ris(?:e|es|ing)|rose|grow\w*|grew|taller|bigger|higher|add\w*|increas\w*|up|jump\w*|"
    r"count\w*\s+up|tick\w*\s+up|more|swell\w*|longer|brighter)\b"
)
_DOWN_RE = re.compile(
    r"\b(?:fall\w*|fell|drop\w*|shrink\w*|shrank|decreas\w*|lower\w*|down|dim\w*|fewer|subtract\w*|los(?:e|es|ing)|"
    r"lost|smaller|shorter|less|count\w*\s+down|tick\w*\s+down|fad(?:e|es|ed|ing))\b"
)
_MECHANIC_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "every", "each", "your", "you", "their", "they", "them", "his", "her", "hers", "its",
        "makes", "make", "made", "making", "above", "over", "head", "heads", "person", "people", "everyone",
        "anyone", "someone", "everybody", "town", "this", "that", "with", "for", "from", "into", "when",
        "whenever", "what", "who", "whose", "can", "will", "would", "all", "see", "are", "was", "were", "has",
        "have", "had", "exactly", "hovering", "floats", "float", "appears", "appear", "shows", "show", "visible",
        "except", "never", "only", "keeps", "keep", "leaves", "whole", "undeniable", "one", "here", "there",
        "becomes", "become", "turns", "turn", "gets", "get", "just", "like", "than", "then", "how", "out",
        "but", "not", "any", "some", "everything", "nothing", "since", "matter", "says", "say", "said",
        "tells", "tell", "told", "act", "acts", "front", "before", "after", "read", "reads",
    }
)  # fmt: skip
_STEM_SUFFIXES = ("ing", "ed", "es", "s")


@dataclass(frozen=True)
class LedgerShot:
    """The parts of a shot the ledger reads (works for director drafts and planned scene shots)."""

    beat: str
    narration: str
    description: str
    actor_ids: tuple[str, ...]
    overlays: tuple[OverlaySpec, ...]
    subject_actor_id: str | None = None
    dialogue: tuple[DialogueLine, ...] = ()


@dataclass(frozen=True)
class LedgerNote:
    shot_index: int
    actor_id: str | None
    message: str


@dataclass
class _Entry:
    value: str
    color: str
    refs: list[tuple[int, int]] = field(default_factory=list)
    """Overlay positions showing ``value`` since the last change event (the first may be that event)."""


@dataclass(frozen=True)
class _Stated:
    start: str | None
    end: str | None
    explicit: bool
    """True when a name next to the number, or an overlay already showing it, attributed it (not a guess)."""
    reached: bool = False
    """True when ``start`` is itself a value shown after a change in this shot ("A 2. ... A 3."), so the
    value before the shot is the last one shown, not ``start``."""


# ---------------------------------------------------------------------------
# Small value helpers
# ---------------------------------------------------------------------------


def is_value_overlay(overlay: OverlaySpec) -> bool:
    return OverlayKind(overlay.kind) in VALUE_KINDS and overlay.actor_id is not None and bool(overlay.text.strip())


def _changing(overlay: OverlaySpec) -> bool:
    return OverlayAnimation(overlay.animation) in CHANGING_OVERLAY_ANIMATIONS and bool(overlay.end_text)


def _numeric(text: str | None) -> int | None:
    if not text:
        return None
    match = re.search(r"(\d+)\s*$", text.strip())
    return int(match.group(1)) if match else None


def _channel(overlay: OverlaySpec) -> str:
    return "number" if _numeric(overlay.text) is not None else "text"


def _word_value(token: str) -> str:
    return token if token.isdigit() else str(NUMBER_WORDS[token])


def _with_number(template: str, number: str) -> str:
    """Put ``number`` in place of the trailing digits of ``template`` ("x9", "4" -> "x7", "7")."""
    match = re.search(r"(\d+)\s*$", template.strip())
    if not match:
        return number
    result = template.strip()[: match.start()] + number
    return result if len(result) <= 12 else number


def _same_color(left: str, right: str) -> bool:
    return left.lower() == right.lower()


def _stem(word: str) -> str:
    word = word.lower().replace("’", "'").removesuffix("'s").removesuffix("'")
    for suffix in _STEM_SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


# ---------------------------------------------------------------------------
# Story-level facts: rule direction, fixed protagonist number, mechanic words
# ---------------------------------------------------------------------------


def rule_direction(story: StorySpec) -> str:
    """'up', 'down' or 'any': which way the story's rule lets a count move.

    Only sentences about a count (a number word, digits, "number", "count"...) are read, so a rule
    like "whoever speaks loses their voice" does not make every number count down.
    """
    sentences = _sentences(_CLOCK_TIME_RE.sub(" ", f"{story.beats.rule} {story.premise}".lower()))
    counted = [s for s in sentences if _NUMBER_CONTEXT_RE.search(s) or set(tokenize_words(s)) & set(NUMBER_WORDS)]
    text = " ".join(counted)
    up, down = bool(_UP_RE.search(text)), bool(_DOWN_RE.search(text))
    if up and not down:
        return "up"
    if down and not up:
        return "down"
    return "any"


def _sentences(text: str) -> list[str]:
    return [part for part in _SENTENCE_SPLIT_RE.split(text.replace("’", "'")) if part.strip()]


def _bare_words(text: str) -> set[str]:
    """Lowercase words with possessives stripped ("Mira's" -> "mira")."""
    return {word.lower().removesuffix("'s").removesuffix("'") for word in tokenize_words(text.replace("’", "'"))}


def _name_words(character: CharacterSpec) -> set[str]:
    """Name tokens including titles ("mayor"), for attributing a stated number to a character."""
    tokens = {token.lower() for token in tokenize_words(character.name) if len(token) >= 3}
    titles = {token for token in tokens if token in NAME_TITLE_WORDS and token not in {"the", "old", "young"}}
    return character_name_tokens(character) | titles


def protagonist_number_is_fixed(story: StorySpec) -> bool:
    """True when the story says the protagonist's number/sign never changes."""
    protagonist = story.character(story.protagonist_id)
    if _FIXED_RE.search(protagonist.description.lower()):
        return True
    tokens = character_name_tokens(protagonist)
    others = set().union(*(character_name_tokens(c) for c in story.characters if c.id != protagonist.id))
    for text in (story.premise, story.logline, story.beats.hook, story.beats.rule, story.beats.setup):
        for sentence in _sentences(text.lower()):
            if not _FIXED_RE.search(sentence):
                continue
            words = _bare_words(sentence)
            if words & tokens:
                return True
            if not words & others and _FIXED_HINT_RE.search(sentence):
                return True
    return False


def mechanic_terms(story: StorySpec) -> set[str]:
    """Stems of the words that name the rule's mechanic ("lie", "number", "glow", "shadow")."""
    terms = {"number", "digit", "count", "tally", "score"}
    for word in tokenize_words(story.beats.rule.lower()):
        stem = _stem(word)
        if len(stem) >= 3 and word not in _MECHANIC_STOPWORDS and stem not in _MECHANIC_STOPWORDS:
            if word in NUMBER_WORDS or word.isdigit():
                continue
            terms.add(stem)
    return terms


# ---------------------------------------------------------------------------
# Numbers stated in the narration
# ---------------------------------------------------------------------------


def _pair_ends(text: str) -> dict[int, int]:
    """End position -> start position for every narrated "N became M" / "from N to M" change."""
    return {match.start(2): match.start(1) for pattern in (_PAIR_RE, _FROM_TO_RE) for match in pattern.finditer(text)}


def _matches(text: str, context: bool) -> list[tuple[int, str, bool]]:
    """(position, value, is_end) for each number the text states as an overlay value."""
    found: dict[int, tuple[int, str, bool]] = {}
    for pattern in (_PAIR_RE, _FROM_TO_RE):
        for match in pattern.finditer(text):
            found[match.start(1)] = (match.start(1), _word_value(match.group(1)), False)
            found[match.start(2)] = (match.start(2), _word_value(match.group(2)), True)
    for match in _BECAME_DIGIT_RE.finditer(text):
        found.setdefault(match.start(1), (match.start(1), match.group(1), True))
    for pattern in _APPEAR_RES:
        for match in pattern.finditer(text):
            found.setdefault(match.start(1), (match.start(1), _word_value(match.group(1)), True))
    for match in _CHANGE_TO_RE.finditer(text):
        found[match.start(1)] = (match.start(1), _word_value(match.group(1)), True)
    patterns = _STRONG_STATE_RES + (_WEAK_STATE_RES if context else ())
    for pattern in patterns:
        for match in pattern.finditer(text):
            found.setdefault(match.start(1), (match.start(1), _word_value(match.group(1)), False))
    return [found[key] for key in sorted(found)]


_ROLE_ID_SKIP: frozenset[str] = frozenset({"the", "old", "young", "little", "big", "a", "an", "of", "my"})


def _role_words(character: CharacterSpec) -> set[str]:
    """Role words from a role-style id ("the_old_man" -> {"man"}), since narration names people by role."""
    parts = [part for part in character.id.lower().split("_") if part]
    if len(parts) < 2:
        return set()
    return {part for part in parts[-1:] if len(part) >= 3 and part not in _ROLE_ID_SKIP}


PERSON_NOUNS: frozenset[str] = frozenset(
    {
        "child", "girl", "boy", "kid", "baby", "woman", "man", "mother", "father", "mom", "dad", "mama", "papa",
        "sister", "brother", "daughter", "son", "aunt", "uncle", "grandmother", "grandfather", "grandma", "grandpa",
        "widow", "widower", "wife", "husband", "friend", "neighbor", "neighbour", "stranger", "baker", "butcher",
        "teacher", "keeper", "mayor", "priest", "doctor", "nurse", "shopkeeper", "merchant", "farmer", "guard",
        "smith", "blacksmith", "fisherman", "miller", "tailor", "judge", "sheriff", "constable", "soldier",
        "king", "queen", "prince", "princess", "maid", "servant", "elder", "lady", "gentleman", "clerk",
    }
)  # fmt: skip
"""Nouns for people: a number possessed by one of these ("a baker's 3") belongs to that person."""
_POSSESSOR_RE = re.compile(r"([a-z][a-z\-]*)'s?\s+(?:(?:red|green|gold|golden|blue|glowing|own|new|old)\s+)?$")


def _description_role(character: CharacterSpec) -> str | None:
    """The first person-noun in a character's description ("A quiet child who..." -> "child")."""
    for word in tokenize_words(character.description.lower()):
        if word in PERSON_NOUNS:
            return word
    return None


def possessor_owner(text: str, position: int, story: StorySpec) -> tuple[bool, str | None]:
    """(possessed, owner id) for a number at ``position``: "the old man's 11" -> (True, the old man's id).

    ``possessed`` is True when a person-noun or a cast name owns the number; the owner is None
    when that person is not in the cast (a passing "baker"), so the value is nobody's overlay.
    """
    match = _POSSESSOR_RE.search(text[:position])
    if match is None:
        return False, None
    word = match.group(1)
    for character in story.characters:
        if word in _name_words(character) or word in _role_words(character):
            return True, character.id
    if word not in PERSON_NOUNS:
        return False, None
    owners = [character.id for character in story.characters if _description_role(character) == word]
    return True, owners[0] if len(owners) == 1 else None


def _mentions(text: str, story: StorySpec) -> list[tuple[int, str]]:
    """(position, character id) of every character name (or role-id word) mention in ``text``."""
    words = {character.id: _name_words(character) | _role_words(character) for character in story.characters}
    result: list[tuple[int, str]] = []
    for match in re.finditer(r"[a-z][a-z'\-]*", text):
        token = match.group(0).removesuffix("'s").removesuffix("'")
        for character_id, names in words.items():
            if token in names:
                result.append((match.start(), character_id))
    return result


def stated_values(story: StorySpec, shots: Sequence[LedgerShot], index: int) -> dict[str, _Stated]:
    """Numbers the shot's narration states for characters in the shot, keyed by actor id."""
    shot = shots[index]
    text = shot.narration.lower().replace("’", "'")
    if not text:
        return {}
    window = " ".join(item.narration.lower() for item in shots[max(0, index - STATED_CONTEXT_SHOTS) : index + 1])
    matches = _matches(text, bool(_NUMBER_CONTEXT_RE.search(window)))
    if not matches:
        return {}
    mentions = [(position, actor) for position, actor in _mentions(text, story) if actor in shot.actor_ids]
    showing = [overlay for overlay in shot.overlays if is_value_overlay(overlay) and _channel(overlay) == "number"]
    with_numbers = list(dict.fromkeys(overlay.actor_id for overlay in showing if overlay.actor_id))
    collected: dict[str, dict[str, object]] = {}
    pairs = _pair_ends(text)
    pair_starts = set(pairs.values())
    decided: dict[int, tuple[str, bool] | None] = {}
    for position, value, is_end in matches:
        if position in pairs and pairs[position] in decided:
            # The end of "N became M" belongs to whoever owns N.
            owner_decision = decided[pairs[position]]
            if owner_decision is None:
                continue
            paired_actor, paired_explicit = owner_decision
            slot = collected.setdefault(paired_actor, {"start": None, "end": None, "explicit": False})
            slot["end"] = value
            slot["explicit"] = bool(slot["explicit"]) or paired_explicit
            continue
        decided[position] = None
        holders = [
            overlay.actor_id
            for overlay in showing
            if _numeric(overlay.text) == int(value) or _numeric(overlay.end_text) == int(value)
        ]
        explicit = False
        actor: str | None = None
        possessed, owner = possessor_owner(text, position, story)
        if possessed:
            if owner is None or owner not in shot.actor_ids:
                continue
            actor, explicit = owner, True
        elif mentions:
            actor = min(mentions, key=lambda item: abs(item[0] - position))[1]
            explicit = True
        if holders and actor not in holders and not possessed:
            actor, explicit = holders[0], True
        if actor is None:
            if len(with_numbers) == 1:
                actor = with_numbers[0]
            elif shot.subject_actor_id in with_numbers:
                actor = shot.subject_actor_id
            elif len(shot.actor_ids) == 1:
                actor = shot.actor_ids[0]
        if actor is None:
            continue
        decided[position] = (actor, explicit)
        slot = collected.setdefault(actor, {"start": None, "end": None, "explicit": False})
        if position in pair_starts:
            if slot["start"] is None:
                slot["start"] = value
        elif is_end:
            if slot["start"] is None and slot["end"] is not None:
                # Two shown values in one shot ("a seven flickered, then grew to forty"): the first is the start.
                slot["start"] = slot["end"]
                slot["reached"] = True
            slot["end"] = value
        elif slot["start"] is None and slot["end"] is None:
            slot["start"] = value
        else:
            slot["end"] = value
        slot["explicit"] = bool(slot["explicit"]) or explicit
    return {
        actor: _Stated(
            start=slot["start"] if isinstance(slot["start"], str) else None,
            end=slot["end"] if isinstance(slot["end"], str) else None,
            explicit=bool(slot["explicit"]),
            reached=bool(slot.get("reached")),
        )
        for actor, slot in collected.items()
    }


def _story_stated_value(story: StorySpec) -> str | None:
    """A number the story's own summary gives the protagonist ("Mira's number appeared as a 7")."""
    tokens = character_name_tokens(story.character(story.protagonist_id))
    for text in (story.beats.rule, story.beats.setup, story.beats.hook, story.premise):
        for sentence in _sentences(text.lower()):
            if not _bare_words(sentence) & tokens:
                continue
            matches = [item for item in _matches(sentence, bool(_NUMBER_CONTEXT_RE.search(sentence))) if not item[2]]
            if matches:
                return matches[0][1]
    return None


def narration_describes_number(shot: LedgerShot) -> bool:
    """The narration explicitly talks about a shown number (never thin these shots)."""
    text = shot.narration.lower().replace("’", "'")
    if not text:
        return False
    if _NUMBER_CONTEXT_RE.search(text) or narration_mentions_number_change(shot.narration):
        return True
    if _matches(text, False):
        return True
    words = set(tokenize_words(text))
    for overlay in shot.overlays:
        if not is_value_overlay(overlay):
            continue
        for value in (overlay.text, overlay.end_text):
            if not value:
                continue
            number = _numeric(value)
            if value.strip().lower() in words or (number is not None and _WORD_FOR_NUMBER.get(number) in words):
                return True
    return False


# ---------------------------------------------------------------------------
# Ledger pass
# ---------------------------------------------------------------------------


def _change_animation(start: str, end: str) -> OverlayAnimation:
    return (
        OverlayAnimation.COUNT_UP
        if _numeric(start) is not None and _numeric(end) is not None
        else (OverlayAnimation.GLITCH)
    )


def _direction_allows(direction: str, start: str, end: str) -> bool:
    first, last = _numeric(start), _numeric(end)
    if first is None or last is None or direction == "any":
        return True
    return last > first if direction == "up" else last < first


def _step(direction: str, start: str) -> str | None:
    number = _numeric(start)
    if number is None:
        return None
    if direction == "down":
        return _with_number(start, str(max(0, number - 1))) if number > 0 else None
    return _with_number(start, str(number + 1))


class _Ledger:
    def __init__(self, story: StorySpec, shots: Sequence[LedgerShot]) -> None:
        self.story = story
        self.shots = shots
        self.overlays: list[list[OverlaySpec]] = [list(shot.overlays) for shot in shots]
        self.notes: list[LedgerNote] = []
        self.entries: dict[tuple[str, str], _Entry] = {}
        self.direction = rule_direction(story)
        self.protagonist = story.protagonist_id
        self.fixed = protagonist_number_is_fixed(story)
        self.locks: dict[str, tuple[str, str]] = {}
        self.stated = [stated_values(story, shots, index) for index in range(len(shots))]
        if self.fixed:
            self._find_locks()

    # -- fixed protagonist number -----------------------------------------------------------

    def _find_locks(self) -> None:
        """The protagonist's fixed value per channel: narration-stated first, else first shown."""
        stated_number: str | None = None
        stated_color: str | None = None
        first: OverlaySpec | None = None
        for index, shot in enumerate(self.shots):
            if shot.beat in NUMBER_FREEZE_BEATS:
                break
            stated = self.stated[index].get(self.protagonist)
            shown = None if stated is None else stated.start or stated.end
            if stated_number is None and stated is not None and stated.explicit and shown is not None:
                stated_number, stated_color = shown, narration_color(shot.narration)
            for overlay in shot.overlays:
                if not is_value_overlay(overlay) or overlay.actor_id != self.protagonist:
                    continue
                if _channel(overlay) == "number" and first is None:
                    first = overlay
                if _channel(overlay) == "text" and "text" not in self.locks:
                    self.locks["text"] = (overlay.text, overlay.color)
        if first is None:
            return
        number = stated_number or _story_stated_value(self.story)
        value = _with_number(first.text, number) if number is not None else first.text
        self.locks["number"] = (value, first.color if stated_color is None else stated_color)

    # -- bookkeeping ------------------------------------------------------------------------

    def _note(self, index: int, actor_id: str | None, message: str) -> None:
        self.notes.append(LedgerNote(index, actor_id, message))

    def _set(self, index: int, position: int, **update: object) -> OverlaySpec:
        current = self.overlays[index][position]
        changed = {key: value for key, value in update.items() if getattr(current, key) != value}
        if changed:
            current = current.model_copy(update=changed)
            self.overlays[index][position] = current
        return current

    def _back_propagate(self, key: tuple[str, str], value: str, index: int) -> None:
        """Rewrite earlier overlays (since the last change event) to the value the narration states."""
        entry = self.entries[key]
        for shot_index, position in entry.refs:
            overlay = self.overlays[shot_index][position]
            if _changing(overlay):
                if overlay.text == value:
                    self._set(shot_index, position, end_text=None, animation=OverlayAnimation.STEADY)
                else:
                    self._set(shot_index, position, end_text=value, animation=_change_animation(overlay.text, value))
            else:
                self._set(shot_index, position, text=value)
            self._note(
                shot_index,
                key[0],
                f"shot {shot_index + 1}: {key[0]}'s number now shows {value!r}, as shot {index + 1}'s narration states",
            )
        entry.value = value

    # -- main walk --------------------------------------------------------------------------

    def run(self) -> tuple[list[list[OverlaySpec]], list[LedgerNote]]:
        twist = False
        for index, shot in enumerate(self.shots):
            if not twist and shot.beat in NUMBER_FREEZE_BEATS:
                twist = True
                for channel, (value, color) in self.locks.items():
                    key = (self.protagonist, channel)
                    entry = self.entries.get(key)
                    if entry is None:
                        self.entries[key] = _Entry(value, color)
                    else:
                        entry.value, entry.color = value, color
            handled: set[str] = set()
            for position in range(len(self.overlays[index])):
                overlay = self.overlays[index][position]
                if not is_value_overlay(overlay) or overlay.actor_id is None:
                    continue
                actor = overlay.actor_id
                channel = _channel(overlay)
                stated = self.stated[index].get(actor) if channel == "number" and actor not in handled else None
                if channel == "number":
                    handled.add(actor)
                if actor == self.protagonist and channel in self.locks and not twist:
                    self._apply_lock(index, position, channel, stated)
                else:
                    self._apply_entry(index, position, channel, stated, twist)
            self._add_stated(index, handled, twist)
        self._drop_transferred_number()
        return self.overlays, self.notes

    def _drop_transferred_number(self) -> None:
        """A twist that reveals the protagonist's fixed number was someone else's all along.

        Once a twist/ending shot shows that exact number (same text and color) above another
        character, the number belongs to them: later shots stop showing it above the protagonist
        (a steady overlay, not a change), unless that shot's narration states it for her again.
        """
        lock = self.locks.get("number")
        if lock is None:
            return
        value, color = lock
        moved_at: int | None = None
        for index, shot in enumerate(self.shots):
            if moved_at is None:
                if shot.beat in NUMBER_FREEZE_BEATS and any(
                    is_value_overlay(overlay)
                    and overlay.actor_id not in (None, self.protagonist)
                    and overlay.text == value
                    and _same_color(overlay.color, color)
                    for overlay in self.overlays[index]
                ):
                    moved_at = index
                continue
            stated = self.stated[index].get(self.protagonist)
            if stated is not None and stated.explicit and value in (stated.start, stated.end):
                continue
            kept = [
                overlay
                for overlay in self.overlays[index]
                if not (
                    is_value_overlay(overlay)
                    and overlay.actor_id == self.protagonist
                    and overlay.text == value
                    and not _changing(overlay)
                )
            ]
            if len(kept) != len(self.overlays[index]):
                self.overlays[index] = kept
                self._note(
                    index,
                    self.protagonist,
                    f"shot {index + 1}: removed the protagonist's {value!r}; the twist showed it belonged to another",
                )

    def _apply_lock(self, index: int, position: int, channel: str, stated: _Stated | None) -> None:
        value, color = self.locks[channel]
        overlay = self.overlays[index][position]
        if stated is not None and stated.explicit and stated.start not in (None, value):
            self._note(
                index,
                self.protagonist,
                f"shot {index + 1}: the narration gives the protagonist {stated.start!r}, "
                f"but her number never changes ({value!r})",
            )
        animation = OverlayAnimation.STEADY if _changing(overlay) else overlay.animation
        if overlay.text != value or overlay.end_text is not None or not _same_color(overlay.color, color):
            self._set(index, position, text=value, end_text=None, color=color, animation=animation)
            self._note(index, self.protagonist, f"shot {index + 1}: kept the protagonist's fixed number at {value!r}")

    def _reached_from(self, value: str, stated: _Stated) -> bool:
        """A stated start the shot itself reaches ("A 2. ... A 3.") continues from ``value`` under the rule.

        Only a value exactly one rule step past the last shown one counts as reached in this shot; any
        other stated start ("a seven flickered, then grew to forty") corrects the earlier overlays instead.
        """
        if not stated.reached or stated.start is None:
            return False
        return _step(self.direction, value) == _with_number(value, stated.start)

    def _anchored_change(self, key: tuple[str, str], entry: _Entry, wanted: str) -> bool:
        """The current value was itself stated by earlier narration, so a new stated value is a change to it.

        "A 13 flickered red." ... "The 14 glowed.": the 14 is where this shot's count must end, not a
        correction that rewrites the earlier 13 (which its own narration states). Only moves the rule allows.
        """
        if not _direction_allows(self.direction, entry.value, wanted):
            return False
        for shot_index, _position in entry.refs:
            stated = self.stated[shot_index].get(key[0])
            if stated is None or not stated.explicit:
                continue
            values = {_with_number(entry.value, value) for value in (stated.start, stated.end) if value is not None}
            if entry.value in values:
                return True
        return False

    def _apply_entry(self, index: int, position: int, channel: str, stated: _Stated | None, twist: bool) -> None:
        overlay = self.overlays[index][position]
        actor = overlay.actor_id or ""
        key = (actor, channel)
        entry = self.entries.get(key)
        shot = self.shots[index]
        changing = _changing(overlay)
        start = overlay.text
        end = overlay.end_text if changing else None
        if stated is not None and not stated.explicit and entry is not None:
            stated = None
        stated_end = _with_number(overlay.text, stated.end) if stated is not None and stated.end else None
        if stated is not None and stated.start is not None:
            wanted = _with_number(overlay.text, stated.start)
            if (
                entry is not None
                and entry.value != wanted
                and (twist or self._reached_from(entry.value, stated) or self._anchored_change(key, entry, wanted))
            ):
                start, stated_end = entry.value, stated_end or wanted
            elif entry is not None and entry.value != wanted:
                self._back_propagate(key, wanted, index)
                start = wanted
            else:
                start = wanted
        elif entry is not None and start != entry.value:
            if changing and stated_end is not None and stated_end == entry.value and not twist:
                # The narration demands this change ("climbs to 7") but 7 was already shown:
                # the earlier overlays were wrong, so they take this change's start value.
                self._back_propagate(key, start, index)
            elif changing:
                start = entry.value
            elif narration_mentions_number_change(shot.narration):
                start, end = entry.value, overlay.text
            else:
                start = entry.value
        if stated_end is not None:
            end = stated_end
        elif end is not None and not _direction_allows(self.direction, start, end) and not twist:
            end = _step(self.direction, start)
        if (
            entry is None
            and changing
            and end is not None
            and end == start
            and stated is not None
            and stated.start is None
            and _numeric(end) is not None
        ):
            # A first appearance the narration announces ("a red 1 flickered above her") on an overlay the
            # director animated: count into the stated value from the one before it under the rule.
            previous = _step("up" if self.direction == "down" else "down", end)
            if previous is not None:
                start = previous
        if end is not None and end == start:
            end = None
        color = overlay.color
        if entry is not None and not _same_color(color, entry.color):
            named = narration_color(shot.narration)
            if not (named and _same_color(named, color)) and not (twist and end is not None):
                color = entry.color
        animation = overlay.animation
        if end is not None:
            if not changing:
                animation = _change_animation(start, end)
        elif changing:
            animation = OverlayAnimation.STEADY
        before = (overlay.text, overlay.end_text, overlay.color.lower(), overlay.animation)
        updated = self._set(index, position, text=start, end_text=end, color=color, animation=animation)
        if (updated.text, updated.end_text, updated.color.lower(), updated.animation) != before:
            shown = f"{start}->{end}" if end is not None else start
            self._note(
                index, actor, f"shot {index + 1}: {actor}'s {channel} overlay set to {shown!r} to match the ledger"
            )
        value = end if end is not None else start
        if entry is None or end is not None:
            self.entries[key] = _Entry(value, color, [(index, position)])
        else:
            entry.color = color
            entry.refs.append((index, position))

    def _add_stated(self, index: int, handled: set[str], twist: bool) -> None:
        """Show a number the narration states for a character in the shot who has no overlay."""
        shot = self.shots[index]
        for actor, stated in self.stated[index].items():
            if actor in handled or actor not in shot.actor_ids or not stated.explicit:
                continue
            if len(self.overlays[index]) >= MAX_OVERLAYS_PER_SHOT:
                return
            key = (actor, "number")
            entry = self.entries.get(key)
            locked = actor == self.protagonist and "number" in self.locks and not twist
            if locked:
                value, color = self.locks["number"]
                if stated.start not in (None, value) or stated.end is not None:
                    continue
                start, end = value, None
            else:
                start = stated.start or (entry.value if entry is not None else None)
                end = stated.end
                if start is None:
                    start, end = end, None
                if start is None:
                    continue
                reached = entry is not None and (
                    self._reached_from(entry.value, stated)
                    or (stated.start is not None and self._anchored_change(key, entry, stated.start))
                )
                if (
                    entry is not None
                    and stated.start is not None
                    and entry.value != stated.start
                    and not twist
                    and not reached
                ):
                    self._back_propagate(key, stated.start, index)
                elif entry is not None and stated.start is not None and entry.value != stated.start:
                    start, end = entry.value, stated.end or stated.start
                color = entry.color if entry is not None else narration_color(shot.narration) or DEFAULT_LEDGER_COLOR
            if end == start:
                end = None
            overlay = OverlaySpec(
                kind=OverlayKind.FLOATING_NUMBER,
                actor_id=actor,
                text=start,
                end_text=end,
                color=color,
                animation=_change_animation(start, end) if end is not None else OverlayAnimation.STEADY,
            )
            self.overlays[index].append(overlay)
            position = len(self.overlays[index]) - 1
            shown = f"{start}->{end}" if end is not None else start
            self._note(index, actor, f"shot {index + 1}: showed {actor}'s number {shown!r}, which the narration states")
            if not locked:
                value = end if end is not None else start
                if entry is None or end is not None:
                    self.entries[key] = _Entry(value, color, [(index, position)])
                else:
                    entry.refs.append((index, position))


def reconcile_overlays(
    story: StorySpec, shots: Sequence[LedgerShot]
) -> tuple[list[list[OverlaySpec]], list[LedgerNote]]:
    """Make every character's overlay values consistent across shots. Pure and idempotent."""
    return _Ledger(story, shots).run()


# ---------------------------------------------------------------------------
# Thinning
# ---------------------------------------------------------------------------


def references_mechanic(shot: LedgerShot, terms: set[str]) -> bool:
    if narration_describes_number(shot):
        return True
    text = " ".join([shot.narration, shot.description, *(line.text for line in shot.dialogue)])
    stems = {_stem(word) for word in tokenize_words(text)}
    return any(stem.startswith(term) for stem in stems for term in terms)


def thin_overlays(
    story: StorySpec, shots: Sequence[LedgerShot], max_fraction: float = MAX_OVERLAY_SHOT_FRACTION
) -> tuple[list[list[OverlaySpec]], list[LedgerNote]]:
    """Keep value overlays only where the mechanic matters; drop ambient ones down to ``max_fraction``.

    Never removed: change events (count_up/glitch), overlays in shots whose narration explicitly
    talks about the number, rule-beat overlays, the protagonist's number on twist/ending shots,
    and shatter and shadow_double overlays. Ambient numbers in shots that do not touch the mechanic
    always go. While the share of shots carrying any overlay is above ``max_fraction``, shots on
    ordinary beats lose overlays kept only because the shot mentions the rule (repeats first), then plain
    emphasis (icons, glows, sparkles), but only when that empties the shot.
    """
    terms = mechanic_terms(story)
    protagonist = story.protagonist_id
    result: list[list[OverlaySpec]] = [list(shot.overlays) for shot in shots]
    notes: list[LedgerNote] = []
    optional: list[int] = []
    for index, shot in enumerate(shots):
        explicit = narration_describes_number(shot)
        mechanic = explicit or references_mechanic(shot, terms)
        stated = stated_values(story, shots, index)
        named = {actor for _, actor in _mentions(shot.narration.lower(), story)}
        kept: list[OverlaySpec] = []
        dropped: list[str] = []
        shot_optional = False
        for overlay in result[index]:
            if not is_value_overlay(overlay) or _changing(overlay):
                kept.append(overlay)
                continue
            actor = overlay.actor_id
            focus = actor in named or actor in stated or actor == protagonist or actor == shot.subject_actor_id
            sole = sum(is_value_overlay(item) for item in result[index]) == 1
            required = shot.beat == "rule" or (actor == protagonist and shot.beat in NUMBER_FREEZE_BEATS)
            if required or (explicit and (focus or sole)):
                kept.append(overlay)
            elif mechanic and focus:
                kept.append(overlay)
                shot_optional = True
            else:
                dropped.append(f"{actor}:{overlay.text}")
        if dropped:
            notes.append(LedgerNote(index, None, f"shot {index + 1}: dropped ambient overlays {', '.join(dropped)}"))
        result[index] = kept
        if shot_optional and not explicit and shot.beat != "rule":
            optional.append(index)
    total = len(shots)
    if not total:
        return result, notes

    def share() -> float:
        return sum(bool(overlays) for overlays in result) / total

    def redundant(index: int) -> bool:
        if index == 0:
            return False
        previous = {(o.actor_id, o.text) for o in result[index - 1] if is_value_overlay(o)}
        return any((o.actor_id, o.text) in previous for o in result[index] if is_value_overlay(o))

    def removable(index: int) -> list[OverlaySpec]:
        """Overlays the share cap may remove: keyword-only numbers and plain emphasis on ordinary beats."""
        shot = shots[index]
        if shot.beat in KEY_BEATS or narration_describes_number(shot):
            return []
        return [
            o
            for o in result[index]
            if (index in optional and is_value_overlay(o) and not _changing(o)) or OverlayKind(o.kind) in EMPHASIS_KINDS
        ]

    candidates = sorted(
        (index for index in range(total) if result[index] and len(removable(index)) == len(result[index])),
        key=lambda index: (index not in optional, not redundant(index), -index),
    )
    for index in candidates:
        if share() <= max_fraction:
            break
        dropping = removable(index)
        if not dropping or len(dropping) != len(result[index]):
            continue
        result[index] = []
        labels = ", ".join(f"{o.actor_id}:{o.text or OverlayKind(o.kind).value}" for o in dropping)
        notes.append(LedgerNote(index, None, f"shot {index + 1}: dropped overlays {labels} to keep them sparse"))
    return result, notes


# ---------------------------------------------------------------------------
# Change timing against the timed captions
# ---------------------------------------------------------------------------

CHANGE_CAPTION_LEAD_S = 0.08
"""A change lands this long before the caption naming its end value appears."""
MIN_VALUE_HOLD_FRACTION = 0.12
"""The start value stays readable for at least this share of the shot before an early change."""
DEFAULT_SWAP_POSITION = {OverlayAnimation.COUNT_UP: 0.72, OverlayAnimation.GLITCH: 0.5}
"""Where the renderer puts the last value swap inside the overlay window when ``change_at`` is unset."""


def _number_tokens(text: str) -> list[int]:
    values: list[int] = []
    for token in re.findall(r"\d+|[a-z]+", text.lower()):
        if token.isdigit():
            values.append(int(token))
        elif token in NUMBER_WORDS:
            values.append(NUMBER_WORDS[token])
    return values


def caption_change_deadline(overlay: OverlaySpec, segments: Sequence[CaptionSegment]) -> float | None:
    """Seconds into the shot by which ``overlay`` must show its end value, from the first caption naming it.

    When that caption also names the start value or an intermediate count ("each night. 10. 11. 12."), the
    count plays while the caption is up, so the deadline is the caption's end; otherwise ("the dark. The 14
    glowed.") the end value must already be on screen when the caption appears.
    """
    end = _numeric(overlay.end_text)
    if end is None:
        return None
    start = _numeric(overlay.text)
    for segment in segments:
        values = _number_tokens(segment.text)
        if end not in values:
            continue
        before = values[: values.index(end)]
        counting = False
        if start is not None:
            low, high = min(start, end), max(start, end)
            counting = any(value == start or low < value < high for value in before)
        return segment.end_s if counting else segment.start_s
    return None


def align_change_timing(shot: ShotSpec) -> ShotSpec:
    """Move a count_up / glitch earlier when a caption names its end value before the default swap.

    Sets ``change_at`` (shot fraction of the last swap) and, if needed, starts the overlay earlier so the
    starting value is still readable. Pure and idempotent; shots without such a caption are returned as is.
    """
    duration = max(shot.duration_s, 1e-3)
    segments = shot.captions.segments
    overlays: list[OverlaySpec] = []
    changed = False
    for overlay in shot.overlays:
        updated = overlay
        swap_position = DEFAULT_SWAP_POSITION.get(OverlayAnimation(overlay.animation))
        if is_value_overlay(overlay) and _changing(overlay) and swap_position is not None:
            deadline = caption_change_deadline(overlay, segments)
            span = overlay.end_fraction - overlay.start_fraction
            default_swap = overlay.start_fraction + swap_position * span
            change_at: float | None = None
            start_fraction = overlay.start_fraction
            if deadline is not None:
                wanted = max(0.0, (deadline - CHANGE_CAPTION_LEAD_S) / duration)
                if wanted < default_swap - 1e-6:
                    start_fraction = min(start_fraction, max(0.0, wanted - MIN_VALUE_HOLD_FRACTION))
                    change_at = round(min(max(wanted, start_fraction + 0.04), 1.0), 4)
                    start_fraction = round(start_fraction, 4)
            if change_at != overlay.change_at or start_fraction != overlay.start_fraction:
                updated = overlay.model_copy(update={"change_at": change_at, "start_fraction": start_fraction})
                changed = True
        overlays.append(updated)
    if not changed:
        return shot
    return shot.model_copy(update={"overlays": overlays})


def align_scene_change_timing(scene: SceneSpec) -> SceneSpec:
    """:func:`align_change_timing` for every shot (run after the captions are word-timed)."""
    shots = [align_change_timing(shot) for shot in scene.shots]
    if all(new is old for new, old in zip(shots, scene.shots, strict=True)):
        return scene
    return scene.model_copy(update={"shots": shots})


def overlay_shot_fraction(overlays_per_shot: Sequence[Sequence[OverlaySpec]]) -> float:
    if not overlays_per_shot:
        return 0.0
    return sum(bool(overlays) for overlays in overlays_per_shot) / len(overlays_per_shot)


__all__ = [
    "DEFAULT_LEDGER_COLOR",
    "MAX_OVERLAY_SHOT_FRACTION",
    "LedgerNote",
    "LedgerShot",
    "align_change_timing",
    "align_scene_change_timing",
    "caption_change_deadline",
    "is_value_overlay",
    "mechanic_terms",
    "narration_describes_number",
    "overlay_shot_fraction",
    "protagonist_number_is_fixed",
    "reconcile_overlays",
    "references_mechanic",
    "rule_direction",
    "stated_values",
    "thin_overlays",
]
