"""Storyteller stage: premise -> finished narration, critiqued and rewritten (STORYREVISOR.md).

The storyteller is the first language-model stage. Its system prompt carries the STORYREVISOR.md
directive; it returns continuous narration plus internal development notes (concepts, ending
design, causal chain, critique, revisions) that are saved to the run directory and never narrated.

After each draft the narrative critique loop (STORYREVISOR.md Phase 6/7) runs:

1. deterministic story checks (``story_checks``): the exact "In this" opening, the duration-scaled
   word band, banned empty retention phrases, banned predictable final lines and a comforting
   ending are errors; familiar trope markers, generic hook adjectives, invented place names and
   name overuse are warnings fed to the editor;
2. one story-editor call (``run_story_editor``) that returns ``pass`` or ``revise`` with concrete
   issues keyed to the STORYREVISOR checks.

A ``revise`` verdict or any deterministic error sends the draft back to the storyteller with the
feedback (a rewrite), at most ``MAX_REWRITE_ROUNDS`` times. The best round (fewest deterministic
errors, then an editor pass, then fewest editor errors, then the latest) is kept.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field

from storyforge.agents.drafts import (
    EditorVerdict,
    StoryDevelopment,
    StoryEditorOutput,
    StorytellerOutput,
)
from storyforge.agents.prompts import PROMPT_VERSION, mood_contract, render_template
from storyforge.models.enums import Severity, StoryMood
from storyforge.models.reports import ModelCallRecord
from storyforge.models.specs import (
    MAX_DURATION_S,
    MIN_DURATION_S,
    count_words,
    preferred_word_range,
    word_target,
    word_target_range,
)
from storyforge.pipeline.validation import invented_place_names, narration_sentences, proper_name_counts
from storyforge.providers.base import LLMProvider, ProviderError
from storyforge.tone import is_uplifting, resolve_story_mood, tone_contract, uplifting_phrases

logger = logging.getLogger(__name__)

STORYTELLER_TEMPERATURE = 0.9
STORYTELLER_MAX_TOKENS = 16000
STORY_EDITOR_TEMPERATURE = 0.3
STORY_EDITOR_MAX_TOKENS = 6000
MAX_REWRITE_ROUNDS = 2
"""Rewrites after the first draft (so at most 1 + 2 storyteller calls and as many editor calls)."""
MAX_STORY_NAME_USES = 3
"""Uses of one character name above which the storyteller is warned (STORYREVISOR.md VII)."""
CLOSING_SENTENCES = 2
"""How many final sentences the ending checks read."""

OPENING = "In this "
_FRAGMENT_RE = re.compile(r"^In this\s*[:.!?…;—–-]")
MIN_OPENING_SENTENCE_WORDS = 4

# Codes whose failure makes a story unusable even after the rewrite rounds: the "In this" opening is
# an invariant (STORYREVISOR.md XIII). Other errors left after the last rewrite (for example a word
# count just outside the band) keep the best draft and become a run warning; runtime is checked again
# by QA, where a duration mismatch is only a warning.
HARD_CHECK_CODES: frozenset[str] = frozenset({"missing_in_this_opening", "in_this_fragment"})

EMPTY_RETENTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("But what happened next was even worse", re.compile(r"\bwhat happened next was (?:even )?worse\b")),
    (
        "Little did they know",
        re.compile(r"\blittle did (?:they|he|she|we|i|you|anyone|anybody|nobody|the \w+) know\b"),
    ),
    ("Everything was about to change", re.compile(r"\beverything (?:was|is) about to change\b")),
    (
        "Nothing could prepare them for what came next",
        re.compile(
            r"\bnothing could (?:have )?prepared? (?:them|him|her|us|me|you|anyone) for what (?:came|comes) next\b"
        ),
    ),
)

PREDICTABLE_ENDING_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("And they were never seen again", re.compile(r"\b(?:they|he|she|it|we|i) (?:was|were) never seen again\b")),
    ("But the nightmare had only begun", re.compile(r"\bthe nightmare (?:had |has )?only (?:just )?begun\b")),
    (
        "Some say the screams can still be heard",
        re.compile(r"\bsome say (?:the|her|his|their|its) (?:screams?|cries|voices?) (?:can|could) still be heard\b"),
    ),
    (
        "realized they were already dead",
        re.compile(
            r"\breali[sz]ed (?:that )?(?:he|she|they|i|we|you)"
            r"(?: (?:was|were|had been|had already been)|'d been|'d already been)(?: already)? dead\b"
        ),
    ),
    ("the real monster was ...", re.compile(r"\bthe real monsters? (?:was|were|is|are|had been|had always been)\b")),
)

TROPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "a phone call from a future self",
        re.compile(
            r"\bfuture sel(?:f|ves)\b|\bcall(?:ed|s|ing)? from (?:the future|(?:his|her|their|my|your) future)\b"
        ),
    ),
    (
        "dead all along",
        re.compile(r"\b(?:dead|a ghost|ghosts) all along\b|\b(?:had been|was|were) dead the whole time\b"),
    ),
    (
        "a mirror reflection moving on its own",
        re.compile(
            r"\breflection\b[^.!?]{0,60}\b(?:mov(?:ed|es|ing)|blink(?:ed|s)?|smil(?:ed|es)|wav(?:ed|es)|"
            r"turn(?:ed|s)|stepp?(?:ed|s)|lagg?(?:ed|s)|did not|didn't)\b"
        ),
    ),
    (
        "something at exactly 3:00 AM",
        re.compile(r"\b3(?::00)?\s*a\.?m\b|\b(?:3|three) (?:o'clock )?(?:in the morning|a\.?m\b)"),
    ),
    (
        "a voice saying the character's name",
        re.compile(
            r"\bvoice\b[^.!?]{0,60}\b(?:said|says|saying|called|calls|whisper(?:ed|s)|spoke)\b[^.!?]{0,30}\bname\b"
        ),
    ),
    (
        "an old photograph of someone who should not exist",
        re.compile(
            r"\b(?:photograph|photo|picture)\b[^.!?]{0,80}\b(?:shouldn't|should not|couldn't|could not|"
            r"impossible|before (?:he|she|they|i) (?:was|were) born|a hundred years|century)\b"
        ),
    ),
    (
        "a simulation or dream reveal",
        re.compile(
            r"\bsimulation\b|\b(?:it was all|all of it was|it had all been|everything was|was only|was just) "
            r"(?:just |only )?(?:a |an )?(?:dream|nightmare)\b"
        ),
    ),
    (
        "the narrator was the monster",
        re.compile(r"\b(?:i|the narrator) (?:was|am|had been|had always been) the (?:monster|killer|ghost|thing)\b"),
    ),
    (
        "a time loop",
        re.compile(
            r"\btime loop\b|\bthe same day (?:again|over and over|repeat\w*)\b|\b(?:relive|relived|reliving) the\b"
        ),
    ),
)

GENERIC_HOOK_ADJECTIVES_RE = re.compile(r"\b(creepy|terrifying|strange|mysterious)\b", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


class StoryDraft(BaseModel):
    """One storyteller draft: the narration the rest of the pipeline adapts, plus internal notes."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=80)
    mood: StoryMood
    narration: str = Field(min_length=1, max_length=4000)
    word_count: int = Field(ge=0, description="Counted with storyforge.models.specs.count_words.")
    reported_word_count: int = Field(0, ge=0, description="The count the storyteller reported.")
    development: StoryDevelopment


class StoryCheckIssue(BaseModel):
    """A deterministic story-check finding."""

    model_config = ConfigDict(extra="forbid")

    code: str
    severity: Severity
    message: str

    def line(self) -> str:
        return f"[{self.severity.value}] {self.code}: {self.message}"


class StoryRound(BaseModel):
    """One storyteller draft with its deterministic checks and the editor's critique."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    draft: StoryDraft
    checks: list[StoryCheckIssue] = Field(default_factory=list)
    editor: StoryEditorOutput | None = None

    def deterministic_errors(self) -> list[StoryCheckIssue]:
        return [issue for issue in self.checks if issue.severity in (Severity.ERROR, Severity.CRITICAL)]

    def editor_errors(self) -> int:
        if self.editor is None:
            return 0
        return sum(issue.severity in (Severity.ERROR, Severity.CRITICAL) for issue in self.editor.issues)

    def editor_passed(self) -> bool:
        return self.editor is not None and self.editor.verdict == EditorVerdict.PASS

    def accepted(self) -> bool:
        return not self.deterministic_errors() and self.editor_passed()

    def hard_errors(self) -> list[StoryCheckIssue]:
        return [issue for issue in self.deterministic_errors() if issue.code in HARD_CHECK_CODES]

    def rank(self) -> tuple[int, int, int, int, int]:
        """Sort key: no hard (opening) errors first, then fewer deterministic errors, then an editor pass, then
        fewer editor errors, then later rounds. A usable round always beats one that would fail the run."""
        return (
            len(self.hard_errors()),
            len(self.deterministic_errors()),
            0 if self.editor_passed() else 1,
            self.editor_errors(),
            -self.index,
        )


class StoryDevelopmentResult(BaseModel):
    """Outcome of the storyteller stage (persisted as ``state/storyteller.json``)."""

    model_config = ConfigDict(extra="forbid")

    final: StoryDraft
    selected_round: int = Field(ge=0)
    rounds: list[StoryRound]
    storyteller_calls: list[ModelCallRecord] = Field(default_factory=list)
    editor_calls: list[ModelCallRecord] = Field(default_factory=list)

    @property
    def selected(self) -> StoryRound:
        return self.rounds[self.selected_round]

    def calls(self) -> list[ModelCallRecord]:
        """Every model call in the order it was made (storyteller, editor, storyteller, ...)."""
        ordered: list[ModelCallRecord] = []
        for index in range(max(len(self.storyteller_calls), len(self.editor_calls))):
            if index < len(self.storyteller_calls):
                ordered.append(self.storyteller_calls[index])
            if index < len(self.editor_calls):
                ordered.append(self.editor_calls[index])
        return ordered

    def summary(self) -> dict[str, object]:
        """Compact facts for the manifest, metrics and progress events."""
        selected = self.selected
        return {
            "storyteller_rounds": len(self.rounds),
            "rewrite_rounds": max(0, len(self.rounds) - 1),
            "selected_round": self.selected_round,
            "editor_verdicts": [item.editor.verdict.value if item.editor else "none" for item in self.rounds],
            "final_word_count": self.final.word_count,
            "accepted": selected.accepted(),
            "remaining_errors": [issue.code for issue in selected.deterministic_errors()],
            "warnings": [issue.code for issue in selected.checks if issue.severity == Severity.WARNING],
        }


# ---------------------------------------------------------------------------
# Deterministic story checks
# ---------------------------------------------------------------------------


def _normalized(text: str) -> str:
    """Lowercase words separated by single spaces (punctuation-tolerant phrase matching)."""
    lowered = text.lower().replace("’", "'").replace("‘", "'")
    return " ".join(re.sub(r"[^a-z0-9':]+", " ", lowered).split())


def first_sentence(narration: str) -> str:
    sentences = narration_sentences(narration)
    return sentences[0] if sentences else ""


def closing_text(narration: str, sentences: int = CLOSING_SENTENCES) -> str:
    return " ".join(narration_sentences(narration)[-sentences:])


def opening_problems(narration: str) -> list[StoryCheckIssue]:
    """The exact, case-sensitive "In this" opening as a complete sentence (STORYREVISOR.md II)."""
    text = " ".join(narration.split())
    sentence = first_sentence(text)
    if _FRAGMENT_RE.match(text):
        return [
            StoryCheckIssue(
                code="in_this_fragment",
                severity=Severity.ERROR,
                message=f'The opening "{sentence}" is a standalone "In this" fragment; write one complete, natural '
                'sentence that begins "In this" and states the central rule.',
            )
        ]
    if not text.startswith(OPENING):
        hint = ' (it is case-sensitive: capital "I", then "this")' if text.lower().startswith("in this") else ""
        start = " ".join(text.split()[:4])
        return [
            StoryCheckIssue(
                code="missing_in_this_opening",
                severity=Severity.ERROR,
                message=f'The narration must begin with the exact words "In this"{hint}; it begins "{start}".',
            )
        ]
    if count_words(sentence) < MIN_OPENING_SENTENCE_WORDS:
        return [
            StoryCheckIssue(
                code="in_this_fragment",
                severity=Severity.ERROR,
                message=f'The opening "{sentence}" is a fragment; write one complete, natural sentence that begins '
                '"In this" and states the central rule.',
            )
        ]
    return []


def word_count_problems(narration: str, duration_s: float) -> list[StoryCheckIssue]:
    words = count_words(narration)
    word_min, word_max = word_target_range(duration_s)
    if word_min <= words <= word_max:
        return []
    pref_min, pref_max = preferred_word_range(duration_s)
    direction = "Shorten" if words > word_max else "Lengthen"
    return [
        StoryCheckIssue(
            code="word_count",
            severity=Severity.ERROR,
            message=f"The narration has {words} words; {word_min}-{word_max} are allowed for {duration_s:g} s "
            f"(prefer {pref_min}-{pref_max}). {direction} it without padding or cutting the causal chain.",
        )
    ]


def banned_phrase_problems(narration: str) -> list[StoryCheckIssue]:
    issues: list[StoryCheckIssue] = []
    normalized = _normalized(narration)
    for label, pattern in EMPTY_RETENTION_PATTERNS:
        if pattern.search(normalized):
            issues.append(
                StoryCheckIssue(
                    code="empty_retention_phrase",
                    severity=Severity.ERROR,
                    message=f'"{label}" is an empty retention trick; replace it with an actual story development.',
                )
            )
    closing = _normalized(closing_text(narration))
    for label, pattern in PREDICTABLE_ENDING_PATTERNS:
        if pattern.search(closing):
            issues.append(
                StoryCheckIssue(
                    code="predictable_final_line",
                    severity=Severity.ERROR,
                    message=f'The ending uses the stock line "{label}"; the last sentence must earn its impact '
                    "with a concrete consequence of this story.",
                )
            )
    return issues


def comforting_ending_problems(narration: str, mood: StoryMood | None) -> list[StoryCheckIssue]:
    """Darkness rule (REVISE2 / STORYREVISOR.md VIII): no comfort at the end unless the user asked for uplift."""
    if mood is not None and is_uplifting(mood):
        return []
    phrases = uplifting_phrases(closing_text(narration))
    if not phrases:
        return []
    return [
        StoryCheckIssue(
            code="comforting_ending",
            severity=Severity.ERROR,
            message=f"The closing lines read as comforting ({', '.join(repr(phrase) for phrase in phrases)}); the "
            "ending must leave a devastating, tragic or disturbing outcome, not an uplifting resolution.",
        )
    ]


def trope_warnings(narration: str) -> list[StoryCheckIssue]:
    lowered = " ".join(narration.lower().replace("’", "'").split())
    return [
        StoryCheckIssue(
            code="familiar_trope",
            severity=Severity.WARNING,
            message=f"The story uses a familiar trope ({label}); keep it only with an exceptionally original "
            "mechanism, a meaningful conflict and an unexpected payoff.",
        )
        for label, pattern in TROPE_PATTERNS
        if pattern.search(lowered)
    ]


def style_warnings(narration: str) -> list[StoryCheckIssue]:
    issues: list[StoryCheckIssue] = []
    adjectives = sorted({match.lower() for match in GENERIC_HOOK_ADJECTIVES_RE.findall(first_sentence(narration))})
    if adjectives:
        issues.append(
            StoryCheckIssue(
                code="generic_hook_adjective",
                severity=Severity.WARNING,
                message=f"The first sentence leans on generic adjectives ({', '.join(adjectives)}) instead of a "
                "specific, interesting idea.",
            )
        )
    for phrase in invented_place_names(narration):
        issues.append(
            StoryCheckIssue(
                code="invented_place_name",
                severity=Severity.WARNING,
                message=f"{phrase!r} looks like an invented place name; use a generic place ('the town', "
                "'the river', 'the school').",
            )
        )
    for name, count in sorted(proper_name_counts(narration).items()):
        if count > MAX_STORY_NAME_USES:
            issues.append(
                StoryCheckIssue(
                    code="name_overuse",
                    severity=Severity.WARNING,
                    message=f"The narration uses the name {name} {count} times; refer to people by role ('the "
                    f"mother', 'the clerk') and keep a name to at most {MAX_STORY_NAME_USES} uses.",
                )
            )
    return issues


def story_checks(narration: str, *, duration_s: float, mood: StoryMood | None) -> list[StoryCheckIssue]:
    """Every deterministic story check, errors first. ``mood`` is the final story mood."""
    issues = [
        *opening_problems(narration),
        *word_count_problems(narration, duration_s),
        *banned_phrase_problems(narration),
        *comforting_ending_problems(narration, mood),
        *trope_warnings(narration),
        *style_warnings(narration),
    ]
    return sorted(issues, key=lambda issue: 0 if issue.severity in (Severity.ERROR, Severity.CRITICAL) else 1)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


def build_storyteller_prompts(
    *, prompt: str, duration_s: float, mood: StoryMood | None, feedback: str = ""
) -> tuple[str, str]:
    word_min, word_max = word_target_range(duration_s)
    pref_min, pref_max = preferred_word_range(duration_s)
    mood_instruction, moods = mood_contract(prompt, mood)
    system_prompt = render_template(f"storyteller.system.{PROMPT_VERSION}")
    user_prompt = render_template(
        f"storyteller.user.{PROMPT_VERSION}",
        premise=" ".join(prompt.split()),
        duration_s=f"{duration_s:g}",
        word_min=word_min,
        word_max=word_max,
        pref_min=pref_min,
        pref_max=pref_max,
        word_target=word_target(duration_s),
        mood_instruction=mood_instruction,
        moods=", ".join(item.value for item in moods),
        feedback=feedback,
    )
    return system_prompt, user_prompt


def rewrite_feedback(round_: StoryRound) -> str:
    """The <rewrite> block for the next storyteller call: previous draft plus every finding."""
    lines = [issue.line() for issue in round_.checks]
    if round_.editor is not None:
        for issue in round_.editor.issues:
            suggestion = f" Fix: {issue.suggestion.strip()}" if issue.suggestion.strip() else ""
            lines.append(f"[{issue.severity.value}] {issue.check.value}: {issue.message.strip()}{suggestion}")
        if round_.editor.summary.strip():
            lines.append(f"Editor summary: {round_.editor.summary.strip()}")
    if not lines:
        lines.append("The editor asked for a stronger revision.")
    return render_template(
        f"storyteller.rewrite.{PROMPT_VERSION}",
        title=round_.draft.title,
        narration=round_.draft.narration,
        issues="\n".join(f"- {line}" for line in lines),
    )


def build_story_editor_prompts(
    *, prompt: str, draft: StoryDraft, duration_s: float, checks: list[StoryCheckIssue]
) -> tuple[str, str]:
    word_min, word_max = word_target_range(duration_s)
    pref_min, pref_max = preferred_word_range(duration_s)
    findings = "\n".join(f"- {issue.line()}" for issue in checks) if checks else "none"
    system_prompt = render_template(f"story_editor.system.{PROMPT_VERSION}")
    user_prompt = render_template(
        f"story_editor.user.{PROMPT_VERSION}",
        premise=" ".join(prompt.split()),
        duration_s=f"{duration_s:g}",
        word_min=word_min,
        word_max=word_max,
        pref_min=pref_min,
        pref_max=pref_max,
        word_count=draft.word_count,
        tone_contract=tone_contract(draft.mood),
        title=draft.title,
        narration=draft.narration,
        findings=findings,
    )
    return system_prompt, user_prompt


# ---------------------------------------------------------------------------
# Model calls
# ---------------------------------------------------------------------------


def draft_from_output(output: StorytellerOutput, *, prompt: str, mood: StoryMood | None) -> StoryDraft:
    """Normalize whitespace, recount words and apply the tone rules to the storyteller's mood choice."""
    final_mood, coerced = resolve_story_mood(requested=mood, drafted=output.mood, premise=prompt)
    if coerced:
        logger.info("storyteller mood: %s", coerced)
    narration = " ".join(output.narration.split())
    return StoryDraft(
        title=" ".join(output.title.split())[:80] or "Untitled",
        mood=final_mood,
        narration=narration,
        word_count=count_words(narration),
        reported_word_count=output.word_count,
        development=output.development,
    )


def run_storyteller(
    provider: LLMProvider,
    *,
    prompt: str,
    duration_s: float,
    seed: int,
    mood: StoryMood | None = None,
    feedback: str = "",
) -> tuple[StoryDraft, ModelCallRecord]:
    """One storyteller call (a first draft, or a rewrite when ``feedback`` carries a <rewrite> block)."""
    system_prompt, user_prompt = build_storyteller_prompts(
        prompt=prompt, duration_s=duration_s, mood=mood, feedback=feedback
    )
    result = provider.generate_structured(
        stage="storyteller",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        output_model=StorytellerOutput,
        seed=seed,
        temperature=STORYTELLER_TEMPERATURE,
        max_tokens=STORYTELLER_MAX_TOKENS,
    )
    return draft_from_output(result.value, prompt=prompt, mood=mood), result.call


def run_story_editor(
    provider: LLMProvider,
    *,
    prompt: str,
    draft: StoryDraft,
    duration_s: float,
    checks: list[StoryCheckIssue],
    seed: int,
) -> tuple[StoryEditorOutput, ModelCallRecord]:
    """One story-editor critique call. Error-severity issues always mean ``revise``."""
    system_prompt, user_prompt = build_story_editor_prompts(
        prompt=prompt, draft=draft, duration_s=duration_s, checks=checks
    )
    result = provider.generate_structured(
        stage="story_editor",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        output_model=StoryEditorOutput,
        seed=seed,
        temperature=STORY_EDITOR_TEMPERATURE,
        max_tokens=STORY_EDITOR_MAX_TOKENS,
    )
    output = result.value
    if output.verdict == EditorVerdict.PASS and any(
        issue.severity in (Severity.ERROR, Severity.CRITICAL) for issue in output.issues
    ):
        output = output.model_copy(update={"verdict": EditorVerdict.REVISE})
    return output, result.call


ProgressCallback = Callable[[str, float], None]


def develop_story(
    provider: LLMProvider,
    *,
    prompt: str,
    duration_s: float,
    seed: int,
    mood: StoryMood | None = None,
    max_rewrites: int = MAX_REWRITE_ROUNDS,
    on_progress: ProgressCallback | None = None,
) -> StoryDevelopmentResult:
    """Storyteller draft -> deterministic checks + editor critique -> rewrite (at most ``max_rewrites``)."""
    if not MIN_DURATION_S <= duration_s <= MAX_DURATION_S:
        raise ValueError(f"duration must be within {MIN_DURATION_S}-{MAX_DURATION_S} seconds, got {duration_s}")
    if len(prompt.strip()) < 3:
        raise ValueError("the premise prompt is too short")
    total_rounds = 1 + max(0, max_rewrites)
    rounds: list[StoryRound] = []
    storyteller_calls: list[ModelCallRecord] = []
    editor_calls: list[ModelCallRecord] = []
    feedback = ""

    def progress(message: str, done: float) -> None:
        if on_progress is not None:
            on_progress(message, max(0.0, min(1.0, done / total_rounds)))

    for index in range(total_rounds):
        label = "draft" if index == 0 else f"rewrite {index}"
        progress(f"round {index + 1}: storyteller {label}", index)
        draft, call = run_storyteller(
            provider, prompt=prompt, duration_s=duration_s, seed=seed + index, mood=mood, feedback=feedback
        )
        storyteller_calls.append(call)
        checks = story_checks(draft.narration, duration_s=duration_s, mood=draft.mood)
        errors = [issue.code for issue in checks if issue.severity in (Severity.ERROR, Severity.CRITICAL)]
        progress(
            f"round {index + 1}: '{draft.title}', {draft.word_count} words, "
            f"{len(errors)} check error(s){': ' + ', '.join(errors) if errors else ''}; editor reviewing",
            index + 0.5,
        )
        editor, editor_call = run_story_editor(
            provider, prompt=prompt, draft=draft, duration_s=duration_s, checks=checks, seed=seed + index
        )
        editor_calls.append(editor_call)
        round_ = StoryRound(index=index, draft=draft, checks=checks, editor=editor)
        rounds.append(round_)
        issue_codes = ", ".join(issue.check.value for issue in editor.issues) or "no issues"
        progress(f"round {index + 1}: editor verdict {editor.verdict.value} ({issue_codes})", index + 1)
        if round_.accepted():
            break
        logger.info(
            "storyteller round %d needs a rewrite: %s",
            index + 1,
            "; ".join([issue.line() for issue in round_.deterministic_errors()] + [f"editor {editor.verdict.value}"]),
        )
        feedback = rewrite_feedback(round_)
    best = min(rounds, key=lambda item: item.rank())
    hard = best.hard_errors()
    if hard:
        raise ProviderError(
            "storyteller could not produce a valid story: " + "; ".join(issue.message for issue in hard)
        )
    return StoryDevelopmentResult(
        final=best.draft,
        selected_round=best.index,
        rounds=rounds,
        storyteller_calls=storyteller_calls,
        editor_calls=editor_calls,
    )


__all__ = [
    "HARD_CHECK_CODES",
    "MAX_REWRITE_ROUNDS",
    "OPENING",
    "StoryCheckIssue",
    "StoryDevelopmentResult",
    "StoryDraft",
    "StoryRound",
    "build_story_editor_prompts",
    "build_storyteller_prompts",
    "develop_story",
    "rewrite_feedback",
    "run_story_editor",
    "run_storyteller",
    "story_checks",
]
