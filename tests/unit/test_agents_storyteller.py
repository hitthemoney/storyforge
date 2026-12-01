"""Storyteller stage (STORYREVISOR.md): deterministic story checks, the editor rewrite loop and prompts."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel

from storyforge.agents.drafts import StoryDevelopment, StoryEditorOutput, StorytellerOutput
from storyforge.agents.prompts import PROMPT_TEMPLATES, STORYTELLER_SYSTEM_V1, template_hashes
from storyforge.agents.storyteller import (
    HARD_CHECK_CODES,
    MAX_REWRITE_ROUNDS,
    build_story_editor_prompts,
    build_storyteller_prompts,
    develop_story,
    run_story_editor,
    run_storyteller,
    story_checks,
)
from storyforge.models.enums import Severity, StoryMood
from storyforge.models.reports import ModelCallRecord
from storyforge.models.specs import count_words, preferred_word_range, word_target_range
from storyforge.providers.base import LLMProvider, ProviderError, StructuredResult
from storyforge.providers.fixture import FixtureProvider

PROMPT = "In this town, every lie appears as a number above your head"


@pytest.fixture(scope="module")
def good_narration() -> str:
    draft, _ = run_storyteller(FixtureProvider(), prompt=PROMPT, duration_s=120, seed=5)
    return draft.narration


def _codes(narration: str, duration: float = 120, mood: StoryMood | None = StoryMood.EERIE) -> dict[str, Severity]:
    return {issue.code: issue.severity for issue in story_checks(narration, duration_s=duration, mood=mood)}


def _replace_ending(narration: str, line: str) -> str:
    """Swap the final sentence for ``line`` (keeps the word count roughly the same)."""
    head = narration.rsplit(". ", 1)[0]
    return f"{head}. {line}"


# ---------------------------------------------------------------------------
# Deterministic checks
# ---------------------------------------------------------------------------


def test_fixture_story_passes_every_check(good_narration: str) -> None:
    assert story_checks(good_narration, duration_s=120, mood=StoryMood.EERIE) == []


@pytest.mark.parametrize(
    ("opening", "code"),
    [
        ("in this town, every lie appears as a number above your head.", "missing_in_this_opening"),
        ("Once, in this town, every lie appeared as a number above your head.", "missing_in_this_opening"),
        ("IN THIS town, every lie appears as a number above your head.", "missing_in_this_opening"),
        ("In this: a town where every lie appears as a number.", "in_this_fragment"),
        ("In this. A town where every lie appears as a number.", "in_this_fragment"),
    ],
)
def test_opening_must_be_the_exact_in_this_sentence(good_narration: str, opening: str, code: str) -> None:
    rest = good_narration.split(". ", 1)[1]
    codes = _codes(f"{opening} {rest}")
    assert codes.get(code) == Severity.ERROR
    assert code in HARD_CHECK_CODES


@pytest.mark.parametrize("duration", [90, 120, 150])
def test_word_band_scales_with_duration(good_narration: str, duration: int) -> None:
    low, high = word_target_range(duration)
    assert (low, high) == (round(duration * 280 / 120), round(duration * 360 / 120))
    assert preferred_word_range(duration) == (round(duration * 300 / 120), round(duration * 350 / 120))
    words = good_narration.split()
    too_long = " ".join(words + ["and the town waited."] * ((high - len(words)) // 4 + 2))
    too_short = " ".join(words[: low - 5]) + "."
    assert count_words(too_long) > high and count_words(too_short) < low
    assert _codes(too_long, duration).get("word_count") == Severity.ERROR
    assert _codes(too_short, duration).get("word_count") == Severity.ERROR
    in_band = " ".join(words[: (low + high) // 2]) if len(words) >= (low + high) // 2 else None
    if in_band is not None:
        assert "word_count" not in _codes(in_band + ".", duration)


@pytest.mark.parametrize(
    "phrase",
    [
        "But what happened next was even worse.",
        "LITTLE DID THEY KNOW, the bridge was rotten.",
        "Little did the mayor know...",
        "Everything was about to change!",
        "Nothing could prepare them for what came next.",
        "Nothing could have prepared her for what came next.",
    ],
)
def test_empty_retention_phrases_are_errors(good_narration: str, phrase: str) -> None:
    first, rest = good_narration.split(". ", 1)
    assert _codes(f"{first}. {phrase} {rest}").get("empty_retention_phrase") == Severity.ERROR


@pytest.mark.parametrize(
    "line",
    [
        "And they were never seen again.",
        "But the nightmare had only begun.",
        "Some say the screams can still be heard.",
        "And that's when he realized he was already dead.",
        "That was when she realized she had been already dead.",
        "Only then had he realized he'd been dead.",
        "Because the real monster was him.",
    ],
)
def test_predictable_final_lines_are_errors(good_narration: str, line: str) -> None:
    assert _codes(_replace_ending(good_narration, line)).get("predictable_final_line") == Severity.ERROR


def test_comforting_ending_is_an_error_unless_the_user_chose_uplift(good_narration: str) -> None:
    comforting = _replace_ending(good_narration, "She smiled, and at last everything was okay.")
    assert _codes(comforting).get("comforting_ending") == Severity.ERROR
    assert _codes(comforting, mood=None).get("comforting_ending") == Severity.ERROR
    assert "comforting_ending" not in _codes(comforting, mood=StoryMood.HEARTWARMING)
    # Negated comfort ("no hope") is not comfort.
    assert "comforting_ending" not in _codes(_replace_ending(good_narration, "There was no hope left in town."))


@pytest.mark.parametrize(
    "sentence",
    [
        "Her phone rang, and her future self begged her to stay home.",
        "The keeper had been dead all along.",
        "Her reflection smiled before she did.",
        "Every night at 3:00 AM the bell rang by itself.",
        "It always happened at 3 AM.",
        "It was 3 in the morning when the bell rang.",
        "A voice in the dark whispered her name.",
        "An old photograph showed the keeper, a hundred years before she was born.",
        "None of it was real; the town was a simulation.",
        "It was all a dream.",
        "I was the monster all along.",
        "She woke up on the same day again, trapped in a time loop.",
    ],
)
def test_familiar_tropes_are_warnings_not_errors(good_narration: str, sentence: str) -> None:
    first, rest = good_narration.split(". ", 1)
    issues = story_checks(f"{first}. {sentence} {rest}", duration_s=120, mood=StoryMood.EERIE)
    tropes = [issue for issue in issues if issue.code == "familiar_trope"]
    assert tropes and all(issue.severity == Severity.WARNING for issue in tropes)


def test_style_warnings(good_narration: str) -> None:
    rest = good_narration.split(". ", 1)[1]
    generic = f"In this strange, creepy town, every lie appears as a number above your head. {rest}"
    assert _codes(generic).get("generic_hook_adjective") == Severity.WARNING
    assert "generic_hook_adjective" not in _codes(f"{good_narration} The strange part was the silence.")

    place = good_narration.replace("the clock tower", "the Ravenwood Tower", 1)
    assert place != good_narration
    assert _codes(place).get("invented_place_name") == Severity.WARNING

    named = good_narration.replace("the child", "Juno")
    assert _codes(named).get("name_overuse") == Severity.WARNING
    assert "name_overuse" not in _codes(good_narration)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


def test_storyteller_prompt_carries_the_storyrevisor_directive() -> None:
    for heading in (
        "# I. FUNDAMENTAL CREATIVE PHILOSOPHY",
        '# II. THE MANDATORY "IN THIS..." OPENING',
        "# III. STORY DESIGN",
        "# IV. NARRATIVE RETENTION AND PACING",
        "# V. TWISTS AND REVELATIONS",
        "# VI. EMOTIONAL AND THEMATIC DEPTH",
        "# VII. STYLE AND LANGUAGE",
        "# VIII. DARKNESS AND ENDINGS",
        "# IX. WORLD LOGIC AND CONTINUITY",
        "# X. ORIGINALITY AND VARIATION",
        "# XI. INTERNAL STORY DEVELOPMENT PROCESS",
        "# XII. OUTPUT CONTRACT",
        "# XIII. PRIORITY ORDER",
    ):
        assert heading in STORYTELLER_SYSTEM_V1, heading
    for phrase in ("A twist is a storytelling tool, not an obligation.", "This is encouraged but not mandatory."):
        assert phrase in STORYTELLER_SYSTEM_V1
    hashes = template_hashes()
    for name in ("storyteller.system.v1", "storyteller.user.v1", "story_editor.system.v1", "story_editor.user.v1"):
        assert name in PROMPT_TEMPLATES and len(hashes[name]) == 64


def test_storyteller_user_prompt_has_band_mood_and_feedback() -> None:
    _, user_prompt = build_storyteller_prompts(prompt=PROMPT, duration_s=90, mood=None, feedback="<rewrite>x</rewrite>")
    assert f"<premise>\n{PROMPT}\n</premise>" in user_prompt
    assert "between 210 and 270 words" in user_prompt
    assert "eerie" in user_prompt and "heartwarming" not in user_prompt.split("Allowed moods:")[1]
    assert user_prompt.rstrip().endswith("<rewrite>x</rewrite>")
    _, chosen = build_storyteller_prompts(prompt=PROMPT, duration_s=120, mood=StoryMood.HEARTWARMING)
    assert "Allowed moods: heartwarming" in chosen


def test_editor_prompt_lists_checks_and_findings(good_narration: str) -> None:
    draft, _ = run_storyteller(FixtureProvider(), prompt=PROMPT, duration_s=120, seed=5)
    checks = story_checks(good_narration + " Little did they know.", duration_s=120, mood=draft.mood)
    system_prompt, user_prompt = build_story_editor_prompts(prompt=PROMPT, draft=draft, duration_s=120, checks=checks)
    for code in (
        "hook_strength",
        "familiar_trope",
        "protagonist_agency",
        "slow_start",
        "repetition",
        "causal_gaps",
        "rule_consistency",
        "unfair_withholding",
        "obvious_twist",
        "ending_earned",
        "plot_holes",
        "padding",
        "comforting_ending",
    ):
        assert code in system_prompt, code
    assert "empty_retention_phrase" in user_prompt
    assert f"<story_narration>\n{draft.narration}\n</story_narration>" in user_prompt


# ---------------------------------------------------------------------------
# Rewrite loop
# ---------------------------------------------------------------------------


class ScriptedProvider(LLMProvider):
    """Returns queued outputs per stage and records every user prompt."""

    name = "scripted"

    def __init__(self, storyteller: list[Any], editor: list[Any]) -> None:
        super().__init__("scripted/model")
        self.queues = {"storyteller": list(storyteller), "story_editor": list(editor)}
        self.calls: list[tuple[str, str]] = []

    def generate_structured(
        self, *, stage, system_prompt, user_prompt, output_model, seed, temperature=0.7, max_tokens=8000
    ):
        self.calls.append((stage, user_prompt))
        item = self.queues[stage].pop(0)
        data = item.model_dump(mode="json") if isinstance(item, BaseModel) else item
        record = ModelCallRecord(stage=stage, provider=self.name, model=self.model, total_tokens=10)
        return StructuredResult(value=output_model.model_validate(data), call=record)

    def ping(self) -> ModelCallRecord:
        return ModelCallRecord(stage="ping", provider=self.name, model=self.model)


_DEVELOPMENT = StoryDevelopment(
    concepts=["one", "two", "three", "four", "five"],
    selected="three",
    ending_design="The bridge falls empty.",
    causal_chain=[
        "Premise",
        "Problem",
        "Decision",
        "Consequence",
        "Complication",
        "Discovery",
        "Irreversible choice",
        "Outcome",
    ],
    critique=["Too slow."],
    revisions=["Faster."],
)


def _story(narration: str, title: str = "The Count") -> StorytellerOutput:
    return StorytellerOutput(
        development=_DEVELOPMENT, title=title, mood=StoryMood.EERIE, narration=narration, word_count=0
    )


def _verdict(verdict: str, issues: list[dict[str, str]] | None = None) -> StoryEditorOutput:
    return StoryEditorOutput.model_validate({"verdict": verdict, "issues": issues or [], "summary": verdict})


def test_bad_story_is_rewritten_with_feedback(good_narration: str) -> None:
    bad = "Once upon a time " + good_narration
    provider = ScriptedProvider(
        storyteller=[_story(bad, "First"), _story(good_narration, "Second")],
        editor=[
            _verdict(
                "revise",
                [{"check": "slow_start", "severity": "error", "message": "Too slow.", "suggestion": "Cut it."}],
            ),
            _verdict("pass"),
        ],
    )
    result = develop_story(provider, prompt=PROMPT, duration_s=120, seed=1)
    assert [stage for stage, _ in provider.calls] == ["storyteller", "story_editor", "storyteller", "story_editor"]
    assert result.final.title == "Second" and result.selected_round == 1
    rewrite_prompt = provider.calls[2][1]
    assert "<rewrite>" in rewrite_prompt and "<previous_draft>" in rewrite_prompt
    assert "missing_in_this_opening" in rewrite_prompt and "slow_start: Too slow. Fix: Cut it." in rewrite_prompt
    summary = result.summary()
    assert summary["storyteller_rounds"] == 2 and summary["rewrite_rounds"] == 1
    assert summary["editor_verdicts"] == ["revise", "pass"] and summary["accepted"] is True
    assert summary["final_word_count"] == count_words(good_narration)
    assert [call.stage for call in result.calls()] == ["storyteller", "story_editor"] * 2


def test_rewrites_stop_after_two_rounds_and_keep_the_best(good_narration: str) -> None:
    padded = good_narration + " Little did they know."
    worse = "In this town. " + good_narration + " Everything was about to change."
    provider = ScriptedProvider(
        storyteller=[_story(worse, "Worst"), _story(good_narration, "Best"), _story(padded, "Middle")],
        editor=[_verdict("revise"), _verdict("revise"), _verdict("revise")],
    )
    result = develop_story(provider, prompt=PROMPT, duration_s=120, seed=1)
    assert len(result.rounds) == 1 + MAX_REWRITE_ROUNDS
    assert sum(stage == "storyteller" for stage, _ in provider.calls) == 3
    assert result.final.title == "Best" and result.selected_round == 1
    assert result.summary()["accepted"] is False


def test_editor_pass_with_errors_counts_as_revise(good_narration: str) -> None:
    provider = ScriptedProvider(
        storyteller=[],
        editor=[_verdict("pass", [{"check": "plot_holes", "severity": "error", "message": "The ladder."}])],
    )
    draft, _ = run_storyteller(FixtureProvider(), prompt=PROMPT, duration_s=120, seed=5)
    output, _ = run_story_editor(provider, prompt=PROMPT, draft=draft, duration_s=120, checks=[], seed=1)
    assert output.verdict.value == "revise"


def test_missing_opening_after_every_rewrite_fails(good_narration: str) -> None:
    bad = "Once upon a time " + good_narration
    provider = ScriptedProvider(storyteller=[_story(bad)] * 3, editor=[_verdict("pass")] * 3)
    with pytest.raises(ProviderError, match="In this"):
        develop_story(provider, prompt=PROMPT, duration_s=120, seed=1)


def test_usable_round_beats_a_later_round_with_a_broken_opening(good_narration: str) -> None:
    soft = good_narration + " Little did they know."
    broken = "Once " + good_narration
    provider = ScriptedProvider(
        storyteller=[_story(soft, "Soft"), _story(broken, "Broken"), _story(broken, "Broken")],
        editor=[_verdict("revise")] * 3,
    )
    result = develop_story(provider, prompt=PROMPT, duration_s=120, seed=1)
    assert result.selected_round == 0 and result.final.title == "Soft"
    assert result.selected.hard_errors() == []


def test_word_count_miss_is_kept_with_a_warning_not_a_failure(good_narration: str) -> None:
    short = " ".join(good_narration.split()[:200]) + "."
    provider = ScriptedProvider(storyteller=[_story(short)] * 3, editor=[_verdict("pass")] * 3)
    result = develop_story(provider, prompt=PROMPT, duration_s=120, seed=1)
    assert result.summary()["remaining_errors"] == ["word_count"]
    assert result.summary()["accepted"] is False


def test_fixture_story_passes_in_one_round() -> None:
    result = develop_story(FixtureProvider(), prompt=PROMPT, duration_s=120, seed=9)
    assert len(result.rounds) == 1 and result.selected.accepted()
    assert result.final.narration.startswith("In this ")
    notes = result.final.development
    assert len(notes.concepts) >= 5
    for note in [*notes.concepts, *notes.critique, *notes.revisions]:
        assert note not in result.final.narration


def test_user_mood_wins_and_writer_choice_stays_dark() -> None:
    chosen = develop_story(FixtureProvider(), prompt=PROMPT, duration_s=120, seed=9, mood=StoryMood.TENSE)
    assert chosen.final.mood == StoryMood.TENSE
    provider = ScriptedProvider(storyteller=[], editor=[])
    uplifting = _story("x").model_copy(update={"mood": StoryMood.HEARTWARMING})
    good = develop_story(FixtureProvider(), prompt=PROMPT, duration_s=120, seed=9).final.narration
    provider.queues["storyteller"] = [uplifting.model_copy(update={"narration": good})]
    provider.queues["story_editor"] = [_verdict("pass")]
    result = develop_story(provider, prompt=PROMPT, duration_s=120, seed=1)
    assert result.final.mood == StoryMood.EERIE
