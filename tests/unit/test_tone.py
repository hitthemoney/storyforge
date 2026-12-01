"""Tone policy (REVISE2.md): dark by default, dark-only writer moods, critic/repair darkness codes."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pytest

from storyforge.agents.critic import build_critic_prompts, critic_issue_to_quality
from storyforge.agents.director import normalize_storyboard, run_director, story_context_json
from storyforge.agents.drafts import CriticIssue, WriterOutput
from storyforge.agents.prompts import MOOD_INSTRUCTIONS, render_template, shot_vocabulary
from storyforge.agents.repair import build_repair_prompts
from storyforge.agents.storyteller import build_storyteller_prompts, run_storyteller
from storyforge.agents.writer import build_writer_prompts, run_writer, story_from_output
from storyforge.audio.music import MOOD_PROFILES, SCALE_INTERVALS
from storyforge.models import ProjectSpec, QualityIssue, RenderSettings, RepairRequest
from storyforge.models.enums import Severity, StoryMood
from storyforge.models.specs import DEFAULT_DURATION_S, MusicSpec, StorySpec
from storyforge.pipeline.planner import build_scene
from storyforge.pipeline.validation import narration_sentences, validate_project
from storyforge.providers.fixture import FixtureProvider
from storyforge.tone import (
    AUTO_MOODS,
    DEFAULT_MOOD,
    EXPLICIT_ONLY_MOODS,
    MOOD_LIGHTING,
    is_uplifting,
    premise_requests_uplift,
    resolve_music_mood,
    resolve_story_mood,
    tone_contract,
    uplifting_phrases,
)
from storyforge.tone import (
    DARKNESS_CODES as TONE_DARKNESS_CODES,
)

PROMPT = "In this town, every lie appears as a number above your head"
REPO = Path(__file__).resolve().parents[2]
DARKNESS_CODES = ("comforting_ending", "softened_twist", "redemptive_arc", "missing_tragedy")


@pytest.fixture(scope="module")
def story() -> StorySpec:
    return run_writer(FixtureProvider(), prompt=PROMPT, duration_s=DEFAULT_DURATION_S, seed=11)[0]


@pytest.fixture(scope="module")
def project(story: StorySpec) -> ProjectSpec:
    draft, _ = run_director(FixtureProvider(), story=story, duration_s=DEFAULT_DURATION_S, seed=11)
    scene = build_scene(story, draft, duration_s=DEFAULT_DURATION_S, seed=11)
    return ProjectSpec(
        job_id="job_tone", prompt=PROMPT, seed=11, model="fixture", story=story, scene=scene, render=RenderSettings()
    )


def _output(story: StorySpec, mood: StoryMood) -> WriterOutput:
    return WriterOutput(
        title=story.title,
        logline=story.logline,
        mood=mood,
        theme=story.theme,
        beats=story.beats,
        protagonist_id=story.protagonist_id,
        characters=list(story.characters),
        locations=list(story.locations),
        narration=story.narration,
    )


def _with_last_narration(project: ProjectSpec, narration: str) -> ProjectSpec:
    shots = list(project.scene.shots)
    shots[-1] = shots[-1].model_copy(update={"narration": narration})
    joined = " ".join(shot.narration for shot in shots if shot.narration.strip())
    return project.model_copy(
        update={
            "scene": project.scene.model_copy(update={"shots": shots}),
            "story": project.story.model_copy(update={"narration": joined}),
        }
    )


# ---------------------------------------------------------------------------
# Mood vocabulary
# ---------------------------------------------------------------------------


def test_allowed_writer_moods_and_default() -> None:
    assert [mood.value for mood in AUTO_MOODS] == ["eerie", "tense", "melancholy", "mysterious", "ominous"]
    assert {mood.value for mood in EXPLICIT_ONLY_MOODS} == {"heartwarming", "whimsical", "triumphant"}
    assert DEFAULT_MOOD == StoryMood.EERIE
    assert set(AUTO_MOODS) | set(EXPLICIT_ONLY_MOODS) == set(StoryMood)
    assert not set(AUTO_MOODS) & set(EXPLICIT_ONLY_MOODS)
    assert StoryMood("ominous") == StoryMood.OMINOUS


@pytest.mark.parametrize("mood", list(StoryMood))
def test_every_mood_keyed_table_has_an_entry(mood: StoryMood) -> None:
    assert mood in MOOD_PROFILES
    assert MOOD_LIGHTING.get(mood)
    assert MOOD_INSTRUCTIONS[mood].startswith(f"{mood.value}:")


def test_ominous_profile_is_low_slow_and_sparse() -> None:
    ominous = MOOD_PROFILES[StoryMood.OMINOUS]
    others = [profile for mood, profile in MOOD_PROFILES.items() if mood != StoryMood.OMINOUS]
    assert ominous.tempo_scale <= min(profile.tempo_scale for profile in others)
    assert ominous.pluck_density <= min(profile.pluck_density for profile in others)
    assert ominous.pad_brightness_hz[1] <= min(profile.pad_brightness_hz[1] for profile in others)
    assert SCALE_INTERVALS["phrygian"][1] == 1
    assert MusicSpec(mood=StoryMood.OMINOUS, scale="phrygian").scale == "phrygian"
    assert {lighting.value for lighting in MOOD_LIGHTING[StoryMood.OMINOUS]} >= {"night", "dramatic"}


# ---------------------------------------------------------------------------
# Deterministic mood coercion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("drafted", list(EXPLICIT_ONLY_MOODS))
def test_uplifting_writer_choice_is_coerced_when_not_requested(drafted: StoryMood) -> None:
    mood, note = resolve_story_mood(requested=None, drafted=drafted, premise=PROMPT)
    assert mood == StoryMood.EERIE
    assert note and drafted.value in note


@pytest.mark.parametrize("drafted", list(AUTO_MOODS))
def test_dark_writer_choice_is_kept(drafted: StoryMood) -> None:
    assert resolve_story_mood(requested=None, drafted=drafted, premise=PROMPT) == (drafted, None)


def test_explicit_request_and_warm_premise_unlock_uplifting_moods() -> None:
    assert resolve_story_mood(requested=StoryMood.HEARTWARMING, drafted=StoryMood.EERIE) == (
        StoryMood.HEARTWARMING,
        None,
    )
    warm = "A heartwarming story about a robot who learns to bake"
    assert premise_requests_uplift(warm) and not premise_requests_uplift(PROMPT)
    assert resolve_story_mood(requested=None, drafted=StoryMood.WHIMSICAL, premise=warm) == (StoryMood.WHIMSICAL, None)


def test_story_from_output_coerces_and_logs(story: StorySpec, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="storyforge.agents.writer"):
        coerced = story_from_output(
            _output(story, StoryMood.TRIUMPHANT), prompt=PROMPT, duration_s=DEFAULT_DURATION_S, mood=None
        )
    assert coerced.mood == StoryMood.EERIE
    assert "coerced" in caplog.text
    requested = story_from_output(
        _output(story, StoryMood.EERIE), prompt=PROMPT, duration_s=DEFAULT_DURATION_S, mood=StoryMood.TRIUMPHANT
    )
    assert requested.mood == StoryMood.TRIUMPHANT


def test_fixture_writer_defaults_to_eerie_and_honours_requests() -> None:
    auto, _ = run_writer(FixtureProvider(), prompt=PROMPT, duration_s=DEFAULT_DURATION_S, seed=3)
    assert auto.mood == StoryMood.EERIE
    warm, _ = run_writer(
        FixtureProvider(), prompt=PROMPT, duration_s=DEFAULT_DURATION_S, seed=3, mood=StoryMood.HEARTWARMING
    )
    assert warm.mood == StoryMood.HEARTWARMING


def test_music_mood_stays_dark_under_a_dark_story(story: StorySpec) -> None:
    assert resolve_music_mood(StoryMood.EERIE, StoryMood.TRIUMPHANT)[0] == StoryMood.EERIE
    assert resolve_music_mood(StoryMood.EERIE, StoryMood.TENSE) == (StoryMood.TENSE, None)
    assert resolve_music_mood(StoryMood.HEARTWARMING, StoryMood.HEARTWARMING) == (StoryMood.HEARTWARMING, None)
    draft, _ = run_director(FixtureProvider(), story=story, duration_s=DEFAULT_DURATION_S, seed=11)
    bright = draft.model_copy(update={"music": draft.music.model_copy(update={"mood": StoryMood.WHIMSICAL})})
    normalized, notes = normalize_storyboard(story, bright, DEFAULT_DURATION_S)
    assert normalized.music.mood == story.mood
    assert any("music mood" in note for note in notes)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


def test_storyteller_prompt_is_dark_and_limits_auto_moods() -> None:
    system_prompt, user_prompt = build_storyteller_prompts(prompt=PROMPT, duration_s=DEFAULT_DURATION_S, mood=None)
    flat = " ".join(system_prompt.split())
    for phrase in (
        "the ending should not resolve into a conventional uplifting message",
        "A devastating realization.",
        "One of eerie, tense, melancholy, mysterious, or ominous",
        '"In this"',
        "Millbrook",
    ):
        assert phrase.lower() in flat.lower(), phrase
    mood_line = next(line for line in user_prompt.splitlines() if line.startswith("- Mood:"))
    assert "eerie, tense, melancholy, mysterious, ominous" in mood_line
    assert "Never choose heartwarming, whimsical, triumphant" in mood_line
    assert "tragedy of dread, loss or moral horror" in mood_line
    allowed = next(line for line in user_prompt.splitlines() if line.startswith("- Allowed moods:"))
    assert allowed == "- Allowed moods: eerie, tense, melancholy, mysterious, ominous"


@pytest.mark.parametrize("mood", list(EXPLICIT_ONLY_MOODS))
def test_explicit_uplifting_mood_still_requires_tragedy(mood: StoryMood) -> None:
    _, storyteller_prompt = build_storyteller_prompts(prompt=PROMPT, duration_s=DEFAULT_DURATION_S, mood=mood)
    assert f"- Mood: {mood.value}:" in storyteller_prompt
    assert f"- Allowed moods: {mood.value}\n" in storyteller_prompt
    draft, _ = run_storyteller(FixtureProvider(), prompt=PROMPT, duration_s=DEFAULT_DURATION_S, seed=3, mood=mood)
    assert draft.mood == mood
    _, user_prompt = build_writer_prompts(prompt=PROMPT, duration_s=DEFAULT_DURATION_S, mood=mood, draft=draft)
    for text in (storyteller_prompt, user_prompt):
        assert f"- Mood: {mood.value}:" in text
        assert "EXPLICITLY requested" in text
        assert "tragedy, a paradox or an uncanny loop" in text
    assert f"mood: {mood.value}\n" in user_prompt + "\n"


def test_warm_premise_offers_uplifting_moods_with_tragedy() -> None:
    _, user_prompt = build_storyteller_prompts(
        prompt="A wholesome tale of a lighthouse keeper", duration_s=DEFAULT_DURATION_S, mood=None
    )
    mood_line = next(line for line in user_prompt.splitlines() if line.startswith("- Mood:"))
    assert "heartwarming" in mood_line and "tragedy, a paradox or an uncanny loop" in mood_line


def test_storyteller_coerces_an_unrequested_uplifting_mood() -> None:
    from storyforge.agents.drafts import StorytellerOutput
    from storyforge.agents.storyteller import draft_from_output

    draft, _ = run_storyteller(FixtureProvider(), prompt=PROMPT, duration_s=DEFAULT_DURATION_S, seed=3)
    output = StorytellerOutput(
        development=draft.development,
        title=draft.title,
        mood=StoryMood.TRIUMPHANT,
        narration=draft.narration,
        word_count=draft.word_count,
    )
    assert draft_from_output(output, prompt=PROMPT, mood=None).mood == DEFAULT_MOOD
    assert draft_from_output(output, prompt=PROMPT, mood=StoryMood.TRIUMPHANT).mood == StoryMood.TRIUMPHANT


def test_critic_prompt_flags_comfort_as_errors(project: ProjectSpec) -> None:
    system_prompt, user_prompt = build_critic_prompts(project, validate_project(project))
    severity_policy = system_prompt.split("Severity policy")[1].split('- "warning"')[0]
    for code in DARKNESS_CODES:
        assert code in severity_policy, code
    assert '"tone_contract"' in user_prompt and "Dark by contract" in user_prompt


@pytest.mark.parametrize("code", DARKNESS_CODES)
def test_critic_darkness_codes_always_block(code: str) -> None:
    assert code in TONE_DARKNESS_CODES
    issue = CriticIssue(code=code, severity=Severity.WARNING, message="The ending comforts.", shot_ids=["s01"])
    assert critic_issue_to_quality(issue, {"s01"}).severity == Severity.ERROR
    other = CriticIssue(code="weak_hook", severity=Severity.WARNING, message="Hook is soft.", shot_ids=["s01"])
    assert critic_issue_to_quality(other, {"s01"}).severity == Severity.WARNING


def test_tone_contract_switches_for_explicit_uplift() -> None:
    assert "missing_tragedy" in tone_contract(StoryMood.HEARTWARMING)
    assert "never comfort" in tone_contract(StoryMood.OMINOUS)
    assert is_uplifting(StoryMood.TRIUMPHANT) and not is_uplifting(StoryMood.MELANCHOLY)


def test_repair_prompt_knows_darkness_fixes(project: ProjectSpec) -> None:
    final = project.scene.shots[-1].id
    request = RepairRequest(
        iteration=1,
        source="critic",
        issues=[
            QualityIssue(
                code="comforting_ending",
                severity=Severity.ERROR,
                message="The ending comforts.",
                shot_ids=[final],
                field_path=f"scene.shots.{final}.narration",
            )
        ],
        target_shot_ids=[final],
    )
    system_prompt, user_prompt = build_repair_prompts(project, request, [final])
    for code in (*DARKNESS_CODES, "uplifting_ending"):
        assert code in system_prompt, code
    assert '"tone_contract"' in user_prompt


def test_director_gets_mood_lighting_and_music_guidance(story: StorySpec) -> None:
    assert '"mood_lighting"' in story_context_json(story)
    assert "phrygian" in shot_vocabulary() and "music.mood" in shot_vocabulary()
    assert "mood_lighting" in render_template("director.system.v1")


# ---------------------------------------------------------------------------
# Validation heuristic
# ---------------------------------------------------------------------------


def test_uplifting_phrases_heuristic() -> None:
    assert uplifting_phrases("She smiled, finally free, and everything was okay.") == [
        "smiled",
        "finally free",
        "everything was okay",
    ]
    assert "hope" in uplifting_phrases("There was hope again.")
    assert uplifting_phrases("There was no hope left.") == []
    assert uplifting_phrases("Nobody smiled. The bridge was gone.") == []
    assert uplifting_phrases("The hopeless child waited.") == []


def test_validator_warns_on_uplifting_final_line(project: ProjectSpec) -> None:
    assert "uplifting_ending" not in {issue.code for issue in validate_project(project).issues}
    last = project.scene.shots[-1].narration
    happy = _with_last_narration(project, f"{last} The child smiled, and they lived happily together again.")
    issues = [issue for issue in validate_project(happy).issues if issue.code == "uplifting_ending"]
    assert len(issues) == 1
    assert issues[0].severity == Severity.WARNING
    assert issues[0].shot_ids == [happy.scene.shots[-1].id]
    requested = happy.model_copy(update={"story": happy.story.model_copy(update={"mood": StoryMood.HEARTWARMING})})
    assert "uplifting_ending" not in {issue.code for issue in validate_project(requested).issues}


def test_fixture_story_ends_dark(story: StorySpec) -> None:
    closing = " ".join(narration_sentences(story.narration)[-3:])
    assert uplifting_phrases(closing) == []
    assert "turned away" in story.narration


# ---------------------------------------------------------------------------
# Web mood picker
# ---------------------------------------------------------------------------


def _ts_values(source: str, const: str) -> list[str]:
    block = source.split(f"export const {const}")[1].split("];")[0]
    return re.findall(r'value: "([a-z]+)"', block)


def test_web_mood_picker_groups_dark_and_explicit_moods() -> None:
    presets = (REPO / "apps/web/src/lib/moods.ts").read_text(encoding="utf-8")
    dark = _ts_values(presets, "DARK_MOODS")
    explicit = _ts_values(presets, "EXPLICIT_MOODS")
    assert dark == ["auto", *(mood.value for mood in AUTO_MOODS)]
    assert sorted(explicit) == sorted(mood.value for mood in EXPLICIT_ONLY_MOODS)
    assert "Explicit only" in presets
    types = (REPO / "apps/web/src/types.ts").read_text(encoding="utf-8")
    for mood in StoryMood:
        assert f'"{mood.value}"' in types, mood
    composer = (REPO / "apps/web/src/components/Generator.tsx").read_text(encoding="utf-8")
    assert "MOOD_GROUPS" in composer
