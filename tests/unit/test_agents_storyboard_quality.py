"""Storyboard quality: phrase-aware narration cuts, visible rule overlays, hook/cast presence, shot variety."""

from __future__ import annotations

from typing import Any

import pytest

from storyforge.agents.director import (
    MICRO_SHOT_WORDS,
    boundary_penalty,
    build_director_prompts,
    drop_repeated_dialogue,
    ensure_hook_character,
    ensure_named_characters,
    ensure_protagonist_presence,
    is_dangling_token,
    joined_narration,
    keep_protagonist_number,
    limit_shot_words,
    merge_micro_shots,
    merge_mid_sentence_cuts,
    normalize_storyboard,
    preferred_shot_range,
    run_director,
    shot_count_target,
    shot_word_range,
    show_number_changes,
    smooth_boundaries,
    split_narration,
    split_tokens,
    vary_consecutive_shots,
)
from storyforge.agents.drafts import ActionDraft, CameraDraft, ShotBeat, ShotDraft, StoryboardDraft
from storyforge.agents.prompts import PROMPT_TEMPLATES
from storyforge.agents.storyteller import build_storyteller_prompts
from storyforge.agents.writer import run_writer
from storyforge.models import ProjectSpec, RenderSettings
from storyforge.models.enums import (
    AnimationClip,
    CameraPreset,
    Expression,
    OverlayAnimation,
    OverlayKind,
    Severity,
    StagePosition,
)
from storyforge.models.specs import DialogueLine, OverlaySpec, StorySpec, count_words
from storyforge.pipeline.planner import build_scene
from storyforge.pipeline.validation import (
    increment_number_text,
    narration_mentions_number_change,
    protagonist_number_mismatches,
    validate_project,
)
from storyforge.providers.fixture import FixtureProvider
from storyforge.timing import MAX_NARRATION_WORDS_PER_SHOT

PROMPT = "In this town, every lie appears as a number above your head"
CLIMB = "Tell a lie, and it climbs—one digit at a time, glowing red for all to see."


@pytest.fixture(scope="module")
def story() -> StorySpec:
    return run_writer(FixtureProvider(), prompt=PROMPT, duration_s=120, seed=47)[0]


@pytest.fixture(scope="module")
def draft(story: StorySpec) -> StoryboardDraft:
    return run_director(FixtureProvider(), story=story, duration_s=120, seed=47)[0]


@pytest.fixture(scope="module")
def project(story: StorySpec, draft: StoryboardDraft) -> ProjectSpec:
    scene = build_scene(story, draft, duration_s=120, seed=47)
    return ProjectSpec(
        job_id="job_quality", prompt=PROMPT, seed=47, model="fixture", story=story, scene=scene, render=RenderSettings()
    )


def _shot(
    narration: str,
    actors: list[str],
    *,
    beat: ShotBeat = ShotBeat.ESCALATION,
    description: str | None = None,
    location: str = "plaza",
    overlays: list[OverlaySpec] | None = None,
    preset: CameraPreset = CameraPreset.STATIC_MEDIUM,
    dialogue: list[DialogueLine] | None = None,
) -> ShotDraft:
    positions = [StagePosition.CENTER, StagePosition.LEFT, StagePosition.RIGHT, StagePosition.FAR_LEFT]
    return ShotDraft(
        beat=beat,
        description=description or f"Shot showing: {narration[:60]}",
        location_id=location,
        narration=narration,
        actions=[
            ActionDraft(actor_id=actor, clip=AnimationClip.IDLE, expression=Expression.NEUTRAL, position=positions[i])
            for i, actor in enumerate(actors)
        ],
        camera=CameraDraft(preset=preset, subject_actor_id=actors[0] if actors else None),
        overlays=overlays or [],
        dialogue=dialogue or [],
    )


def _number(actor: str | None, text: str, **updates: Any) -> OverlaySpec:
    return OverlaySpec(kind=OverlayKind.FLOATING_NUMBER, actor_id=actor, text=text, **updates)


def _with_shots(project: ProjectSpec, updates: dict[int, dict[str, object]]) -> ProjectSpec:
    shots = list(project.scene.shots)
    for index, update in updates.items():
        shots[index] = shots[index].model_copy(update=update)
    return project.model_copy(update={"scene": project.scene.model_copy(update={"shots": shots})})


def _issues(project: ProjectSpec, code: str) -> list:
    return [issue for issue in validate_project(project).issues if issue.code == code]


# ---------------------------------------------------------------------------
# Narration slicing
# ---------------------------------------------------------------------------


def test_boundary_penalty_prefers_sentences_then_clauses_and_avoids_dangling_words() -> None:
    assert boundary_penalty("see.") < boundary_penalty("time,") < boundary_penalty("digit") < boundary_penalty("at")
    for word in ("at", "a", "the", "and", "of", "to", "in", "on", "for", "with", "but", "or"):
        assert is_dangling_token(word)
        assert is_dangling_token(word.capitalize())
    assert not is_dangling_token("at,")
    assert not is_dangling_token("time")


def test_split_never_cuts_mid_phrase_on_a_dangling_word() -> None:
    first, second = split_narration(CLIMB, 2)
    assert f"{first} {second}" == CLIMB
    assert first.endswith("time,")
    assert not is_dangling_token(first.split()[-1])


def test_split_prefers_sentence_boundaries_and_keeps_the_word_cap() -> None:
    text = (
        "Above every head in Millbrook floats a number. Tell a lie, and it climbs—one digit at a time, "
        "glowing red for all to see. Tell only truth, and it stays at zero. Mira was born with a 1. "
        "It never moved, not once, not when she lied and not when she told the truth to the whole town."
    )
    for count in (5, 6, 7, 8):
        parts = split_narration(text, count)
        assert " ".join(parts) == text
        assert all(count_words(part) <= MAX_NARRATION_WORDS_PER_SHOT for part in parts)
        assert not any(is_dangling_token(part.split()[-1]) for part in parts)
    assert split_narration(text, 5) == split_narration(text, 5)
    assert split_narration(text, 6)[0] == "Above every head in Millbrook floats a number."


def test_split_tokens_measures_the_cap_in_spoken_words() -> None:
    words = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen"
    tokens = [*words.split(), "seventeen", "eighteen."]
    chunks = split_tokens(tokens, [18.0])
    assert len(chunks) == 1
    two = split_tokens(tokens, [9.0, 9.0])
    assert all(count_words(" ".join(chunk)) <= MAX_NARRATION_WORDS_PER_SHOT for chunk in two)


def test_smooth_boundaries_moves_a_dangling_cut_to_the_clause(story: StorySpec) -> None:
    shots = [
        _shot("Tell a lie, and it climbs—one digit at", ["ivy"]),
        _shot("a time, glowing red for all to see.", ["ivy"]),
    ]
    smoothed, notes = smooth_boundaries(shots)
    assert notes
    assert [shot.narration for shot in smoothed] == [
        "Tell a lie, and it climbs—one digit at a time,",
        "glowing red for all to see.",
    ]
    assert joined_narration(smoothed) == CLIMB
    unchanged, none = smooth_boundaries(smoothed)
    assert none == [] and unchanged == smoothed


def test_normalized_storyboard_has_no_dangling_cuts(story: StorySpec, draft: StoryboardDraft) -> None:
    for shot in draft.shots[:-1]:
        assert not is_dangling_token(shot.narration.split()[-1]), shot.narration
    assert joined_narration(draft.shots) == " ".join(story.narration.split())


# ---------------------------------------------------------------------------
# Pacing
# ---------------------------------------------------------------------------


def test_preferred_shot_range_scales_with_duration() -> None:
    # REVISE2 pace: one cut every ~3-3.5 s (35-40 shots for 120 s, ~45 for 150 s).
    assert preferred_shot_range(120) == (34, 40)
    assert shot_count_target(120) == 37
    low, high = preferred_shot_range(150)
    assert (low, high) == (43, 50)
    assert preferred_shot_range(90) == (26, 30)
    words_low, words_high = shot_word_range(120)
    assert MICRO_SHOT_WORDS < words_low < words_high <= MAX_NARRATION_WORDS_PER_SHOT


def test_merge_micro_shots_folds_two_word_shots_into_a_neighbour() -> None:
    shots = [
        _shot("Constable Rook demanded proof from the quiet girl.", ["mayor_vex", "mira"]),
        _shot("She did.", ["mira"]),
        _shot("The 1 stayed exactly where it was.", ["mira"]),
        _shot("Far away, the bridge creaked.", [], location="bridge"),
    ]
    merged, notes = merge_micro_shots(shots, floor_count=2, ceiling_count=10)
    assert notes
    assert len(merged) == 3
    assert joined_narration(merged) == joined_narration(shots)
    assert all(count_words(shot.narration) > 3 for shot in merged[:-1])
    floor, _ = merge_micro_shots(shots, floor_count=4, ceiling_count=10)
    assert len(floor) == 4


def test_merge_micro_shots_never_merges_across_locations_or_over_the_cap() -> None:
    shots = [
        _shot("A long sentence that already carries thirteen spoken words in this one shot.", ["mira"]),
        _shot("She ran.", ["mira"], location="bridge"),
        _shot("Another long sentence that carries a lot of words in this shot too.", ["mira"]),
    ]
    merged, notes = merge_micro_shots(shots, floor_count=1, ceiling_count=1)
    assert merged == shots and notes == []


def test_repeated_dialogue_is_dropped() -> None:
    shot = _shot(
        "Constable Rook demanded proof: 'Say something false,' he ordered.",
        ["mayor_vex"],
        dialogue=[DialogueLine(actor_id="mayor_vex", text="Say something false.")],
    )
    keep = _shot("He waited.", ["mayor_vex"], dialogue=[DialogueLine(actor_id="mayor_vex", text="Well?")])
    result, notes = drop_repeated_dialogue([shot, keep])
    assert result[0].dialogue == [] and len(notes) == 1
    assert result[1].dialogue == keep.dialogue


@pytest.mark.parametrize(
    ("duration", "band", "preferred"),
    [(90, (210, 270), (225, 262)), (120, (280, 360), (300, 350)), (150, (350, 450), (375, 438))],
)
def test_storyteller_word_band_scales_with_duration(
    duration: int, band: tuple[int, int], preferred: tuple[int, int]
) -> None:
    # STORYREVISOR.md IV: 280-360 words for 120 s (prefer 300-350), scaled with the requested duration.
    _, user_prompt = build_storyteller_prompts(prompt=PROMPT, duration_s=duration, mood=None)
    assert f"between {band[0]} and {band[1]} words" in user_prompt
    assert f"{preferred[0]}-{preferred[1]} words" in user_prompt
    assert "150 words" not in user_prompt and "60 seconds" not in user_prompt


def test_long_sentences_are_split_under_the_shot_word_cap(story: StorySpec) -> None:
    # The adapter no longer limits sentence length; the director cuts long sentences deterministically.
    long_sentence = " ".join(f"word{index}" for index in range(MAX_NARRATION_WORDS_PER_SHOT * 3)) + "."
    shots = [_shot("In this town, numbers float.", ["ivy"], beat=ShotBeat.HOOK), _shot(long_sentence, ["ivy"])]
    limited, notes = limit_shot_words(shots, high=10)
    assert notes
    assert all(count_words(shot.narration) <= MAX_NARRATION_WORDS_PER_SHOT for shot in limited)
    assert joined_narration(limited) == joined_narration(shots)


def test_director_prompt_states_visual_rules(story: StorySpec) -> None:
    system_prompt, user_prompt = build_director_prompts(story, 120)
    assert "best between 34 and 40" in user_prompt
    assert "aim for about 37" in user_prompt
    assert "15 seconds" not in user_prompt and "60" not in user_prompt.split("<story_json>")[0]
    assert '"count_up"' in system_prompt
    assert "hook shot MUST show at least one character" in system_prompt
    assert "40%" in system_prompt
    assert "dangling word" in system_prompt


# ---------------------------------------------------------------------------
# Hook and cast presence
# ---------------------------------------------------------------------------


def test_empty_hook_gets_the_protagonist(story: StorySpec) -> None:
    shots = [_shot("Above every head floats a number.", [], beat=ShotBeat.HOOK), _shot("Later.", ["ivy"])]
    fixed, notes = ensure_hook_character(story, shots)
    assert fixed[0].actor_ids() == [story.protagonist_id]
    assert fixed[0].camera.subject_actor_id == story.protagonist_id
    assert notes and fixed[1] == shots[1]


def test_named_characters_are_added_unless_absence_is_explained(story: StorySpec) -> None:
    shots = [
        _shot("Ivy pointed at Mayor Vex's glowing number.", ["mira"]),
        _shot("Mira remembered Ivy's laugh.", ["mira"], description="Mira alone, lost in a memory of her friend."),
    ]
    fixed, notes = ensure_named_characters(story, shots)
    assert set(fixed[0].actor_ids()) == {"mira", "ivy", "mayor_vex"}
    assert fixed[1].actor_ids() == ["mira"]
    assert len(notes) == 2


def test_protagonist_presence_reaches_forty_percent(story: StorySpec) -> None:
    shots = [_shot(f"Ivy walks the plaza, step {index}.", ["ivy"]) for index in range(8)]
    shots[2] = _shot("Ivy thinks about Mira.", ["ivy"])
    shots[5] = _shot("The empty bridge at night.", [], location="bridge")
    shots[6] = _shot("She hid her secret from everyone.", ["ivy"])
    shots[7] = _shot("Mira smiled.", ["mira"])
    fixed, notes = ensure_protagonist_presence(story, shots)
    present = [index for index, shot in enumerate(fixed) if story.protagonist_id in shot.actor_ids()]
    assert len(present) >= 0.4 * len(fixed)
    assert 2 in present and 5 in present
    assert notes


def test_validator_flags_hook_without_character(project: ProjectSpec) -> None:
    broken = _with_shots(project, {0: {"actor_ids": [], "actions": [], "overlays": [], "dialogue": []}})
    issues = _issues(broken, "hook_without_character")
    assert issues and issues[0].severity == Severity.ERROR
    assert issues[0].shot_ids == ["shot_01"]
    assert not validate_project(broken).passed
    assert not _issues(project, "hook_without_character")


# ---------------------------------------------------------------------------
# Rule overlays
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (CLIMB, True),
        ("Ivy's number rose to 3.", True),
        ("A number that never changes.", False),
        ("Still, the 1 did not rise.", False),
        ("The 1 stayed.", False),
        ("Above every head floats a number.", False),
        ("Her lie changed everything.", False),
        ("Her mother Odette begged the number to rise,", False),
        ("Say something false, he dared, let us watch it jump.", False),
        ("Then her number began to climb.", True),
        ("Every lie made her number jump to 7.", True),
    ],
)
def test_narration_number_change_detection(text: str, expected: bool) -> None:
    assert narration_mentions_number_change(text) is expected


def test_increment_number_text() -> None:
    assert increment_number_text("0") == "1"
    assert increment_number_text("x9") == "x10"
    assert increment_number_text("LIAR") is None


def test_steady_number_becomes_count_up_in_the_named_color(story: StorySpec) -> None:
    shots = [_shot(CLIMB, ["ivy"], overlays=[_number("ivy", "0", animation=OverlayAnimation.STEADY)])]
    fixed, notes = show_number_changes(story, shots)
    overlay = fixed[0].overlays[0]
    assert overlay.animation == OverlayAnimation.COUNT_UP
    assert (overlay.text, overlay.end_text, overlay.color) == ("0", "1", "#ff3b3b")
    assert notes


def test_missing_number_is_added_on_the_liar_not_the_protagonist(story: StorySpec) -> None:
    shots = [
        _shot("Ivy waved.", ["ivy"], overlays=[_number("ivy", "2", color="#50c878")]),
        _shot("Ivy lied again, and her number climbed.", ["mira", "ivy"]),
    ]
    fixed, _ = show_number_changes(story, shots)
    added = fixed[1].overlays[-1]
    assert added.actor_id == "ivy"
    assert (added.text, added.end_text, added.animation) == ("2", "3", OverlayAnimation.COUNT_UP)
    assert added.color == "#50c878"


def test_protagonist_number_is_never_auto_animated(story: StorySpec) -> None:
    alone = _shot("Every lie made her number jump to 8.", ["mira"], overlays=[_number("mira", "7")])
    with_liar = _shot("Every lie made the number climb.", ["mira", "ivy"], overlays=[_number("mira", "7")])
    fixed, _ = show_number_changes(story, [alone, with_liar])
    assert fixed[0] == alone
    mira = [o for o in fixed[1].overlays if o.actor_id == "mira"]
    assert [(o.text, o.animation) for o in mira] == [("7", OverlayAnimation.POP)]
    assert any(o.actor_id == "ivy" and o.animation == OverlayAnimation.COUNT_UP for o in fixed[1].overlays)


def test_protagonist_number_stays_consistent_until_the_twist(story: StorySpec) -> None:
    red = "#ff3b3b"
    shots = [
        _shot("Mira was born with a 1.", ["mira"], beat=ShotBeat.SETUP, overlays=[_number("mira", "1", color=red)]),
        _shot("It never moved.", ["mira"], beat=ShotBeat.SETUP, overlays=[_number("mira", "0", color="#ffd23f")]),
        _shot("The crowd stared at her.", ["mira", "ivy"]),
        _shot("No number came for Ivy.", ["ivy"]),
        _shot("The truth: it was a 7 all along.", ["mira"], beat=ShotBeat.TWIST, overlays=[_number("mira", "7")]),
        _shot("Mira smiled at last.", ["mira"], beat=ShotBeat.ENDING),
    ]
    fixed, notes = keep_protagonist_number(story, shots)
    texts = [[(o.text, o.color) for o in shot.overlays if o.actor_id == "mira"] for shot in fixed]
    assert texts[0] == [("1", red)]
    assert texts[1] == [("1", red)]
    assert texts[2] == []
    assert texts[3] == []
    assert texts[4] == [("7", "#ffd23f")]
    assert texts[5] == [("7", "#ffd23f")]
    beats = [shot.beat.value for shot in fixed]
    assert protagonist_number_mismatches(beats, [shot.overlays for shot in fixed], "mira") == []
    assert protagonist_number_mismatches(beats, [shot.overlays for shot in shots], "mira") == [(1, 0, "1", red)]
    assert notes


def test_validator_flags_overlay_narration_mismatch(project: ProjectSpec) -> None:
    shot = project.scene.shots[2]
    actor = shot.actor_ids[0]
    steady = _number(actor, "0", animation=OverlayAnimation.STEADY)
    broken = _with_shots(project, {2: {"narration": CLIMB, "overlays": [steady]}})
    issues = _issues(broken, "overlay_narration_mismatch")
    assert issues and issues[0].severity == Severity.WARNING
    assert issues[0].shot_ids == [shot.id]
    fixed_overlay = steady.model_copy(update={"animation": OverlayAnimation.COUNT_UP, "end_text": "1"})
    fixed = _with_shots(project, {2: {"narration": CLIMB, "overlays": [fixed_overlay]}})
    assert not _issues(fixed, "overlay_narration_mismatch")


def test_validator_flags_inconsistent_protagonist_number(project: ProjectSpec) -> None:
    protagonist = project.story.protagonist_id
    shots = project.scene.shots
    stripped = {
        index: {"overlays": [o for o in shot.overlays if o.actor_id != protagonist]} for index, shot in enumerate(shots)
    }
    candidates = [
        index
        for index, shot in enumerate(shots)
        if protagonist in shot.actor_ids and shot.beat not in ("twist", "ending")
    ]
    first, second = candidates[0], candidates[1]
    consistent = dict(stripped)
    consistent[first] = {"overlays": [_number(protagonist, "4", color="#ff3b3b")]}
    consistent[second] = {"overlays": [_number(protagonist, "4", color="#ff3b3b")]}
    assert not _issues(_with_shots(project, consistent), "protagonist_number_inconsistent")
    broken = dict(consistent)
    broken[second] = {"overlays": [_number(protagonist, "5", color="#ff3b3b")]}
    issues = _issues(_with_shots(project, broken), "protagonist_number_inconsistent")
    assert [issue.shot_ids for issue in issues] == [[shots[second].id]]


# ---------------------------------------------------------------------------
# Shot variety
# ---------------------------------------------------------------------------


def test_consecutive_duplicates_get_new_description_and_camera(story: StorySpec) -> None:
    description = "Mayor Vex smirks and tells a lie; a red digit blinks upward above his head."
    shots = [
        _shot("Tell a lie, and it climbs,", ["mayor_vex"], description=description, preset=CameraPreset.CLOSE_UP),
        _shot("glowing red for all to see.", ["mayor_vex"], description=description, preset=CameraPreset.CLOSE_UP),
    ]
    varied, notes = vary_consecutive_shots(story, shots)
    assert varied[0] == shots[0]
    assert varied[1].description != description and len(varied[1].description) <= 300
    assert varied[1].camera.preset != CameraPreset.CLOSE_UP
    assert len(notes) == 2
    # The new description describes a picture; it never quotes the narration like a prompt.
    assert "glowing red for all to see" not in varied[1].description
    assert '"' not in varied[1].description and "shot shows" not in varied[1].description.lower()
    assert "Mayor Vex" in varied[1].description


def test_adapter_prompt_keeps_the_story_and_casts_everyone_the_camera_shows() -> None:
    system = PROMPT_TEMPLATES["writer.system.v1"]
    assert "12 words or fewer" not in system  # the director splits long sentences instead
    assert "Do not add a twist, a moral, an echo of the opening" in " ".join(system.split())
    assert "Any person the camera must show" in " ".join(system.split())


def test_validator_flags_duplicate_consecutive_shot(project: ProjectSpec) -> None:
    shots = project.scene.shots
    broken = _with_shots(project, {4: {"description": shots[3].description}})
    issues = _issues(broken, "duplicate_consecutive_shot")
    assert issues and issues[0].severity == Severity.WARNING
    assert issues[0].shot_ids == [shots[4].id]
    assert not _issues(project, "duplicate_consecutive_shot")


# ---------------------------------------------------------------------------
# End to end on a synthetic draft that reproduces the acceptance-run defects
# ---------------------------------------------------------------------------


def test_normalize_fixes_acceptance_run_defects(story: StorySpec, draft: StoryboardDraft) -> None:
    shots = list(draft.shots)
    shots[0] = shots[0].model_copy(update={"actions": [], "overlays": [_number(None, "0")]})
    shots[1] = shots[1].model_copy(
        update={
            "narration": shots[1].narration,
            "overlays": [_number(shots[1].actions[0].actor_id, "0", animation=OverlayAnimation.STEADY)],
        }
    )
    shots[3] = shots[3].model_copy(update={"description": shots[2].description, "camera": shots[2].camera})
    shots[3] = shots[3].model_copy(update={"location_id": shots[2].location_id})
    broken = draft.model_copy(update={"shots": shots})
    normalized, notes = normalize_storyboard(story, broken, 120)
    assert normalized.shots[0].actor_ids()
    assert joined_narration(normalized.shots) == " ".join(story.narration.split())
    assert any("hook" in note for note in notes)
    scene = build_scene(story, normalized, duration_s=120, seed=47)
    project = ProjectSpec(
        job_id="job_quality2",
        prompt=PROMPT,
        seed=47,
        model="fixture",
        story=story,
        scene=scene,
        render=RenderSettings(),
    )
    codes = {issue.code for issue in validate_project(project).issues}
    for code in (
        "hook_without_character",
        "overlay_narration_mismatch",
        "protagonist_number_inconsistent",
        "duplicate_consecutive_shot",
        "protagonist_underused",
    ):
        assert code not in codes
    again, _ = normalize_storyboard(story, broken, 120)
    assert again.model_dump() == normalized.model_dump()


def test_dash_attached_dangling_word_is_not_a_slice_end() -> None:
    from storyforge.agents.director import is_dangling_token, split_tokens

    assert is_dangling_token("moved—a")
    assert not is_dangling_token("moved—")
    tokens = [
        "The",
        "0",
        "above",
        "her",
        "head",
        "never",
        "moved—a",
        "finger",
        "tells",
        "no",
        "lie",
        "the",
        "town",
        "can",
        "count.",
    ]
    first, _second = split_tokens(tokens, [7.0, 7.0])
    assert first[-1] != "moved—a"


def test_mid_sentence_cut_is_merged_into_one_clip(story: StorySpec) -> None:
    shots = [
        _shot("Counting down the steps a person has left", ["ivy"]),
        _shot("to take before they die.", ["ivy"]),
        _shot("She looked away.", ["ivy"]),
    ]
    merged, notes = merge_mid_sentence_cuts(shots, low=1)
    assert notes
    assert [shot.narration for shot in merged] == [
        "Counting down the steps a person has left to take before they die.",
        "She looked away.",
    ]
    # Never below the minimum shot count, and never past the word limit.
    assert merge_mid_sentence_cuts(shots, low=3)[0] == shots
    assert merge_mid_sentence_cuts(shots, low=1, max_words=10)[0] == shots
