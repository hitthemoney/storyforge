"""Overlay ledger (accurate numbers above heads) and overlay thinning (numbers only where they matter)."""

from __future__ import annotations

from typing import Any

import pytest

from storyforge.agents.director import (
    apply_overlay_ledger,
    merge_shots,
    normalize_storyboard,
    run_director,
    show_number_changes,
)
from storyforge.agents.drafts import ActionDraft, CameraDraft, ShotBeat, ShotDraft, StoryboardDraft
from storyforge.agents.writer import run_writer
from storyforge.models import ProjectSpec, RenderSettings
from storyforge.models.enums import AnimationClip, CameraPreset, Expression, OverlayAnimation, OverlayKind, Severity
from storyforge.models.specs import OverlaySpec, StorySpec
from storyforge.pipeline.overlay_ledger import (
    MAX_OVERLAY_SHOT_FRACTION,
    LedgerShot,
    overlay_shot_fraction,
    protagonist_number_is_fixed,
    reconcile_overlays,
    rule_direction,
    thin_overlays,
)
from storyforge.pipeline.planner import build_scene
from storyforge.pipeline.validation import validate_project
from storyforge.providers.fixture import FixtureProvider

PROMPT = "In this town, every lie appears as a number above your head"
RED = "#ff3b3b"


@pytest.fixture(scope="module")
def fixed_story() -> StorySpec:
    """The fixture story: the protagonist (mira) has a number that never moves."""
    return run_writer(FixtureProvider(), prompt=PROMPT, duration_s=120, seed=47)[0]


@pytest.fixture(scope="module")
def story(fixed_story: StorySpec) -> StorySpec:
    """The same cast, but nobody's number is fixed: an ordinary 'lies make it climb' rule."""
    characters = [
        character.model_copy(update={"description": "A quiet child who watches everything."})
        if character.id == fixed_story.protagonist_id
        else character
        for character in fixed_story.characters
    ]
    beats = fixed_story.beats.model_copy(update={"setup": "The child watches the numbers of the town climb."})
    return fixed_story.model_copy(update={"characters": characters, "beats": beats})


def _shot(
    narration: str,
    actors: list[str],
    overlays: list[OverlaySpec] | None = None,
    *,
    beat: ShotBeat = ShotBeat.ESCALATION,
    description: str = "A quiet moment in the square.",
) -> ShotDraft:
    return ShotDraft(
        beat=beat,
        description=description,
        location_id="plaza",
        narration=narration,
        actions=[
            ActionDraft(actor_id=actor, clip=AnimationClip.IDLE, expression=Expression.NEUTRAL) for actor in actors
        ],
        camera=CameraDraft(preset=CameraPreset.STATIC_MEDIUM, subject_actor_id=actors[0] if actors else None),
        overlays=overlays or [],
    )


def _number(actor: str | None, text: str, **updates: Any) -> OverlaySpec:
    return OverlaySpec(kind=OverlayKind.FLOATING_NUMBER, actor_id=actor, text=text, color=RED, **updates)


def _view(shot: ShotDraft) -> LedgerShot:
    return LedgerShot(
        beat=shot.beat.value,
        narration=shot.narration,
        description=shot.description,
        actor_ids=tuple(shot.actor_ids()),
        overlays=tuple(shot.overlays),
        subject_actor_id=shot.camera.subject_actor_id,
    )


def _values(shots: list[ShotDraft], actor: str) -> list[list[tuple[str, str | None]]]:
    return [[(o.text, o.end_text) for o in shot.overlays if o.actor_id == actor] for shot in shots]


def _assert_idempotent(story: StorySpec, shots: list[ShotDraft]) -> None:
    again, notes = apply_overlay_ledger(story, shots)
    assert notes == []
    assert again == shots


# ---------------------------------------------------------------------------
# Story facts
# ---------------------------------------------------------------------------


def test_story_facts(fixed_story: StorySpec, story: StorySpec) -> None:
    assert protagonist_number_is_fixed(fixed_story)
    assert not protagonist_number_is_fixed(story)
    assert rule_direction(story) == "up"
    falling = story.model_copy(
        update={"beats": story.beats.model_copy(update={"rule": "Every kind act makes the number above you fall."})}
    )
    assert rule_direction(falling) == "down"
    voice = story.model_copy(
        update={"beats": story.beats.model_copy(update={"rule": "At 3:00, whoever speaks loses their voice."})}
    )
    assert rule_direction(voice) == "any"


# ---------------------------------------------------------------------------
# Ledger: accuracy
# ---------------------------------------------------------------------------


def test_number_never_jumps_without_a_change_event(story: StorySpec) -> None:
    shots = [
        _shot("Ivy waved at the baker.", ["ivy"], [_number("ivy", "2")]),
        _shot("The square went quiet.", ["ivy"], [_number("ivy", "5", animation=OverlayAnimation.STEADY)]),
    ]
    fixed, notes = apply_overlay_ledger(story, shots)
    assert _values(fixed, "ivy") == [[("2", None)], [("2", None)]]
    assert any("shot 2" in note for note in notes)
    _assert_idempotent(story, fixed)


def test_jump_with_narrated_change_becomes_a_count_up(story: StorySpec) -> None:
    shots = [
        _shot("Ivy waved.", ["ivy"], [_number("ivy", "2")]),
        _shot("Ivy lied, and her number climbed.", ["ivy"], [_number("ivy", "3")]),
    ]
    fixed, _ = apply_overlay_ledger(story, shots)
    overlay = fixed[1].overlays[0]
    assert (overlay.text, overlay.end_text, overlay.animation) == ("2", "3", OverlayAnimation.COUNT_UP)


def test_count_up_starts_from_the_last_shown_value(story: StorySpec) -> None:
    shots = [
        _shot("Ivy waved.", ["ivy"], [_number("ivy", "2")]),
        _shot("Nobody spoke.", ["mira"]),
        _shot(
            "Ivy lied, and it climbed.",
            ["ivy"],
            [_number("ivy", "4", end_text="5", animation=OverlayAnimation.COUNT_UP)],
        ),
        _shot("Ivy looked away.", ["ivy"], [_number("ivy", "4")]),
    ]
    fixed, notes = apply_overlay_ledger(story, shots)
    assert _values(fixed, "ivy") == [[("2", None)], [], [("2", "5")], [("5", None)]]
    assert len(notes) == 2
    _assert_idempotent(story, fixed)


def test_count_never_moves_against_the_rule(story: StorySpec) -> None:
    shots = [
        _shot("Ivy waved.", ["ivy"], [_number("ivy", "3")]),
        _shot("Ivy lied again.", ["ivy"], [_number("ivy", "3", end_text="1", animation=OverlayAnimation.COUNT_UP)]),
    ]
    fixed, _ = apply_overlay_ledger(story, shots)
    assert _values(fixed, "ivy")[1] == [("3", "4")]


def test_color_does_not_change_without_a_reason(story: StorySpec) -> None:
    shots = [
        _shot("Ivy waved.", ["ivy"], [_number("ivy", "2")]),
        _shot("Ivy smiled.", ["ivy"], [_number("ivy", "2").model_copy(update={"color": "#ffd23f"})]),
        _shot("Her number burned gold now.", ["ivy"], [_number("ivy", "2").model_copy(update={"color": "#ffd23f"})]),
    ]
    fixed, _ = apply_overlay_ledger(story, shots)
    assert [shot.overlays[0].color for shot in fixed] == [RED, RED, "#ffd23f"]


def test_protagonist_fixed_number_follows_the_narration_until_the_twist(fixed_story: StorySpec) -> None:
    shots = [
        _shot("Tell a lie, and the number shows it.", ["mira"], [_number("mira", "1")], beat=ShotBeat.RULE),
        _shot("Mira never lied, so the child's number stayed at zero.", ["mira"], [_number("mira", "1")]),
        _shot("Kids pointed.", ["mira"], [_number("mira", "1", end_text="2", animation=OverlayAnimation.COUNT_UP)]),
        _shot("It read one, for the lie she told.", ["mira"], [_number("mira", "1")]),
        _shot("Still the crowd stared.", ["mira"], [_number("mira", "1")], beat=ShotBeat.TWIST),
        _shot("The truth: it was a 7 all along.", ["mira"], [_number("mira", "7")], beat=ShotBeat.TWIST),
    ]
    fixed, notes = apply_overlay_ledger(fixed_story, shots)
    values = _values(fixed, "mira")
    assert values[:5] == [[("0", None)]] * 5
    assert fixed[2].overlays[0].animation == OverlayAnimation.STEADY
    assert values[5] == [("0", "7")]
    assert fixed[5].overlays[0].animation == OverlayAnimation.COUNT_UP
    assert notes
    _assert_idempotent(fixed_story, fixed)


def test_narration_stated_numbers_win(story: StorySpec) -> None:
    shots = [
        _shot("Then the mayor promised the bridge was safe.", ["mayor_vex"], [_number("mayor_vex", "3")]),
        _shot(
            "A seven flickered above the mayor, then grew to forty.",
            ["mayor_vex", "mira"],
            [_number("mayor_vex", "7", animation=OverlayAnimation.POP)],
        ),
        _shot("Ivy's number stayed at 3.", ["ivy", "mira"]),
    ]
    fixed, _ = apply_overlay_ledger(story, shots)
    assert _values(fixed, "mayor_vex") == [[("7", None)], [("7", "40")], []]
    assert fixed[1].overlays[0].animation == OverlayAnimation.COUNT_UP
    assert _values(fixed, "ivy")[2] == [("3", None)]
    _assert_idempotent(story, fixed)


def test_narrated_change_to_an_already_shown_value_fixes_the_earlier_shot(story: StorySpec) -> None:
    shots = [
        _shot("A golden number blinks awake over every student.", ["ivy"], [_number("ivy", "7")]),
        _shot(
            "Ivy's climbs to 7 as she poses for photos.",
            ["ivy"],
            [_number("ivy", "5", end_text="7", animation=OverlayAnimation.COUNT_UP)],
        ),
    ]
    fixed, _ = apply_overlay_ledger(story, shots)
    assert _values(fixed, "ivy") == [[("5", None)], [("5", "7")]]


def test_wishes_are_not_changes(story: StorySpec) -> None:
    shots = [
        _shot("Mira stood alone.", ["mira", "ivy"], [_number("ivy", "4")]),
        _shot("Her mother begged the number to rise.", ["ivy"], [_number("ivy", "4")]),
    ]
    fixed, notes = apply_overlay_ledger(story, shots)
    assert fixed == shots and notes == []


def test_free_floating_overlays_are_ignored(story: StorySpec) -> None:
    shots = [
        _shot("Above every head floats a number.", ["ivy"], [_number(None, "3"), _number("ivy", "1")]),
        _shot("A number glows.", ["ivy"], [_number(None, "9"), _number("ivy", "1")]),
    ]
    _, notes = reconcile_overlays(story, [_view(shot) for shot in shots])
    assert notes == []


# ---------------------------------------------------------------------------
# Thinning: numbers only where they matter
# ---------------------------------------------------------------------------


AMBIENT_LINES = (
    "Rain fell on the old roofs.",
    "The bakery smelled of bread.",
    "Children chased pigeons in the square.",
    "The bell tower cast a long shadow.",
    "A cart rattled over the cobbles.",
    "Shutters creaked in the wind.",
    "The river ran dark and fast.",
    "Lanterns flickered on along the street.",
    "A dog barked somewhere far away.",
    "Evening settled over the rooftops.",
)


def _ambient_storyboard() -> list[ShotDraft]:
    shots = [
        _shot("Above every head in town floats a number.", ["mira"], [_number("mira", "0")], beat=ShotBeat.HOOK),
        _shot(
            "Tell a lie, and it climbs.",
            ["ivy"],
            [_number("ivy", "0", end_text="1", animation="count_up")],
            beat=ShotBeat.RULE,
        ),
    ]
    for index, line in enumerate(AMBIENT_LINES):
        shots.append(
            _shot(
                line,
                ["mira", "ivy"],
                [_number("mira", "0"), _number("ivy", "1")],
                beat=ShotBeat.SETUP if index < 3 else ShotBeat.ESCALATION,
            )
        )
    shots.append(_shot("Mira's number never moved.", ["mira", "ivy"], [_number("mira", "0"), _number("ivy", "1")]))
    shots.append(_shot("Ivy lied once more.", ["mira", "ivy"], [_number("mira", "0"), _number("ivy", "1")]))
    shots.append(_shot("And her number climbed.", ["ivy"], [_number("ivy", "1", end_text="2", animation="count_up")]))
    shots.append(_shot("The bridge fell.", ["mira"], [_number("mira", "0")], beat=ShotBeat.TWIST))
    shots.append(_shot("Above her head, still.", ["mira"], [_number("mira", "0")], beat=ShotBeat.ENDING))
    return shots


def test_thinning_keeps_mechanic_shots_and_drops_ambient_ones(story: StorySpec) -> None:
    shots = _ambient_storyboard()
    assert overlay_shot_fraction([shot.overlays for shot in shots]) == 1.0
    thinned, notes = thin_overlays(story, [_view(shot) for shot in shots])
    assert overlay_shot_fraction(thinned) <= MAX_OVERLAY_SHOT_FRACTION
    assert notes
    narrations = [shot.narration for shot in shots]
    kept = {narrations[index] for index, overlays in enumerate(thinned) if overlays}
    assert "Above every head in town floats a number." in kept
    assert "Tell a lie, and it climbs." in kept
    assert "And her number climbed." in kept
    assert "Mira's number never moved." in kept
    assert "The bridge fell." in kept
    assert all(not thinned[index] for index in range(2, 12))
    explicit = narrations.index("Mira's number never moved.")
    assert [o.actor_id for o in thinned[explicit]] == ["mira"]
    for before, after in zip(shots, thinned, strict=True):
        changes = [o for o in before.overlays if o.animation == OverlayAnimation.COUNT_UP]
        assert all(change in after for change in changes)


def test_thinning_respects_the_share_cap_on_keyword_shots(story: StorySpec) -> None:
    lines = [f"Ivy lied to the {noun}." for noun in ("baker", "mayor", "teacher", "guard", "priest")]
    lines += [f"Ivy told the {noun} another lie." for noun in ("baker", "mayor", "teacher", "guard", "priest")]
    shots = [_shot(line, ["ivy"], [_number("ivy", "1")]) for line in lines]
    thinned, _ = thin_overlays(story, [_view(shot) for shot in shots])
    assert overlay_shot_fraction(thinned) <= MAX_OVERLAY_SHOT_FRACTION
    assert overlay_shot_fraction(thinned) >= MAX_OVERLAY_SHOT_FRACTION - 0.15
    looser, _ = thin_overlays(story, [_view(shot) for shot in shots], max_fraction=1.0)
    assert overlay_shot_fraction(looser) == 1.0


# ---------------------------------------------------------------------------
# Director normalization and validation
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def normalized(fixed_story: StorySpec) -> StoryboardDraft:
    return run_director(FixtureProvider(), story=fixed_story, duration_s=120, seed=47)[0]


def test_normalized_fixture_storyboard_is_accurate_and_sparse(
    fixed_story: StorySpec, normalized: StoryboardDraft
) -> None:
    shots = list(normalized.shots)
    assert overlay_shot_fraction([shot.overlays for shot in shots]) <= MAX_OVERLAY_SHOT_FRACTION
    mira = {o.text for shot in shots for o in shot.overlays if o.actor_id == "mira" and o.text}
    assert mira == {"0"}
    mayor = [o for shot in shots for o in shot.overlays if o.actor_id == "mayor_vex"]
    assert [(o.text, o.end_text) for o in mayor] == [("7", "40")]
    _, notes = reconcile_overlays(fixed_story, [_view(shot) for shot in shots])
    assert notes == []
    again, _ = normalize_storyboard(fixed_story, normalized, 120)
    assert again.model_dump() == normalized.model_dump()


def _project(story: StorySpec, draft: StoryboardDraft) -> ProjectSpec:
    scene = build_scene(story, draft, duration_s=120, seed=47)
    return ProjectSpec(
        job_id="job_ledger", prompt=PROMPT, seed=47, model="fixture", story=story, scene=scene, render=RenderSettings()
    )


def test_validator_reports_remaining_ledger_problems(fixed_story: StorySpec, normalized: StoryboardDraft) -> None:
    project = _project(fixed_story, normalized)
    codes = {issue.code for issue in validate_project(project).issues}
    assert "overlay_value_inconsistent" not in codes
    assert "overlay_overuse" not in codes
    shots = list(project.scene.shots)
    actor = next(a for a in ("ivy", "grandpa_ike", "mayor_vex") if sum(a in shot.actor_ids for shot in shots) >= 2)
    first, second = [index for index, shot in enumerate(shots) if actor in shot.actor_ids][:2]
    neutral = "The square went quiet."
    shots[first] = shots[first].model_copy(update={"overlays": [_number(actor, "2")], "narration": neutral})
    shots[second] = shots[second].model_copy(update={"overlays": [_number(actor, "6")], "narration": neutral})
    broken = project.model_copy(update={"scene": project.scene.model_copy(update={"shots": shots})})
    issues = [issue for issue in validate_project(broken).issues if issue.code == "overlay_value_inconsistent"]
    assert issues and issues[0].severity == Severity.WARNING
    assert [issue.shot_ids for issue in issues] == [[shots[second].id]]


def test_validator_flags_overlay_overuse(fixed_story: StorySpec, normalized: StoryboardDraft) -> None:
    project = _project(fixed_story, normalized)
    shots = [
        shot.model_copy(update={"overlays": [OverlaySpec(kind=OverlayKind.SPARKLES)]}) for shot in project.scene.shots
    ]
    crowded = project.model_copy(update={"scene": project.scene.model_copy(update={"shots": shots})})
    issues = [issue for issue in validate_project(crowded).issues if issue.code == "overlay_overuse"]
    assert issues and issues[0].severity == Severity.WARNING


def test_narrated_pair_change_sets_both_ends_and_skips_people_outside_the_cast(story: StorySpec) -> None:
    shots = [
        _shot(
            "Then the numbers in town began to climb.",
            ["mayor_vex"],
            [_number("mayor_vex", "0", end_text="1", animation=OverlayAnimation.COUNT_UP)],
        ),
        _shot(
            "A baker's 3 became 4. The mayor's 11 became 12.",
            ["mayor_vex", "mira"],
            [_number("mayor_vex", "1", end_text="12", animation=OverlayAnimation.COUNT_UP)],
        ),
    ]
    fixed, _ = apply_overlay_ledger(story, shots)
    assert _values(fixed, "mayor_vex") == [[("0", "11")], [("11", "12")]]
    assert _values(fixed, "mira") == [[], []]
    _assert_idempotent(story, fixed)


def test_role_style_ids_attribute_numbers_named_by_role(story: StorySpec) -> None:
    characters = [
        character.model_copy(update={"id": "the_old_man", "name": "Osric"})
        if character.id == "mayor_vex"
        else character
        for character in story.characters
    ]
    role_story = story.model_copy(update={"characters": characters})
    shots = [
        _shot("He swore he paid.", ["the_old_man"], [_number("the_old_man", "4")]),
        _shot(
            "The old man's 11 became 12.",
            ["the_old_man", "mira"],
            [_number("the_old_man", "4", end_text="5", animation=OverlayAnimation.COUNT_UP)],
        ),
    ]
    fixed, _ = apply_overlay_ledger(role_story, shots)
    assert _values(fixed, "the_old_man") == [[("11", None)], [("11", "12")]]


def test_twist_that_moves_the_fixed_number_to_another_character_clears_it_from_the_protagonist(
    fixed_story: StorySpec,
) -> None:
    shots = [
        _shot("Every lie shows above the liar.", ["mira"], [_number("mira", "7")], beat=ShotBeat.RULE),
        _shot("Day after day, the 7 never moved.", ["mira"], [_number("mira", "7")]),
        _shot("The red 7 hung over Ivy, not the child.", ["ivy", "mira"], [_number("ivy", "7")], beat=ShotBeat.TWIST),
        _shot("The child walked into the trees.", ["mira"], [_number("mira", "7")], beat=ShotBeat.TWIST),
        _shot("It had never been hers.", ["mira"], [_number("mira", "7")], beat=ShotBeat.ENDING),
    ]
    fixed, notes = apply_overlay_ledger(fixed_story, shots)
    mira = _values(fixed, "mira")
    assert mira[0] == mira[1] == [("7", None)]
    assert mira[3] == mira[4] == []
    assert _values(fixed, "ivy")[2] == [("7", None)]
    assert any("belonged to another" in note for note in notes)
    _assert_idempotent(fixed_story, fixed)


def test_a_number_that_appears_is_the_value_after_the_change(story: StorySpec) -> None:
    """ "A red 1 flickered above her" / "A 2." / "The 3 bloomed" count up 0->1->2->3, one lie at a time."""
    shots = [
        _shot(
            '"No," said Ivy. A red 1 flickered above her.',
            ["ivy"],
            [_number("ivy", "1", end_text="2", animation=OverlayAnimation.COUNT_UP)],
        ),
        _shot(
            '"Nothing." A 2.',
            ["ivy", "mira"],
            [_number("ivy", "2", end_text="3", animation=OverlayAnimation.COUNT_UP)],
        ),
        _shot(
            "The 3 bloomed, red as a wound.",
            ["ivy"],
            [_number("ivy", "3", end_text="4", animation=OverlayAnimation.COUNT_UP)],
        ),
    ]
    fixed, _ = apply_overlay_ledger(story, shots)
    assert _values(fixed, "ivy") == [[("0", "1")], [("1", "2")], [("2", "3")]]
    _assert_idempotent(story, fixed)


def test_rule_shot_never_pins_a_lie_on_an_unnamed_bystander(story: StorySpec) -> None:
    shots = [
        _shot("Each lie made the red number overhead rise.", ["ivy", "mira"], beat=ShotBeat.RULE),
        _shot("Ivy lied, and her number rose.", ["ivy"], beat=ShotBeat.ESCALATION),
    ]
    changed, _ = show_number_changes(story, shots)
    rule_overlays = changed[0].overlays
    assert rule_overlays and all(overlay.actor_id is None for overlay in rule_overlays)
    assert [(o.actor_id, o.end_text) for o in changed[1].overlays] == [("ivy", "1")]


def test_merging_shots_keeps_one_overlay_per_actor(story: StorySpec) -> None:
    first = _shot("The 7 never moved,", ["mira"], [_number("mira", "7")])
    second = _shot("not once.", ["mira"], [_number("mira", "7")])
    merged = merge_shots(first, second, second_is_last=False)
    assert [(o.actor_id, o.text) for o in merged.overlays] == [("mira", "7")]
    changing = _shot(
        "Then it rose.", ["mira"], [_number("mira", "7", end_text="8", animation=OverlayAnimation.COUNT_UP)]
    )
    merged = merge_shots(first, changing, second_is_last=False)
    assert [(o.text, o.end_text) for o in merged.overlays] == [("7", "8")]


def test_successive_values_narrated_in_one_shot_continue_from_the_last_shown_value(story: StorySpec) -> None:
    """ "A 1 appeared." then "A 2. ... A 3." in the next shot: the 2 is reached in that shot, not before it."""
    shots = [
        _shot("Ivy lied to keep her safe. A 1 appeared above her.", ["ivy"], [_number("ivy", "0", end_text="1")]),
        _shot(
            '"She is sleeping." A 2. "She is mine." A 3.',
            ["ivy"],
            [_number("ivy", "1", end_text="3", animation=OverlayAnimation.COUNT_UP)],
        ),
        _shot("The numbers rose all winter. 5. 7. 9.", ["ivy"], [_number("ivy", "3", end_text="9")]),
    ]
    shots = [
        shot.model_copy(
            update={
                "overlays": [
                    overlay.model_copy(update={"animation": OverlayAnimation.COUNT_UP}) for overlay in shot.overlays
                ]
            }
        )
        for shot in shots
    ]
    fixed, _ = apply_overlay_ledger(story, shots)
    assert _values(fixed, "ivy") == [[("0", "1")], [("1", "3")], [("3", "9")]]
    _assert_idempotent(story, fixed)


def test_a_bare_then_value_continues_the_count_in_the_same_shot(story: StorySpec) -> None:
    """ "A red 3 bloomed above her. Then 4." shows 3 -> 4, and "Her 4 had become a 6" continues from 4."""
    count_up = OverlayAnimation.COUNT_UP
    shots = [
        _shot("A red 3 bloomed above Ivy. Then 4.", ["ivy"], [_number("ivy", "3", end_text="4", animation=count_up)]),
        _shot("Ivy looked at the floor.", ["ivy"], [_number("ivy", "4")]),
        _shot("Her 4 had become a 6.", ["ivy"], [_number("ivy", "4", end_text="6", animation=count_up)]),
    ]
    fixed, notes = apply_overlay_ledger(story, shots)
    assert _values(fixed, "ivy") == [[("3", "4")], [("4", None)], [("4", "6")]], notes
    _assert_idempotent(story, fixed)


def test_count_up_ends_on_the_value_the_narration_states(story: StorySpec) -> None:
    """ "The 14 glowed." after a 13: the shot's count_up runs 13 -> 14 and ends on the stated 14."""
    shots = [
        _shot("A 13 flickered red. The child nodded.", ["ivy", "mira"], [_number("ivy", "13")]),
        _shot(
            '"She is good," her mother told the dark. The 14 glowed.',
            ["ivy"],
            [_number("ivy", "12", end_text="13", animation=OverlayAnimation.COUNT_UP)],
        ),
    ]
    fixed, _ = apply_overlay_ledger(story, shots)
    assert _values(fixed, "ivy") == [[("13", None)], [("13", "14")]]
    _assert_idempotent(story, fixed)


def test_hook_keeps_the_number_its_narration_states(fixed_story: StorySpec) -> None:
    """The hook ("born with a 0 above her head") always shows that 0, even after thinning."""
    protagonist = fixed_story.protagonist_id
    shots = [
        _shot(
            "The child was born with a 0 above her head,",
            [protagonist],
            [_number(protagonist, "0")],
            beat=ShotBeat.HOOK,
        ),
        _shot("and it never moved.", [protagonist], [_number(protagonist, "0")], beat=ShotBeat.HOOK),
        *[_shot("The bakery smelled of rain.", ["ivy"], beat=ShotBeat.SETUP) for _ in range(3)],
    ]
    fixed, _ = apply_overlay_ledger(fixed_story, shots)
    overlays, _ = thin_overlays(fixed_story, [_view(shot) for shot in fixed])
    hook = [(o.actor_id, o.text, o.end_text) for o in overlays[0]]
    assert hook == [(protagonist, "0", None)]
