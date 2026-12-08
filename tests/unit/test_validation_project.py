"""Deterministic project validation: runtime, references, completeness, captions, narration."""

from __future__ import annotations

import pytest

from storyforge.agents.director import run_director
from storyforge.agents.writer import run_writer
from storyforge.models import ProjectSpec, RenderSettings
from storyforge.models.enums import Severity
from storyforge.models.specs import CaptionSegment, CaptionSpec, ShotSpec
from storyforge.pipeline.planner import build_scene
from storyforge.pipeline.validation import validate_project
from storyforge.providers.fixture import FixtureProvider

PROMPT = "In this town, every lie appears as a number above your head"


@pytest.fixture(scope="module")
def project() -> ProjectSpec:
    provider = FixtureProvider()
    story, _ = run_writer(provider, prompt=PROMPT, duration_s=120, seed=5)
    draft, _ = run_director(provider, story=story, duration_s=120, seed=5)
    scene = build_scene(story, draft, duration_s=120, seed=5)
    return ProjectSpec(
        job_id="job_validate", prompt=PROMPT, seed=5, model="fixture", story=story, scene=scene, render=RenderSettings()
    )


def _codes(project: ProjectSpec, severity: Severity | None = None) -> set[str]:
    report = validate_project(project)
    return {issue.code for issue in report.issues if severity is None or issue.severity == severity}


def _replace_shot(project: ProjectSpec, index: int, **updates: object) -> ProjectSpec:
    shots = list(project.scene.shots)
    shots[index] = shots[index].model_copy(update=updates)
    return project.model_copy(update={"scene": project.scene.model_copy(update={"shots": shots})})


def test_valid_project_passes(project: ProjectSpec) -> None:
    report = validate_project(project)
    assert report.source == "validator"
    assert report.passed, [issue.message for issue in report.blocking_issues()]
    assert all(report.checks.values())
    assert report.details["shot_count"] == len(project.scene.shots)


def test_missing_ending_detected(project: ProjectSpec) -> None:
    broken = _replace_shot(project, len(project.scene.shots) - 1, beat="twist")
    report = validate_project(broken)
    assert not report.passed
    assert "missing_ending" in {issue.code for issue in report.blocking_issues()}
    assert report.checks["ending"] is False


def test_missing_rule_detected_but_a_twist_is_optional(project: ProjectSpec) -> None:
    shots = [
        shot.model_copy(update={"beat": "escalation"}) if shot.beat in ("twist", "rule") else shot
        for shot in project.scene.shots
    ]
    broken = project.model_copy(update={"scene": project.scene.model_copy(update={"shots": shots})})
    report = validate_project(broken)
    messages = " ".join(issue.message for issue in report.issues if issue.code == "missing_beat")
    assert "'twist'" not in messages
    assert "'rule'" in messages


def test_word_count_and_narration_mismatch(project: ProjectSpec) -> None:
    story = project.story.model_copy(update={"narration": "A very short story."})
    broken = project.model_copy(update={"story": story})
    codes = {issue.code for issue in validate_project(broken).blocking_issues()}
    assert {"word_count", "narration_mismatch"} <= codes


def test_word_count_error_is_not_sent_to_repair(project: ProjectSpec) -> None:
    story = project.story.model_copy(update={"narration": "A very short story."})
    broken = project.model_copy(update={"story": story})
    issue = next(issue for issue in validate_project(broken).issues if issue.code == "word_count")
    assert issue.severity == Severity.ERROR and not issue.repairable


def test_missing_in_this_opening_is_a_warning(project: ProjectSpec) -> None:
    assert "missing_in_this_opening" not in {issue.code for issue in validate_project(project).issues}
    story = project.story.model_copy(update={"narration": "Once, " + project.story.narration})
    broken = project.model_copy(update={"story": story})
    issue = next(issue for issue in validate_project(broken).issues if issue.code == "missing_in_this_opening")
    assert issue.severity == Severity.WARNING and not issue.repairable


def test_shot_count_and_runtime_relative_to_target(project: ProjectSpec) -> None:
    story = project.story.model_copy(update={"target_duration_s": 90.0})
    broken = project.model_copy(update={"story": story})
    report = validate_project(broken)
    assert "shot_count" in {issue.code for issue in report.blocking_issues()}
    assert "runtime_out_of_range" in {issue.code for issue in report.issues}


def test_runtime_absolute_range_is_blocking(project: ProjectSpec) -> None:
    shots = [shot.model_copy(update={"duration_s": 2.0}) for shot in project.scene.shots]
    broken = project.model_copy(update={"scene": project.scene.model_copy(update={"shots": shots})})
    assert "runtime_out_of_range" in {issue.code for issue in validate_project(broken).blocking_issues()}


def test_caption_too_long_detected(project: ProjectSpec) -> None:
    long_segment = CaptionSegment.model_construct(
        text="one two three four five six seven eight nine ten eleven", start_s=0.0, end_s=1.0, emphasized_words=[]
    )
    broken = _replace_shot(
        project, 2, captions=CaptionSpec.model_construct(style="storyforge_bold", segments=[long_segment])
    )
    issues = [issue for issue in validate_project(broken).issues if issue.code == "caption_too_long"]
    assert issues and issues[0].shot_ids == ["shot_03"]


def test_shot_too_short_detected(project: ProjectSpec) -> None:
    broken = _replace_shot(project, 4, duration_s=0.8)
    issues = [issue for issue in validate_project(broken).issues if issue.code == "shot_too_short"]
    assert issues and issues[0].shot_ids == ["shot_05"]


def test_missing_transforms_detected(project: ProjectSpec) -> None:
    shot = project.scene.shots[1]
    action = shot.actions[0].model_copy(update={"start": None})
    camera = shot.camera.model_copy(update={"end": None})
    broken = _replace_shot(project, 1, actions=[action, *shot.actions[1:]], camera=camera)
    codes = _codes(broken, Severity.ERROR)
    assert {"missing_transform", "missing_camera_transform"} <= codes


def test_transform_out_of_range_detected(project: ProjectSpec) -> None:
    shot = project.scene.shots[1]
    assert shot.actions[0].start is not None
    moved = shot.actions[0].start.model_copy(update={"x": 5.9})
    action = shot.actions[0].model_copy(update={"start": moved})
    broken = _replace_shot(project, 1, actions=[action, *shot.actions[1:]])
    assert "transform_out_of_range" in _codes(broken, Severity.ERROR)


def test_unknown_reference_detected(project: ProjectSpec) -> None:
    shot = project.scene.shots[0]
    action = shot.actions[0].model_copy(update={"look_at_actor_id": "ghost"})
    broken = _replace_shot(project, 0, actions=[action, *shot.actions[1:]])
    issues = [issue for issue in validate_project(broken).issues if issue.code == "unknown_reference"]
    assert issues and issues[0].field_path == "scene.shots.shot_01.actions.look_at_actor_id"
    unknown_location = _replace_shot(project, 3, location_id="moon_base")
    assert "unknown_reference" in _codes(unknown_location, Severity.ERROR)


def test_unsupported_value_detected(project: ProjectSpec) -> None:
    shot = project.scene.shots[0]
    action = shot.actions[0].model_copy(update={"clip": "moonwalk"})
    broken = _replace_shot(project, 0, actions=[action, *shot.actions[1:]])
    assert "unsupported_value" in _codes(broken, Severity.ERROR)


def test_timeline_gap_detected(project: ProjectSpec) -> None:
    shots = list(project.scene.shots)
    shots[2], shots[3] = shots[3], shots[2]
    broken = project.model_copy(update={"scene": project.scene.model_copy(update={"shots": shots})})
    assert "timeline_gap" in _codes(broken, Severity.ERROR)


def test_cast_size_detected(project: ProjectSpec) -> None:
    story = project.story.model_copy(update={"characters": project.story.characters[:1]})
    broken = project.model_copy(update={"story": story})
    assert "cast_size" in _codes(broken, Severity.ERROR)


def test_validator_report_is_deterministic(project: ProjectSpec) -> None:
    assert validate_project(project) == validate_project(project)


def test_shot_spec_is_strict(project: ProjectSpec) -> None:
    data = project.scene.shots[0].model_dump(mode="json")
    data["captions"]["segments"][0]["text"] = "x" * 60
    with pytest.raises(ValueError):
        ShotSpec.model_validate(data)


def test_repeated_narration_line_is_flagged_but_refrains_and_the_echo_are_not(project: ProjectSpec) -> None:
    assert "repeated_narration_line" not in _codes(project)
    line = "The judge lowered his hand."
    repeated = _replace_shot(project, 3, narration=line)
    repeated = _replace_shot(repeated, 6, narration=line)
    report = validate_project(repeated)
    issues = [issue for issue in report.issues if issue.code == "repeated_narration_line"]
    assert len(issues) == 1
    assert issues[0].severity == Severity.WARNING
    assert issues[0].shot_ids == [repeated.scene.shots[3].id, repeated.scene.shots[6].id]
    callback = _replace_shot(_replace_shot(project, 3, narration=line), 12, narration=line)
    assert "repeated_narration_line" not in _codes(callback)
    refrain = _replace_shot(_replace_shot(project, 3, narration="Not yet."), 6, narration="Not yet.")
    assert "repeated_narration_line" not in _codes(refrain)
    first = project.scene.shots[0].narration
    echo = _replace_shot(project, len(project.scene.shots) - 1, narration=first)
    assert "repeated_narration_line" not in _codes(echo)
    # The closing echo split across the last two shots ("...never moved;" / "her mother looked away.").
    last = len(project.scene.shots) - 1
    head = first.rstrip(".!?") + ";"
    split = _replace_shot(_replace_shot(project, last - 1, narration=head), last, narration="and nothing else did.")
    split_story = split.story.model_copy(
        update={"narration": " ".join(shot.narration for shot in split.scene.shots if shot.narration.strip())}
    )
    split = split.model_copy(update={"story": split_story})
    assert "repeated_narration_line" not in _codes(split)


def test_negated_change_after_the_verb_is_not_a_narrated_change() -> None:
    from storyforge.pipeline.validation import narration_mentions_number_change

    assert not narration_mentions_number_change("To a red number above the liar's head. Truth changes nothing.")
    assert narration_mentions_number_change("Her number changed to 3.")
    assert narration_mentions_number_change("Truth changes nothing, but the 7 rose.")


# -- location and motion variety ---------------------------------------------------


def _with_shots(project: ProjectSpec, shots: list[ShotSpec]) -> ProjectSpec:
    return project.model_copy(update={"scene": project.scene.model_copy(update={"shots": shots})})


def _variety_issue(project: ProjectSpec, code: str):
    return next((issue for issue in validate_project(project).issues if issue.code == code), None)


def test_spread_out_storyboard_passes_variety_checks(project: ProjectSpec) -> None:
    codes = _codes(project)
    assert "location_overuse" not in codes
    assert "idle_overuse" not in codes


def test_one_location_holding_most_shots_is_blocking(project: ProjectSpec) -> None:
    busiest = project.scene.shots[0].location_id
    shots = [shot.model_copy(update={"location_id": busiest}) for shot in project.scene.shots]
    issue = _variety_issue(_with_shots(project, shots), "location_overuse")
    assert issue is not None
    assert issue.severity == Severity.ERROR
    allowed = int(0.6 * len(shots))
    assert len(issue.shot_ids) == len(shots) - allowed
    # The hook and the final shot are never asked to move.
    assert shots[0].id not in issue.shot_ids
    assert shots[-1].id not in issue.shot_ids
    assert "never shown" in issue.message


def test_mostly_idle_storyboard_is_blocking_and_flags_the_excess(project: ProjectSpec) -> None:
    shots = [
        shot.model_copy(update={"actions": [action.model_copy(update={"clip": "idle"}) for action in shot.actions]})
        for shot in project.scene.shots
    ]
    issue = _variety_issue(_with_shots(project, shots), "idle_overuse")
    assert issue is not None
    assert issue.severity == Severity.ERROR
    idle = sum(1 for shot in shots if shot.actions)
    assert len(issue.shot_ids) == idle - int(0.35 * len(shots))
    assert len(set(issue.shot_ids)) == len(issue.shot_ids)


def test_short_storyboards_skip_variety_checks(project: ProjectSpec) -> None:
    busiest = project.scene.shots[0].location_id
    shots = [shot.model_copy(update={"location_id": busiest}) for shot in project.scene.shots[:5]]
    assert _variety_issue(_with_shots(project, shots), "location_overuse") is None


def test_storyboard_of_actors_facing_the_camera_is_blocking(project: ProjectSpec) -> None:
    shots = [
        shot.model_copy(update={"actions": [action.model_copy(update={"facing": "camera"}) for action in shot.actions]})
        for shot in project.scene.shots
    ]
    issue = _variety_issue(_with_shots(project, shots), "presenter_overuse")
    assert issue is not None
    assert issue.severity == Severity.ERROR
    presenter = sum(1 for shot in shots if shot.actions)
    assert len(issue.shot_ids) == presenter - int(0.3 * len(shots))


def test_spread_out_storyboard_is_not_a_presenter_video(project: ProjectSpec) -> None:
    assert "presenter_overuse" not in _codes(project)
