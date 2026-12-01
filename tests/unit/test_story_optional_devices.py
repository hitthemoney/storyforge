"""Twist and mirrored ending are optional (STORYREVISOR.md V and VIII): director, validator and critic agree."""

from __future__ import annotations

import pytest

from storyforge.agents.critic import critic_report
from storyforge.agents.director import normalize_beats, run_director
from storyforge.agents.drafts import (
    ActionDraft,
    CameraDraft,
    CriticIssue,
    CriticOutput,
    CriticScores,
    ShotBeat,
    ShotDraft,
    beat_rank,
)
from storyforge.agents.writer import run_writer
from storyforge.models import ProjectSpec, RenderSettings
from storyforge.models.enums import AnimationClip, CameraPreset, Expression, Severity
from storyforge.models.specs import StoryBeats, story_has_twist
from storyforge.pipeline.planner import build_scene
from storyforge.pipeline.validation import validate_project
from storyforge.providers.fixture import FixtureProvider

PROMPT = "In this town, every lie appears as a number above your head"


def _project(*, twist: str | None) -> ProjectSpec:
    provider = FixtureProvider()
    story, _ = run_writer(provider, prompt=PROMPT, duration_s=120, seed=11)
    if twist is not None:
        story = story.model_copy(update={"beats": story.beats.model_copy(update={"twist": twist})})
    draft, _ = run_director(provider, story=story, duration_s=120, seed=11)
    scene = build_scene(story, draft, duration_s=120, seed=11)
    return ProjectSpec(
        job_id="job_optional",
        prompt=PROMPT,
        seed=11,
        model="fixture",
        story=story,
        scene=scene,
        render=RenderSettings(),
    )


@pytest.fixture(scope="module")
def no_twist_project() -> ProjectSpec:
    return _project(twist="none")


@pytest.fixture(scope="module")
def twist_project() -> ProjectSpec:
    return _project(twist=None)


@pytest.mark.parametrize(
    ("text", "expected"),
    [("", False), ("none", False), ("None.", False), ("no twist", False), ("The keeper lied all along.", True)],
)
def test_story_has_twist(text: str, expected: bool) -> None:
    assert story_has_twist(text) is expected


def test_story_beats_accept_an_empty_twist() -> None:
    beats = StoryBeats(hook="h", rule="r", setup="s", escalation=["a", "b"], ending="e")
    assert beats.twist == "" and not beats.has_twist
    assert StoryBeats.model_validate({**beats.model_dump(), "twist": "none"}).has_twist is False


def test_climax_ranks_with_twist_before_the_ending() -> None:
    assert beat_rank(ShotBeat.CLIMAX) == beat_rank(ShotBeat.TWIST)
    assert beat_rank(ShotBeat.ESCALATION) < beat_rank(ShotBeat.CLIMAX) < beat_rank(ShotBeat.ENDING)


def _shot(beat: ShotBeat, words: int = 10) -> ShotDraft:
    return ShotDraft(
        beat=beat,
        description="A quiet moment.",
        location_id="plaza",
        narration=" ".join(["word"] * words) + ".",
        actions=[ActionDraft(actor_id="mira", clip=AnimationClip.IDLE, expression=Expression.NEUTRAL)],
        camera=CameraDraft(preset=CameraPreset.STATIC_MEDIUM, subject_actor_id="mira"),
    )


@pytest.mark.parametrize(("has_twist", "late"), [(True, ShotBeat.TWIST), (False, ShotBeat.CLIMAX)])
def test_normalized_late_beats_follow_the_story(has_twist: bool, late: ShotBeat) -> None:
    shots = [_shot(ShotBeat.HOOK)] + [_shot(ShotBeat.ESCALATION) for _ in range(18)] + [_shot(ShotBeat.ENDING)]
    beats = [shot.beat for shot in normalize_beats(shots, has_twist)]
    other = ShotBeat.CLIMAX if late == ShotBeat.TWIST else ShotBeat.TWIST
    assert late in beats and other not in beats
    first = beats.index(late)
    assert len(beats) - first <= 0.2 * len(beats) + 1
    assert beats[0] == ShotBeat.HOOK and beats[-1] == ShotBeat.ENDING


def test_story_without_a_twist_validates_with_climax_beats(no_twist_project: ProjectSpec) -> None:
    beats = [shot.beat for shot in no_twist_project.scene.shots]
    assert "climax" in beats and "twist" not in beats
    report = validate_project(no_twist_project)
    codes = {issue.code for issue in report.issues}
    assert report.passed, [issue.message for issue in report.blocking_issues()]
    for code in ("twist_timing", "beat_order", "missing_beat", "missing_echo"):
        assert code not in codes, code


def test_twist_timing_is_a_warning_only_when_a_twist_exists(
    twist_project: ProjectSpec, no_twist_project: ProjectSpec
) -> None:
    for project, beat in ((twist_project, "twist"), (no_twist_project, "climax")):
        shots = list(project.scene.shots)
        middle = len(shots) // 2
        shots[middle] = shots[middle].model_copy(update={"beat": beat})
        early = project.model_copy(update={"scene": project.scene.model_copy(update={"shots": shots})})
        timing = [issue for issue in validate_project(early).issues if issue.code == "twist_timing"]
        if beat == "twist":
            assert timing and all(issue.severity == Severity.WARNING for issue in timing)
        else:
            assert not timing


def test_last_line_without_echo_is_not_flagged(no_twist_project: ProjectSpec) -> None:
    shots = list(no_twist_project.scene.shots)
    shots[-1] = shots[-1].model_copy(update={"narration": "The door stayed shut."})
    joined = " ".join(shot.narration for shot in shots if shot.narration.strip())
    project = no_twist_project.model_copy(
        update={
            "scene": no_twist_project.scene.model_copy(update={"shots": shots}),
            "story": no_twist_project.story.model_copy(update={"narration": joined}),
        }
    )
    assert "missing_echo" not in {issue.code for issue in validate_project(project).issues}


def _critic(issues: list[CriticIssue]) -> CriticOutput:
    scores = CriticScores(
        coherence=8,
        character_consistency=8,
        visual_coverage=8,
        ending_resolution=8,
        hook_strength=8,
        twist_strength=8,
    )
    return CriticOutput(issues=issues, scores=scores, passed=False)


def test_critic_twist_and_echo_codes_never_block_a_story_without_a_twist(
    no_twist_project: ProjectSpec, twist_project: ProjectSpec
) -> None:
    last = no_twist_project.scene.shots[-1].id
    issues = [
        CriticIssue(code="weak_twist", severity=Severity.ERROR, message="No real twist.", shot_ids=[last]),
        CriticIssue(code="missing_echo", severity=Severity.ERROR, message="No echo.", shot_ids=[last]),
    ]
    report = critic_report(_critic(issues), no_twist_project)
    assert report.passed and {issue.severity for issue in report.issues} == {Severity.INFO}
    with_twist = critic_report(_critic(issues), twist_project)
    severities = {issue.code: issue.severity for issue in with_twist.issues}
    assert severities == {"weak_twist": Severity.ERROR, "missing_echo": Severity.INFO}


def test_critic_comforting_ending_still_blocks(no_twist_project: ProjectSpec) -> None:
    last = no_twist_project.scene.shots[-1].id
    issue = CriticIssue(code="comforting_ending", severity=Severity.ERROR, message="Too warm.", shot_ids=[last])
    assert not critic_report(_critic([issue]), no_twist_project).passed


def test_critic_twist_timing_is_at_most_a_warning(twist_project: ProjectSpec) -> None:
    last = twist_project.scene.shots[-1].id
    issue = CriticIssue(code="twist_timing", severity=Severity.ERROR, message="Twist too early.", shot_ids=[last])
    report = critic_report(_critic([issue]), twist_project)
    assert report.passed and report.issues[0].severity == Severity.WARNING
