"""Tests for QA-driven repair planning and deterministic shot fixes."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_qa_support import SHOT_COUNT, build_project, build_shot

from storyforge.models.enums import AnimationClip, CameraPreset, LightingMood, Severity
from storyforge.models.reports import QualityIssue, QualityReport, RepairRequest
from storyforge.models.specs import MAX_FINAL_SHOT_DURATION_S, ProjectSpec
from storyforge.qa.checks import required_duration_token
from storyforge.qa.repair_planner import apply_deterministic_fixes, invalidate_shot_cache, plan_qa_repair


def _issue(
    code: str,
    shot_ids: list[str],
    *,
    severity: Severity = Severity.ERROR,
    repairable: bool = True,
    suggestion: str | None = None,
) -> QualityIssue:
    return QualityIssue(
        code=code,
        severity=severity,
        message=f"{code} in {', '.join(shot_ids) or 'story'}",
        shot_ids=shot_ids,
        repairable=repairable,
        suggestion=suggestion,
    )


def _report(*issues: QualityIssue) -> QualityReport:
    blocking = any(issue.severity in (Severity.ERROR, Severity.CRITICAL) for issue in issues)
    return QualityReport(source="qa", passed=not blocking, issues=list(issues))


def _assert_only_changed(before: ProjectSpec, after: ProjectSpec, changed: set[str]) -> None:
    assert before.story.stable_hash() == after.story.stable_hash()
    for old, new in zip(before.scene.shots, after.scene.shots, strict=True):
        if old.id in changed:
            assert old.stable_hash() != new.stable_hash()
        else:
            assert old.stable_hash() == new.stable_hash(), old.id


@pytest.fixture(autouse=True)
def _testing_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STORYFORGE_TESTING", "1")


def test_plan_targets_only_repairable_shot_issues() -> None:
    project = build_project()
    report = _report(
        _issue("black_frames", ["shot_03"]),
        _issue("long_silence", ["shot_05"], repairable=False),
        _issue("captions_outside_safe_zone", ["shot_06"], repairable=False),
        _issue("final_missing", []),
        _issue("frozen_frames", ["shot_09", "shot_10"], severity=Severity.WARNING),
        _issue("character_color_not_visible", ["shot_11"], severity=Severity.WARNING, repairable=False),
        _issue("dark_frames", ["shot_99"], severity=Severity.WARNING),
    )
    request = plan_qa_repair(report, project, 1)
    assert request is not None
    assert request.source == "qa"
    assert request.iteration == 1
    assert request.target_shot_ids == ["shot_03", "shot_09", "shot_10"]
    assert {issue.code for issue in request.issues} == {"black_frames", "frozen_frames"}
    assert request.story_fields == []
    assert "shot_03" in request.instructions


def test_plan_returns_none_without_repairable_issues_or_past_iteration_limit() -> None:
    project = build_project()
    unrepairable = _report(_issue("long_silence", ["shot_02"], repairable=False))
    assert plan_qa_repair(unrepairable, project, 1) is None
    assert plan_qa_repair(_report(), project, 1) is None
    repairable = _report(_issue("black_frames", ["shot_02"]))
    assert plan_qa_repair(repairable, project, 3) is None
    assert plan_qa_repair(repairable, project, 0) is None
    assert plan_qa_repair(repairable, project, 2) is not None


def test_dark_frames_brighten_lighting_only_on_target() -> None:
    shots = [build_shot(sequence) for sequence in range(1, SHOT_COUNT + 1)]
    shots[2] = build_shot(3, lighting=LightingMood.NIGHT)
    shots[4] = build_shot(5, lighting=LightingMood.SUSPENSE)
    shots[7] = build_shot(8, lighting=LightingMood.NIGHT)
    project = build_project(shots)
    request = plan_qa_repair(
        _report(_issue("black_frames", ["shot_03"]), _issue("dark_frames", ["shot_05"], severity=Severity.WARNING)),
        project,
        1,
    )
    assert request is not None
    fixed = apply_deterministic_fixes(project, request)
    assert fixed is not None
    repaired, result = fixed
    assert repaired.scene.shot("shot_03").lighting_mood == LightingMood.GOLDEN_HOUR
    assert repaired.scene.shot("shot_05").lighting_mood == LightingMood.DRAMATIC
    assert repaired.scene.shot("shot_08").lighting_mood == LightingMood.NIGHT
    assert result.changed_shot_ids == ["shot_03", "shot_05"]
    assert "scene.shots.shot_03.lighting_mood" in result.changed_paths
    assert "shot_08" in result.unchanged_shot_ids
    _assert_only_changed(project, repaired, {"shot_03", "shot_05"})


def test_frozen_shot_gets_active_clip_and_moving_camera() -> None:
    shots = [build_shot(sequence) for sequence in range(1, SHOT_COUNT + 1)]
    shots[5] = build_shot(6, clip=AnimationClip.IDLE, preset=CameraPreset.STATIC_MEDIUM)
    shots[6] = build_shot(7, clip=AnimationClip.BREATHE, preset=CameraPreset.STATIC_MEDIUM)
    project = build_project(shots)
    request = RepairRequest(
        iteration=1,
        source="qa",
        issues=[_issue("frozen_frames", ["shot_06"])],
        target_shot_ids=["shot_06"],
    )
    fixed = apply_deterministic_fixes(project, request)
    assert fixed is not None
    repaired, result = fixed
    shot = repaired.scene.shot("shot_06")
    assert shot.camera.preset == CameraPreset.SLOW_PUSH_IN
    assert shot.actions[0].clip not in (AnimationClip.IDLE, AnimationClip.BREATHE)
    assert shot.actions[0].intensity >= 0.6
    assert shot.camera.start is not None and shot.camera.end is not None
    assert repaired.scene.shot("shot_07").actions[0].clip == AnimationClip.BREATHE
    assert result.changed_shot_ids == ["shot_06"]
    _assert_only_changed(project, repaired, {"shot_06"})


def test_overflow_extends_duration_from_issue_hint() -> None:
    project = build_project()
    request = RepairRequest(
        iteration=2,
        source="qa",
        issues=[
            _issue("narration_overflow", ["shot_04"], suggestion=f"Extend. {required_duration_token(2.2)}"),
            _issue("final_hold_short", ["shot_14"], suggestion=f"Extend. {required_duration_token(9.5)}"),
        ],
        target_shot_ids=["shot_04", "shot_14"],
    )
    fixed = apply_deterministic_fixes(project, request)
    assert fixed is not None
    repaired, result = fixed
    assert repaired.scene.shot("shot_04").duration_s == pytest.approx(2.2)
    assert repaired.scene.shot("shot_14").duration_s == pytest.approx(MAX_FINAL_SHOT_DURATION_S)
    assert result.iteration == 2
    assert set(result.changed_shot_ids) == {"shot_04", "shot_14"}
    _assert_only_changed(project, repaired, {"shot_04", "shot_14"})


def test_rerender_only_issues_keep_spec_and_report_targets() -> None:
    project = build_project()
    request = RepairRequest(
        iteration=1,
        source="qa",
        issues=[_issue("magenta_pixels", ["shot_02"]), _issue("shot_missing_render", ["shot_05"])],
        target_shot_ids=["shot_02", "shot_05"],
    )
    fixed = apply_deterministic_fixes(project, request)
    assert fixed is not None
    repaired, result = fixed
    assert repaired.stable_hash() == project.stable_hash()
    assert result.changed_shot_ids == []
    assert "re-render" in result.notes


def test_no_deterministic_fix_returns_none() -> None:
    project = build_project()
    bright = build_project()
    request = RepairRequest(
        iteration=1,
        source="qa",
        issues=[_issue("ending_beat_missing", ["shot_14"])],
        target_shot_ids=["shot_14"],
    )
    assert apply_deterministic_fixes(project, request) is None
    already_bright = RepairRequest(
        iteration=1,
        source="qa",
        issues=[_issue("dark_frames", ["shot_02"], severity=Severity.WARNING)],
        target_shot_ids=["shot_02"],
    )
    assert bright.scene.shot("shot_02").lighting_mood == LightingMood.WARM_DAY
    assert apply_deterministic_fixes(bright, already_bright) is None
    untargeted = RepairRequest(
        iteration=1,
        source="qa",
        issues=[_issue("black_frames", ["shot_03"])],
        target_shot_ids=["shot_77"],
    )
    assert apply_deterministic_fixes(project, untargeted) is None


def test_invalidate_shot_cache_removes_only_requested_stamps(tmp_path: Path) -> None:
    shots_dir = tmp_path / "shots"
    shots_dir.mkdir()
    for shot_id in ("shot_01", "shot_02"):
        (shots_dir / f"{shot_id}.cache.json").write_text("{}", encoding="utf-8")
    removed = invalidate_shot_cache(tmp_path, ["shot_02", "shot_09"])
    assert removed == [shots_dir / "shot_02.cache.json"]
    assert (shots_dir / "shot_01.cache.json").exists()


@pytest.mark.parametrize("code", ["final_duration_target_mismatch", "final_duration_out_of_range"])
def test_duration_issues_never_trigger_a_shot_repair(code: str) -> None:
    project = build_project()
    # Even if an issue were (wrongly) marked repairable and pinned to the last shot,
    # the repair loop must not try to squeeze or stretch shots to hit a runtime.
    report = _report(_issue(code, [f"shot_{SHOT_COUNT:02d}"], repairable=True))
    assert plan_qa_repair(report, project, iteration=1) is None
    warning = _report(_issue(code, [], severity=Severity.WARNING, repairable=False))
    assert warning.passed
    assert plan_qa_repair(warning, project, iteration=1) is None
