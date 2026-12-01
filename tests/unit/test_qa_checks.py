"""End-to-end tests of ``storyforge.qa.checks.run_qa`` on synthetic FFmpeg media."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from test_qa_support import (
    TOTAL_DURATION_S,
    QAFixture,
    build_run,
    write_final_video,
    write_keyframe,
)

from storyforge.models.enums import Severity
from storyforge.models.reports import QualityReport
from storyforge.qa import checks
from storyforge.qa.checks import run_qa
from storyforge.qa.repair_planner import plan_qa_repair
from storyforge.renderers.base import ShotRenderReport

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg is required for QA tests")


@pytest.fixture(autouse=True)
def _deterministic_caption_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use QA's own ASS layout estimate so tests do not depend on the captions module's font metrics."""
    monkeypatch.setenv("STORYFORGE_TESTING", "1")
    monkeypatch.setattr(checks, "_caption_boxes", checks._estimate_caption_boxes)


@pytest.fixture(scope="module")
def base_run(tmp_path_factory: pytest.TempPathFactory) -> QAFixture:
    return build_run(tmp_path_factory.mktemp("qa_base"))


def _clone(base: QAFixture, destination: Path) -> QAFixture:
    shutil.copytree(base.run_dir, destination)
    remap = {str(base.run_dir): str(destination)}

    def moved(raw: str) -> str:
        for old, new in remap.items():
            if raw.startswith(old):
                return new + raw[len(old) :]
        return raw

    shot_results = {
        shot_id: result.model_copy(
            update={
                "video_path": moved(result.video_path),
                "report_path": moved(result.report_path),
                "keyframes": [moved(path) for path in result.keyframes],
            }
        )
        for shot_id, result in base.shot_results.items()
    }
    shot_audio = {
        shot_id: audio.model_copy(update={"path": moved(audio.path) if audio.path else None})
        for shot_id, audio in base.shot_audio.items()
    }
    return QAFixture(run_dir=destination, project=base.project, shot_results=shot_results, shot_audio=shot_audio)


def _run(fixture: QAFixture, **overrides: object) -> QualityReport:
    arguments: dict[str, object] = {
        "run_dir": fixture.run_dir,
        "project": fixture.project,
        "shot_results": fixture.shot_results,
        "shot_audio": fixture.shot_audio,
        "expected_duration_s": TOTAL_DURATION_S,
        # The synthetic fixture is far shorter than a real story; widen the hard range.
        "duration_range_s": (TOTAL_DURATION_S - 5.0, TOTAL_DURATION_S + 5.0),
    }
    arguments.update(overrides)
    return run_qa(**arguments)  # type: ignore[arg-type]


def _codes(report: QualityReport) -> set[str]:
    return {issue.code for issue in report.issues}


def _issue(report: QualityReport, code: str):
    return next(issue for issue in report.issues if issue.code == code)


def test_clean_run_passes_every_check(base_run: QAFixture, tmp_path: Path) -> None:
    fixture = _clone(base_run, tmp_path / "run")
    report = _run(fixture)
    assert report.source == "qa"
    assert report.passed, report.summary + json.dumps([issue.model_dump(mode="json") for issue in report.issues])
    assert all(report.checks.values()), report.checks
    for name in (
        "shots_rendered",
        "shot_frame_counts",
        "final_resolution",
        "final_aspect_ratio",
        "final_duration_timeline",
        "no_long_silence",
        "no_black_frames",
        "no_frozen_frames",
        "captions_safe_zone",
        "captions_match_narration",
        "narration_covers_story",
        "shot_timing",
        "characters_consistent",
        "characters_visible",
        "recognizable_ending",
        "final_frame_intentional",
        "no_magenta",
        "brightness",
    ):
        assert name in report.checks
    assert (fixture.run_dir / "qa" / "contact_sheet.png").exists()
    assert report.details["final"]["width"] == 180
    assert report.details["final_frame"]["faded_out"] is True
    assert plan_qa_repair(report, fixture.project, 1) is None


def test_black_frames_are_detected_and_mapped_to_shot(base_run: QAFixture, tmp_path: Path) -> None:
    fixture = _clone(base_run, tmp_path / "run")
    write_final_video(
        fixture.run_dir / "final.mp4",
        video_filters=["drawbox=c=black:t=fill:enable='between(t,6.1,7.3)'"],
    )
    report = _run(fixture)
    assert not report.passed
    issue = _issue(report, "black_frames")
    assert issue.severity == Severity.ERROR
    assert issue.shot_ids == ["shot_05"]
    assert issue.repairable
    request = plan_qa_repair(report, fixture.project, 1)
    assert request is not None
    assert request.target_shot_ids == ["shot_05"]


def test_long_silence_is_detected(base_run: QAFixture, tmp_path: Path) -> None:
    fixture = _clone(base_run, tmp_path / "run")
    write_final_video(fixture.run_dir / "final.mp4", audio_filters=["volume=enable='between(t,8,12)':volume=0"])
    report = _run(fixture)
    assert not report.checks["no_long_silence"]
    issue = _issue(report, "long_silence")
    assert "shot_07" in issue.shot_ids
    assert not issue.repairable


def test_frozen_sequence_is_detected(base_run: QAFixture, tmp_path: Path) -> None:
    fixture = _clone(base_run, tmp_path / "run")
    write_final_video(
        fixture.run_dir / "final.mp4",
        video_filters=["drawbox=c=gray:t=fill:enable='between(t,9.0,12.6)'"],
    )
    report = _run(fixture)
    issue = _issue(report, "frozen_frames")
    assert issue.severity == Severity.ERROR
    assert {"shot_07", "shot_08"} <= set(issue.shot_ids)
    request = plan_qa_repair(report, fixture.project, 1)
    assert request is not None
    assert set(request.target_shot_ids) == set(issue.shot_ids)


def test_resolution_mismatch_is_an_error(base_run: QAFixture, tmp_path: Path) -> None:
    fixture = _clone(base_run, tmp_path / "run")
    write_final_video(fixture.run_dir / "final.mp4", width=360, height=640)
    report = _run(fixture)
    assert not report.passed
    assert "final_resolution_mismatch" in _codes(report)
    assert report.checks["final_aspect_ratio"]


def test_missing_final_video_is_critical(base_run: QAFixture, tmp_path: Path) -> None:
    fixture = _clone(base_run, tmp_path / "run")
    (fixture.run_dir / "final.mp4").unlink()
    report = _run(fixture)
    assert not report.passed
    assert _issue(report, "final_missing").severity == Severity.CRITICAL
    assert not report.checks["no_black_frames"]


def test_caption_narration_mismatch_targets_shot(base_run: QAFixture, tmp_path: Path) -> None:
    fixture = _clone(base_run, tmp_path / "run")
    shots = list(fixture.project.scene.shots)
    altered = shots[3].model_copy(deep=True)
    altered.captions.segments[0] = altered.captions.segments[0].model_copy(update={"text": "Something else entirely"})
    shots[3] = altered
    project = fixture.project.model_copy(update={"scene": fixture.project.scene.model_copy(update={"shots": shots})})
    report = _run(fixture, project=project)
    issue = _issue(report, "captions_narration_mismatch")
    assert issue.shot_ids == ["shot_04"]
    assert not report.checks["captions_match_narration"]


def test_captions_outside_safe_zone(base_run: QAFixture, tmp_path: Path) -> None:
    fixture = _clone(base_run, tmp_path / "run")
    from test_qa_support import write_ass

    write_ass(fixture.run_dir / "captions.ass", fixture.project, y_position=300.0)
    report = _run(fixture)
    assert "captions_outside_safe_zone" in _codes(report)
    assert not report.checks["captions_safe_zone"]


def test_character_color_mismatch_and_missing_shirt_pixels(base_run: QAFixture, tmp_path: Path) -> None:
    fixture = _clone(base_run, tmp_path / "run")
    report_path = Path(fixture.shot_results["shot_06"].report_path)
    shot_report = ShotRenderReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    colors = {actor: dict(parts) for actor, parts in shot_report.character_colors.items()}
    colors["mira"]["shirt"] = "#00ff00"
    other_keyframe = fixture.run_dir / "frames" / "shot_06" / "frame_0000.png"
    write_keyframe(other_keyframe, shirt_color="#20c020")
    updated = shot_report.model_copy(update={"character_colors": colors, "keyframes": [str(other_keyframe)]})
    report_path.write_text(updated.model_dump_json(), encoding="utf-8")
    shot_results = dict(fixture.shot_results)
    shot_results["shot_06"] = shot_results["shot_06"].model_copy(update={"keyframes": [str(other_keyframe)]})
    report = _run(fixture, shot_results=shot_results)
    mismatch = _issue(report, "character_color_mismatch")
    assert mismatch.shot_ids == ["shot_06"]
    inconsistent = _issue(report, "character_colors_inconsistent")
    assert inconsistent.shot_ids == ["shot_06"]
    not_visible = _issue(report, "character_color_not_visible")
    assert not_visible.shot_ids == ["shot_06"]
    assert not_visible.severity == Severity.WARNING
    request = plan_qa_repair(report, fixture.project, 1)
    assert request is not None
    assert request.target_shot_ids == ["shot_06"]


def test_missing_shot_render_and_frame_mismatch(base_run: QAFixture, tmp_path: Path) -> None:
    fixture = _clone(base_run, tmp_path / "run")
    shot_results = dict(fixture.shot_results)
    del shot_results["shot_02"]
    shot_results["shot_03"] = shot_results["shot_03"].model_copy(update={"frame_count": 30})
    report = _run(fixture, shot_results=shot_results)
    assert _issue(report, "shot_missing_render").shot_ids == ["shot_02"]
    assert _issue(report, "shot_frame_count_mismatch").shot_ids == ["shot_03"]
    request = plan_qa_repair(report, fixture.project, 2)
    assert request is not None
    assert request.target_shot_ids == ["shot_02", "shot_03"]


def test_narration_overflow_and_missing_audio(base_run: QAFixture, tmp_path: Path) -> None:
    fixture = _clone(base_run, tmp_path / "run")
    shot_audio = dict(fixture.shot_audio)
    shot_audio["shot_04"] = shot_audio["shot_04"].model_copy(update={"duration_s": 1.6})
    del shot_audio["shot_09"]
    report = _run(fixture, shot_audio=shot_audio)
    overflow = _issue(report, "narration_overflow")
    assert overflow.shot_ids == ["shot_04"]
    assert overflow.suggestion is not None and "required_duration_s=1.900" in overflow.suggestion
    assert _issue(report, "shot_audio_missing").shot_ids == ["shot_09"]


def test_final_hold_too_short(base_run: QAFixture, tmp_path: Path) -> None:
    fixture = _clone(base_run, tmp_path / "run")
    shot_audio = dict(fixture.shot_audio)
    shot_audio["shot_14"] = shot_audio["shot_14"].model_copy(update={"duration_s": 2.4})
    report = _run(fixture, shot_audio=shot_audio)
    issue = _issue(report, "final_hold_short")
    assert issue.shot_ids == ["shot_14"]
    assert not report.checks["final_frame_intentional"]


def test_duration_far_from_target_is_only_a_warning(base_run: QAFixture, tmp_path: Path) -> None:
    fixture = _clone(base_run, tmp_path / "run")
    report = _run(fixture, expected_duration_s=TOTAL_DURATION_S + 60.0)
    issue = _issue(report, "final_duration_target_mismatch")
    assert issue.severity == Severity.WARNING
    assert not issue.repairable
    assert report.checks["final_duration_timeline"]
    assert report.checks["final_duration_target"]
    assert report.checks["final_duration_range"]
    assert report.passed, report.summary


def test_duration_outside_supported_range_fails(base_run: QAFixture, tmp_path: Path) -> None:
    fixture = _clone(base_run, tmp_path / "run")
    too_long = _run(fixture, duration_range_s=(TOTAL_DURATION_S + 10.0, TOTAL_DURATION_S + 60.0))
    issue = _issue(too_long, "final_duration_out_of_range")
    assert issue.severity == Severity.ERROR
    assert not too_long.checks["final_duration_range"]
    assert not too_long.passed
    too_short = _run(fixture, duration_range_s=(1.0, TOTAL_DURATION_S - 3.0))
    assert "final_duration_out_of_range" in _codes(too_short)
    assert not too_short.passed


def test_default_duration_range_is_ninety_to_one_fifty() -> None:
    import inspect

    default = inspect.signature(run_qa).parameters["duration_range_s"].default
    assert default == (90.0, 150.0)


def test_renderer_visibility_warnings_do_not_fail_qa(base_run: QAFixture, tmp_path: Path) -> None:
    fixture = _clone(base_run, tmp_path / "run")
    for result in fixture.shot_results.values():
        report_path = Path(result.report_path)
        report = ShotRenderReport.model_validate_json(report_path.read_text())
        actor = report.actor_boxes[0].actor_id if report.actor_boxes else "extra"
        updated = report.model_copy(update={"warnings": [*report.warnings, f"{actor} not visible at frame 3"]})
        report_path.write_text(updated.model_dump_json())
    report = _run(fixture)
    assert report.passed, report.summary


def test_black_frames_inside_fades_are_ignored(base_run: QAFixture, tmp_path: Path) -> None:
    fixture = _clone(base_run, tmp_path / "run")
    tail_start = TOTAL_DURATION_S - 1.1
    write_final_video(
        fixture.run_dir / "final.mp4",
        video_filters=[
            f"drawbox=c=black:t=fill:enable='lt(t,0.28)+gte(t,{tail_start:.2f})'",
        ],
    )
    report = _run(fixture)
    assert "black_frames" not in _codes(report)
    assert "frozen_frames" not in _codes(report)
