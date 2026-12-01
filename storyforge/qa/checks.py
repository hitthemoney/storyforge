"""Automated QA of the complete rendered story.

``run_qa`` inspects the composed ``final.mp4``, every shot render, its render
report and keyframes, the narration audio and the burned captions, and returns
a ``QualityReport`` (``source="qa"``). Every finding is a ``QualityIssue`` with a
stable code, severity, the affected shot ids and whether a targeted shot repair
could fix it (see ``storyforge.qa.repair_planner``).
"""

from __future__ import annotations

import difflib
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from storyforge.audio.base import ShotAudio
from storyforge.models.enums import AnimationClip, CameraPreset, Severity
from storyforge.models.reports import QualityIssue, QualityReport
from storyforge.models.specs import (
    MAX_DURATION_S,
    MAX_FINAL_SHOT_DURATION_S,
    MIN_DURATION_S,
    CharacterSpec,
    ProjectSpec,
    ShotSpec,
    tokenize_words,
)
from storyforge.qa import frames as media
from storyforge.renderers.base import ShotRenderReport, ShotRenderResult
from storyforge.timing import FINAL_HOLD_S, FIRST_LINE_DEADLINE_S, NARRATION_LEAD_IN_S, NARRATION_TAIL_S

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

DEFAULT_LEAD_IN_S = NARRATION_LEAD_IN_S
DEFAULT_TAIL_S = NARRATION_TAIL_S
TIMELINE_TOLERANCE_S = 0.25
TARGET_TOLERANCE_MIN_S = 5.0
TARGET_TOLERANCE_FRACTION = 0.12
ASPECT_RATIO = 9.0 / 16.0
ASPECT_TOLERANCE = 0.01
FRAME_COUNT_TOLERANCE = 1
SILENCE_TAIL_ALLOWANCE_S = 1.5
SILENCE_MAX_S = 2.0
BLACK_IGNORE_HEAD_S = 0.3
BLACK_IGNORE_TAIL_S = 1.2
BLACK_MIN_REPORTED_S = 0.2
FREEZE_IGNORE_TAIL_S = 1.2
INTERVAL_SHOT_OVERLAP_S = 0.25
MIN_FINAL_SHOT_S = 2.5
MIN_FINAL_HOLD_S = 1.0
FINAL_CUTOFF_MARGIN_S = 0.8
FINAL_HOLD_TARGET_S = FINAL_HOLD_S
FADE_CHECK_FROM_END_S = 0.05
FADE_REFERENCE_FROM_END_S = 1.6
FADED_ABSOLUTE_LUMA = 0.06
FADED_RELATIVE_LUMA = 0.6
DARK_LUMA = 0.08
BRIGHT_LUMA = 0.9
BLOWN_OUT_FRACTION = 0.35
MAGENTA_FRACTION = 0.02
COLOR_PRESENCE_FRACTION = 0.012
MIN_BOX_AREA = 0.002
COLOR_SAMPLE_WIDTH = 360
CAPTION_MINOR_DIFF_RATIO = 0.97
NARRATION_MINOR_DIFF_RATIO = 0.9
ASS_MATCH_RATIO = 0.9
SHOT_TIMING_GRACE_S = 0.02

STATIC_CAMERA_PRESETS: frozenset[CameraPreset] = frozenset(
    {
        CameraPreset.STATIC_MEDIUM,
        CameraPreset.CLOSE_UP,
        CameraPreset.REACTION_CLOSE_UP,
        CameraPreset.OVER_THE_SHOULDER,
        CameraPreset.OVERHEAD,
    }
)
IDLE_CLIPS: frozenset[AnimationClip] = frozenset({AnimationClip.IDLE, AnimationClip.BREATHE, AnimationClip.SIT})

_TERMINAL_SENTENCE_RE = re.compile(r"[.!?\u2026][\"'\u201d\u2019)\]]*$")
_REQUIRED_DURATION_TEMPLATE = "required_duration_s={value:.3f}"


def _normalize_words(text: str) -> list[str]:
    """Lowercase spoken words with punctuation and apostrophes removed."""
    normalized: list[str] = []
    for word in tokenize_words(text):
        cleaned = re.sub(r"[^a-z0-9]", "", word.lower())
        if cleaned:
            normalized.append(cleaned)
    return normalized


def _word_similarity(left: list[str], right: list[str]) -> float:
    if not left and not right:
        return 1.0
    return difflib.SequenceMatcher(a=left, b=right, autojunk=False).ratio()


def required_duration_token(value: float) -> str:
    """Machine-readable hint embedded in issue suggestions for deterministic timing fixes."""
    return _REQUIRED_DURATION_TEMPLATE.format(value=value)


# ---------------------------------------------------------------------------
# Issue collection
# ---------------------------------------------------------------------------


@dataclass
class _Collector:
    issues: list[QualityIssue] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def start(self, check: str) -> None:
        self.checks.setdefault(check, True)

    def add(
        self,
        check: str,
        code: str,
        severity: Severity,
        message: str,
        *,
        shot_ids: list[str] | None = None,
        repairable: bool = False,
        suggestion: str | None = None,
        field_path: str | None = None,
    ) -> None:
        self.checks.setdefault(check, True)
        if severity in (Severity.ERROR, Severity.CRITICAL):
            self.checks[check] = False
        self.issues.append(
            QualityIssue(
                code=code,
                severity=severity,
                message=message[:600],
                shot_ids=sorted(set(shot_ids or [])),
                repairable=repairable,
                suggestion=suggestion[:600] if suggestion else None,
                field_path=field_path[:200] if field_path else None,
            )
        )

    def fail(self, check: str) -> None:
        self.checks[check] = False

    def guard(
        self,
        check: str,
        function: Callable[[], None],
        *,
        failure_severity: Severity = Severity.ERROR,
    ) -> None:
        """Run one check; an unexpected exception becomes a QA issue instead of aborting QA."""
        self.start(check)
        try:
            function()
        except Exception as error:
            logger.warning("QA check %s failed to run: %s", check, error)
            self.add(
                check,
                "qa_check_error",
                failure_severity,
                f"QA check '{check}' could not run: {type(error).__name__}: {str(error)[:300]}",
                repairable=False,
            )


@dataclass(frozen=True)
class _TimelineEntry:
    shot_id: str
    start_s: float
    end_s: float


def _timeline(project: ProjectSpec) -> list[_TimelineEntry]:
    entries: list[_TimelineEntry] = []
    cursor = 0.0
    for shot in project.scene.shots:
        entries.append(_TimelineEntry(shot.id, cursor, cursor + shot.duration_s))
        cursor += shot.duration_s
    return entries


def _shots_for_interval(timeline: list[_TimelineEntry], interval: media.Interval) -> list[str]:
    """Shots that overlap ``interval`` meaningfully (or the single best overlap)."""
    overlaps: list[tuple[float, str]] = []
    for entry in timeline:
        overlap = min(entry.end_s, interval.end_s) - max(entry.start_s, interval.start_s)
        if overlap > 0:
            overlaps.append((overlap, entry.shot_id))
    if not overlaps:
        return []
    threshold = min(INTERVAL_SHOT_OVERLAP_S, interval.duration_s * 0.5)
    selected = [shot_id for overlap, shot_id in overlaps if overlap >= threshold]
    if not selected:
        selected = [max(overlaps)[1]]
    return selected


def _resolve(run_dir: Path, raw: str | None) -> Path | None:
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = run_dir / path
    return path


def _is_intentionally_static(shot: ShotSpec) -> bool:
    if shot.camera.preset not in STATIC_CAMERA_PRESETS or shot.camera.shake > 0.0:
        return False
    return all(action.clip in IDLE_CLIPS for action in shot.actions)


def expected_character_colors(character: CharacterSpec) -> dict[str, str]:
    """Part name -> lowercase hex color as defined by the immutable CharacterSpec."""
    colors: dict[str, str | None] = {
        "skin": character.skin_color,
        "shirt": character.clothing.shirt,
        "pants": character.clothing.pants,
        "shoes": character.clothing.shoes,
        "hair": character.hair.color,
        "jacket": character.clothing.jacket,
        "accent": character.clothing.accent,
    }
    return {part: color.lower() for part, color in colors.items() if color}


# ---------------------------------------------------------------------------
# QA runner
# ---------------------------------------------------------------------------


@dataclass
class _QAState:
    run_dir: Path
    project: ProjectSpec
    shot_results: dict[str, ShotRenderResult]
    shot_audio: dict[str, ShotAudio]
    expected_duration_s: float
    timeline: list[_TimelineEntry]
    collector: _Collector
    work_dir: Path
    final_path: Path
    min_duration_s: float = float(MIN_DURATION_S)
    max_duration_s: float = float(MAX_DURATION_S)
    final_info: media.ProbedMedia | None = None
    reports: dict[str, ShotRenderReport] = field(default_factory=dict)
    keyframes: dict[str, list[Path]] = field(default_factory=dict)
    decoded: dict[Path, np.ndarray] = field(default_factory=dict)

    @property
    def timeline_duration_s(self) -> float:
        return self.timeline[-1].end_s if self.timeline else 0.0

    def decode_keyframe(self, path: Path) -> np.ndarray:
        cached = self.decoded.get(path)
        if cached is None:
            cached = media.decode_png(path, work_dir=self.work_dir, max_width=COLOR_SAMPLE_WIDTH)
            self.decoded[path] = cached
        return cached


def run_qa(
    *,
    run_dir: Path,
    project: ProjectSpec,
    shot_results: dict[str, ShotRenderResult],
    shot_audio: dict[str, ShotAudio],
    expected_duration_s: float,
    duration_range_s: tuple[float, float] = (float(MIN_DURATION_S), float(MAX_DURATION_S)),
) -> QualityReport:
    """Verify the complete rendered story and return a ``QualityReport`` with ``source="qa"``.

    ``expected_duration_s`` (the requested target) only produces a warning when missed;
    the final video must land inside ``duration_range_s`` to pass.
    """
    run_dir = Path(run_dir)
    qa_dir = run_dir / "qa"
    work_dir = qa_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    collector = _Collector()
    state = _QAState(
        run_dir=run_dir,
        project=project,
        shot_results=shot_results,
        shot_audio=shot_audio,
        expected_duration_s=expected_duration_s,
        timeline=_timeline(project),
        collector=collector,
        work_dir=work_dir,
        final_path=run_dir / "final.mp4",
        min_duration_s=duration_range_s[0],
        max_duration_s=duration_range_s[1],
    )
    collector.details["timeline"] = [
        {"shot_id": entry.shot_id, "start_s": round(entry.start_s, 3), "end_s": round(entry.end_s, 3)}
        for entry in state.timeline
    ]
    collector.details["planned_duration_s"] = round(state.timeline_duration_s, 3)
    collector.details["expected_duration_s"] = expected_duration_s
    collector.details["duration_range_s"] = [duration_range_s[0], duration_range_s[1]]

    collector.guard("shots_rendered", lambda: _check_shot_renders(state))
    collector.guard("final_video", lambda: _check_final_video(state))
    collector.guard("media_events", lambda: _check_media_events(state))
    collector.guard("captions_safe_zone", lambda: _check_caption_safe_zone(state))
    collector.guard("captions_match_narration", lambda: _check_caption_text(state))
    collector.guard("narration_covers_story", lambda: _check_narration_coverage(state))
    collector.guard("shot_timing", lambda: _check_shot_timing(state))
    collector.guard("opening_line_early", lambda: _check_opening_line(state), failure_severity=Severity.WARNING)
    collector.guard("characters_consistent", lambda: _check_character_reports(state))
    collector.guard("characters_visible", lambda: _check_character_pixels(state))
    collector.guard("no_missing_materials", lambda: _check_materials_and_brightness(state))
    collector.guard("recognizable_ending", lambda: _check_ending(state))
    collector.guard("final_frame_intentional", lambda: _check_final_frame(state))
    collector.guard(
        "contact_sheet",
        lambda: _write_contact_sheet(state, qa_dir / "contact_sheet.png"),
        failure_severity=Severity.WARNING,
    )

    blocking = [issue for issue in collector.issues if issue.severity in (Severity.ERROR, Severity.CRITICAL)]
    warnings = [issue for issue in collector.issues if issue.severity == Severity.WARNING]
    total_checks = len(collector.checks)
    passed_checks = sum(1 for value in collector.checks.values() if value)
    scores = {
        "checks_passed_ratio": round(passed_checks / total_checks, 4) if total_checks else 0.0,
        "error_count": float(len(blocking)),
        "warning_count": float(len(warnings)),
    }
    if "spoken_coverage_ratio" in collector.details:
        scores["spoken_coverage_ratio"] = float(collector.details["spoken_coverage_ratio"])
    if "narration_story_similarity" in collector.details:
        scores["narration_story_similarity"] = float(collector.details["narration_story_similarity"])
    passed = not blocking
    failing = sorted(name for name, value in collector.checks.items() if not value)
    summary = (
        f"QA passed: {passed_checks}/{total_checks} checks, {len(warnings)} warning(s)."
        if passed
        else f"QA failed: {len(blocking)} blocking issue(s) in {', '.join(failing)}; {len(warnings)} warning(s)."
    )
    return QualityReport(
        source="qa",
        passed=passed,
        issues=collector.issues,
        scores=scores,
        checks=collector.checks,
        details=collector.details,
        summary=summary,
    )


# ---------------------------------------------------------------------------
# Shot renders
# ---------------------------------------------------------------------------


def _load_report(state: _QAState, shot_id: str, result: ShotRenderResult | None) -> ShotRenderReport | None:
    candidates: list[Path] = []
    if result is not None:
        resolved = _resolve(state.run_dir, result.report_path)
        if resolved is not None:
            candidates.append(resolved)
    candidates.append(state.run_dir / "shots" / f"{shot_id}.report.json")
    for candidate in candidates:
        if candidate.exists():
            return ShotRenderReport.model_validate_json(candidate.read_text(encoding="utf-8"))
    return None


def _collect_keyframes(state: _QAState, shot_id: str, result: ShotRenderResult | None) -> list[Path]:
    raw_paths: list[str] = []
    if result is not None:
        raw_paths.extend(result.keyframes)
    report = state.reports.get(shot_id)
    if report is not None:
        raw_paths.extend(report.keyframes)
    paths: list[Path] = []
    for raw in raw_paths:
        resolved = _resolve(state.run_dir, raw)
        if resolved is not None and resolved.exists() and resolved not in paths:
            paths.append(resolved)
    if not paths:
        frames_dir = state.run_dir / "frames" / shot_id
        if frames_dir.is_dir():
            paths = sorted(frames_dir.glob("*.png"))
    return paths


def _check_shot_renders(state: _QAState) -> None:
    collector = state.collector
    check = "shots_rendered"
    frame_check = "shot_frame_counts"
    collector.start(frame_check)
    render = state.project.render
    planned_ids = [shot.id for shot in state.project.scene.shots]
    measurements: dict[str, Any] = {}
    for shot in state.project.scene.shots:
        result = state.shot_results.get(shot.id)
        expected_frames = max(1, round(shot.duration_s * render.fps))
        if result is None:
            collector.add(
                check,
                "shot_missing_render",
                Severity.ERROR,
                f"{shot.id} has no render result.",
                shot_ids=[shot.id],
                repairable=True,
                suggestion="Render the shot again.",
            )
            continue
        report = _load_report(state, shot.id, result)
        if report is not None:
            state.reports[shot.id] = report
        else:
            collector.add(
                check,
                "shot_report_missing",
                Severity.WARNING,
                f"{shot.id} has no render report; character and material checks are limited.",
                shot_ids=[shot.id],
                repairable=True,
            )
        state.keyframes[shot.id] = _collect_keyframes(state, shot.id, result)
        video_path = _resolve(state.run_dir, result.video_path)
        if video_path is None or not video_path.exists():
            collector.add(
                check,
                "shot_video_missing",
                Severity.ERROR,
                f"{shot.id} video file is missing.",
                shot_ids=[shot.id],
                repairable=True,
                suggestion="Render the shot again.",
            )
            continue
        info = media.probe_media(video_path)
        probed_frames = info.frame_count
        if probed_frames is None and info.fps > 0:
            probed_frames = round(info.duration_s * info.fps)
        measurements[shot.id] = {
            "expected_frames": expected_frames,
            "result_frames": result.frame_count,
            "probed_frames": probed_frames,
            "width": info.width,
            "height": info.height,
            "duration_s": round(info.duration_s, 3),
        }
        if not info.has_video:
            collector.add(
                check,
                "shot_video_unreadable",
                Severity.ERROR,
                f"{shot.id} video has no readable video stream.",
                shot_ids=[shot.id],
                repairable=True,
            )
            continue
        counts = [count for count in (result.frame_count, probed_frames) if count is not None]
        if any(abs(count - expected_frames) > FRAME_COUNT_TOLERANCE for count in counts):
            collector.add(
                frame_check,
                "shot_frame_count_mismatch",
                Severity.ERROR,
                f"{shot.id} has {counts} frames; expected {expected_frames} "
                f"({shot.duration_s:.2f} s at {render.fps} fps).",
                shot_ids=[shot.id],
                repairable=True,
                suggestion="Re-render the shot with the planned duration.",
            )
        # Shot clips are stored at the RENDER resolution (720x1280 in the fast mode; upscaled once in compose) and
        # at the OUTPUT fps (rendered frames are duplicated on encode), so frame counts use render.fps.
        if (info.width, info.height) != (render.frame_width, render.frame_height):
            collector.add(
                check,
                "shot_resolution_mismatch",
                Severity.ERROR,
                f"{shot.id} is {info.width}x{info.height}; expected {render.render_resolution()}.",
                shot_ids=[shot.id],
                repairable=True,
            )
    extra = sorted(set(state.shot_results) - set(planned_ids))
    if extra:
        collector.add(
            check,
            "unplanned_shot_results",
            Severity.WARNING,
            f"Render results exist for shots that are not in the plan: {', '.join(extra)}.",
            repairable=False,
        )
    collector.details["shot_renders"] = measurements


# ---------------------------------------------------------------------------
# Final video container checks
# ---------------------------------------------------------------------------


def _check_final_video(state: _QAState) -> None:
    collector = state.collector
    render = state.project.render
    for name in (
        "final_exists",
        "final_readable",
        "final_resolution",
        "final_aspect_ratio",
        "final_duration_timeline",
        "final_duration_target",
        "final_streams",
        "final_pix_fmt",
        "final_codec",
    ):
        collector.start(name)
    collector.checks.pop("final_video", None)
    if not state.final_path.exists():
        collector.add("final_exists", "final_missing", Severity.CRITICAL, "final.mp4 does not exist.")
        for name in (
            "final_readable",
            "final_resolution",
            "final_aspect_ratio",
            "final_duration_timeline",
            "final_duration_target",
            "final_streams",
            "final_pix_fmt",
            "final_codec",
        ):
            collector.fail(name)
        return
    try:
        info = media.probe_media(state.final_path)
    except Exception as error:
        collector.add(
            "final_readable",
            "final_unreadable",
            Severity.CRITICAL,
            f"ffprobe could not read final.mp4: {str(error)[:300]}",
        )
        for name in (
            "final_resolution",
            "final_aspect_ratio",
            "final_duration_timeline",
            "final_duration_target",
            "final_streams",
            "final_pix_fmt",
            "final_codec",
        ):
            collector.fail(name)
        return
    state.final_info = info
    collector.details["final"] = {
        "width": info.width,
        "height": info.height,
        "duration_s": round(info.duration_s, 3),
        "fps": round(info.fps, 3),
        "video_codec": info.video_codec,
        "audio_codec": info.audio_codec,
        "pix_fmt": info.pix_fmt,
        "frame_count": info.frame_count,
        "bytes": state.final_path.stat().st_size,
    }
    if info.duration_s <= 0.0:
        collector.add("final_readable", "final_unreadable", Severity.CRITICAL, "final.mp4 reports zero duration.")
    if (info.width, info.height) != (render.width, render.height):
        collector.add(
            "final_resolution",
            "final_resolution_mismatch",
            Severity.ERROR,
            f"final.mp4 is {info.width}x{info.height}; expected {render.width}x{render.height}.",
        )
    aspect = info.width / info.height if info.height else 0.0
    if abs(aspect - ASPECT_RATIO) > ASPECT_TOLERANCE:
        collector.add(
            "final_aspect_ratio",
            "final_aspect_ratio",
            Severity.ERROR,
            f"final.mp4 aspect ratio is {aspect:.4f}; expected 9:16 ({ASPECT_RATIO:.4f}).",
        )
    planned = state.timeline_duration_s
    if abs(info.duration_s - planned) > TIMELINE_TOLERANCE_S:
        collector.add(
            "final_duration_timeline",
            "final_duration_timeline_mismatch",
            Severity.ERROR,
            f"final.mp4 lasts {info.duration_s:.2f} s but the planned timeline is {planned:.2f} s.",
        )
    # The requested duration is a soft goal: finishing the script at a natural pace matters
    # more, so a target mismatch is only a warning. QA fails on runtime only outside the
    # supported MIN_DURATION_S..MAX_DURATION_S range.
    target_tolerance = max(TARGET_TOLERANCE_MIN_S, TARGET_TOLERANCE_FRACTION * state.expected_duration_s)
    if abs(info.duration_s - state.expected_duration_s) > target_tolerance:
        collector.add(
            "final_duration_target",
            "final_duration_target_mismatch",
            Severity.WARNING,
            f"final.mp4 lasts {info.duration_s:.2f} s; requested {state.expected_duration_s:.1f} s "
            f"(tolerance {target_tolerance:.1f} s). Narration plays at its natural pace, so this is not a failure.",
        )
    collector.start("final_duration_range")
    if not state.min_duration_s <= info.duration_s <= state.max_duration_s:
        collector.add(
            "final_duration_range",
            "final_duration_out_of_range",
            Severity.ERROR,
            f"final.mp4 lasts {info.duration_s:.2f} s, outside the supported "
            f"{state.min_duration_s:g}-{state.max_duration_s:g} s range.",
        )
    if not info.has_video or not info.has_audio:
        missing = [name for name, present in (("video", info.has_video), ("audio", info.has_audio)) if not present]
        collector.add(
            "final_streams",
            "final_missing_stream",
            Severity.ERROR,
            f"final.mp4 is missing its {' and '.join(missing)} stream.",
        )
    if info.pix_fmt != "yuv420p":
        collector.add(
            "final_pix_fmt",
            "final_pix_fmt",
            Severity.ERROR,
            f"final.mp4 pixel format is {info.pix_fmt}; expected yuv420p.",
        )
    if (info.video_codec or "").lower() != "h264":
        collector.add(
            "final_codec",
            "final_codec",
            Severity.ERROR,
            f"final.mp4 video codec is {info.video_codec}; expected h264.",
        )
    preview = state.run_dir / "preview.mp4"
    if not preview.exists():
        collector.add("final_exists", "preview_missing", Severity.WARNING, "preview.mp4 does not exist.")


# ---------------------------------------------------------------------------
# Silence / black / freeze detection on the final video
# ---------------------------------------------------------------------------


def _check_media_events(state: _QAState) -> None:
    collector = state.collector
    collector.checks.pop("media_events", None)
    for name in ("no_long_silence", "no_black_frames", "no_frozen_frames"):
        collector.start(name)
    info = state.final_info
    if info is None or not info.has_video:
        for name in ("no_long_silence", "no_black_frames", "no_frozen_frames"):
            collector.fail(name)
        return
    detection = media.detect_media_events(
        state.final_path,
        duration_s=info.duration_s,
        has_audio=info.has_audio,
        work_dir=state.work_dir,
    )
    duration = info.duration_s
    collector.details["detections"] = {
        "black": [interval.to_json() for interval in detection.black],
        "frozen": [interval.to_json() for interval in detection.frozen],
        "silent": [interval.to_json() for interval in detection.silent],
    }
    if not info.has_audio:
        collector.fail("no_long_silence")
    for interval in detection.silent:
        clipped = interval.clipped(0.0, duration - SILENCE_TAIL_ALLOWANCE_S)
        if clipped is None or clipped.duration_s <= SILENCE_MAX_S:
            continue
        collector.add(
            "no_long_silence",
            "long_silence",
            Severity.ERROR,
            f"Audio is silent for {clipped.duration_s:.2f} s from {clipped.start_s:.2f} s.",
            shot_ids=_shots_for_interval(state.timeline, clipped),
            repairable=False,
            suggestion="Check narration placement, music bed and mix levels.",
        )
    for interval in detection.black:
        clipped = interval.clipped(BLACK_IGNORE_HEAD_S, duration - BLACK_IGNORE_TAIL_S)
        if clipped is None or clipped.duration_s < BLACK_MIN_REPORTED_S:
            continue
        shot_ids = _shots_for_interval(state.timeline, clipped)
        collector.add(
            "no_black_frames",
            "black_frames",
            Severity.ERROR,
            f"Black frames for {clipped.duration_s:.2f} s from {clipped.start_s:.2f} s ({', '.join(shot_ids)}).",
            shot_ids=shot_ids,
            repairable=bool(shot_ids),
            suggestion="Brighten the lighting mood or re-plan the camera so it is not inside geometry.",
        )
    shots_by_id = {shot.id: shot for shot in state.project.scene.shots}
    for interval in detection.frozen:
        clipped = interval.clipped(0.0, duration - FREEZE_IGNORE_TAIL_S)
        if clipped is None or clipped.duration_s < 1.0:
            continue
        shot_ids = _shots_for_interval(state.timeline, clipped)
        intentional = bool(shot_ids) and all(_is_intentionally_static(shots_by_id[shot_id]) for shot_id in shot_ids)
        collector.add(
            "no_frozen_frames",
            "frozen_frames",
            Severity.WARNING if intentional else Severity.ERROR,
            f"Frozen picture for {clipped.duration_s:.2f} s from {clipped.start_s:.2f} s ({', '.join(shot_ids)})"
            + ("; the shot is planned as static but should still show subtle motion." if intentional else "."),
            shot_ids=shot_ids,
            repairable=bool(shot_ids),
            suggestion="Use a more active animation clip and a moving camera preset.",
        )


# ---------------------------------------------------------------------------
# Captions
# ---------------------------------------------------------------------------


def _caption_boxes(ass_path: Path, width: int, height: int) -> list[tuple[float, float, float, float, float, float]]:
    try:
        from storyforge.captions.ass import caption_layout_boxes
    except ImportError:
        return _estimate_caption_boxes(ass_path, width, height)
    return [tuple(float(value) for value in box) for box in caption_layout_boxes(ass_path)]  # type: ignore[misc]


def _safe_zone() -> dict[str, float]:
    try:
        from storyforge.captions.ass import CAPTION_SAFE_ZONE
    except ImportError:
        return {"top": 0.12, "bottom": 0.78, "left": 0.08, "right": 0.92}
    return dict(CAPTION_SAFE_ZONE)


def _ass_time(raw: str) -> float:
    hours, minutes, seconds = raw.strip().split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


_ASS_TAG_RE = re.compile(r"\{[^}]*\}")
_ASS_POS_RE = re.compile(r"\\pos\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)")
_ASS_AN_RE = re.compile(r"\\an(\d)")
_ASS_FS_RE = re.compile(r"\\fs([\d.]+)")


@dataclass(frozen=True)
class _AssEvent:
    start_s: float
    end_s: float
    style: str
    margin_l: int
    margin_r: int
    margin_v: int
    raw_text: str

    @property
    def plain_text(self) -> str:
        return _ASS_TAG_RE.sub("", self.raw_text).replace("\\N", " ").replace("\\n", " ").replace("\\h", " ")


def _parse_ass(ass_path: Path) -> tuple[dict[str, str], dict[str, dict[str, str]], list[_AssEvent]]:
    script_info: dict[str, str] = {}
    styles: dict[str, dict[str, str]] = {}
    events: list[_AssEvent] = []
    section = ""
    style_format: list[str] = []
    event_format: list[str] = []
    for raw_line in ass_path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line.lower()
            continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if section == "[script info]":
            script_info[key] = value
        elif section in ("[v4+ styles]", "[v4 styles]"):
            if key == "Format":
                style_format = [item.strip() for item in value.split(",")]
            elif key == "Style" and style_format:
                parts = [item.strip() for item in value.split(",", len(style_format) - 1)]
                style = dict(zip(style_format, parts, strict=False))
                styles[style.get("Name", "Default")] = style
        elif section == "[events]":
            if key == "Format":
                event_format = [item.strip() for item in value.split(",")]
            elif key == "Dialogue" and event_format:
                parts = [item.strip() for item in value.split(",", len(event_format) - 1)]
                fields = dict(zip(event_format, parts, strict=False))
                events.append(
                    _AssEvent(
                        start_s=_ass_time(fields.get("Start", "0:00:00.00")),
                        end_s=_ass_time(fields.get("End", "0:00:00.00")),
                        style=fields.get("Style", "Default"),
                        margin_l=int(float(fields.get("MarginL", "0") or 0)),
                        margin_r=int(float(fields.get("MarginR", "0") or 0)),
                        margin_v=int(float(fields.get("MarginV", "0") or 0)),
                        raw_text=fields.get("Text", ""),
                    )
                )
    return script_info, styles, events


def _estimate_caption_boxes(
    ass_path: Path, width: int, height: int
) -> list[tuple[float, float, float, float, float, float]]:
    """Approximate libass layout boxes (used only when the captions module is unavailable)."""
    script_info, styles, events = _parse_ass(ass_path)
    play_x = float(script_info.get("PlayResX", width) or width)
    play_y = float(script_info.get("PlayResY", height) or height)
    scale_x = width / play_x if play_x else 1.0
    scale_y = height / play_y if play_y else 1.0
    boxes: list[tuple[float, float, float, float, float, float]] = []
    for event in events:
        style = styles.get(event.style, {})
        font_size = float(style.get("Fontsize", "48") or 48)
        alignment = int(float(style.get("Alignment", "2") or 2))
        margin_l = event.margin_l or int(float(style.get("MarginL", "0") or 0))
        margin_r = event.margin_r or int(float(style.get("MarginR", "0") or 0))
        margin_v = event.margin_v or int(float(style.get("MarginV", "0") or 0))
        outline = float(style.get("Outline", "0") or 0)
        style_scale = float(style.get("ScaleX", "100") or 100) / 100.0
        size_match = _ASS_FS_RE.search(event.raw_text)
        if size_match:
            font_size = float(size_match.group(1))
        align_match = _ASS_AN_RE.search(event.raw_text)
        if align_match:
            alignment = int(align_match.group(1))
        lines = [_ASS_TAG_RE.sub("", part) for part in re.split(r"\\[Nn]", event.raw_text)]
        longest = max((len(line) for line in lines), default=0)
        text_width = longest * font_size * 0.58 * style_scale + 2 * outline
        text_height = len(lines) * font_size * 1.2 + 2 * outline
        column = (alignment - 1) % 3
        row = (alignment - 1) // 3
        pos_match = _ASS_POS_RE.search(event.raw_text)
        if pos_match:
            anchor_x = float(pos_match.group(1))
            anchor_y = float(pos_match.group(2))
        else:
            anchor_x = (
                margin_l if column == 0 else play_x - margin_r if column == 2 else (play_x + margin_l - margin_r) / 2
            )
            anchor_y = play_y - margin_v if row == 0 else margin_v if row == 2 else play_y / 2
        x0 = anchor_x if column == 0 else anchor_x - text_width if column == 2 else anchor_x - text_width / 2
        y0 = anchor_y - text_height if row == 0 else anchor_y if row == 2 else anchor_y - text_height / 2
        boxes.append(
            (
                event.start_s,
                event.end_s,
                x0 * scale_x,
                y0 * scale_y,
                (x0 + text_width) * scale_x,
                (y0 + text_height) * scale_y,
            )
        )
    return boxes


def _check_caption_safe_zone(state: _QAState) -> None:
    collector = state.collector
    check = "captions_safe_zone"
    ass_path = state.run_dir / "captions.ass"
    if not ass_path.exists():
        collector.add(check, "captions_missing", Severity.ERROR, "captions.ass does not exist.")
        return
    width, height = state.project.render.width, state.project.render.height
    zone = _safe_zone()
    left, right = zone["left"] * width, zone["right"] * width
    top, bottom = zone["top"] * height, zone["bottom"] * height
    boxes = _caption_boxes(ass_path, width, height)
    outside: list[tuple[float, float, float, float, float, float]] = []
    for box in boxes:
        _, _, x0, y0, x1, y1 = box
        if x0 < left - 1 or x1 > right + 1 or y0 < top - 1 or y1 > bottom + 1:
            outside.append(box)
    collector.details["captions"] = {
        "events": len(boxes),
        "outside_safe_zone": len(outside),
        "safe_zone_px": {"left": left, "right": right, "top": top, "bottom": bottom},
        "vertical_extent_px": [
            min((box[3] for box in boxes), default=0.0),
            max((box[5] for box in boxes), default=0.0),
        ],
    }
    if not boxes:
        collector.add(check, "captions_empty", Severity.ERROR, "captions.ass contains no caption events.")
        return
    if outside:
        shot_ids: set[str] = set()
        for start, end, *_ in outside:
            shot_ids.update(_shots_for_interval(state.timeline, media.Interval(start, max(end, start + 0.01))))
        first = outside[0]
        collector.add(
            check,
            "captions_outside_safe_zone",
            Severity.ERROR,
            f"{len(outside)} caption event(s) leave the mobile safe zone; first box "
            f"({first[2]:.0f},{first[3]:.0f})-({first[4]:.0f},{first[5]:.0f}) px at {first[0]:.2f} s.",
            shot_ids=sorted(shot_ids),
            repairable=False,
            suggestion="Shorten caption segments or reduce the caption font size.",
        )


def _check_caption_text(state: _QAState) -> None:
    collector = state.collector
    check = "captions_match_narration"
    mismatched: list[str] = []
    minor: list[str] = []
    overflow: list[str] = []
    caption_words_total: list[str] = []
    spoken_words_total: list[str] = []
    for shot in state.project.scene.shots:
        spoken = _normalize_words(shot.spoken_text())
        captioned = _normalize_words(" ".join(segment.text for segment in shot.captions.segments))
        caption_words_total.extend(captioned)
        spoken_words_total.extend(spoken)
        if spoken and not shot.captions.segments:
            mismatched.append(shot.id)
            continue
        if spoken != captioned:
            if "".join(spoken) == "".join(captioned) or _word_similarity(spoken, captioned) >= CAPTION_MINOR_DIFF_RATIO:
                minor.append(shot.id)
            else:
                mismatched.append(shot.id)
        if any(segment.end_s > shot.duration_s + SHOT_TIMING_GRACE_S for segment in shot.captions.segments):
            overflow.append(shot.id)
    collector.details["caption_words"] = len(caption_words_total)
    collector.details["spoken_words"] = len(spoken_words_total)
    if mismatched:
        collector.add(
            check,
            "captions_narration_mismatch",
            Severity.ERROR,
            f"Caption words do not match the spoken narration/dialogue in {', '.join(mismatched)}.",
            shot_ids=mismatched,
            repairable=False,
            suggestion="Rebuild caption segments from the narration word timings.",
        )
    if minor:
        collector.add(
            check,
            "captions_minor_mismatch",
            Severity.WARNING,
            f"Captions differ slightly from the spoken words in {', '.join(minor)}.",
            shot_ids=minor,
            repairable=False,
        )
    if overflow:
        collector.add(
            check,
            "captions_overflow_shot",
            Severity.ERROR,
            f"Caption segments end after the shot ends in {', '.join(overflow)}.",
            shot_ids=overflow,
            repairable=False,
            suggestion="Retime caption segments to fit inside their shot.",
        )
    ass_path = state.run_dir / "captions.ass"
    if ass_path.exists():
        _, _, events = _parse_ass(ass_path)
        ass_words: list[str] = []
        previous_text: str | None = None
        for event in sorted(events, key=lambda item: item.start_s):
            text = event.plain_text.strip()
            if text == previous_text:
                continue
            previous_text = text
            ass_words.extend(_normalize_words(text))
        similarity = _word_similarity(ass_words, spoken_words_total)
        collector.details["ass_word_similarity"] = round(similarity, 4)
        if spoken_words_total and similarity < ASS_MATCH_RATIO:
            collector.add(
                check,
                "burned_captions_mismatch",
                Severity.WARNING,
                f"Burned captions (captions.ass) match the spoken words with similarity {similarity:.2f}.",
                repairable=False,
            )


# ---------------------------------------------------------------------------
# Narration coverage and shot timing
# ---------------------------------------------------------------------------


def _check_narration_coverage(state: _QAState) -> None:
    collector = state.collector
    check = "narration_covers_story"
    audio_check = "shot_audio_present"
    collector.start(audio_check)
    story_words = _normalize_words(state.project.story.narration)
    shot_words = _normalize_words(" ".join(shot.narration for shot in state.project.scene.shots))
    matcher = difflib.SequenceMatcher(a=story_words, b=shot_words, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    coverage = matched / len(story_words) if story_words else 0.0
    similarity = matcher.ratio()
    collector.details["narration_story_similarity"] = round(similarity, 4)
    collector.details["narration_story_coverage"] = round(coverage, 4)
    collector.details["story_narration_words"] = len(story_words)
    collector.details["shot_narration_words"] = len(shot_words)
    if story_words != shot_words:
        if similarity >= NARRATION_MINOR_DIFF_RATIO and coverage >= NARRATION_MINOR_DIFF_RATIO:
            collector.add(
                check,
                "narration_minor_divergence",
                Severity.WARNING,
                f"Shot narration differs slightly from the story narration (similarity {similarity:.2f}).",
                repairable=False,
            )
        else:
            collector.add(
                check,
                "narration_incomplete",
                Severity.ERROR,
                f"Shot narration covers {coverage:.0%} of the story narration (similarity {similarity:.2f}).",
                repairable=False,
                suggestion="Distribute the complete story narration across the shots.",
            )
    total_audio = 0.0
    missing: list[str] = []
    for shot in state.project.scene.shots:
        if not shot.spoken_text():
            continue
        audio = state.shot_audio.get(shot.id)
        path = _resolve(state.run_dir, audio.path) if audio is not None else None
        if audio is None or path is None or not path.exists() or audio.duration_s <= 0.0:
            missing.append(shot.id)
            continue
        total_audio += audio.duration_s
    timeline_total = state.timeline_duration_s
    coverage_ratio = total_audio / timeline_total if timeline_total else 0.0
    collector.details["spoken_audio_s"] = round(total_audio, 3)
    collector.details["spoken_coverage_ratio"] = round(coverage_ratio, 4)
    if missing:
        collector.add(
            audio_check,
            "shot_audio_missing",
            Severity.ERROR,
            f"Shots with spoken text have no narration audio: {', '.join(missing)}.",
            shot_ids=missing,
            repairable=False,
            suggestion="Re-run narration synthesis for these shots.",
        )


def _spoken_end(state: _QAState, shot: ShotSpec) -> float:
    audio = state.shot_audio.get(shot.id)
    if audio is None or audio.duration_s <= 0.0:
        return 0.0
    return DEFAULT_LEAD_IN_S + audio.duration_s


def _check_shot_timing(state: _QAState) -> None:
    collector = state.collector
    check = "shot_timing"
    measurements: dict[str, dict[str, float]] = {}
    for shot in state.project.scene.shots:
        audio = state.shot_audio.get(shot.id)
        if audio is None or audio.duration_s <= 0.0:
            continue
        spoken_end = _spoken_end(state, shot)
        measurements[shot.id] = {
            "duration_s": shot.duration_s,
            "spoken_s": round(audio.duration_s, 3),
            "slack_s": round(shot.duration_s - spoken_end, 3),
        }
        if shot.duration_s + SHOT_TIMING_GRACE_S < spoken_end:
            required = min(MAX_FINAL_SHOT_DURATION_S, round(spoken_end + DEFAULT_TAIL_S, 3))
            collector.add(
                check,
                "narration_overflow",
                Severity.ERROR,
                f"{shot.id} lasts {shot.duration_s:.2f} s but its narration needs {spoken_end:.2f} s "
                f"(including {DEFAULT_LEAD_IN_S:.2f} s lead-in), so speech runs into the next shot.",
                shot_ids=[shot.id],
                repairable=True,
                field_path=f"scene.shots.{shot.id}.duration_s",
                suggestion=f"Extend the shot. {required_duration_token(required)}",
            )
    collector.details["shot_timing"] = measurements


def first_narration_start_s(project: ProjectSpec, shot_audio: dict[str, ShotAudio]) -> float | None:
    """Seconds into the video at which the first spoken word starts (None when nothing is spoken).

    The first shot with audio starts at its timeline offset; speech begins ``DEFAULT_LEAD_IN_S``
    later plus the first word's offset inside the clip (the light silence trim keeps ~40 ms).
    """
    start = 0.0
    for shot in project.scene.shots:
        audio = shot_audio.get(shot.id)
        if audio is not None and audio.duration_s > 0.0:
            first_word = audio.word_timings[0].start_s if audio.word_timings else 0.0
            return round(start + DEFAULT_LEAD_IN_S + max(0.0, first_word), 4)
        start += shot.duration_s
    return None


def _check_opening_line(state: _QAState) -> None:
    """REVISE2: the opening line plays within the first second.

    A WARNING, not an error: a late first line is a pacing flaw, not a broken video, and there is no
    deterministic repair (moving narration means re-storyboarding). The validator warns earlier when
    shot_01 carries no narration, and the shared timing constants keep the normal case at ~0.15 s.
    """
    collector = state.collector
    check = "opening_line_early"
    first = first_narration_start_s(state.project, state.shot_audio)
    collector.details["first_narration_start_s"] = first
    if first is None:
        return
    if first >= FIRST_LINE_DEADLINE_S:
        collector.add(
            check,
            "opening_line_late",
            Severity.WARNING,
            f"The first narration starts {first:.2f} s into the video; the opening line should play within "
            f"{FIRST_LINE_DEADLINE_S:.1f} s.",
            shot_ids=[state.project.scene.shots[0].id],
            repairable=False,
            suggestion="Start the narration in the first shot.",
        )


# ---------------------------------------------------------------------------
# Character consistency
# ---------------------------------------------------------------------------


def _check_character_reports(state: _QAState) -> None:
    collector = state.collector
    check = "characters_consistent"
    characters = state.project.characters_by_id()
    first_seen: dict[str, tuple[str, dict[str, str]]] = {}
    unreported: list[str] = []
    for shot in state.project.scene.shots:
        report = state.reports.get(shot.id)
        if report is None:
            continue
        reported_lower = {
            actor_id: {part: color.lower() for part, color in parts.items()}
            for actor_id, parts in report.character_colors.items()
        }
        for actor_id in shot.actor_ids:
            character = characters.get(actor_id)
            if character is None:
                continue
            reported = reported_lower.get(actor_id)
            if not reported:
                unreported.append(f"{shot.id}:{actor_id}")
                continue
            expected = expected_character_colors(character)
            mismatches = [
                f"{part} {reported[part]} != {color}"
                for part, color in expected.items()
                if part in reported and reported[part] != color
            ]
            if mismatches:
                collector.add(
                    check,
                    "character_color_mismatch",
                    Severity.ERROR,
                    f"{shot.id}: {character.name} ({actor_id}) rendered with {'; '.join(mismatches)}.",
                    shot_ids=[shot.id],
                    repairable=True,
                    suggestion="Re-render the shot with the CharacterSpec palette.",
                )
            previous = first_seen.get(actor_id)
            if previous is None:
                first_seen[actor_id] = (shot.id, reported)
                continue
            previous_shot, previous_colors = previous
            differing = sorted(
                part
                for part in set(previous_colors) & set(reported)
                if previous_colors[part] != reported[part] and part in expected
            )
            if differing:
                collector.add(
                    check,
                    "character_colors_inconsistent",
                    Severity.ERROR,
                    f"{character.name} ({actor_id}) changes {', '.join(differing)} "
                    f"between {previous_shot} and {shot.id}.",
                    shot_ids=[shot.id],
                    repairable=True,
                    suggestion="Re-render the shot so the character matches earlier shots.",
                )
    if unreported:
        collector.add(
            check,
            "character_colors_unreported",
            Severity.WARNING,
            f"Render reports omit character colors for {len(unreported)} actor appearance(s): "
            f"{', '.join(unreported[:12])}.",
            repairable=False,
        )


def _nearest_box(report: ShotRenderReport, actor_id: str, frame_number: int | None) -> Any:
    boxes = [box for box in report.actor_boxes if box.actor_id == actor_id and box.visible]
    if not boxes:
        return None
    if frame_number is None:
        return boxes[len(boxes) // 2]
    return min(boxes, key=lambda box: abs(box.frame - frame_number))


def _check_character_pixels(state: _QAState) -> None:
    collector = state.collector
    check = "characters_visible"
    characters = state.project.characters_by_id()
    samples: dict[str, dict[str, float]] = {}
    not_found: list[str] = []
    for shot in state.project.scene.shots:
        report = state.reports.get(shot.id)
        keyframes = state.keyframes.get(shot.id, [])
        if report is None or not keyframes or not report.actor_boxes:
            continue
        for actor_id in shot.actor_ids:
            character = characters.get(actor_id)
            if character is None:
                continue
            targets = [character.clothing.shirt] + ([character.clothing.jacket] if character.clothing.jacket else [])
            best: float | None = None
            for keyframe in keyframes:
                box = _nearest_box(report, actor_id, media.frame_number_from_name(keyframe))
                if box is None:
                    continue
                area = max(0.0, box.x_max - box.x_min) * max(0.0, box.y_max - box.y_min)
                if area < MIN_BOX_AREA:
                    continue
                rgb = state.decode_keyframe(keyframe)
                region = media.crop_normalized(rgb, box.x_min, box.y_min, box.x_max, box.y_max)
                if region.size == 0:
                    continue
                fraction = max(media.color_presence_fraction(region, color) for color in targets)
                best = fraction if best is None else max(best, fraction)
            if best is None:
                continue
            samples.setdefault(shot.id, {})[actor_id] = round(best, 4)
            if best < COLOR_PRESENCE_FRACTION:
                not_found.append(f"{shot.id}:{actor_id}")
    collector.details["character_color_presence"] = samples
    if not_found:
        shot_ids = sorted({item.split(":", 1)[0] for item in not_found})
        collector.add(
            check,
            "character_color_not_visible",
            Severity.WARNING,
            f"Clothing color not detected inside the actor screen box for {', '.join(not_found[:12])}.",
            shot_ids=shot_ids,
            repairable=False,
            suggestion="Check framing, occlusion and lighting for these actors.",
        )


# ---------------------------------------------------------------------------
# Materials, magenta and brightness from keyframes
# ---------------------------------------------------------------------------


def _check_materials_and_brightness(state: _QAState) -> None:
    collector = state.collector
    for name in ("no_magenta", "brightness"):
        collector.start(name)
    measurements: dict[str, dict[str, float]] = {}
    for shot in state.project.scene.shots:
        report = state.reports.get(shot.id)
        if report is not None and report.missing_materials:
            collector.add(
                "no_missing_materials",
                "missing_materials",
                Severity.ERROR,
                f"{shot.id} rendered with missing materials: {', '.join(report.missing_materials[:8])}.",
                shot_ids=[shot.id],
                repairable=True,
                suggestion="Re-render the shot; every material must be procedural.",
            )
        keyframes = state.keyframes.get(shot.id, [])
        if not keyframes:
            continue
        lumas: list[float] = []
        magenta: list[float] = []
        blown: list[float] = []
        for keyframe in keyframes:
            rgb = state.decode_keyframe(keyframe)
            lumas.append(media.mean_luma(rgb))
            magenta.append(media.magenta_fraction(rgb))
            blown.append(media.blown_out_fraction(rgb))
        mean_luma = float(np.mean(lumas))
        measurements[shot.id] = {
            "mean_luma": round(mean_luma, 4),
            "max_magenta_fraction": round(max(magenta), 4),
            "max_blown_fraction": round(max(blown), 4),
        }
        if max(magenta) > MAGENTA_FRACTION:
            collector.add(
                "no_magenta",
                "magenta_pixels",
                Severity.ERROR,
                f"{shot.id} keyframes contain {max(magenta):.1%} near-magenta pixels (missing texture color).",
                shot_ids=[shot.id],
                repairable=True,
                suggestion="Re-render the shot; check for missing materials.",
            )
        if mean_luma < DARK_LUMA:
            collector.add(
                "brightness",
                "dark_frames",
                Severity.WARNING,
                f"{shot.id} keyframes are very dark (mean luma {mean_luma:.3f}).",
                shot_ids=[shot.id],
                repairable=True,
                field_path=f"scene.shots.{shot.id}.lighting_mood",
                suggestion="Use a brighter lighting mood.",
            )
        elif mean_luma > BRIGHT_LUMA or max(blown) > BLOWN_OUT_FRACTION:
            collector.add(
                "brightness",
                "overexposed_frames",
                Severity.WARNING,
                f"{shot.id} keyframes are blown out (mean luma {mean_luma:.3f}, {max(blown):.0%} clipped).",
                shot_ids=[shot.id],
                repairable=True,
                field_path=f"scene.shots.{shot.id}.lighting_mood",
                suggestion="Use a softer lighting mood.",
            )
    collector.details["keyframe_measurements"] = measurements


# ---------------------------------------------------------------------------
# Ending and final frame
# ---------------------------------------------------------------------------


def _check_ending(state: _QAState) -> None:
    collector = state.collector
    check = "recognizable_ending"
    story = state.project.story
    shots = state.project.scene.shots
    last = shots[-1]
    if last.beat.strip().lower() != "ending":
        collector.add(
            check,
            "ending_beat_missing",
            Severity.ERROR,
            f"The last shot {last.id} is tagged '{last.beat}', not 'ending'.",
            shot_ids=[last.id],
            repairable=False,
            field_path=f"scene.shots.{last.id}.beat",
        )
    if not story.beats.ending.strip():
        collector.add(check, "story_ending_empty", Severity.ERROR, "The story has no ending beat.")
    narrated = [shot.narration.strip() for shot in shots if shot.narration.strip()]
    final_sentence = narrated[-1] if narrated else story.narration.strip()
    if not _TERMINAL_SENTENCE_RE.search(final_sentence):
        collector.add(
            check,
            "ending_unfinished_sentence",
            Severity.ERROR,
            "The final narration sentence does not end with terminal punctuation.",
            shot_ids=[last.id],
            repairable=False,
        )
    if last.duration_s < MIN_FINAL_SHOT_S:
        collector.add(
            check,
            "final_shot_too_short",
            Severity.ERROR,
            f"The final shot lasts {last.duration_s:.2f} s; at least {MIN_FINAL_SHOT_S:.1f} s is needed for an ending.",
            shot_ids=[last.id],
            repairable=True,
            field_path=f"scene.shots.{last.id}.duration_s",
            suggestion=f"Extend the final shot. {required_duration_token(MIN_FINAL_SHOT_S + 0.2)}",
        )


def _check_final_frame(state: _QAState) -> None:
    collector = state.collector
    check = "final_frame_intentional"
    last = state.project.scene.shots[-1]
    spoken_end = _spoken_end(state, last)
    hold = last.duration_s - spoken_end
    absolute_spoken_end = (state.timeline[-1].start_s if state.timeline else 0.0) + spoken_end
    details: dict[str, Any] = {"final_hold_s": round(hold, 3), "narration_end_s": round(absolute_spoken_end, 3)}
    collector.details["final_frame"] = details
    if hold < MIN_FINAL_HOLD_S or absolute_spoken_end > state.timeline_duration_s - FINAL_CUTOFF_MARGIN_S:
        required = min(MAX_FINAL_SHOT_DURATION_S, round(spoken_end + FINAL_HOLD_TARGET_S, 3))
        collector.add(
            check,
            "final_hold_short",
            Severity.ERROR,
            f"The final shot holds only {hold:.2f} s after narration ends; speech would feel cut off.",
            shot_ids=[last.id],
            repairable=True,
            field_path=f"scene.shots.{last.id}.duration_s",
            suggestion=f"Extend the final shot to hold after the last line. {required_duration_token(required)}",
        )
    info = state.final_info
    if info is None or not info.has_video:
        collector.fail(check)
        return
    last_frame = media.decode_rgb(
        state.final_path,
        width=info.width,
        height=info.height,
        work_dir=state.work_dir,
        max_width=180,
        seek_from_end_s=FADE_CHECK_FROM_END_S + 0.25,
    )
    reference_time = max(0.0, info.duration_s - FADE_REFERENCE_FROM_END_S)
    reference = media.decode_rgb(
        state.final_path,
        width=info.width,
        height=info.height,
        work_dir=state.work_dir,
        max_width=180,
        seek_s=reference_time,
    )
    last_luma = media.mean_luma(last_frame)
    reference_luma = media.mean_luma(reference)
    faded = last_luma <= FADED_ABSOLUTE_LUMA or last_luma <= FADED_RELATIVE_LUMA * reference_luma
    details.update(
        {"last_frame_luma": round(last_luma, 4), "reference_luma": round(reference_luma, 4), "faded_out": faded}
    )
    if not faded:
        collector.add(
            check,
            "final_frame_not_faded",
            Severity.WARNING,
            f"The last frame (luma {last_luma:.3f}) is not darker than the final hold (luma {reference_luma:.3f}); "
            "the ending may feel abrupt.",
            shot_ids=[last.id],
            repairable=False,
            suggestion="Apply the closing fade-out during composition.",
        )


def _write_contact_sheet(state: _QAState, out_path: Path) -> None:
    info = state.final_info
    if info is None or not info.has_video:
        state.collector.add(
            "contact_sheet",
            "contact_sheet_skipped",
            Severity.WARNING,
            "No readable final video; contact sheet was not produced.",
        )
        return
    media.make_contact_sheet(state.final_path, out_path, duration_s=info.duration_s)
    state.collector.details["contact_sheet"] = str(out_path)
