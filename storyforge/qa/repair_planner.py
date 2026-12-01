"""Turn QA findings into targeted shot repairs.

``plan_qa_repair`` selects the repairable shot-level issues from a QA report and
builds a ``RepairRequest`` limited to the affected shots. ``apply_deterministic_fixes``
applies repairs that need no language model (lighting, motion, timing); when none
applies it returns ``None`` so the pipeline can call the LLM repair agent.

Both functions only ever touch ``request.target_shot_ids``; every other shot is
verified to be byte-identical (``stable_hash``) after a deterministic fix.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from storyforge.models.blocking import FACING_ROTATIONS, STAGE_POSITIONS
from storyforge.models.enums import AnimationClip, CameraPreset, Facing, LightingMood, Severity
from storyforge.models.reports import QualityIssue, QualityReport, RepairRequest, RepairResult
from storyforge.models.specs import (
    MAX_FINAL_SHOT_DURATION_S,
    MIN_SHOT_DURATION_S,
    CharacterSpec,
    ProjectSpec,
    ShotSpec,
    Transform,
)

logger = logging.getLogger(__name__)

MAX_QA_REPAIR_ITERATIONS = 2

# Issues fixed by changing the shot's lighting mood.
LIGHTING_DARK_CODES: frozenset[str] = frozenset({"black_frames", "dark_frames"})
LIGHTING_BRIGHT_CODES: frozenset[str] = frozenset({"overexposed_frames"})
# Issues fixed by adding motion (clip + camera).
MOTION_CODES: frozenset[str] = frozenset({"frozen_frames"})
# Issues fixed by lengthening the shot.
TIMING_CODES: frozenset[str] = frozenset({"narration_overflow", "final_hold_short", "final_shot_too_short"})
# Issues whose fix is a fresh render of an unchanged spec (cache must be invalidated).
RERENDER_CODES: frozenset[str] = frozenset(
    {
        "shot_missing_render",
        "shot_video_missing",
        "shot_video_unreadable",
        "shot_frame_count_mismatch",
        "shot_resolution_mismatch",
        "shot_report_missing",
        "character_color_mismatch",
        "character_colors_inconsistent",
        "missing_materials",
        "magenta_pixels",
    }
)
REPAIRABLE_CODES: frozenset[str] = (
    LIGHTING_DARK_CODES | LIGHTING_BRIGHT_CODES | MOTION_CODES | TIMING_CODES | RERENDER_CODES
)
# Warnings that are still worth one targeted repair attempt.
REPAIRABLE_WARNING_CODES: frozenset[str] = frozenset({"dark_frames", "overexposed_frames", "frozen_frames"})
# Runtime issues are never "fixed" by a shot repair: a missed target is only a warning (the
# story plays at its natural pace) and squeezing shots to hit a number would rush the ending.
DURATION_CODES: frozenset[str] = frozenset({"final_duration_target_mismatch", "final_duration_out_of_range"})

BRIGHTER_LIGHTING: dict[LightingMood, LightingMood] = {
    LightingMood.NIGHT: LightingMood.GOLDEN_HOUR,
    LightingMood.SUSPENSE: LightingMood.DRAMATIC,
    LightingMood.DRAMATIC: LightingMood.GOLDEN_HOUR,
    LightingMood.DREAMY: LightingMood.WARM_DAY,
    LightingMood.GOLDEN_HOUR: LightingMood.WARM_DAY,
    LightingMood.COOL_DAY: LightingMood.WARM_DAY,
    LightingMood.CLINICAL: LightingMood.WARM_DAY,
}
SOFTER_LIGHTING: dict[LightingMood, LightingMood] = {
    LightingMood.WARM_DAY: LightingMood.COOL_DAY,
    LightingMood.CLINICAL: LightingMood.COOL_DAY,
    LightingMood.COOL_DAY: LightingMood.GOLDEN_HOUR,
    LightingMood.DREAMY: LightingMood.GOLDEN_HOUR,
}
STATIC_TO_MOVING_CAMERA: dict[CameraPreset, CameraPreset] = {
    CameraPreset.STATIC_MEDIUM: CameraPreset.SLOW_PUSH_IN,
    CameraPreset.CLOSE_UP: CameraPreset.SLOW_PUSH_IN,
    CameraPreset.REACTION_CLOSE_UP: CameraPreset.SLOW_PUSH_IN,
    CameraPreset.OVER_THE_SHOULDER: CameraPreset.SLOW_PUSH_IN,
    CameraPreset.OVERHEAD: CameraPreset.PULL_BACK,
    CameraPreset.ESTABLISHING_WIDE: CameraPreset.PULL_BACK,
}
QUIET_CLIPS: frozenset[AnimationClip] = frozenset({AnimationClip.IDLE, AnimationClip.BREATHE})
ACTIVE_CLIP_ROTATION: tuple[AnimationClip, ...] = (
    AnimationClip.LOOK_LEFT,
    AnimationClip.LOOK_RIGHT,
    AnimationClip.TURN,
)
MIN_ACTIVE_INTENSITY = 0.6
TIMING_EXTENSION_FALLBACK_S = 0.6

_REQUIRED_DURATION_RE = re.compile(r"required_duration_s=([0-9]+(?:\.[0-9]+)?)")


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


def _is_actionable(issue: QualityIssue, valid_shot_ids: set[str]) -> bool:
    if issue.code in DURATION_CODES:
        return False
    if not issue.repairable or issue.code not in REPAIRABLE_CODES:
        return False
    if not any(shot_id in valid_shot_ids for shot_id in issue.shot_ids):
        return False
    if issue.severity in (Severity.ERROR, Severity.CRITICAL):
        return True
    return issue.severity == Severity.WARNING and issue.code in REPAIRABLE_WARNING_CODES


def plan_qa_repair(report: QualityReport, project: ProjectSpec, iteration: int) -> RepairRequest | None:
    """Build a ``RepairRequest`` for repairable shot-level QA issues, or ``None``."""
    if iteration < 1 or iteration > MAX_QA_REPAIR_ITERATIONS:
        return None
    valid_shot_ids = {shot.id for shot in project.scene.shots}
    selected: list[QualityIssue] = []
    for issue in report.issues:
        if not _is_actionable(issue, valid_shot_ids):
            continue
        shot_ids = [shot_id for shot_id in issue.shot_ids if shot_id in valid_shot_ids]
        selected.append(issue.model_copy(update={"shot_ids": shot_ids}))
    if not selected:
        return None
    order = {shot.id: index for index, shot in enumerate(project.scene.shots)}
    targets = sorted({shot_id for issue in selected for shot_id in issue.shot_ids}, key=order.__getitem__)
    lines = [
        f"QA repair iteration {iteration}: change only shots {', '.join(targets)}; keep every other shot unchanged."
    ]
    for issue in selected:
        hint = f" Suggested fix: {issue.suggestion}" if issue.suggestion else ""
        lines.append(f"- [{issue.code}] {', '.join(issue.shot_ids)}: {issue.message}{hint}")
    instructions = "\n".join(lines)
    if len(instructions) > 2000:
        instructions = instructions[:1997] + "..."
    return RepairRequest(
        iteration=iteration,
        source="qa",
        issues=selected,
        target_shot_ids=targets,
        story_fields=[],
        instructions=instructions,
    )


# ---------------------------------------------------------------------------
# Deterministic fixes
# ---------------------------------------------------------------------------


def _required_duration(issue: QualityIssue) -> float | None:
    if not issue.suggestion:
        return None
    match = _REQUIRED_DURATION_RE.search(issue.suggestion)
    return float(match.group(1)) if match else None


def _default_transform(position: Any, facing: Facing) -> Transform:
    x, y = STAGE_POSITIONS[position]
    return Transform(x=x, y=y, rotation_deg=FACING_ROTATIONS.get(facing, 0.0))


def _actor_transforms(shot: ShotSpec) -> dict[str, tuple[Transform, Transform]]:
    transforms: dict[str, tuple[Transform, Transform]] = {}
    for action in shot.actions:
        start = action.start or _default_transform(action.position, action.facing)
        if action.end is not None:
            end = action.end
        elif action.end_position is not None:
            end = _default_transform(action.end_position, action.facing)
        else:
            end = start
        transforms[action.actor_id] = (start, end)
    return transforms


def _replan_camera(
    shot_data: dict[str, Any], characters: dict[str, CharacterSpec], location_kind: str | None = None
) -> dict[str, Any]:
    """Recompute camera transforms after a preset change so the renderer sees the new move."""
    shot = ShotSpec.model_validate(shot_data)
    try:
        from storyforge.pipeline.camera_planner import plan_shot_camera
    except ImportError:
        logger.warning("camera planner unavailable; clearing camera transforms for %s", shot.id)
        shot_data["camera"]["start"] = None
        shot_data["camera"]["end"] = None
        return shot_data
    shot_characters = {actor_id: characters[actor_id] for actor_id in shot.actor_ids if actor_id in characters}
    transforms, start, end = plan_shot_camera(shot, _actor_transforms(shot), shot_characters, location_kind)
    for action in shot_data["actions"]:
        pair = transforms.get(action["actor_id"])
        if pair is not None:
            action["start"], action["end"] = pair[0].model_dump(mode="json"), pair[1].model_dump(mode="json")
    shot_data["camera"]["start"] = start.model_dump(mode="json")
    shot_data["camera"]["end"] = end.model_dump(mode="json")
    return shot_data


def _codes_by_shot(issues: Iterable[QualityIssue], targets: set[str]) -> dict[str, list[QualityIssue]]:
    grouped: dict[str, list[QualityIssue]] = {}
    for issue in issues:
        for shot_id in issue.shot_ids:
            if shot_id in targets:
                grouped.setdefault(shot_id, []).append(issue)
    return grouped


def _fix_shot(
    shot: ShotSpec,
    issues: list[QualityIssue],
    characters: dict[str, CharacterSpec],
    location_kind: str | None = None,
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Return (new shot data, changed field paths, notes) for one shot."""
    data = shot.model_dump(mode="json")
    changed: list[str] = []
    notes: list[str] = []
    codes = {issue.code for issue in issues}
    prefix = f"scene.shots.{shot.id}"
    camera_changed = False

    if codes & LIGHTING_DARK_CODES:
        brighter = BRIGHTER_LIGHTING.get(shot.lighting_mood)
        if brighter is not None:
            data["lighting_mood"] = brighter.value
            changed.append(f"{prefix}.lighting_mood")
            notes.append(f"{shot.id}: lighting {shot.lighting_mood.value} -> {brighter.value}")
        if "black_frames" in codes and shot.camera.preset != CameraPreset.ESTABLISHING_WIDE and brighter is None:
            data["camera"]["preset"] = CameraPreset.ESTABLISHING_WIDE.value
            camera_changed = True
            changed.append(f"{prefix}.camera.preset")
            notes.append(f"{shot.id}: camera {shot.camera.preset.value} -> establishing_wide (black frames)")
    elif codes & LIGHTING_BRIGHT_CODES:
        softer = SOFTER_LIGHTING.get(shot.lighting_mood)
        if softer is not None:
            data["lighting_mood"] = softer.value
            changed.append(f"{prefix}.lighting_mood")
            notes.append(f"{shot.id}: lighting {shot.lighting_mood.value} -> {softer.value}")

    if codes & MOTION_CODES:
        for index, action in enumerate(data["actions"]):
            clip = AnimationClip(action["clip"])
            if clip in QUIET_CLIPS:
                replacement = ACTIVE_CLIP_ROTATION[(shot.sequence + index) % len(ACTIVE_CLIP_ROTATION)]
                action["clip"] = replacement.value
                changed.append(f"{prefix}.actions.{action['actor_id']}.clip")
                notes.append(f"{shot.id}: {action['actor_id']} clip {clip.value} -> {replacement.value}")
            if action["intensity"] < MIN_ACTIVE_INTENSITY:
                action["intensity"] = MIN_ACTIVE_INTENSITY
                changed.append(f"{prefix}.actions.{action['actor_id']}.intensity")
        moving = STATIC_TO_MOVING_CAMERA.get(CameraPreset(data["camera"]["preset"]))
        if moving is not None:
            notes.append(f"{shot.id}: camera {data['camera']['preset']} -> {moving.value}")
            data["camera"]["preset"] = moving.value
            camera_changed = True
            changed.append(f"{prefix}.camera.preset")

    if codes & TIMING_CODES:
        required = max(
            (value for value in (_required_duration(issue) for issue in issues) if value is not None),
            default=shot.duration_s + TIMING_EXTENSION_FALLBACK_S,
        )
        # Speech is never cut: a timing repair may stretch any shot to the hard maximum.
        new_duration = round(min(MAX_FINAL_SHOT_DURATION_S, max(MIN_SHOT_DURATION_S, required)), 3)
        if new_duration > shot.duration_s + 1e-6:
            data["duration_s"] = new_duration
            changed.append(f"{prefix}.duration_s")
            notes.append(f"{shot.id}: duration {shot.duration_s:.2f} s -> {new_duration:.2f} s")
        elif shot.duration_s >= MAX_FINAL_SHOT_DURATION_S:
            notes.append(f"{shot.id}: already at the maximum shot duration; timing needs an LLM repair")

    if camera_changed:
        data = _replan_camera(data, characters, location_kind)
        changed.append(f"{prefix}.camera.start")
        changed.append(f"{prefix}.camera.end")
    return data, changed, notes


def apply_deterministic_fixes(project: ProjectSpec, request: RepairRequest) -> tuple[ProjectSpec, RepairResult] | None:
    """Apply LLM-free fixes to ``request.target_shot_ids`` only.

    Returns ``None`` when no issue in the request has a deterministic fix. Issues
    whose remedy is a fresh render of an unchanged spec (missing renders, material
    or color problems) are reported in ``RepairResult.notes`` and listed as targets
    for re-rendering; callers must invalidate those shots' render cache
    (see ``invalidate_shot_cache``).
    """
    targets = {shot_id for shot_id in request.target_shot_ids}
    valid = {shot.id for shot in project.scene.shots}
    targets &= valid
    if not targets:
        return None
    grouped = _codes_by_shot(request.issues, targets)
    characters = project.characters_by_id()
    project_data = project.model_dump(mode="json")
    changed_paths: list[str] = []
    changed_shots: list[str] = []
    notes: list[str] = []
    rerender_only: list[str] = []
    handled_any = False
    for index, shot in enumerate(project.scene.shots):
        if shot.id not in targets:
            continue
        issues = grouped.get(shot.id, [])
        codes = {issue.code for issue in issues}
        if codes & RERENDER_CODES:
            rerender_only.append(shot.id)
            handled_any = True
        if not codes & (LIGHTING_DARK_CODES | LIGHTING_BRIGHT_CODES | MOTION_CODES | TIMING_CODES):
            continue
        location_kind = next(
            (location.kind.value for location in project.story.locations if location.id == shot.location_id), None
        )
        new_data, shot_paths, shot_notes = _fix_shot(shot, issues, characters, location_kind)
        notes.extend(shot_notes)
        if not shot_paths:
            continue
        project_data["scene"]["shots"][index] = new_data
        changed_paths.extend(shot_paths)
        changed_shots.append(shot.id)
        handled_any = True
    if not handled_any:
        return None
    repaired = ProjectSpec.model_validate(project_data)
    _verify_untouched(project, repaired, set(changed_shots))
    if rerender_only:
        notes.append(f"re-render without spec changes: {', '.join(rerender_only)}")
    unchanged = [shot.id for shot in project.scene.shots if shot.id not in changed_shots]
    result = RepairResult(
        iteration=request.iteration,
        changed_shot_ids=changed_shots,
        changed_story_fields=[],
        changed_paths=changed_paths,
        unchanged_shot_ids=unchanged,
        notes="; ".join(notes)[:2000],
    )
    return repaired, result


def _verify_untouched(original: ProjectSpec, repaired: ProjectSpec, changed: set[str]) -> None:
    """Raise if anything outside the changed shots differs (story, audio, render, other shots)."""
    if original.story.stable_hash() != repaired.story.stable_hash():
        raise RuntimeError("deterministic QA repair modified the story")
    if original.scene.audio.stable_hash() != repaired.scene.audio.stable_hash():
        raise RuntimeError("deterministic QA repair modified the audio plan")
    if original.render.stable_hash() != repaired.render.stable_hash():
        raise RuntimeError("deterministic QA repair modified render settings")
    for before, after in zip(original.scene.shots, repaired.scene.shots, strict=True):
        if before.id in changed:
            continue
        if before.stable_hash() != after.stable_hash():
            raise RuntimeError(f"deterministic QA repair modified untargeted shot {before.id}")


def invalidate_shot_cache(run_dir: Path, shot_ids: Iterable[str]) -> list[Path]:
    """Delete render cache stamps for ``shot_ids`` so the next render pass re-renders them."""
    removed: list[Path] = []
    for shot_id in shot_ids:
        stamp = Path(run_dir) / "shots" / f"{shot_id}.cache.json"
        if stamp.exists():
            stamp.unlink()
            removed.append(stamp)
    return removed
