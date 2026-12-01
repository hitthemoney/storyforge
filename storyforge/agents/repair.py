"""Repair agent: minimal field-level fixes to only the shots named by a ``RepairRequest``.

Only the target shots (plus a short story summary and read-only neighbours) are sent
to the model. Patches are applied field by field; target shots are re-planned
(transforms, camera paths, captions) only where a changed field requires it, and every
other shot is copied unchanged and verified with ``stable_hash``.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from pydantic import ValidationError

from storyforge.agents.director import fix_references
from storyforge.agents.drafts import RepairOutput, ShotDraft, ShotPatch, StoryFieldPatch
from storyforge.agents.prompts import PROMPT_VERSION, render_template, shot_vocabulary
from storyforge.agents.storyteller import OPENING, story_checks
from storyforge.models.enums import Severity
from storyforge.models.reports import ModelCallRecord, RepairRequest, RepairResult
from storyforge.models.specs import ProjectSpec, ShotSpec, StorySpec, count_words
from storyforge.pipeline.overlay_ledger import LedgerShot, reconcile_overlays
from storyforge.pipeline.planner import draft_from_shot, estimate_duration, frame_round, plan_shot
from storyforge.pipeline.validation import narration_sentences, validate_project
from storyforge.providers.base import LLMProvider
from storyforge.timing import MAX_NARRATION_WORDS_PER_SHOT
from storyforge.tone import tone_contract

logger = logging.getLogger(__name__)

REPAIR_TEMPERATURE = 0.3
REPAIR_MAX_TOKENS = 12000

PATCHABLE_STORY_FIELDS: frozenset[str] = frozenset(
    {
        "title",
        "logline",
        "theme",
        "beats.hook",
        "beats.rule",
        "beats.setup",
        "beats.escalation",
        "beats.twist",
        "beats.ending",
    }
)

BLOCKING_FIELDS = frozenset({"actions", "camera", "location_id", "overlays"})
SPOKEN_FIELDS = frozenset({"narration", "dialogue"})


class RepairIntegrityError(RuntimeError):
    """Raised when applying a repair would modify a shot that was not targeted."""


def _diff_paths(before: Any, after: Any, prefix: str) -> list[str]:
    if isinstance(before, dict) and isinstance(after, dict):
        paths: list[str] = []
        for key in sorted(set(before) | set(after)):
            paths.extend(_diff_paths(before.get(key), after.get(key), f"{prefix}.{key}"))
        return paths
    return [] if before == after else [prefix]


def _target_ids(project: ProjectSpec, request: RepairRequest) -> list[str]:
    known = [shot.id for shot in project.scene.shots]
    requested = set(request.target_shot_ids)
    if not requested and not request.story_fields:
        requested = {shot_id for issue in request.issues for shot_id in issue.shot_ids}
    return [shot_id for shot_id in known if shot_id in requested]


def _allowed_story_fields(request: RepairRequest) -> list[str]:
    """Patchable story fields named by the request; "story.beats.twist" and "beats.twist" are equivalent."""
    fields = (field.removeprefix("story.") for field in request.story_fields)
    return sorted(field for field in dict.fromkeys(fields) if field in PATCHABLE_STORY_FIELDS)


def _story_value(story: StorySpec, path: str) -> Any:
    value: Any = story.model_dump(mode="json")
    for part in path.split("."):
        value = value[part]
    return value


def build_repair_prompts(project: ProjectSpec, request: RepairRequest, targets: list[str]) -> tuple[str, str]:
    story = project.story
    shots = project.scene.shots
    index_of = {shot.id: index for index, shot in enumerate(shots)}
    target_set = set(targets)
    neighbours: dict[str, dict[str, str]] = {}
    for shot_id in targets:
        index = index_of[shot_id]
        for neighbour_index in (index - 1, index + 1):
            if 0 <= neighbour_index < len(shots) and shots[neighbour_index].id not in target_set:
                neighbour = shots[neighbour_index]
                neighbours[neighbour.id] = {
                    "beat": neighbour.beat,
                    "narration": neighbour.narration,
                    "description": neighbour.description,
                }
    sentences = narration_sentences(story.narration)
    context = {
        "title": story.title,
        "logline": story.logline,
        "mood": story.mood.value,
        "tone_contract": tone_contract(story.mood),
        "first_line": sentences[0] if sentences else "",
        "last_line": sentences[-1] if sentences else "",
        "beats": story.beats.model_dump(mode="json"),
        "protagonist_id": story.protagonist_id,
        "characters": [
            {
                "id": character.id,
                "name": character.name,
                "role": character.role.value,
                "description": character.description,
            }
            for character in story.characters
        ],
        "locations": [
            {"id": location.id, "kind": location.kind.value, "name": location.name} for location in story.locations
        ],
    }
    issues = [
        {
            "code": issue.code,
            "severity": issue.severity.value,
            "message": issue.message,
            "shot_ids": issue.shot_ids,
            "field_path": issue.field_path,
            "suggestion": issue.suggestion,
        }
        for issue in request.issues
    ]
    target_drafts = {
        shot_id: draft_from_shot(project.scene.shot(shot_id)).model_dump(mode="json") for shot_id in targets
    }
    allowed = _allowed_story_fields(request)
    allowed_detail = {path: _story_value(story, path) for path in allowed}
    system_prompt = render_template(
        f"repair.system.{PROMPT_VERSION}",
        allowed_story_fields=", ".join(allowed) if allowed else "(none)",
        max_shot_words=MAX_NARRATION_WORDS_PER_SHOT,
    )
    user_prompt = render_template(
        f"repair.user.{PROMPT_VERSION}",
        issues=json.dumps(issues, indent=1, ensure_ascii=False),
        instructions=request.instructions.strip() or "Fix the issues with the smallest possible changes.",
        story_context=json.dumps(context, indent=1, ensure_ascii=False),
        neighbours=json.dumps(neighbours, indent=1, ensure_ascii=False) if neighbours else "{}",
        target_shots=json.dumps(target_drafts, indent=1, ensure_ascii=False),
        allowed_story_fields_detail=json.dumps(allowed_detail, indent=1, ensure_ascii=False) if allowed else "none",
        vocabulary=shot_vocabulary(),
    )
    return system_prompt, user_prompt


def _spoken_words(draft: ShotDraft) -> int:
    return count_words(draft.narration) + sum(count_words(line.text) for line in draft.dialogue)


def _apply_shot_patch(draft: ShotDraft, patch: ShotPatch) -> tuple[ShotDraft, set[str]]:
    changed = patch.changed_fields()
    data = draft.model_dump(mode="json")
    patch_data = patch.model_dump(mode="json", exclude={"shot_id"})
    for name in changed:
        data[name] = patch_data[name]
    updated = ShotDraft.model_validate(data)
    before = draft.model_dump(mode="json")
    after = updated.model_dump(mode="json")
    return updated, {name for name in after if before[name] != after[name]}


def _rebuild_shot(
    story: StorySpec,
    original: ShotSpec,
    draft: ShotDraft,
    changed: set[str],
    seed: int,
) -> ShotSpec:
    spoken_changed = bool(changed & SPOKEN_FIELDS)
    duration = frame_round(estimate_duration(draft)) if spoken_changed else original.duration_s
    planned = plan_shot(
        story,
        draft,
        index=original.sequence,
        duration_s=duration,
        seed=seed,
        captions=None if spoken_changed else original.captions,
    )
    data = original.model_dump(mode="json")
    planned_data = planned.model_dump(mode="json")
    take: set[str] = set()
    field_map = {"actions": {"actions", "actor_ids"}, "camera": {"camera"}, "location_id": {"location_id"}}
    for name in changed:
        take |= field_map.get(name, {name})
    if changed & BLOCKING_FIELDS:
        take |= {"actions", "actor_ids", "camera", "dialogue", "overlays"}
    if spoken_changed:
        take |= {"narration", "dialogue", "captions", "duration_s", "emphasized_words", "sound_cues"}
    if "emphasized_words" in changed:
        take |= {"emphasized_words"}
    for name in take:
        data[name] = planned_data[name]
    return ShotSpec.model_validate(data)


def _apply_story_patch(story_data: dict[str, Any], patch: StoryFieldPatch) -> None:
    parts = patch.field_path.split(".")
    container = story_data
    for part in parts[:-1]:
        container = container[part]
    leaf = parts[-1]
    current = container[leaf]
    if isinstance(current, list) != isinstance(patch.value, list):
        raise ValueError(
            f"story field {patch.field_path} expects a {'list' if isinstance(current, list) else 'string'}"
        )
    container[leaf] = patch.value


def _reconcile_patched_overlays(
    story: StorySpec, shots: list[ShotSpec], patched: set[str], notes: list[str]
) -> list[ShotSpec]:
    """Run the overlay ledger over the repaired scene and adopt its fixes on the patched shots only.

    A repair patch can reintroduce an inaccurate number (a jump, a count_up from the wrong value,
    a number the twist moved to someone else); the ledger corrects it deterministically. Shots the
    repair did not patch are never touched, so the repair's integrity contract still holds.
    """
    if not patched:
        return shots
    views = [
        LedgerShot(
            beat=shot.beat,
            narration=shot.narration,
            description=shot.description,
            actor_ids=tuple(shot.actor_ids),
            overlays=tuple(shot.overlays),
            subject_actor_id=shot.camera.subject_actor_id,
            dialogue=tuple(shot.dialogue),
        )
        for shot in shots
    ]
    reconciled, _ = reconcile_overlays(story, views)
    result = list(shots)
    for index, (shot, overlays) in enumerate(zip(shots, reconciled, strict=True)):
        if shot.id in patched and overlays != list(shot.overlays):
            result[index] = shot.model_copy(update={"overlays": overlays})
            notes.append(f"{shot.id}: overlay ledger corrected the repaired overlays")
    return result


def _error_codes(narration: str, story: StorySpec) -> set[str]:
    return {
        issue.code
        for issue in story_checks(narration, duration_s=story.target_duration_s, mood=story.mood)
        if issue.severity in (Severity.ERROR, Severity.CRITICAL)
    }


def _narration_patch_problem(
    project: ProjectSpec, drafts: dict[str, ShotDraft], changed_fields: dict[str, set[str]]
) -> str | None:
    """Why the patched shot narration must be rejected, or None when it is acceptable.

    The narration was written, checked and edited by the storyteller stage (STORYREVISOR.md) before any
    storyboard existed. A repair may reword a few words, but it may never break the "In this" opening or add a
    story-check error (banned phrases, stock final lines, a comforting ending, the word band) the story did not have.
    """
    patched = {
        shot_id: drafts[shot_id].narration for shot_id, fields in changed_fields.items() if "narration" in fields
    }
    if not patched:
        return None
    before = " ".join(" ".join(shot.narration.split()) for shot in project.scene.shots if shot.narration.strip())
    after = " ".join(
        " ".join(patched.get(shot.id, shot.narration).split())
        for shot in project.scene.shots
        if patched.get(shot.id, shot.narration).strip()
    )
    if after == before:
        return None
    if before.startswith(OPENING) and not after.startswith(OPENING):
        return 'the narration would no longer begin with the exact words "In this"'
    added = sorted(_error_codes(after, project.story) - _error_codes(before, project.story))
    if added:
        return f"the narration would add story check errors ({', '.join(added)})"
    return None


def apply_repair_output(
    project: ProjectSpec,
    request: RepairRequest,
    output: RepairOutput,
    targets: list[str],
) -> tuple[ProjectSpec, RepairResult]:
    """Deterministically apply model patches restricted to ``targets`` and allowed story fields."""
    notes: list[str] = []
    target_set = set(targets)
    story = project.story
    allowed_fields = set(_allowed_story_fields(request))
    story_data = story.model_dump(mode="json")
    for patch in output.story_patches:
        if patch.field_path not in allowed_fields:
            notes.append(f"ignored story patch to {patch.field_path} (not allowed)")
            continue
        try:
            _apply_story_patch(story_data, patch)
        except (KeyError, ValueError) as error:
            notes.append(f"ignored story patch to {patch.field_path}: {error}")
            continue

    drafts: dict[str, ShotDraft] = {}
    changed_fields: dict[str, set[str]] = {}
    for patch in output.shot_patches:
        if patch.shot_id not in target_set:
            notes.append(f"ignored patch for non-target shot {patch.shot_id}")
            continue
        base = drafts.get(patch.shot_id) or draft_from_shot(project.scene.shot(patch.shot_id))
        try:
            updated, changed = _apply_shot_patch(base, patch)
        except ValidationError as error:
            notes.append(f"ignored invalid patch for {patch.shot_id}: {error.errors()[0].get('msg', 'invalid')}")
            continue
        spoken_after = _spoken_words(updated)
        if (
            changed & SPOKEN_FIELDS
            and spoken_after > MAX_NARRATION_WORDS_PER_SHOT
            and spoken_after > _spoken_words(base)
        ):
            notes.append(
                f"ignored spoken-text patch for {patch.shot_id}: {spoken_after} words exceed the "
                f"{MAX_NARRATION_WORDS_PER_SHOT}-word shot limit"
            )
            updated = updated.model_copy(update={"narration": base.narration, "dialogue": base.dialogue})
            changed -= SPOKEN_FIELDS
        drafts[patch.shot_id] = updated
        changed_fields.setdefault(patch.shot_id, set()).update(changed)

    rejection = _narration_patch_problem(project, drafts, changed_fields)
    if rejection:
        notes.append(f"ignored narration patches: {rejection}")
        for shot_id, fields in changed_fields.items():
            if "narration" in fields:
                drafts[shot_id] = drafts[shot_id].model_copy(
                    update={"narration": project.scene.shot(shot_id).narration}
                )
                fields.discard("narration")

    shots = list(project.scene.shots)
    narration_changed = False
    working_story = StorySpec.model_validate(story_data)
    for index, shot in enumerate(shots):
        if shot.id not in drafts or not changed_fields.get(shot.id):
            continue
        previous_location = shots[index - 1].location_id if index > 0 else None
        fixed, fix_notes = fix_references(working_story, drafts[shot.id], previous_location)
        notes.extend(f"{shot.id}: {note}" for note in fix_notes)
        original_draft = draft_from_shot(shot).model_dump(mode="json")
        fixed_data = fixed.model_dump(mode="json")
        changed = {name for name in fixed_data if fixed_data[name] != original_draft[name]}
        if not changed:
            continue
        if "narration" in changed:
            narration_changed = True
        shots[index] = _rebuild_shot(working_story, shot, fixed, changed, project.seed)

    patched = {shot_id for shot_id, fields in changed_fields.items() if fields}
    shots = _reconcile_patched_overlays(working_story, shots, patched, notes)

    if narration_changed:
        story_data["narration"] = " ".join(" ".join(shot.narration.split()) for shot in shots if shot.narration.strip())
    new_story = StorySpec.model_validate(story_data)
    new_scene = project.scene.model_copy(update={"shots": shots})
    new_project = ProjectSpec.model_validate(
        {
            **project.model_dump(mode="json"),
            "story": new_story.model_dump(mode="json"),
            "scene": new_scene.model_dump(mode="json"),
        }
    )

    changed_paths: list[str] = []
    changed_shot_ids: list[str] = []
    unchanged_shot_ids: list[str] = []
    for before, after in zip(project.scene.shots, new_project.scene.shots, strict=True):
        if before.stable_hash() == after.stable_hash():
            unchanged_shot_ids.append(before.id)
            continue
        if before.id not in target_set:
            raise RepairIntegrityError(f"repair modified non-target shot {before.id}")
        changed_shot_ids.append(before.id)
        changed_paths.extend(
            _diff_paths(before.model_dump(mode="json"), after.model_dump(mode="json"), f"scene.shots.{before.id}")
        )
    story_paths = _diff_paths(project.story.model_dump(mode="json"), new_project.story.model_dump(mode="json"), "story")
    allowed_story_paths = {f"story.{field}" for field in allowed_fields} | {"story.narration"}
    for path in story_paths:
        if not any(path == allowed or path.startswith(allowed + ".") for allowed in allowed_story_paths):
            raise RepairIntegrityError(f"repair modified story field {path} that was not requested")
    changed_paths.extend(story_paths)
    if project.scene.audio.stable_hash() != new_project.scene.audio.stable_hash():
        raise RepairIntegrityError("repair modified the audio plan")

    report = validate_project(new_project)
    notes.append(f"validator after repair: {report.summary}")
    if output.notes.strip():
        notes.append(f"model: {output.notes.strip()[:400]}")
    result = RepairResult(
        iteration=request.iteration,
        changed_shot_ids=changed_shot_ids,
        changed_story_fields=sorted({path.removeprefix("story.") for path in story_paths}),
        changed_paths=changed_paths,
        unchanged_shot_ids=unchanged_shot_ids,
        notes="; ".join(notes)[:4000],
    )
    return new_project, result


def run_repair(
    provider: LLMProvider,
    *,
    project: ProjectSpec,
    request: RepairRequest,
) -> tuple[ProjectSpec, RepairResult, ModelCallRecord]:
    """Ask for field-level patches for the targeted shots and apply them deterministically."""
    targets = _target_ids(project, request)
    if not targets and not _allowed_story_fields(request):
        record = ModelCallRecord(stage="repair", provider=provider.name, model=provider.model, attempts=0)
        result = RepairResult(
            iteration=request.iteration,
            unchanged_shot_ids=[shot.id for shot in project.scene.shots],
            notes="nothing to repair: no target shots or patchable story fields",
        )
        return project, result, record
    system_prompt, user_prompt = build_repair_prompts(project, request, targets)
    response = provider.generate_structured(
        stage="repair",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        output_model=RepairOutput,
        seed=project.seed + 100 * request.iteration,
        temperature=REPAIR_TEMPERATURE,
        max_tokens=REPAIR_MAX_TOKENS,
    )
    new_project, result = apply_repair_output(project, request, response.value, targets)
    logger.info(
        "repair %d changed shots %s (%d paths)", request.iteration, result.changed_shot_ids, len(result.changed_paths)
    )
    return new_project, result, response.call


__all__ = [
    "PATCHABLE_STORY_FIELDS",
    "RepairIntegrityError",
    "apply_repair_output",
    "build_repair_prompts",
    "run_repair",
]
