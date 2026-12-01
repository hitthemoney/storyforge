"""Repair agent: only target shots and allowed story fields change; everything else is identical."""

from __future__ import annotations

import json
from typing import Any

import pytest

from storyforge.agents.director import run_director
from storyforge.agents.drafts import RepairOutput
from storyforge.agents.prompts import extract_tagged
from storyforge.agents.repair import apply_repair_output, build_repair_prompts, run_repair
from storyforge.agents.writer import run_writer
from storyforge.models import ProjectSpec, QualityIssue, RenderSettings, RepairRequest
from storyforge.models.enums import Severity
from storyforge.models.reports import ModelCallRecord
from storyforge.models.specs import count_words
from storyforge.pipeline.planner import build_scene, draft_from_shot
from storyforge.pipeline.validation import validate_project
from storyforge.providers.base import LLMProvider, StructuredResult
from storyforge.providers.fixture import FixtureProvider
from storyforge.timing import MAX_NARRATION_WORDS_PER_SHOT

PROMPT = "In this town, every lie appears as a number above your head"


class ScriptedProvider(LLMProvider):
    name = "scripted"

    def __init__(self, outputs: list[dict[str, Any]]) -> None:
        super().__init__("scripted/model")
        self.outputs = list(outputs)
        self.user_prompts: list[str] = []

    def generate_structured(
        self, *, stage, system_prompt, user_prompt, output_model, seed, temperature=0.7, max_tokens=8000
    ):
        self.user_prompts.append(user_prompt)
        record = ModelCallRecord(stage=stage, provider=self.name, model=self.model)
        return StructuredResult(value=output_model.model_validate(self.outputs.pop(0)), call=record)

    def ping(self) -> ModelCallRecord:
        return ModelCallRecord(stage="ping", provider=self.name, model=self.model)


@pytest.fixture(scope="module")
def project() -> ProjectSpec:
    provider = FixtureProvider()
    story, _ = run_writer(provider, prompt=PROMPT, duration_s=120, seed=13)
    draft, _ = run_director(provider, story=story, duration_s=120, seed=13)
    scene = build_scene(story, draft, duration_s=120, seed=13)
    return ProjectSpec(
        job_id="job_repair", prompt=PROMPT, seed=13, model="fixture", story=story, scene=scene, render=RenderSettings()
    )


def _request(targets: list[str], story_fields: list[str] | None = None) -> RepairRequest:
    return RepairRequest(
        iteration=1,
        source="critic",
        issues=[
            QualityIssue(
                code="weak_visual",
                severity=Severity.ERROR,
                message="The shot does not show what the narration says.",
                shot_ids=targets,
            )
        ],
        target_shot_ids=targets,
        story_fields=story_fields or [],
    )


def _assert_only(project: ProjectSpec, repaired: ProjectSpec, targets: set[str]) -> None:
    for before, after in zip(project.scene.shots, repaired.scene.shots, strict=True):
        if before.id not in targets:
            assert before.stable_hash() == after.stable_hash(), before.id


def test_repair_touches_only_target_shots(project: ProjectSpec) -> None:
    targets = ["shot_04", "shot_09"]
    repaired, result, record = run_repair(FixtureProvider(), project=project, request=_request(targets))
    _assert_only(project, repaired, set(targets))
    assert set(result.changed_shot_ids) == set(targets)
    assert set(result.unchanged_shot_ids) == {shot.id for shot in project.scene.shots} - set(targets)
    assert result.changed_paths
    assert all(path.startswith(("scene.shots.shot_04.", "scene.shots.shot_09.")) for path in result.changed_paths)
    assert repaired.story.stable_hash() == project.story.stable_hash()
    assert repaired.scene.audio == project.scene.audio
    assert record.stage == "repair"
    for shot_id in targets:
        assert repaired.scene.shot(shot_id).camera.preset != project.scene.shot(shot_id).camera.preset
        assert repaired.scene.shot(shot_id).camera.start is not None


def test_repair_prompt_contains_only_target_shots(project: ProjectSpec) -> None:
    _, user_prompt = build_repair_prompts(project, _request(["shot_05"]), ["shot_05"])
    targets = json.loads(extract_tagged(user_prompt, "target_shots") or "{}")
    assert list(targets) == ["shot_05"]
    neighbours = json.loads(extract_tagged(user_prompt, "neighbour_shots_read_only") or "{}")
    assert set(neighbours) == {"shot_04", "shot_06"}


def test_patches_for_non_target_shots_are_ignored(project: ProjectSpec) -> None:
    output = {
        "shot_patches": [
            {"shot_id": "shot_03", "description": "Changed without permission."},
            {"shot_id": "shot_07", "lighting_mood": "night"},
        ]
    }
    repaired, result, _ = run_repair(ScriptedProvider([output]), project=project, request=_request(["shot_07"]))
    assert repaired.scene.shot("shot_03") == project.scene.shot("shot_03")
    assert repaired.scene.shot("shot_07").lighting_mood.value == "night"
    assert result.changed_paths == ["scene.shots.shot_07.lighting_mood"]
    assert "non-target" in result.notes


def test_description_patch_keeps_transforms(project: ProjectSpec) -> None:
    output = {"shot_patches": [{"shot_id": "shot_06", "description": "A clearer description of the moment."}]}
    repaired, result, _ = run_repair(ScriptedProvider([output]), project=project, request=_request(["shot_06"]))
    assert result.changed_paths == ["scene.shots.shot_06.description"]
    assert repaired.scene.shot("shot_06").actions == project.scene.shot("shot_06").actions


def test_action_patch_replans_only_that_shot(project: ProjectSpec) -> None:
    shot = project.scene.shot("shot_08")
    draft = draft_from_shot(shot)
    actions = [action.model_dump(mode="json") for action in draft.actions]
    actions[0]["position"] = "far_left"
    actions[0]["clip"] = "wave"
    output = {"shot_patches": [{"shot_id": "shot_08", "actions": actions}]}
    repaired, result, _ = run_repair(ScriptedProvider([output]), project=project, request=_request(["shot_08"]))
    _assert_only(project, repaired, {"shot_08"})
    new_action = repaired.scene.shot("shot_08").actions[0]
    assert new_action.clip.value == "wave"
    assert new_action.start is not None and new_action.start.x < -2.0
    assert any(path.startswith("scene.shots.shot_08.actions") for path in result.changed_paths)


def test_narration_patch_keeps_global_narration_consistent(project: ProjectSpec) -> None:
    # A shot with room for three more words under the per-shot cap (REVISE2 lowered it to 12).
    shot = next(
        item
        for item in project.scene.shots[3:]
        if count_words(item.spoken_text()) + 3 <= MAX_NARRATION_WORDS_PER_SHOT and item.narration
    )
    new_text = shot.narration.rstrip(".!?") + ", louder than ever."
    output = {"shot_patches": [{"shot_id": shot.id, "narration": new_text}]}
    repaired, result, _ = run_repair(ScriptedProvider([output]), project=project, request=_request([shot.id]))
    joined = " ".join(item.narration for item in repaired.scene.shots if item.narration)
    assert repaired.story.narration == joined
    assert "louder than ever" in repaired.story.narration
    assert "narration" in result.changed_story_fields
    assert repaired.scene.shot(shot.id).captions.segments
    _assert_only(project, repaired, {shot.id})
    assert validate_project(repaired).checks["narration_coverage"]


def test_story_patches_respect_allowed_fields(project: ProjectSpec) -> None:
    output = {
        "story_patches": [
            {"field_path": "beats.twist", "value": "The bell keeper's single lie was to protect the child."},
            {"field_path": "title", "value": "Not Allowed"},
        ]
    }
    request = _request(["shot_15"], story_fields=["beats.twist"])
    repaired, result, _ = run_repair(ScriptedProvider([output]), project=project, request=request)
    assert repaired.story.beats.twist.startswith("The bell keeper")
    assert repaired.story.title == project.story.title
    assert result.changed_story_fields == ["beats.twist"]
    assert "not allowed" in result.notes
    _assert_only(project, repaired, set())


def test_empty_request_is_a_noop(project: ProjectSpec) -> None:
    request = RepairRequest(
        iteration=2,
        source="qa",
        issues=[QualityIssue(code="general", severity=Severity.WARNING, message="Nothing specific.")],
    )
    repaired, result, record = run_repair(ScriptedProvider([]), project=project, request=request)
    assert repaired is project
    assert result.changed_paths == []
    assert record.attempts == 0


def test_apply_is_deterministic(project: ProjectSpec) -> None:
    output = RepairOutput.model_validate({"shot_patches": [{"shot_id": "shot_02", "lighting_mood": "dramatic"}]})
    first, _ = apply_repair_output(project, _request(["shot_02"]), output, ["shot_02"])
    second, _ = apply_repair_output(project, _request(["shot_02"]), output, ["shot_02"])
    assert first.stable_hash() == second.stable_hash()


def test_narration_patch_over_word_cap_is_ignored(project: ProjectSpec) -> None:
    long_text = " ".join(["word"] * 30) + "."
    output = RepairOutput.model_validate({"shot_patches": [{"shot_id": "shot_03", "narration": long_text}]})
    repaired, result = apply_repair_output(project, _request(["shot_03"]), output, ["shot_03"])
    assert repaired.scene.shot("shot_03").narration == project.scene.shot("shot_03").narration
    assert repaired.story.narration == project.story.narration
    assert "word shot limit" in result.notes


def test_repaired_overlays_pass_through_the_overlay_ledger(project: ProjectSpec) -> None:
    """A patch that breaks the protagonist's fixed number is corrected on the patched shot only."""
    protagonist = project.story.protagonist_id
    shot = next(
        shot
        for shot in project.scene.shots[9:]
        if len(shot.overlays) == 1 and shot.overlays[0].actor_id == protagonist and shot.beat == "escalation"
    )
    overlays = [overlay.model_dump(mode="json") for overlay in shot.overlays]
    assert overlays and overlays[0]["text"] == "0"
    overlays[0]["text"] = "5"
    output = {"shot_patches": [{"shot_id": shot.id, "overlays": overlays}]}
    repaired, result, _ = run_repair(ScriptedProvider([output]), project=project, request=_request([shot.id]))
    _assert_only(project, repaired, {shot.id})
    assert [overlay.text for overlay in repaired.scene.shot(shot.id).overlays] == ["0"]
    assert "overlay ledger corrected" in result.notes


def test_narration_patch_that_breaks_the_in_this_opening_is_ignored(project: ProjectSpec) -> None:
    first = project.scene.shots[0]
    assert project.story.narration.startswith("In this ")
    reworded = first.narration.replace("In this", "Inside this", 1)
    output = RepairOutput.model_validate(
        {"shot_patches": [{"shot_id": first.id, "narration": reworded, "lighting_mood": "night"}]}
    )
    repaired, result = apply_repair_output(project, _request([first.id]), output, [first.id])
    assert repaired.story.narration == project.story.narration
    assert repaired.scene.shot(first.id).narration == first.narration
    assert repaired.scene.shot(first.id).lighting_mood.value == "night"
    assert '"In this"' in result.notes


def test_narration_patch_that_adds_a_banned_phrase_is_ignored(project: ProjectSpec) -> None:
    shot = next(item for item in project.scene.shots[3:] if item.narration and count_words(item.narration) >= 6)
    words = shot.narration.split()
    patched = "Little did they know, " + " ".join(words[4:])
    output = RepairOutput.model_validate({"shot_patches": [{"shot_id": shot.id, "narration": patched}]})
    repaired, result = apply_repair_output(project, _request([shot.id]), output, [shot.id])
    assert repaired.story.narration == project.story.narration
    assert "empty_retention_phrase" in result.notes
