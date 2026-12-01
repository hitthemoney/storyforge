"""Strict Pydantic validation of the story, scene and project models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from storyforge.agents.director import run_director
from storyforge.agents.writer import run_writer
from storyforge.models import (
    CaptionSegment,
    CharacterSpec,
    OverlaySpec,
    ProjectSpec,
    RenderSettings,
    ShotSpec,
    StorySpec,
)
from storyforge.pipeline.planner import build_scene
from storyforge.providers.fixture import FixtureProvider

PROMPT = "In this town, every lie appears as a number above your head"


@pytest.fixture(scope="module")
def project() -> ProjectSpec:
    provider = FixtureProvider()
    story, _ = run_writer(provider, prompt=PROMPT, duration_s=120, seed=7)
    draft, _ = run_director(provider, story=story, duration_s=120, seed=7)
    scene = build_scene(story, draft, duration_s=120, seed=7)
    return ProjectSpec(
        job_id="job_models",
        prompt=PROMPT,
        seed=7,
        model=provider.model,
        story=story,
        scene=scene,
        render=RenderSettings(),
    )


def _project_data(project: ProjectSpec) -> dict:
    return project.model_dump(mode="json")


def test_valid_project_round_trips(project: ProjectSpec) -> None:
    restored = ProjectSpec.model_validate_json(project.model_dump_json())
    assert restored.stable_hash() == project.stable_hash()


def test_unknown_fields_are_rejected(project: ProjectSpec) -> None:
    data = _project_data(project)
    data["story"]["surprise_field"] = 1
    with pytest.raises(ValidationError):
        ProjectSpec.model_validate(data)


def test_invalid_hex_color_rejected(project: ProjectSpec) -> None:
    character = project.story.characters[0].model_dump(mode="json")
    character["skin_color"] = "peach"
    with pytest.raises(ValidationError):
        CharacterSpec.model_validate(character)


def test_unsupported_enum_rejected(project: ProjectSpec) -> None:
    shot = project.scene.shots[0].model_dump(mode="json")
    shot["actions"][0]["clip"] = "moonwalk"
    with pytest.raises(ValidationError):
        ShotSpec.model_validate(shot)
    shot = project.scene.shots[0].model_dump(mode="json")
    shot["camera"]["preset"] = "drone_flyover"
    with pytest.raises(ValidationError):
        ShotSpec.model_validate(shot)


def test_unknown_location_reference_rejected(project: ProjectSpec) -> None:
    data = _project_data(project)
    data["scene"]["shots"][2]["location_id"] = "moon_base"
    with pytest.raises(ValidationError, match="unknown location_id"):
        ProjectSpec.model_validate(data)


def test_unknown_actor_reference_rejected(project: ProjectSpec) -> None:
    data = _project_data(project)
    shot = data["scene"]["shots"][1]
    shot["actor_ids"][0] = "ghost"
    shot["actions"][0]["actor_id"] = "ghost"
    shot["camera"]["subject_actor_id"] = "ghost"
    shot["camera"]["focus_actor_id"] = "ghost"
    for overlay in shot["overlays"]:
        overlay["actor_id"] = None
    shot["dialogue"] = []
    with pytest.raises(ValidationError, match="unknown actor ids"):
        ProjectSpec.model_validate(data)


def test_actions_must_reference_shot_actors(project: ProjectSpec) -> None:
    shot = project.scene.shots[0].model_dump(mode="json")
    shot["actor_ids"] = shot["actor_ids"][:1]
    with pytest.raises(ValidationError):
        ShotSpec.model_validate(shot)


def test_shot_id_must_match_sequence(project: ProjectSpec) -> None:
    shot = project.scene.shots[0].model_dump(mode="json")
    shot["id"] = "shot_09"
    with pytest.raises(ValidationError, match="must match sequence"):
        ShotSpec.model_validate(shot)


def test_shot_duration_bounds(project: ProjectSpec) -> None:
    shot = project.scene.shots[0].model_dump(mode="json")
    shot["duration_s"] = 0.5
    with pytest.raises(ValidationError):
        ShotSpec.model_validate(shot)


def test_story_requires_protagonist_role(project: ProjectSpec) -> None:
    data = project.story.model_dump(mode="json")
    data["protagonist_id"] = data["characters"][1]["id"]
    with pytest.raises(ValidationError, match="protagonist"):
        StorySpec.model_validate(data)


def test_caption_segment_limits() -> None:
    CaptionSegment(text="Every lie floats above", start_s=0.0, end_s=1.0)
    with pytest.raises(ValidationError):
        CaptionSegment(text="one two three four five six seven eight nine", start_s=0.0, end_s=1.0)
    with pytest.raises(ValidationError):
        CaptionSegment(text="backwards", start_s=1.0, end_s=0.5)


def test_overlay_validation() -> None:
    with pytest.raises(ValidationError):
        OverlaySpec(kind="floating_number", text="")
    with pytest.raises(ValidationError):
        OverlaySpec(kind="icon")
    with pytest.raises(ValidationError):
        OverlaySpec(kind="sparkles", start_fraction=0.8, end_fraction=0.5)


def test_characters_are_immutable(project: ProjectSpec) -> None:
    character = project.story.characters[0]
    with pytest.raises(ValidationError):
        character.name = "Someone Else"
