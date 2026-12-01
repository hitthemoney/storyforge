"""Continuity critic: prompt content and conversion to QualityReport(source="critic")."""

from __future__ import annotations

from typing import Any

import pytest

from storyforge.agents.critic import build_critic_prompts, run_critic
from storyforge.agents.director import run_director
from storyforge.agents.writer import run_writer
from storyforge.models import ProjectSpec, RenderSettings
from storyforge.models.enums import Severity
from storyforge.models.reports import ModelCallRecord
from storyforge.pipeline.planner import build_scene
from storyforge.pipeline.validation import validate_project
from storyforge.providers.base import LLMProvider, StructuredResult
from storyforge.providers.fixture import FixtureProvider

PROMPT = "Every promise you break turns into a crow that follows you"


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
    story, _ = run_writer(provider, prompt=PROMPT, duration_s=120, seed=8)
    draft, _ = run_director(provider, story=story, duration_s=120, seed=8)
    scene = build_scene(story, draft, duration_s=120, seed=8)
    return ProjectSpec(
        job_id="job_critic", prompt=PROMPT, seed=8, model="fixture", story=story, scene=scene, render=RenderSettings()
    )


def _scores() -> dict[str, float]:
    return {
        "coherence": 7,
        "character_consistency": 8,
        "visual_coverage": 5,
        "ending_resolution": 9,
        "hook_strength": 8,
        "twist_strength": 7,
    }


def test_fixture_critic_report(project: ProjectSpec) -> None:
    report, record = run_critic(FixtureProvider(), project=project, validator_report=validate_project(project))
    assert report.source == "critic"
    assert report.passed
    assert set(report.scores) == set(_scores())
    assert record.stage == "critic"


def test_critic_prompt_includes_every_shot(project: ProjectSpec) -> None:
    _, user_prompt = build_critic_prompts(project, validate_project(project))
    for shot in project.scene.shots:
        assert shot.id in user_prompt
    assert project.story.characters[0].name in user_prompt


def test_critic_errors_block_and_get_field_paths(project: ProjectSpec) -> None:
    output = {
        "issues": [
            {
                "code": "Character Missing",
                "severity": "error",
                "message": "The narration mentions the friend but the friend is not in the shot.",
                "shot_ids": ["shot_04"],
                "field_path": "actions",
                "suggestion": "Add the friend.",
            },
            {
                "code": "nitpick",
                "severity": "error",
                "message": "References a shot that does not exist.",
                "shot_ids": ["shot_99"],
            },
        ],
        "scores": _scores(),
        "passed": False,
        "summary": "One real defect.",
    }
    report, _ = run_critic(ScriptedProvider([output]), project=project, validator_report=validate_project(project))
    assert not report.passed
    first, second = report.issues
    assert first.code == "character_missing"
    assert first.field_path == "scene.shots.shot_04.actions"
    assert first.severity == Severity.ERROR
    assert second.severity == Severity.WARNING
    assert second.shot_ids == []
    assert report.checks["visual_coverage"] is False
    assert [issue.code for issue in report.blocking_issues()] == ["character_missing"]


def test_critic_passes_with_only_warnings(project: ProjectSpec) -> None:
    output = {
        "issues": [{"code": "pacing", "severity": "warning", "message": "Slightly slow.", "shot_ids": ["shot_02"]}],
        "scores": _scores(),
        "passed": False,
        "summary": "",
    }
    report, _ = run_critic(ScriptedProvider([output]), project=project, validator_report=validate_project(project))
    assert report.passed
    assert report.details["model_passed"] is False
