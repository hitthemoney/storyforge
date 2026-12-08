"""Continuity critic: reviews the complete storyboard and returns a ``QualityReport(source="critic")``."""

from __future__ import annotations

import json
import re

from storyforge.agents.drafts import CriticIssue, CriticOutput
from storyforge.agents.prompts import PROMPT_VERSION, render_template
from storyforge.models.enums import Severity
from storyforge.models.reports import ModelCallRecord, QualityIssue, QualityReport
from storyforge.models.specs import ProjectSpec, ShotSpec
from storyforge.pipeline.validation import TWIST_WINDOW_FRACTION, narration_sentences
from storyforge.providers.base import LLMProvider
from storyforge.tone import DARKNESS_CODES, tone_contract

CRITIC_TEMPERATURE = 0.2
CRITIC_MAX_TOKENS = 16000
PASSING_SCORE = 6.0

_CODE_RE = re.compile(r"[^a-z0-9_]+")
_VALID_FIELD_ROOTS = frozenset(
    {
        "beat",
        "description",
        "location_id",
        "narration",
        "narration_delivery",
        "actions",
        "camera",
        "dialogue",
        "emphasized_words",
        "overlays",
        "sound_cues",
        "lighting_mood",
        "captions",
    }
)


def _shot_summary(shot: ShotSpec, start_s: float = 0.0) -> dict[str, object]:
    return {
        "id": shot.id,
        "beat": shot.beat,
        "start_s": round(start_s, 2),
        "duration_s": shot.duration_s,
        "location_id": shot.location_id,
        "narration": shot.narration,
        "description": shot.description,
        "actions": [
            {
                "actor_id": action.actor_id,
                "clip": action.clip.value,
                "expression": action.expression.value,
                "position": action.position.value,
                "end_position": action.end_position.value if action.end_position else None,
                "facing": action.facing.value,
                "look_at_actor_id": action.look_at_actor_id,
            }
            for action in shot.actions
        ],
        "camera": {
            "preset": shot.camera.preset.value,
            "subject_actor_id": shot.camera.subject_actor_id,
            "secondary_actor_id": shot.camera.secondary_actor_id,
        },
        "overlays": [
            {
                "kind": overlay.kind.value,
                "actor_id": overlay.actor_id,
                "text": overlay.text,
                "end_text": overlay.end_text,
                "icon": overlay.icon.value if overlay.icon else None,
                "animation": overlay.animation.value,
                **({"clip": overlay.clip.value} if overlay.clip else {}),
            }
            for overlay in shot.overlays
        ],
        "dialogue": [line.model_dump(mode="json") for line in shot.dialogue],
        "sound_cues": [cue.cue.value for cue in shot.sound_cues],
        "lighting_mood": shot.lighting_mood.value,
    }


def _shot_summaries(project: ProjectSpec) -> list[dict[str, object]]:
    summaries: list[dict[str, object]] = []
    start = 0.0
    for shot in project.scene.shots:
        summaries.append(_shot_summary(shot, start))
        start += shot.duration_s
    return summaries


def build_critic_prompts(project: ProjectSpec, validator_report: QualityReport) -> tuple[str, str]:
    story = project.story
    planned = project.scene.total_duration()
    sentences = narration_sentences(story.narration)
    summary = {
        "title": story.title,
        "premise": story.premise,
        "logline": story.logline,
        "mood": story.mood.value,
        "tone_contract": tone_contract(story.mood),
        "theme": story.theme,
        "beats": story.beats.model_dump(mode="json"),
        "protagonist_id": story.protagonist_id,
        "locations": [
            {"id": location.id, "kind": location.kind.value, "name": location.name} for location in story.locations
        ],
        "target_duration_s": story.target_duration_s,
        "planned_duration_s": planned,
        "has_twist": story.beats.has_twist,
        "twist_window": (
            f"the twist must begin at or after {planned * (1.0 - TWIST_WINDOW_FRACTION):.1f}s "
            f"(the final {TWIST_WINDOW_FRACTION:.0%} of {planned:.1f}s)"
            if story.beats.has_twist
            else "no twist: the story ends on a straightforward climax; never flag a missing or weak twist"
        ),
        "first_line": sentences[0] if sentences else "",
        "last_line": sentences[-1] if sentences else "",
    }
    characters = [
        {
            "id": character.id,
            "name": character.name,
            "role": character.role.value,
            "description": character.description,
            "build": character.proportions.build.value,
            "shirt": character.clothing.shirt,
            "hair": f"{character.hair.style.value} {character.hair.color}",
            "accessories": [accessory.value for accessory in character.accessories],
        }
        for character in story.characters
    ]
    findings = [
        {
            "code": issue.code,
            "severity": issue.severity.value,
            "message": issue.message,
            "shot_ids": issue.shot_ids,
        }
        for issue in validator_report.issues
        if issue.severity != Severity.INFO
    ]
    system_prompt = render_template(f"critic.system.{PROMPT_VERSION}")
    user_prompt = render_template(
        f"critic.user.{PROMPT_VERSION}",
        story_summary=json.dumps(summary, indent=2, ensure_ascii=False),
        characters=json.dumps(characters, indent=2, ensure_ascii=False),
        shots=json.dumps(_shot_summaries(project), indent=1, ensure_ascii=False),
        validator_findings=json.dumps(findings, indent=1, ensure_ascii=False) if findings else "none",
    )
    return system_prompt, user_prompt


def _normalize_code(code: str) -> str:
    cleaned = _CODE_RE.sub("_", code.strip().lower()).strip("_")
    cleaned = cleaned[:64]
    return cleaned if len(cleaned) >= 2 else "critic_issue"


def _normalize_field_path(field_path: str | None, shot_ids: list[str]) -> str | None:
    if not field_path:
        return None
    path = field_path.strip()[:200]
    root = re.split(r"[.\[]", path, maxsplit=1)[0]
    if len(shot_ids) == 1 and root in _VALID_FIELD_ROOTS:
        return f"scene.shots.{shot_ids[0]}.{path}"
    return path


def critic_issue_to_quality(issue: CriticIssue, known_shots: set[str]) -> QualityIssue:
    shot_ids = [shot_id for shot_id in dict.fromkeys(issue.shot_ids) if shot_id in known_shots]
    code = _normalize_code(issue.code)
    severity = issue.severity
    if code in DARKNESS_CODES and severity in (Severity.INFO, Severity.WARNING):
        # REVISE2: a comforting ending, softened twist or redemptive arc is an error that triggers repair.
        severity = Severity.ERROR
    if severity in (Severity.ERROR, Severity.CRITICAL) and issue.shot_ids and not shot_ids:
        severity = Severity.WARNING
    return QualityIssue(
        code=code,
        severity=severity,
        message=issue.message.strip()[:600] or "Critic issue",
        shot_ids=shot_ids,
        field_path=_normalize_field_path(issue.field_path, shot_ids),
        repairable=True,
        suggestion=issue.suggestion.strip()[:600] if issue.suggestion else None,
    )


OPTIONAL_DEVICE_CODES: frozenset[str] = frozenset({"missing_echo", "missing_twist"})
"""Codes for devices STORYREVISOR.md makes optional (a mirrored last line, a twist): never blocking."""
TWIST_ONLY_CODES: frozenset[str] = frozenset({"weak_twist", "twist_timing", "obvious_twist", "impossible_twist"})
"""Codes that only apply when the story has a twist."""


def _apply_story_policy(issue: QualityIssue, project: ProjectSpec) -> QualityIssue:
    """Downgrade issues about optional devices: a missing echo, or a twist critique when there is no twist."""
    optional = issue.code in OPTIONAL_DEVICE_CODES or (
        issue.code in TWIST_ONLY_CODES and not project.story.beats.has_twist
    )
    if optional and issue.severity != Severity.INFO:
        return issue.model_copy(update={"severity": Severity.INFO})
    if issue.code == "twist_timing" and issue.severity in (Severity.ERROR, Severity.CRITICAL):
        # Twist timing is a warning at most (STORYREVISOR.md V: a twist is optional and only needs to land late).
        return issue.model_copy(update={"severity": Severity.WARNING})
    return issue


def critic_report(output: CriticOutput, project: ProjectSpec) -> QualityReport:
    known_shots = {shot.id for shot in project.scene.shots}
    issues = [_apply_story_policy(critic_issue_to_quality(issue, known_shots), project) for issue in output.issues]
    scores = {name: round(float(value), 2) for name, value in output.scores.model_dump().items()}
    blocking = [issue for issue in issues if issue.severity in (Severity.ERROR, Severity.CRITICAL)]
    checks = {name: value >= PASSING_SCORE for name, value in scores.items()}
    return QualityReport(
        source="critic",
        passed=not blocking,
        issues=issues,
        scores=scores,
        checks=checks,
        details={"model_passed": output.passed, "blocking_issue_count": len(blocking)},
        summary=output.summary.strip()[:1200],
    )


def run_critic(
    provider: LLMProvider,
    *,
    project: ProjectSpec,
    validator_report: QualityReport,
) -> tuple[QualityReport, ModelCallRecord]:
    """Ask the model for a structured continuity review of the whole storyboard."""
    system_prompt, user_prompt = build_critic_prompts(project, validator_report)
    result = provider.generate_structured(
        stage="critic",
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        output_model=CriticOutput,
        seed=project.seed,
        temperature=CRITIC_TEMPERATURE,
        max_tokens=CRITIC_MAX_TOKENS,
    )
    return critic_report(result.value, project), result.call


__all__ = ["build_critic_prompts", "critic_report", "run_critic"]
