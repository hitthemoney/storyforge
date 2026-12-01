"""Quality, repair, manifest and metrics records persisted for every run."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from storyforge.models.enums import Severity
from storyforge.models.specs import StrictModel


class QualityIssue(StrictModel):
    code: str = Field(min_length=2, max_length=64, description="Stable machine-readable issue code.")
    severity: Severity
    message: str = Field(min_length=1, max_length=600)
    shot_ids: list[str] = Field(default_factory=list)
    field_path: str | None = Field(None, max_length=200, description="Dotted path of the offending field.")
    repairable: bool = True
    suggestion: str | None = Field(None, max_length=600)


class QualityReport(StrictModel):
    source: Literal["validator", "critic", "qa"]
    passed: bool
    issues: list[QualityIssue] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)
    checks: dict[str, bool] = Field(default_factory=dict, description="Named check -> passed.")
    details: dict[str, Any] = Field(default_factory=dict)
    summary: str = ""

    def blocking_issues(self) -> list[QualityIssue]:
        return [issue for issue in self.issues if issue.severity in (Severity.ERROR, Severity.CRITICAL)]


class RepairRequest(StrictModel):
    iteration: int = Field(ge=1, le=2)
    source: Literal["critic", "qa", "validator"]
    issues: list[QualityIssue] = Field(min_length=1)
    target_shot_ids: list[str] = Field(default_factory=list)
    story_fields: list[str] = Field(default_factory=list, description="Story-level dotted paths that may change.")
    instructions: str = Field("", max_length=2000)


class RepairResult(StrictModel):
    iteration: int
    changed_shot_ids: list[str] = Field(default_factory=list)
    changed_story_fields: list[str] = Field(default_factory=list)
    changed_paths: list[str] = Field(default_factory=list, description="Every dotted path that changed.")
    unchanged_shot_ids: list[str] = Field(default_factory=list)
    notes: str = ""


class ModelCallRecord(StrictModel):
    stage: str
    provider: str
    model: str
    attempts: int = 1
    success: bool = True
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    estimated_cost_usd: float | None = None
    latency_s: float = 0.0
    prompt_sha256: str = ""
    response_id: str | None = None
    error: str | None = None


class AssetRecord(StrictModel):
    kind: str
    path: str
    sha256: str | None = None
    bytes: int | None = None
    generator: str = ""
    seed: int | None = None


class StageRecord(StrictModel):
    name: str
    status: str
    started_at: str | None = None
    finished_at: str | None = None
    duration_s: float | None = None
    artifacts: list[str] = Field(default_factory=list)
    cached: bool = False
    error: str | None = None


class StoryStageSummary(StrictModel):
    """Facts about the storyteller stage and the narrative critique loop (manifest.json)."""

    storyteller_rounds: int = Field(0, ge=0, description="Storyteller calls (first draft plus rewrites).")
    rewrite_rounds: int = Field(0, ge=0)
    selected_round: int = Field(0, ge=0, description="0-based round whose draft was kept.")
    editor_verdicts: list[str] = Field(default_factory=list, description="Story-editor verdict per round.")
    final_word_count: int = Field(0, ge=0)
    accepted: bool = Field(False, description="The kept draft had no check errors and an editor pass.")
    remaining_errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    has_twist: bool | None = Field(None, description="Whether the adapted story has a twist (beats.twist).")


class RunManifest(StrictModel):
    schema_version: str = "1.0"
    job_id: str
    created_at: str
    updated_at: str
    prompt: str
    seed: int
    duration_s: float
    quality: str
    model: str
    llm_provider: str
    # False for any run that used a test-only component (such as the Claude Code CLI LLM provider);
    # such runs never count as production/acceptance runs. None in manifests written before this field.
    production_run: bool | None = None
    renderer: str
    renderer_version: str
    tts_provider: str | None = None
    tts_voice: str | None = None
    tts_narrator_voice: str | None = None
    voice_pitch_semitones: float | None = None
    tts_speed: float | None = None
    music_source: str | None = None
    # Render mode (REVISE.md "Render speed"): what Blender rendered vs what final.mp4 is.
    render_resolution: str | None = None
    output_resolution: str | None = None
    upscale: bool | None = None
    rendered_fps: int | None = None
    output_fps: int | None = None
    samples: int | None = None
    motion_blur: bool | None = None
    status: Literal["running", "succeeded", "failed"] = "running"
    stages: list[StageRecord] = Field(default_factory=list)
    model_calls: list[ModelCallRecord] = Field(default_factory=list)
    prompts: dict[str, str] = Field(default_factory=dict, description="Prompt template name -> sha256.")
    shot_cache_keys: dict[str, str] = Field(default_factory=dict)
    assets: list[AssetRecord] = Field(default_factory=list)
    tool_versions: dict[str, str] = Field(default_factory=dict)
    repairs: list[RepairResult] = Field(default_factory=list)
    story: StoryStageSummary | None = Field(
        None, description="Storyteller stage facts (STORYREVISOR.md loop); None in manifests written before it."
    )
    error: str | None = None


class RunMetrics(StrictModel):
    job_id: str
    status: str
    total_runtime_s: float
    stage_times_s: dict[str, float] = Field(default_factory=dict)
    shot_render_times_s: dict[str, float] = Field(default_factory=dict)
    render_time_s: float = 0.0
    model_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float | None = None
    tts_provider: str | None = None
    tts_narrator_voice: str | None = None
    voice_pitch_semitones: float | None = None
    tts_speed: float | None = None
    music_source: str | None = None
    repair_count: int = 0
    critic_repair_count: int = 0
    qa_repair_count: int = 0
    qa_failures: list[str] = Field(default_factory=list)
    qa_passed: bool = False
    output_duration_s: float | None = None
    output_resolution: str | None = None
    render_resolution: str | None = None
    upscale: bool | None = None
    rendered_fps: int | None = None
    output_fps: int | None = None
    samples: int | None = None
    motion_blur: bool | None = None
    rendered_frames: int = 0
    seconds_per_rendered_frame: float | None = None
    shot_count: int = 0
    narration_words: int = 0
    storyteller_rounds: int = 0
    story_editor_verdicts: list[str] = Field(default_factory=list)
    story_word_count: int | None = None
    story_has_twist: bool | None = None
    seed: int
    model: str
    llm_provider: str | None = None
    production_run: bool | None = None
    manual_interventions: int = 0
