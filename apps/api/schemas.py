"""Request and response models for the StoryForge web API."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from storyforge.models.enums import StoryMood
from storyforge.models.specs import DEFAULT_DURATION_S, MAX_DURATION_S, MIN_DURATION_S

JobStatus = Literal["queued", "running", "succeeded", "failed", "interrupted", "cancelled"]
JobAction = Literal["generate", "resume", "retry"]
ShotStatus = Literal["pending", "rendering", "rendered", "cached", "failed"]

MODEL_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,119}$"
# Music choice from the web: "auto", "procedural", "none" or a bare file name inside assets/music (no paths).
MUSIC_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._ -]{0,127}$"


class JobCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=3, max_length=600)
    duration: float = Field(DEFAULT_DURATION_S, ge=MIN_DURATION_S, le=MAX_DURATION_S)
    mood: StoryMood | Literal["auto"] | None = None
    seed: int = Field(42, ge=0, le=2**31 - 1)
    model: str | None = Field(None, max_length=120)
    quality: Literal["preview", "final"] = "preview"
    # Render speed (REVISE.md): off by default = fast 720p->1080p upscale, 12 rendered fps, 16 samples.
    native_res: bool = False
    half_fps: bool = False
    motion_blur: bool = True
    samples: int | None = Field(None, ge=1, le=256)
    music: str = Field("auto", pattern=MUSIC_PATTERN)

    @field_validator("prompt")
    @classmethod
    def _clean_prompt(cls, value: str) -> str:
        cleaned = " ".join(value.replace("\x00", " ").split())
        if len(cleaned) < 3:
            raise ValueError("prompt must contain at least 3 visible characters")
        return cleaned

    @field_validator("model")
    @classmethod
    def _clean_model(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            return None
        if not re.match(MODEL_PATTERN, stripped):
            raise ValueError("model must look like provider/model-name (letters, digits, . _ : / @ + -)")
        return stripped

    def render_options(self) -> dict[str, Any]:
        return {
            "native_res": self.native_res,
            "half_fps": self.half_fps,
            "motion_blur": self.motion_blur,
            "samples": self.samples,
            "music": self.music,
        }

    def mood_value(self) -> str | None:
        if self.mood is None or self.mood == "auto":
            return None
        return StoryMood(self.mood).value


class StageState(BaseModel):
    name: str
    status: str
    started_at: str | None = None
    finished_at: str | None = None
    duration_s: float | None = None
    message: str = ""


class ShotState(BaseModel):
    id: str
    index: int
    status: ShotStatus
    keyframes: list[str] = Field(default_factory=list)
    thumbnail: str | None = None


class ArtifactOut(BaseModel):
    name: str
    kind: str
    size_bytes: int
    modified_at: str
    media_type: str
    url: str
    download_url: str


class JobSummary(BaseModel):
    id: str
    status: JobStatus
    action: JobAction
    attempt: int
    created_at: str
    updated_at: str
    started_at: str | None
    finished_at: str | None
    prompt: str
    duration: float
    mood: str | None
    seed: int
    model: str | None
    quality: str
    native_res: bool = False
    half_fps: bool = False
    motion_blur: bool = True
    samples: int | None = None
    music: str = "auto"
    progress: float
    stage: str | None
    message: str
    current_shot: str | None
    shot_index: int | None
    total_shots: int | None
    error: str | None
    queue_position: int | None = None
    title: str | None = None
    has_final: bool = False


class JobDetail(JobSummary):
    exit_code: int | None = None
    stages: list[StageState] = Field(default_factory=list)
    shots: list[ShotState] = Field(default_factory=list)
    story: dict[str, Any] | None = None
    metrics: dict[str, Any] | None = None
    stderr_tail: str = ""
    event_count: int = 0


class JobList(BaseModel):
    jobs: list[JobSummary]


class ArtifactList(BaseModel):
    job_id: str
    artifacts: list[ArtifactOut]


class HealthOut(BaseModel):
    ok: bool
    service: str = "storyforge-web"
    versions: dict[str, str]
    queue_length: int
    active_job_id: str | None
    hopscotch_key_present: bool
    tools: dict[str, bool]
    frontend_built: bool
    jobs_by_status: dict[str, int]


class ErrorOut(BaseModel):
    detail: str


class MusicTrackOut(BaseModel):
    name: str
    default: bool


class MusicList(BaseModel):
    tracks: list[MusicTrackOut]
    default: str
