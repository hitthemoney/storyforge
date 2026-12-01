"""Run directory layout, atomic persistence and resumable stage checkpoints.

Every intermediate structured result is written to ``state/`` so a failed or
interrupted job can resume from the last completed stage. A stage is skipped on
resume only when its checkpoint entry exists, its recorded input hash matches
the current inputs and every artifact it produced still exists on disk.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from storyforge.audio.base import ShotAudio
from storyforge.credentials import sanitize
from storyforge.events import utc_now
from storyforge.models.reports import ModelCallRecord, QualityReport, RepairResult
from storyforge.models.specs import ProjectSpec, SceneSpec, StorySpec
from storyforge.renderers.base import ShotRenderResult

ModelType = TypeVar("ModelType", bound=BaseModel)

CHECKPOINT_VERSION = "1"

# Top-level entries of a run directory that StoryForge owns (and ``--force`` may delete).
RUN_LAYOUT_ENTRIES: tuple[str, ...] = (
    "final.mp4",
    "preview.mp4",
    "spec.json",
    "storyboard.json",
    "script.txt",
    "manifest.json",
    "metrics.json",
    "logs.ndjson",
    "captions.ass",
    "audio",
    "shots",
    "frames",
    "state",
    "qa",
)


# ---------------------------------------------------------------------------
# Hashing and atomic writes
# ---------------------------------------------------------------------------


def _json_default(value: object) -> object:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set | frozenset):
        return sorted(str(item) for item in value)
    return str(value)


def hash_inputs(*parts: object) -> str:
    """Stable sha256 over arbitrary JSON-compatible inputs (Pydantic models are dumped)."""
    payload = json.dumps(list(parts), sort_keys=True, separators=(",", ":"), default=_json_default)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: Path, text: str) -> Path:
    """Write ``text`` to a temporary file in the same directory, then ``os.replace`` it into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except BaseException:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
        raise
    return path


def atomic_write_json(path: Path, data: object) -> Path:
    if isinstance(data, BaseModel):
        text = data.model_dump_json(indent=2)
    else:
        text = json.dumps(data, indent=2, sort_keys=False, default=_json_default, ensure_ascii=False)
    return atomic_write_text(path, text + "\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sanitize_payload(value: Any) -> Any:
    """Recursively sanitize every string in a JSON-compatible structure."""
    if isinstance(value, str):
        return sanitize(value)
    if isinstance(value, dict):
        return {sanitize(str(key)): sanitize_payload(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [sanitize_payload(item) for item in value]
    return value


# ---------------------------------------------------------------------------
# Run layout
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunPaths:
    """Every path of the run directory layout."""

    root: Path

    def __init__(self, output_dir: Path | str, *, create: bool = True) -> None:
        object.__setattr__(self, "root", Path(output_dir).expanduser().resolve())
        if create:
            self.ensure()

    # Top-level files -------------------------------------------------------
    @property
    def final_mp4(self) -> Path:
        return self.root / "final.mp4"

    @property
    def preview_mp4(self) -> Path:
        return self.root / "preview.mp4"

    @property
    def spec_json(self) -> Path:
        return self.root / "spec.json"

    @property
    def storyboard_json(self) -> Path:
        return self.root / "storyboard.json"

    @property
    def script_txt(self) -> Path:
        return self.root / "script.txt"

    @property
    def manifest_json(self) -> Path:
        return self.root / "manifest.json"

    @property
    def metrics_json(self) -> Path:
        return self.root / "metrics.json"

    @property
    def logs_ndjson(self) -> Path:
        return self.root / "logs.ndjson"

    @property
    def captions_ass(self) -> Path:
        return self.root / "captions.ass"

    # Directories -----------------------------------------------------------
    @property
    def audio_dir(self) -> Path:
        return self.root / "audio"

    @property
    def narration_dir(self) -> Path:
        return self.audio_dir / "narration"

    @property
    def shots_dir(self) -> Path:
        return self.root / "shots"

    @property
    def jobs_dir(self) -> Path:
        return self.shots_dir / "jobs"

    @property
    def frames_dir(self) -> Path:
        return self.root / "frames"

    @property
    def state_dir(self) -> Path:
        return self.root / "state"

    @property
    def qa_dir(self) -> Path:
        return self.root / "qa"

    # Audio files -----------------------------------------------------------
    @property
    def music_wav(self) -> Path:
        return self.audio_dir / "music.wav"

    @property
    def sfx_wav(self) -> Path:
        return self.audio_dir / "sfx.wav"

    @property
    def mix_wav(self) -> Path:
        return self.audio_dir / "mix.wav"

    @property
    def concat_mp4(self) -> Path:
        """Silent concatenation of every shot (input to the final composition)."""
        return self.shots_dir / "story_concat.mp4"

    # State files -----------------------------------------------------------
    @property
    def checkpoint_json(self) -> Path:
        return self.state_dir / "checkpoint.json"

    @property
    def options_json(self) -> Path:
        return self.state_dir / "options.json"

    @property
    def setup_json(self) -> Path:
        return self.state_dir / "setup.json"

    @property
    def storyteller_json(self) -> Path:
        """Storyteller stage: every draft, check, editor critique and the internal development notes."""
        return self.state_dir / "storyteller.json"

    @property
    def writer_json(self) -> Path:
        return self.state_dir / "writer.json"

    @property
    def director_json(self) -> Path:
        return self.state_dir / "director.json"

    @property
    def planned_project_json(self) -> Path:
        """ProjectSpec straight from the deterministic planner (before review)."""
        return self.state_dir / "planned_project.json"

    @property
    def reviewed_project_json(self) -> Path:
        """ProjectSpec after validator/critic review and repairs."""
        return self.state_dir / "reviewed_project.json"

    @property
    def project_json(self) -> Path:
        """Latest timed ProjectSpec (after narration retiming and captions)."""
        return self.state_dir / "project.json"

    @property
    def validator_json(self) -> Path:
        return self.state_dir / "validator.json"

    @property
    def shot_audio_json(self) -> Path:
        return self.state_dir / "shot_audio.json"

    @property
    def render_results_json(self) -> Path:
        return self.state_dir / "render_results.json"

    @property
    def model_calls_json(self) -> Path:
        return self.state_dir / "model_calls.json"

    def validator_n(self, index: int) -> Path:
        return self.state_dir / f"validator_{index}.json"

    def critic_n(self, index: int) -> Path:
        return self.state_dir / f"critic_{index}.json"

    def repair_n(self, index: int) -> Path:
        return self.state_dir / f"repair_{index}.json"

    def qa_n(self, index: int) -> Path:
        return self.state_dir / f"qa_{index}.json"

    # Per-shot paths ----------------------------------------------------------
    def shot_video(self, shot_id: str) -> Path:
        return self.shots_dir / f"{shot_id}.mp4"

    def shot_cache(self, shot_id: str) -> Path:
        return self.shots_dir / f"{shot_id}.cache.json"

    def shot_report(self, shot_id: str) -> Path:
        return self.shots_dir / f"{shot_id}.report.json"

    def shot_job(self, shot_id: str) -> Path:
        return self.jobs_dir / f"{shot_id}.json"

    def shot_frames(self, shot_id: str) -> Path:
        return self.frames_dir / shot_id

    def narration_wav(self, shot_id: str) -> Path:
        return self.narration_dir / f"{shot_id}.wav"

    # Helpers -------------------------------------------------------------------
    def ensure(self) -> RunPaths:
        for directory in (
            self.root,
            self.audio_dir,
            self.narration_dir,
            self.shots_dir,
            self.jobs_dir,
            self.frames_dir,
            self.state_dir,
            self.qa_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        return self

    def relative(self, path: Path | str) -> str:
        """Path relative to the run root when inside it, else the absolute path."""
        candidate = Path(path)
        try:
            return str(candidate.resolve().relative_to(self.root))
        except ValueError:
            return str(candidate)

    def resolve(self, relative_path: str) -> Path:
        candidate = Path(relative_path)
        return candidate if candidate.is_absolute() else self.root / candidate

    def artifact_map(self) -> dict[str, str]:
        """Primary artifact paths reported to the CLI and web API."""
        return {
            "final": str(self.final_mp4),
            "preview": str(self.preview_mp4),
            "spec": str(self.spec_json),
            "storyboard": str(self.storyboard_json),
            "script": str(self.script_txt),
            "manifest": str(self.manifest_json),
            "metrics": str(self.metrics_json),
            "logs": str(self.logs_ndjson),
            "captions": str(self.captions_ass),
            "audio": str(self.audio_dir),
            "shots": str(self.shots_dir),
            "frames": str(self.frames_dir),
            "state": str(self.state_dir),
            "qa": str(self.qa_dir),
        }


def clear_run_directory(paths: RunPaths) -> list[str]:
    """Delete every StoryForge-owned entry so a ``--force`` run keeps nothing stale."""
    removed: list[str] = []
    for name in RUN_LAYOUT_ENTRIES:
        target = paths.root / name
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target)
            removed.append(name)
        elif target.exists() or target.is_symlink():
            target.unlink()
            removed.append(name)
    paths.ensure()
    return removed


# ---------------------------------------------------------------------------
# Job ids
# ---------------------------------------------------------------------------

_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")


def make_job_id(output_dir: Path, now: datetime | None = None) -> str:
    """Stable, filesystem- and URL-safe id derived from the output directory name and a timestamp."""
    moment = (now or datetime.now(UTC)).astimezone(UTC)
    slug = _SLUG_RE.sub("-", output_dir.name).strip("-_").lower() or "run"
    slug = slug[:40].strip("-_") or "run"
    job_id = f"{slug}-{moment.strftime('%Y%m%d%H%M%S')}"
    if len(job_id) < 4:
        job_id = f"job-{job_id}"
    return job_id[:64]


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------


class StageCheckpoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_hash: str
    artifacts: list[str] = Field(default_factory=list, description="Paths relative to the run root.")
    completed_at: str
    duration_s: float = 0.0
    data: dict[str, Any] = Field(default_factory=dict)


class Checkpoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str = CHECKPOINT_VERSION
    job_id: str
    created_at: str
    updated_at: str
    stages: dict[str, StageCheckpoint] = Field(default_factory=dict)


class RunState:
    """Checkpoint plus typed load/save helpers for every intermediate artifact."""

    def __init__(self, paths: RunPaths, checkpoint: Checkpoint) -> None:
        self.paths = paths
        self.checkpoint = checkpoint

    # Construction ------------------------------------------------------------
    @classmethod
    def open(cls, paths: RunPaths, *, job_id: str | None = None) -> RunState:
        """Load the existing checkpoint (keeping its job id) or create a new one."""
        existing = load_checkpoint(paths)
        if existing is not None:
            return cls(paths, existing)
        now = utc_now()
        checkpoint = Checkpoint(job_id=job_id or make_job_id(paths.root), created_at=now, updated_at=now)
        state = cls(paths, checkpoint)
        state.save()
        return state

    @property
    def job_id(self) -> str:
        return self.checkpoint.job_id

    def save(self) -> None:
        self.checkpoint.updated_at = utc_now()
        atomic_write_json(self.paths.checkpoint_json, self.checkpoint)

    # Stage bookkeeping ---------------------------------------------------------
    def is_fresh(self, stage: str, input_hash: str) -> bool:
        entry = self.checkpoint.stages.get(stage)
        if entry is None or entry.input_hash != input_hash:
            return False
        return all(self.paths.resolve(artifact).exists() for artifact in entry.artifacts)

    def entry(self, stage: str) -> StageCheckpoint | None:
        return self.checkpoint.stages.get(stage)

    def complete(
        self,
        stage: str,
        input_hash: str,
        artifacts: Iterable[Path | str],
        *,
        duration_s: float = 0.0,
        data: dict[str, Any] | None = None,
    ) -> None:
        self.checkpoint.stages[stage] = StageCheckpoint(
            input_hash=input_hash,
            artifacts=[self.paths.relative(artifact) for artifact in artifacts],
            completed_at=utc_now(),
            duration_s=round(duration_s, 3),
            data=data or {},
        )
        self.save()

    def invalidate(self, *stages: str) -> None:
        changed = False
        for stage in stages:
            if self.checkpoint.stages.pop(stage, None) is not None:
                changed = True
        if changed:
            self.save()

    # Generic model persistence -------------------------------------------------
    @staticmethod
    def save_model(path: Path, model: BaseModel) -> Path:
        return atomic_write_json(path, model)

    @staticmethod
    def load_model(path: Path, model_type: type[ModelType]) -> ModelType:
        return model_type.model_validate_json(path.read_text(encoding="utf-8"))

    # Storyteller / writer / director --------------------------------------------
    def save_storyteller(self, result: BaseModel) -> Path:
        return atomic_write_json(self.paths.storyteller_json, result)

    def load_storyteller(self, result_type: type[ModelType]) -> ModelType:
        return result_type.model_validate_json(self.paths.storyteller_json.read_text(encoding="utf-8"))

    def save_writer(self, story: StorySpec, call: ModelCallRecord) -> Path:
        payload = {"story": story.model_dump(mode="json"), "call": call.model_dump(mode="json")}
        return atomic_write_json(self.paths.writer_json, payload)

    def load_writer(self) -> tuple[StorySpec, ModelCallRecord]:
        data = read_json(self.paths.writer_json)
        return StorySpec.model_validate(data["story"]), ModelCallRecord.model_validate(data["call"])

    def save_director(self, draft: BaseModel, call: ModelCallRecord) -> Path:
        payload = {"draft": draft.model_dump(mode="json"), "call": call.model_dump(mode="json")}
        return atomic_write_json(self.paths.director_json, payload)

    def load_director(self, draft_type: type[ModelType]) -> tuple[ModelType, ModelCallRecord]:
        data = read_json(self.paths.director_json)
        return draft_type.model_validate(data["draft"]), ModelCallRecord.model_validate(data["call"])

    # Project specs ---------------------------------------------------------------
    def save_project(self, path: Path, project: ProjectSpec) -> Path:
        return atomic_write_json(path, project)

    def load_project(self, path: Path) -> ProjectSpec:
        return ProjectSpec.model_validate_json(path.read_text(encoding="utf-8"))

    # Reports -------------------------------------------------------------------
    def save_validator(self, report: QualityReport, index: int) -> Path:
        atomic_write_json(self.paths.validator_n(index), report)
        return atomic_write_json(self.paths.validator_json, report)

    def load_validator(self) -> QualityReport:
        return QualityReport.model_validate_json(self.paths.validator_json.read_text(encoding="utf-8"))

    def save_critic(self, report: QualityReport, call: ModelCallRecord | None, index: int) -> Path:
        payload = {
            "report": report.model_dump(mode="json"),
            "call": call.model_dump(mode="json") if call is not None else None,
        }
        return atomic_write_json(self.paths.critic_n(index), payload)

    def load_critic(self, index: int) -> tuple[QualityReport, ModelCallRecord | None]:
        data = read_json(self.paths.critic_n(index))
        call = ModelCallRecord.model_validate(data["call"]) if data.get("call") else None
        return QualityReport.model_validate(data["report"]), call

    def save_repair(
        self,
        index: int,
        result: RepairResult,
        call: ModelCallRecord | None,
        *,
        request: BaseModel | None = None,
        source: str = "critic",
    ) -> Path:
        payload = {
            "source": source,
            "request": request.model_dump(mode="json") if request is not None else None,
            "result": result.model_dump(mode="json"),
            "call": call.model_dump(mode="json") if call is not None else None,
        }
        return atomic_write_json(self.paths.repair_n(index), payload)

    def load_repair(self, index: int) -> tuple[RepairResult, ModelCallRecord | None, str]:
        data = read_json(self.paths.repair_n(index))
        call = ModelCallRecord.model_validate(data["call"]) if data.get("call") else None
        return RepairResult.model_validate(data["result"]), call, str(data.get("source", "critic"))

    def load_all_repairs(self) -> list[tuple[RepairResult, ModelCallRecord | None, str]]:
        repairs: list[tuple[RepairResult, ModelCallRecord | None, str]] = []
        index = 1
        while self.paths.repair_n(index).exists():
            repairs.append(self.load_repair(index))
            index += 1
        return repairs

    def save_qa(self, report: QualityReport, index: int) -> Path:
        atomic_write_json(self.paths.qa_dir / f"qa_{index}.json", report)
        return atomic_write_json(self.paths.qa_n(index), report)

    def load_qa(self, index: int) -> QualityReport:
        return QualityReport.model_validate_json(self.paths.qa_n(index).read_text(encoding="utf-8"))

    def latest_qa_index(self) -> int | None:
        index = 0
        latest: int | None = None
        while self.paths.qa_n(index).exists():
            latest = index
            index += 1
        return latest

    # Audio and render results --------------------------------------------------
    def save_shot_audio(self, shot_audio: dict[str, ShotAudio]) -> Path:
        payload = {shot_id: audio.model_dump(mode="json") for shot_id, audio in shot_audio.items()}
        return atomic_write_json(self.paths.shot_audio_json, payload)

    def load_shot_audio(self) -> dict[str, ShotAudio]:
        data = read_json(self.paths.shot_audio_json)
        return {shot_id: ShotAudio.model_validate(item) for shot_id, item in data.items()}

    def save_render_results(self, results: dict[str, ShotRenderResult]) -> Path:
        payload = {shot_id: result.model_dump(mode="json") for shot_id, result in results.items()}
        return atomic_write_json(self.paths.render_results_json, payload)

    def load_render_results(self) -> dict[str, ShotRenderResult]:
        data = read_json(self.paths.render_results_json)
        return {shot_id: ShotRenderResult.model_validate(item) for shot_id, item in data.items()}

    def save_model_calls(self, calls: list[ModelCallRecord]) -> Path:
        return atomic_write_json(self.paths.model_calls_json, [call.model_dump(mode="json") for call in calls])

    def load_model_calls(self) -> list[ModelCallRecord]:
        if not self.paths.model_calls_json.exists():
            return []
        return [ModelCallRecord.model_validate(item) for item in read_json(self.paths.model_calls_json)]

    # Scene ---------------------------------------------------------------------
    def save_storyboard(self, scene: SceneSpec) -> Path:
        return atomic_write_json(self.paths.storyboard_json, scene)


def load_checkpoint(paths: RunPaths) -> Checkpoint | None:
    if not paths.checkpoint_json.exists():
        return None
    try:
        return Checkpoint.model_validate_json(paths.checkpoint_json.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None


def shot_starts(scene: SceneSpec) -> dict[str, float]:
    """Absolute start time of every shot in the composed story."""
    starts: dict[str, float] = {}
    cursor = 0.0
    for shot in scene.shots:
        starts[shot.id] = round(cursor, 4)
        cursor += shot.duration_s
    return starts
