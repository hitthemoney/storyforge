"""End-to-end pipeline orchestrator shared by the CLI and the web API.

Stages (names from ``storyforge.events.PIPELINE_STAGES``)::

    setup -> storyteller -> writer -> director -> critic -> repair -> plan -> narration
          -> render -> music -> sfx -> captions -> compose -> qa -> qa_repair -> finalize

The storyteller writes the narration under STORYREVISOR.md and runs the narrative critique
loop (deterministic story checks + a story-editor call, at most two rewrites); the writer is
the adapter that turns that narration, verbatim, into the structured ``StorySpec``.

Every intermediate is persisted under ``state/`` with a checkpoint entry keyed by
an input hash, so ``resume`` skips completed stages and re-runs only what changed.
Production runs refuse the stub renderer, the fixture LLM provider and fixture
TTS; a Hopscotch failure fails the run (there is no silent fallback).
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from storyforge.audio.base import ShotAudio, TTSProvider
from storyforge.config import StoryForgeConfig, testing_mode
from storyforge.credentials import (
    SETUP_INSTRUCTIONS,
    CredentialError,
    hopscotch_key_present,
    load_hopscotch_key,
    register_secret,
    sanitize,
)
from storyforge.events import EventEmitter, utc_now
from storyforge.models.enums import Quality, Severity, StageStatus, StoryMood
from storyforge.models.reports import (
    ModelCallRecord,
    QualityIssue,
    QualityReport,
    RepairRequest,
    RepairResult,
    RunMetrics,
    StageRecord,
    StoryStageSummary,
)
from storyforge.models.specs import (
    DEFAULT_DURATION_S,
    MAX_DURATION_S,
    MIN_DURATION_S,
    ProjectSpec,
    RenderSettings,
    SceneSpec,
)
from storyforge.pipeline.manifest import build_manifest, collect_tool_versions, write_manifest
from storyforge.pipeline.metrics import StageTimer, build_metrics, write_metrics
from storyforge.pipeline.state import (
    RunPaths,
    RunState,
    atomic_write_json,
    atomic_write_text,
    clear_run_directory,
    file_sha256,
    hash_inputs,
    read_json,
    shot_starts,
)
from storyforge.providers.base import LLMProvider
from storyforge.renderers.base import Renderer, ShotRenderJob, ShotRenderResult, get_renderer
from storyforge.timing import NARRATION_LEAD_IN_S

MAX_CRITIC_REPAIR_ITERATIONS = 2
MAX_QA_REPAIR_CYCLES = 2
SHOT_RENDER_ATTEMPTS = 2
TEST_RESOLUTION_ENV = "STORYFORGE_TEST_RESOLUTION"


class PipelineError(RuntimeError):
    """A sanitized, user-facing pipeline failure."""


class ProductionGuardError(PipelineError):
    """Raised when a production run would use a test-only component."""


# ---------------------------------------------------------------------------
# Options and outcome
# ---------------------------------------------------------------------------


@dataclass
class GenerateOptions:
    prompt: str | None = None
    spec_path: Path | None = None
    duration_s: float = float(DEFAULT_DURATION_S)
    seed: int = 42
    quality: Quality = Quality.FINAL
    renderer: str = "voxel"
    # Render speed (REVISE.md): fast 720p->1080p upscale, 24 rendered fps, 16 samples by default.
    native_res: bool = False
    half_fps: bool = False
    samples: int | None = None
    motion_blur: bool = True
    # Background music: a track path, "procedural" or "none"; None = STORYFORGE_MUSIC_TRACK or assets/music.
    music: str | None = None
    model: str | None = None
    mood: StoryMood | None = None
    output_dir: Path = field(default_factory=lambda: Path("runs") / "story")
    resume: bool = False
    force: bool = False
    json_events: bool = False
    command: str = "generate"
    event_stream: TextIO | None = field(default=None, repr=False, compare=False)
    human_stream: TextIO | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        if self.spec_path is not None:
            self.spec_path = Path(self.spec_path)
        self.quality = Quality(self.quality)
        if self.mood is not None:
            self.mood = StoryMood(self.mood)
        self.duration_s = float(self.duration_s)
        self.seed = int(self.seed)

    def validate(self) -> None:
        if not MIN_DURATION_S <= self.duration_s <= MAX_DURATION_S:
            raise PipelineError(f"--duration must be between {MIN_DURATION_S} and {MAX_DURATION_S} seconds")
        if not 0 <= self.seed <= 2**31 - 1:
            raise PipelineError("--seed must be between 0 and 2147483647")
        if self.renderer not in ("voxel", "stub"):
            raise PipelineError("--renderer must be voxel or stub")
        if self.samples is not None and not 1 <= self.samples <= 256:
            raise PipelineError("--samples must be between 1 and 256")
        if self.prompt is not None:
            stripped = self.prompt.strip()
            if not 3 <= len(stripped) <= 600:
                raise PipelineError("--prompt must be 3-600 characters")

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": self.command,
            "prompt": self.prompt,
            "spec_path": str(self.spec_path) if self.spec_path is not None else None,
            "duration_s": self.duration_s,
            "seed": self.seed,
            "quality": self.quality.value,
            "renderer": self.renderer,
            "native_res": self.native_res,
            "half_fps": self.half_fps,
            "music": self.music,
            "samples": self.samples,
            "motion_blur": self.motion_blur,
            "model": self.model,
            "mood": self.mood.value if self.mood is not None else None,
            "output_dir": str(self.output_dir),
        }

    def render_settings(self) -> RenderSettings:
        return render_settings_for(
            self.quality,
            self.renderer,
            native_res=self.native_res,
            half_fps=self.half_fps,
            samples=self.samples,
            # Only an explicit --no-motion-blur changes the per-quality default (preview renders without blur).
            motion_blur=None if self.motion_blur else False,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GenerateOptions:
        return cls(
            prompt=data.get("prompt"),
            spec_path=Path(data["spec_path"]) if data.get("spec_path") else None,
            duration_s=float(data.get("duration_s", DEFAULT_DURATION_S)),
            seed=int(data.get("seed", 42)),
            quality=Quality(data.get("quality", Quality.FINAL.value)),
            renderer=str(data.get("renderer", "voxel")),
            native_res=bool(data.get("native_res", False)),
            half_fps=bool(data.get("half_fps", False)),
            music=data.get("music"),
            samples=int(data["samples"]) if data.get("samples") is not None else None,
            motion_blur=bool(data.get("motion_blur", True)),
            model=data.get("model"),
            mood=StoryMood(data["mood"]) if data.get("mood") else None,
            output_dir=Path(data.get("output_dir", "runs/story")),
            command=str(data.get("command", "generate")),
        )


@dataclass
class RunOutcome:
    success: bool
    job_id: str
    output_dir: Path
    command: str = "generate"
    paths: dict[str, str] = field(default_factory=dict)
    metrics: RunMetrics | None = None
    qa: dict[str, Any] | None = None
    error: str | None = None
    failed_stage: str | None = None
    tts_provider: str | None = None
    tts_voices: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "job_id": self.job_id,
            "command": self.command,
            "output_dir": str(self.output_dir),
            "paths": self.paths,
            "metrics": self.metrics.model_dump(mode="json") if self.metrics is not None else None,
            "qa": self.qa,
            "error": self.error,
            "failed_stage": self.failed_stage,
            "tts_provider": self.tts_provider,
            "tts_voices": self.tts_voices,
            "warnings": self.warnings,
        }


def qa_summary(report: QualityReport | None) -> dict[str, Any] | None:
    if report is None:
        return None
    return {
        "passed": report.passed,
        "summary": report.summary,
        "checks": dict(report.checks),
        "issues": [
            {
                "code": issue.code,
                "severity": issue.severity.value,
                "message": issue.message,
                "shot_ids": list(issue.shot_ids),
            }
            for issue in report.issues
        ],
    }


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------


class PipelineEmitter(EventEmitter):
    """EventEmitter that also prints concise human-readable progress lines."""

    def __init__(self, job_id: str, log_path: Path | None, stream: TextIO | None, human: TextIO | None) -> None:
        super().__init__(job_id, log_path, stream)
        self.human = human
        self._human_lock = threading.Lock()

    def emit(self, stage: str, status: StageStatus, **kwargs: Any):  # type: ignore[override]
        event = super().emit(stage, status, **kwargs)
        if self.human is not None:
            self._print_human(event)
        return event

    def _print_human(self, event: Any) -> None:
        status = event.status.value if hasattr(event.status, "value") else str(event.status)
        if status == StageStatus.PROGRESS.value and not event.message:
            return
        shot = ""
        if event.current_shot:
            shot = f" {event.current_shot}"
            if event.shot_index is not None and event.total_shots:
                shot += f" ({event.shot_index}/{event.total_shots})"
        message = f" {event.message}" if event.message else ""
        error = f" error: {event.error}" if event.error else ""
        line = f"[{event.progress * 100:5.1f}%] {event.stage:<10} {status:<9}{shot}{message}{error}"
        with self._human_lock:
            self.human.write(line.rstrip() + "\n")
            self.human.flush()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def friendly_error(error: BaseException) -> str:
    message = str(error).strip()
    if not message:
        message = type(error).__name__
    return sanitize(message)[:2000]


def render_settings_for(
    quality: Quality,
    renderer: str,
    *,
    native_res: bool = False,
    half_fps: bool = False,
    samples: int | None = None,
    motion_blur: bool | None = None,
) -> RenderSettings:
    """Render settings for a quality level and render-speed flags.

    Defaults (``final``): 720x1280 rendered and upscaled to 1080x1920, 12 rendered fps duplicated to 24, 16 samples,
    motion blur on. Tests may shrink them with STORYFORGE_TEST_RESOLUTION=WxH[@fps] (native at that size).
    """
    settings = RenderSettings.for_quality(
        quality, renderer, native_res=native_res, half_fps=half_fps, samples=samples, motion_blur=motion_blur
    )
    raw = os.environ.get(TEST_RESOLUTION_ENV, "").strip()
    if not raw or not testing_mode():
        return settings
    size, _, fps_text = raw.partition("@")
    width_text, _, height_text = size.lower().partition("x")
    try:
        update: dict[str, Any] = {
            "width": int(width_text),
            "height": int(height_text),
            "render_width": None,
            "render_height": None,
        }
        if fps_text:
            update["fps"] = int(fps_text)
            update["render_fps"] = None
    except ValueError as error:
        raise PipelineError(f"{TEST_RESOLUTION_ENV} must look like 180x320 or 180x320@12") from error
    return RenderSettings.model_validate({**settings.model_dump(mode="json"), **update})


def with_scene(project: ProjectSpec, scene: SceneSpec) -> ProjectSpec:
    """Return ``project`` with a new scene, fully re-validated."""
    payload = project.model_dump(mode="json")
    payload["scene"] = scene.model_dump(mode="json")
    return ProjectSpec.model_validate(payload)


def format_script(project: ProjectSpec) -> str:
    story = project.story
    characters = project.characters_by_id()
    lines = [
        story.title,
        "=" * len(story.title),
        "",
        f"Logline: {story.logline}",
        f"Premise: {story.premise}",
        f"Mood: {story.mood.value}    Theme: {story.theme}",
        f"Target duration: {story.target_duration_s:.0f}s    Planned duration: {project.scene.total_duration():.2f}s",
        "",
        "Characters:",
    ]
    for character in story.characters:
        lines.append(f"  - {character.name} ({character.role.value}): {character.description}")
    lines.extend(["", "Shots:", ""])
    starts = shot_starts(project.scene)
    for shot in project.scene.shots:
        start = starts[shot.id]
        end = start + shot.duration_s
        lines.append(f"[{shot.id} | {start:6.2f}s - {end:6.2f}s | {shot.beat}] {shot.description}")
        if shot.narration.strip():
            lines.append(f"    NARRATOR: {shot.narration.strip()}")
        for line in shot.dialogue:
            speaker = characters[line.actor_id].name if line.actor_id in characters else line.actor_id
            lines.append(f"    {speaker.upper()}: {line.text}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _repair_targets(issues: list[QualityIssue], project: ProjectSpec) -> tuple[list[str], list[str]]:
    valid_shot_ids = {shot.id for shot in project.scene.shots}
    shot_ids = sorted({shot_id for issue in issues for shot_id in issue.shot_ids if shot_id in valid_shot_ids})
    story_fields = sorted(
        {
            issue.field_path
            for issue in issues
            if issue.field_path and (issue.field_path.startswith("story.") or issue.field_path == "story")
        }
    )
    return shot_ids, story_fields


def build_review_repair_request(
    iteration: int, validator: QualityReport, critic: QualityReport, project: ProjectSpec
) -> RepairRequest | None:
    """RepairRequest for the blocking validator/critic issues, or None when nothing is targetable."""
    validator_issues = [issue for issue in validator.blocking_issues() if issue.repairable]
    critic_issues = [issue for issue in critic.blocking_issues() if issue.repairable]
    issues = validator_issues + critic_issues
    if not issues:
        return None
    shot_ids, story_fields = _repair_targets(issues, project)
    if not shot_ids and not story_fields:
        return None
    source = "validator" if validator_issues and not critic_issues else "critic"
    instructions = "Fix only these blocking issues:\n" + "\n".join(
        f"- [{issue.severity.value}] {issue.code}: {issue.message}"
        + (f" (suggestion: {issue.suggestion})" if issue.suggestion else "")
        for issue in issues
    )
    return RepairRequest(
        iteration=iteration,
        source=source,  # type: ignore[arg-type]
        issues=issues,
        target_shot_ids=shot_ids,
        story_fields=story_fields,
        instructions=instructions[:2000],
    )


def shot_audio_payload(shot_audio: dict[str, ShotAudio]) -> dict[str, Any]:
    return {shot_id: audio.model_dump(mode="json") for shot_id, audio in shot_audio.items()}


def load_shot_audio_file(path: Path) -> dict[str, ShotAudio]:
    data = read_json(path)
    return {shot_id: ShotAudio.model_validate(item) for shot_id, item in data.items()}


def _run_with_file_progress[ResultType](
    func: Callable[[], ResultType],
    directory: Path,
    pattern: str,
    on_new_file: Callable[[Path, int], None],
    poll_s: float = 0.4,
) -> ResultType:
    """Run ``func`` while reporting files that appear in ``directory`` (live per-shot progress)."""
    directory.mkdir(parents=True, exist_ok=True)
    before = {path.name for path in directory.glob(pattern)}
    seen: set[str] = set(before)
    done = threading.Event()
    outcome: dict[str, Any] = {}

    def target() -> None:
        try:
            outcome["value"] = func()
        except BaseException as error:
            outcome["error"] = error
        finally:
            done.set()

    worker = threading.Thread(target=target, name="storyforge-progress-worker", daemon=True)
    worker.start()
    count = 0
    while True:
        finished = done.wait(poll_s)
        for path in sorted(directory.glob(pattern)):
            if path.name not in seen:
                seen.add(path.name)
                count += 1
                on_new_file(path, count)
        if finished:
            break
    worker.join()
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class _StageHandle:
    def __init__(self) -> None:
        self.message = ""
        self.artifact: str | Path | None = None
        self.data: dict[str, object] = {}
        self.artifacts: list[str] = []


class _ProviderNoticeHandler(logging.Handler):
    """Turns provider WARNING logs (retries after a timeout or rate limit) into progress events."""

    def __init__(self, pipeline: Pipeline) -> None:
        super().__init__(level=logging.WARNING)
        self.pipeline = pipeline

    def emit(self, record: logging.LogRecord) -> None:
        with suppress(Exception):  # never let progress reporting break a model call
            self.pipeline.emitter.emit(
                self.pipeline.current_stage, StageStatus.PROGRESS, message=sanitize(record.getMessage())
            )


class Pipeline:
    """One invocation of the pipeline over one run directory."""

    def __init__(self, options: GenerateOptions) -> None:
        options.validate()
        self.options = options
        self.music_source: str | None = None
        self.paths = RunPaths(options.output_dir)
        if options.force:
            clear_run_directory(self.paths)
        self.state = RunState.open(self.paths)
        self.job_id = self.state.job_id
        if options.event_stream is not None:
            stream: TextIO | None = options.event_stream
        else:
            stream = sys.stdout if options.json_events else None
        human = None if options.json_events else (options.human_stream or sys.stderr)
        self.emitter = PipelineEmitter(self.job_id, self.paths.logs_ndjson, stream, human)
        self.timer = StageTimer.resume_from(self.paths.state_dir / "timings.json")
        self.config: StoryForgeConfig = StoryForgeConfig.from_env(model=options.model)
        self._provider: LLMProvider | None = None
        self.renderer: Renderer | None = None
        self.tts: TTSProvider | None = None
        self.tool_versions: dict[str, str] = {}
        self.model_calls: list[ModelCallRecord] = []
        self.repairs: list[RepairResult] = []
        self.critic_repairs = 0
        self.qa_repairs = 0
        self.stage_records: dict[str, StageRecord] = {}
        self.alias: str | None = None
        self.alias_cycle = 0
        self.current_stage = "setup"
        self._reported_errors: set[int] = set()
        self.project: ProjectSpec | None = None
        self.shot_results: dict[str, ShotRenderResult] = {}
        self.shot_audio: dict[str, ShotAudio] = {}
        self.qa_report: QualityReport | None = None
        self.tts_voices: dict[str, str] = {}
        self.tts_narrator_pitch: float | None = None
        self.warnings: list[str] = []
        self.stage_hashes: dict[str, str] = {}
        self.story_summary: dict[str, Any] | None = None
        self._review_calls: list[ModelCallRecord] = []
        self.cycle = 0
        self._qa_repair_calls: list[ModelCallRecord] = []
        self._qa_repair_results: list[RepairResult] = []

    # ------------------------------------------------------------------
    # Event plumbing
    # ------------------------------------------------------------------
    def _emit(self, stage: str, status: StageStatus, **kwargs: Any) -> None:
        if self.alias is not None and stage != self.alias:
            data = dict(kwargs.pop("data", None) or {})
            data["substage"] = stage
            data["substage_status"] = status.value
            data["cycle"] = self.alias_cycle
            message = kwargs.get("message") or ""
            kwargs["message"] = f"{stage}: {message}" if message else f"{stage} {status.value}"
            kwargs["data"] = data
            kwargs.pop("stage_progress", None)
            if status != StageStatus.FAILED:
                status = StageStatus.PROGRESS
            stage = self.alias
        self.emitter.emit(stage, status, **kwargs)

    def _ckey(self, name: str) -> str:
        """Checkpoint key for a production stage; QA repair cycles keep their own entries."""
        return name if self.cycle == 0 else f"{name}#{self.cycle}"

    def _cycle_file(self, stem: str) -> Path:
        return self.paths.state_dir / f"{stem}_{self.cycle}.json"

    def _record_key(self, name: str) -> str:
        return f"{name}#{self.alias_cycle}" if self.alias is not None and name != self.alias else name

    @contextmanager
    def _stage(self, name: str) -> Iterator[_StageHandle]:
        self.current_stage = name
        started = time.monotonic()
        started_at = utc_now()
        handle = _StageHandle()
        self._emit(name, StageStatus.STARTED)
        try:
            yield handle
        except BaseException as error:
            elapsed = time.monotonic() - started
            self.timer.add(name, elapsed)
            message = friendly_error(error)
            self.stage_records[self._record_key(name)] = StageRecord(
                name=name,
                status="failed",
                started_at=started_at,
                finished_at=utc_now(),
                duration_s=round(elapsed, 3),
                error=message,
            )
            if id(error) not in self._reported_errors:
                self._reported_errors.add(id(error))
                self._emit(name, StageStatus.FAILED, message=f"{name} failed", error=message)
            raise
        elapsed = time.monotonic() - started
        self.timer.add(name, elapsed)
        self.stage_records[self._record_key(name)] = StageRecord(
            name=name,
            status="completed",
            started_at=started_at,
            finished_at=utc_now(),
            duration_s=round(elapsed, 3),
            artifacts=[self.paths.relative(item) for item in handle.artifacts],
        )
        self._emit(
            name,
            StageStatus.COMPLETED,
            message=handle.message,
            artifact=handle.artifact,
            data=handle.data or None,
        )

    def _skip(self, name: str, message: str = "cached", *, artifact: str | Path | None = None) -> None:
        now = utc_now()
        self.stage_records[self._record_key(name)] = StageRecord(
            name=name, status="skipped", started_at=now, finished_at=now, duration_s=0.0, cached=True
        )
        self._emit(name, StageStatus.SKIPPED, message=message, artifact=artifact)

    # ------------------------------------------------------------------
    # Components
    # ------------------------------------------------------------------
    @property
    def provider(self) -> LLMProvider:
        if self._provider is None:
            self._provider = self._create_provider()
        return self._provider

    def _create_provider(self) -> LLMProvider:
        from storyforge.providers import get_provider

        if self.config.llm_provider == "fixture" and not testing_mode():
            raise ProductionGuardError(
                "production runs require the Hopscotch provider; the fixture provider is for tests only"
            )
        provider = get_provider(self.config)
        if provider.name == "fixture" and not testing_mode():
            raise ProductionGuardError(
                "production runs require the Hopscotch provider; the fixture provider is for tests only"
            )
        return provider

    def llm_model_label(self) -> str:
        """Model name the configured LLM provider will use (the CLI alias for claude_cli)."""
        if self.config.llm_provider == "claude_cli":
            from storyforge.providers.claude_cli import resolve_claude_model

            return resolve_claude_model()
        return self.config.model

    def production_run(self, llm_provider: str | None = None) -> bool:
        """True only for runs whose every component is a production one (never test mode or claude_cli)."""
        if testing_mode():
            return False
        provider = (llm_provider or self.config.llm_provider or "").strip().lower()
        if provider != "hopscotch":
            return False
        if any(call.provider != "hopscotch" for call in self.model_calls):
            return False
        renderer = self.renderer
        return renderer is None or bool(renderer.production)

    def _check_llm_ready(self) -> str:
        """Verify LLM configuration up front without making a network call."""
        if self.config.llm_provider == "fixture":
            if not testing_mode():
                raise ProductionGuardError(
                    "production runs require the Hopscotch provider; STORYFORGE_LLM_PROVIDER=fixture is for tests only"
                )
            return "fixture"
        if self.config.llm_provider == "claude_cli":
            # TEST-ONLY provider, chosen explicitly: no Hopscotch key is needed, only the local CLI.
            from storyforge.providers.claude_cli import resolve_claude_binary

            if not resolve_claude_binary():
                raise PipelineError(
                    "STORYFORGE_LLM_PROVIDER=claude_cli needs the Claude Code CLI (`claude` on PATH or "
                    "STORYFORGE_CLAUDE_CLI_PATH). Unset STORYFORGE_LLM_PROVIDER to use Hopscotch."
                )
            return "claude_cli"
        if not hopscotch_key_present():
            raise PipelineError(SETUP_INSTRUCTIONS)
        try:
            register_secret(load_hopscotch_key().reveal())
        except CredentialError as error:
            raise PipelineError(SETUP_INSTRUCTIONS) from error
        return self.config.llm_provider

    def _stage_setup(self, *, need_llm: bool) -> None:
        with self._stage("setup") as handle:
            llm_provider = self._check_llm_ready() if need_llm else self.config.llm_provider
            if self.config.llm_provider == "fixture" and not testing_mode():
                raise ProductionGuardError("production runs require the Hopscotch provider")
            if self.config.llm_provider == "claude_cli":
                from storyforge.providers.claude_cli import TEST_ONLY_WARNING

                print(f"WARNING: {TEST_ONLY_WARNING}", file=sys.stderr, flush=True)
            renderer = get_renderer(self.options.renderer)
            if (renderer.name == "stub" or not renderer.production) and not testing_mode():
                raise ProductionGuardError(
                    "production runs require the voxel Blender renderer; the stub renderer is for tests only "
                    "(STORYFORGE_TESTING=1)"
                )
            status = renderer.status()
            if not status.available:
                raise PipelineError(f"renderer '{renderer.name}' is unavailable: {status.detail}")
            self.renderer = renderer

            from storyforge.audio.tts import select_tts_provider

            tts = select_tts_provider(testing=testing_mode(), preferred=self.config.tts_provider)
            if "fixture" in tts.name.lower() and not testing_mode():
                raise ProductionGuardError(
                    "production runs require a real TTS provider (ElevenLabs, an OpenAI-compatible endpoint, "
                    "local Kokoro or macOS say); fixture audio is for tests only"
                )
            self.tts = tts
            self.tool_versions = collect_tool_versions(
                include_blender=renderer.name == "voxel", blender_path=self.config.blender_path
            )
            self.tool_versions["renderer"] = f"{renderer.name} {renderer.version} ({status.version})"
            setup_payload = {
                "job_id": self.job_id,
                "testing": testing_mode(),
                "llm_provider": llm_provider,
                "production_run": self.production_run(llm_provider),
                "model": self.llm_model_label(),
                "renderer": renderer.name,
                "renderer_version": renderer.version,
                "renderer_status": status.model_dump(mode="json"),
                "tts_provider": tts.name,
                "parallel_shots": self.config.parallel_shots,
                "tool_versions": self.tool_versions,
            }
            atomic_write_json(self.paths.setup_json, setup_payload)
            handle.artifacts.append(str(self.paths.setup_json))
            handle.message = (
                f"llm={llm_provider} model={self.llm_model_label()} renderer={renderer.name} tts={tts.name}"
            )
            if llm_provider == "claude_cli":
                handle.message += " (TEST-ONLY llm provider; not a production/acceptance run)"
            handle.data = {
                "llm_provider": llm_provider,
                "production_run": self.production_run(llm_provider),
                "model": self.llm_model_label(),
                "renderer": renderer.name,
                "tts_provider": tts.name,
            }

    # ------------------------------------------------------------------
    # Story stages
    # ------------------------------------------------------------------
    def _stage_storyteller(self) -> Any:
        from storyforge.agents.storyteller import StoryDevelopmentResult, develop_story

        options = self.options
        assert options.prompt is not None
        input_hash = hash_inputs(
            "storyteller",
            options.prompt.strip(),
            options.duration_s,
            options.seed,
            options.mood.value if options.mood else None,
            self.config.llm_provider,
            self.config.model,
        )
        result: StoryDevelopmentResult
        if self.state.is_fresh("storyteller", input_hash):
            result = self.state.load_storyteller(StoryDevelopmentResult)
            self._skip(
                "storyteller",
                f"cached story '{result.final.title}' ({len(result.rounds)} round(s))",
                artifact=self.paths.storyteller_json,
            )
        else:
            with self._stage("storyteller") as handle:
                started = time.monotonic()

                def on_progress(message: str, fraction: float) -> None:
                    self._emit("storyteller", StageStatus.PROGRESS, stage_progress=fraction, message=message)

                result = develop_story(
                    self.provider,
                    prompt=options.prompt.strip(),
                    duration_s=options.duration_s,
                    seed=options.seed,
                    mood=options.mood,
                    on_progress=on_progress,
                )
                self.state.save_storyteller(result)
                self.state.complete(
                    "storyteller",
                    input_hash,
                    [self.paths.storyteller_json],
                    duration_s=time.monotonic() - started,
                )
                summary = result.summary()
                verdicts = [item.editor.verdict.value if item.editor else "none" for item in result.rounds]
                handle.artifact = self.paths.storyteller_json
                handle.artifacts.append(str(self.paths.storyteller_json))
                handle.message = (
                    f"'{result.final.title}', {result.final.word_count} words after "
                    f"{len(result.rounds)} round(s); editor {'/'.join(verdicts)}"
                )
                handle.data = summary
        summary = result.summary()
        if not result.selected.accepted():
            remaining = [issue.code for issue in result.selected.deterministic_errors()] or [
                "editor did not pass the story"
            ]
            self.warnings.append(
                f"storyteller kept round {result.selected_round + 1} of {len(result.rounds)} with unresolved "
                f"story issues: {', '.join(remaining)}"
            )
        self.model_calls.extend(result.calls())
        self.story_summary = summary
        self.stage_hashes["storyteller"] = input_hash
        return result.final

    def _stage_writer(self, draft: Any) -> Any:
        from storyforge.agents.writer import run_writer

        options = self.options
        assert options.prompt is not None
        input_hash = hash_inputs(
            "writer",
            options.prompt.strip(),
            options.duration_s,
            options.seed,
            options.mood.value if options.mood else None,
            draft.title,
            draft.mood.value,
            draft.narration,
            self.config.llm_provider,
            self.config.model,
        )
        if self.state.is_fresh("writer", input_hash):
            story, call = self.state.load_writer()
            self._skip("writer", f"cached story '{story.title}'", artifact=self.paths.writer_json)
        else:
            with self._stage("writer") as handle:
                started = time.monotonic()
                story, call = run_writer(
                    self.provider,
                    prompt=options.prompt.strip(),
                    duration_s=options.duration_s,
                    seed=options.seed,
                    mood=options.mood,
                    draft=draft,
                )
                self.state.save_writer(story, call)
                self.state.complete(
                    "writer", input_hash, [self.paths.writer_json], duration_s=time.monotonic() - started
                )
                handle.artifact = self.paths.writer_json
                handle.artifacts.append(str(self.paths.writer_json))
                handle.message = (
                    f"adapted '{story.title}': {len(story.characters)} characters, "
                    f"{len(story.locations)} locations, {'a twist' if story.beats.has_twist else 'no twist'}"
                )
                handle.data = {"has_twist": story.beats.has_twist}
        self.model_calls.append(call)
        if self.story_summary is not None:
            self.story_summary["has_twist"] = story.beats.has_twist
        self.stage_hashes["writer"] = input_hash
        return story

    def _stage_director(self, story: Any) -> ProjectSpec:
        from storyforge.agents.director import run_director
        from storyforge.agents.drafts import StoryboardDraft
        from storyforge.pipeline.planner import build_scene

        options = self.options
        input_hash = hash_inputs(
            "director", story, options.duration_s, options.seed, self.config.llm_provider, self.config.model
        )
        if self.state.is_fresh("director", input_hash):
            draft, call = self.state.load_director(StoryboardDraft)
            scene = build_scene(story, draft, duration_s=options.duration_s, seed=options.seed)
            self._skip(
                "director", f"cached storyboard with {len(scene.shots)} shots", artifact=self.paths.director_json
            )
        else:
            with self._stage("director") as handle:
                started = time.monotonic()
                draft, call = run_director(self.provider, story=story, duration_s=options.duration_s, seed=options.seed)
                self.state.save_director(draft, call)
                scene = build_scene(story, draft, duration_s=options.duration_s, seed=options.seed)
                self.state.complete(
                    "director", input_hash, [self.paths.director_json], duration_s=time.monotonic() - started
                )
                handle.artifact = self.paths.director_json
                handle.artifacts.append(str(self.paths.director_json))
                handle.message = f"{len(scene.shots)} shots, {scene.total_duration():.1f}s planned"
                handle.data = {"total_shots": len(scene.shots)}
        self.model_calls.append(call)
        writer_model = self.model_calls[0].model if self.model_calls else self.config.model
        project = ProjectSpec(
            job_id=self.job_id,
            prompt=(options.prompt or story.premise).strip(),
            seed=options.seed,
            model=writer_model,
            story=story,
            scene=scene,
            render=options.render_settings(),
        )
        self.state.save_project(self.paths.planned_project_json, project)
        self.stage_hashes["director"] = input_hash
        return project

    def _review(self, project: ProjectSpec, index: int) -> tuple[QualityReport, QualityReport]:
        from storyforge.agents.critic import run_critic
        from storyforge.pipeline.validation import validate_project

        validator = validate_project(project)
        self.state.save_validator(validator, index)
        critic, call = run_critic(self.provider, project=project, validator_report=validator)
        self.state.save_critic(critic, call, index)
        self.model_calls.append(call)
        self._review_calls.append(call)
        return validator, critic

    def _stage_review(self, planned: ProjectSpec) -> ProjectSpec:
        from storyforge.agents.repair import run_repair

        input_hash = hash_inputs("review", planned.stable_hash(), self.config.llm_provider, self.config.model)
        if self.state.is_fresh("review", input_hash):
            entry = self.state.entry("review")
            assert entry is not None
            project = self.state.load_project(self.paths.reviewed_project_json)
            for item in entry.data.get("calls", []):
                self.model_calls.append(ModelCallRecord.model_validate(item))
            for item in entry.data.get("repairs", []):
                self.repairs.append(RepairResult.model_validate(item))
            self.critic_repairs = int(entry.data.get("repair_count", 0))
            self._skip("critic", "cached review", artifact=self.paths.validator_json)
            self._skip("repair", f"cached ({self.critic_repairs} repair iterations)")
            self.stage_hashes["review"] = input_hash
            return project

        self._review_calls = []
        started = time.monotonic()
        project = planned
        review_index = 0
        with self._stage("critic") as handle:
            validator, critic = self._review(project, review_index)
            blocking = validator.blocking_issues() + critic.blocking_issues()
            handle.artifact = self.paths.critic_n(review_index)
            handle.artifacts.extend([str(self.paths.validator_json), str(self.paths.critic_n(review_index))])
            handle.message = (
                f"validator {'passed' if validator.passed else 'failed'}, critic "
                f"{'passed' if critic.passed else 'failed'}, {len(blocking)} blocking issues"
            )
            handle.data = {"blocking_issues": [issue.code for issue in blocking]}

        repair_results: list[RepairResult] = []
        if not blocking:
            self._skip("repair", "no blocking issues")
        else:
            with self._stage("repair") as handle:
                iteration = 0
                while blocking and iteration < MAX_CRITIC_REPAIR_ITERATIONS:
                    request = build_review_repair_request(iteration + 1, validator, critic, project)
                    if request is None:
                        handle.data["untargetable_issues"] = [issue.code for issue in blocking]
                        break
                    iteration += 1
                    self._emit(
                        "repair",
                        StageStatus.PROGRESS,
                        stage_progress=(iteration - 1) / MAX_CRITIC_REPAIR_ITERATIONS,
                        message=(
                            f"iteration {iteration}: {len(request.issues)} issues, shots "
                            f"{', '.join(request.target_shot_ids) or '-'}, "
                            f"fields {', '.join(request.story_fields) or '-'}"
                        ),
                    )
                    project, result, call = run_repair(self.provider, project=project, request=request)
                    self.model_calls.append(call)
                    self._review_calls.append(call)
                    self.state.save_repair(iteration, result, call, request=request, source=request.source)
                    repair_results.append(result)
                    review_index += 1
                    validator, critic = self._review(project, review_index)
                    blocking = validator.blocking_issues() + critic.blocking_issues()
                self.critic_repairs = iteration
                if blocking:
                    remaining = sorted({issue.code for issue in blocking})
                    warning = f"review issues remain after {iteration} repair iterations: {', '.join(remaining)}"
                    self.warnings.append(warning)
                    handle.data["remaining_issues"] = remaining
                handle.message = f"{iteration} repair iterations, {len(blocking)} blocking issues remain"
                handle.artifacts.extend(str(self.paths.repair_n(index)) for index in range(1, iteration + 1))
        self.repairs.extend(repair_results)
        self.state.save_project(self.paths.reviewed_project_json, project)
        self.state.complete(
            "review",
            input_hash,
            [self.paths.reviewed_project_json, self.paths.validator_json],
            duration_s=time.monotonic() - started,
            data={
                "calls": [call.model_dump(mode="json") for call in self._review_calls],
                "repairs": [result.model_dump(mode="json") for result in repair_results],
                "repair_count": self.critic_repairs,
                "review_count": review_index + 1,
            },
        )
        self.stage_hashes["review"] = input_hash
        return project

    def _write_spec_files(self, project: ProjectSpec) -> list[Path]:
        atomic_write_json(self.paths.spec_json, project)
        self.state.save_storyboard(project.scene)
        atomic_write_text(self.paths.script_txt, format_script(project))
        return [self.paths.spec_json, self.paths.storyboard_json, self.paths.script_txt]

    def _stage_plan(self, project: ProjectSpec) -> ProjectSpec:
        from storyforge.pipeline.validation import validate_project

        with self._stage("plan") as handle:
            report = validate_project(project)
            atomic_write_json(self.paths.state_dir / "plan_validation.json", report)
            if report.blocking_issues():
                codes = sorted({issue.code for issue in report.blocking_issues()})
                self.warnings.append(f"plan validation issues: {', '.join(codes)}")
            written = self._write_spec_files(project)
            handle.artifacts.extend(str(path) for path in written)
            handle.artifact = self.paths.spec_json
            handle.message = (
                f"{len(project.scene.shots)} shots, {project.scene.total_duration():.1f}s, "
                f"{project.render.width}x{project.render.height}@{project.render.fps}"
                + (f" (rendered {project.render.render_resolution()})" if project.render.upscale else "")
                + (
                    f" on {project.render.rendered_fps} fps"
                    if project.render.rendered_fps != project.render.fps
                    else ""
                )
            )
            handle.data = {"total_shots": len(project.scene.shots), "validator_passed": report.passed}
        return project

    # ------------------------------------------------------------------
    # Production stages
    # ------------------------------------------------------------------
    def _stage_narration(self, project: ProjectSpec) -> tuple[ProjectSpec, dict[str, ShotAudio]]:
        from storyforge.audio.tts import synthesize_shot_audio
        from storyforge.captions.ass import build_caption_segments
        from storyforge.pipeline.overlay_ledger import align_scene_change_timing
        from storyforge.pipeline.planner import retime_scene

        assert self.tts is not None
        input_hash = hash_inputs(
            "narration",
            project.stable_hash(),
            self._tts_signature(),
            project.scene.audio.narration_rate_wpm,
        )
        timed_path = self._cycle_file("project_timed")
        audio_path = self._cycle_file("shot_audio")
        artifacts = [timed_path, audio_path]
        if self.state.is_fresh(self._ckey("narration"), input_hash):
            timed = self.state.load_project(timed_path)
            shot_audio = load_shot_audio_file(audio_path)
            if all(audio.path is None or Path(audio.path).exists() for audio in shot_audio.values()):
                self._skip("narration", "cached narration", artifact=self.paths.narration_dir)
                self._persist_timed(timed, shot_audio)
                self._finish_narration(timed, shot_audio)
                self.stage_hashes["narration"] = input_hash
                return timed, shot_audio

        with self._stage("narration") as handle:
            started = time.monotonic()
            total = sum(1 for shot in project.scene.shots if shot.spoken_text())
            shot_ids = [shot.id for shot in project.scene.shots]

            def on_new_file(path: Path, count: int) -> None:
                shot_id = next((candidate for candidate in shot_ids if path.name.startswith(candidate)), None)
                index = shot_ids.index(shot_id) + 1 if shot_id else None
                self._emit(
                    "narration",
                    StageStatus.PROGRESS,
                    stage_progress=min(0.95, count / max(1, total)),
                    current_shot=shot_id,
                    shot_index=index,
                    total_shots=len(shot_ids),
                    artifact=path,
                    message=f"synthesized {shot_id or path.name}",
                )

            tts = self.tts
            target_s = project.story.target_duration_s
            rate_wpm = project.scene.audio.narration_rate_wpm
            # One synthesis pass at the natural speaking rate: narration is never sped up
            # to chase the requested duration (the runtime is allowed to drift).
            shot_audio = _run_with_file_progress(
                lambda: synthesize_shot_audio(
                    tts,
                    project.scene,
                    list(project.story.characters),
                    self.paths.narration_dir,
                    narration_rate_wpm=rate_wpm,
                ),
                self.paths.narration_dir,
                "*.wav",
                on_new_file,
            )
            spoken = {shot_id: audio.duration_s for shot_id, audio in shot_audio.items()}
            scene = retime_scene(project.scene, spoken, target_duration_s=target_s)
            scene = build_caption_segments(scene, shot_audio)
            # A changing number shows its end value by the time the caption naming it appears.
            scene = align_scene_change_timing(scene)
            timed = with_scene(project, scene)
            self.state.save_project(timed_path, timed)
            atomic_write_json(audio_path, shot_audio_payload(shot_audio))
            written = self._persist_timed(timed, shot_audio)
            audio_files = [audio.path for audio in shot_audio.values() if audio.path]
            self.state.complete(
                self._ckey("narration"),
                input_hash,
                [*artifacts, *audio_files],
                duration_s=time.monotonic() - started,
            )
            self._finish_narration(timed, shot_audio)
            handle.artifact = self.paths.narration_dir
            handle.artifacts.extend([str(path) for path in written] + audio_files)
            spoken_total = sum(spoken.values())
            handle.message = (
                f"{len(audio_files)} clips via {self.tts_provider_name()}, {spoken_total:.1f}s spoken, "
                f"story retimed to {timed.scene.total_duration():.1f}s"
            )
            handle.data = {"tts_provider": self.tts_provider_name(), "voices": dict(self.tts_voices)}
        self.stage_hashes["narration"] = input_hash
        return timed, shot_audio

    def _persist_timed(self, timed: ProjectSpec, shot_audio: dict[str, ShotAudio]) -> list[Path]:
        """Write the latest timed project (state/project.json, spec.json, storyboard.json, script.txt)."""
        self.state.save_project(self.paths.project_json, timed)
        self.state.save_shot_audio(shot_audio)
        return self._write_spec_files(timed)

    def _finish_narration(self, project: ProjectSpec, shot_audio: dict[str, ShotAudio]) -> None:
        self.project = project
        self.shot_audio = shot_audio
        self.tts_voices = self._voices_used(project)

    def tts_provider_name(self) -> str | None:
        providers = sorted({audio.provider for audio in self.shot_audio.values() if audio.provider})
        if providers:
            return ", ".join(providers)
        return self.tts.name if self.tts is not None else None

    def narrator_voice_info(self) -> tuple[str | None, float | None]:
        """(narrator stock voice id, narrator pitch shift in semitones) for manifest.json / metrics.json."""
        if self.tts is None:
            return None, None
        pitch = self.tts_narrator_pitch if self.tts_narrator_pitch is not None else self.tts.narrator_pitch_semitones()
        return self.tts_voices.get("narrator"), round(pitch, 3)

    def _tts_signature(self) -> str:
        """Provider plus narrator voice and pitch, so changing the voice or pitch invalidates narration checkpoints."""
        from storyforge.audio.tts import tts_signature

        assert self.tts is not None
        return tts_signature(self.tts)

    def _voices_used(self, project: ProjectSpec) -> dict[str, str]:
        if self.tts is None:
            return {}
        from storyforge.audio.tts import assign_voices

        voices: dict[str, str] = {}
        try:
            assigned = assign_voices(
                self.tts,
                list(project.story.characters),
                narrator_hint=project.scene.audio.narrator_voice,
                rate_wpm=project.scene.audio.narration_rate_wpm,
            )
            self.tts_narrator_pitch = assigned["narrator"].pitch_semitones
            speaking = {line.actor_id for shot in project.scene.shots for line in shot.dialogue}
            for role, profile in assigned.items():
                if role == "narrator" or role in speaking:
                    voices[role] = profile.voice_id or "default"
        except Exception as error:
            voices["error"] = friendly_error(error)
        return voices

    def _make_job(self, project: ProjectSpec, index: int) -> ShotRenderJob:
        shot = project.scene.shots[index]
        characters = project.characters_by_id()
        locations = project.locations_by_id()
        return ShotRenderJob(
            job_id=self.job_id,
            shot=shot,
            characters=[characters[actor_id] for actor_id in shot.actor_ids],
            location=locations[shot.location_id],
            settings=project.render,
            seed=project.seed,
            story_mood=project.story.mood,
            is_final_shot=index == len(project.scene.shots) - 1,
            frames_dir=str(self.paths.shot_frames(shot.id)),
            output_path=str(self.paths.shot_video(shot.id)),
            report_path=str(self.paths.shot_report(shot.id)),
        )

    def _stage_render(self, project: ProjectSpec) -> dict[str, ShotRenderResult]:
        assert self.renderer is not None
        renderer = self.renderer
        jobs = [self._make_job(project, index) for index in range(len(project.scene.shots))]
        total_shots = len(jobs)
        shot_index = {job.shot.id: position + 1 for position, job in enumerate(jobs)}
        for job in jobs:
            atomic_write_json(self.paths.shot_job(job.shot.id), job)
        cache_keys = {job.shot.id: renderer.cache_key(job) for job in jobs}
        input_hash = hash_inputs("render", renderer.name, renderer.version, cache_keys)
        results: dict[str, ShotRenderResult] = {}
        cached_hits: dict[str, ShotRenderResult] = {}
        for job in jobs:
            cached = renderer.cached_result(job)
            if cached is not None and Path(cached.video_path).exists():
                cached_hits[job.shot.id] = cached
        if len(cached_hits) == total_shots:
            results.update(cached_hits)
            self.state.save_render_results(results)
            self.state.complete(
                self._ckey("render"), input_hash, [self.paths.render_results_json], data={"cache_keys": cache_keys}
            )
            self._skip("render", f"all {total_shots} shots cached", artifact=self.paths.shots_dir)
            self.shot_results = results
            self.stage_hashes["render"] = self._render_fingerprint(cache_keys, results)
            return results

        with self._stage("render") as handle:
            started = time.monotonic()
            frame_totals = {job.shot.id: job.frame_count() for job in jobs}
            frames_done = {job.shot.id: 0 for job in jobs}
            last_reported: dict[str, float] = {}
            progress_lock = threading.Lock()

            def overall() -> float:
                return min(0.999, sum(frames_done.values()) / max(1, sum(frame_totals.values())))

            for shot_id, cached in cached_hits.items():
                results[shot_id] = cached
                frames_done[shot_id] = frame_totals[shot_id]
                self._emit(
                    "render",
                    StageStatus.PROGRESS,
                    stage_progress=overall(),
                    current_shot=shot_id,
                    shot_index=shot_index[shot_id],
                    total_shots=total_shots,
                    artifact=cached.video_path,
                    message=f"{shot_id} cached (skipped)",
                    data={"shot_status": "skipped", "cached": True},
                )

            def make_callback(shot_id: str) -> Callable[[int, int], None]:
                def callback(done: int, total: int) -> None:
                    with progress_lock:
                        if total > 0:
                            frame_totals[shot_id] = total
                        frames_done[shot_id] = max(0, min(done, frame_totals[shot_id]))
                        fraction = frames_done[shot_id] / max(1, frame_totals[shot_id])
                        previous = last_reported.get(shot_id, -1.0)
                        if fraction < 1.0 and fraction - previous < 0.1:
                            return
                        last_reported[shot_id] = fraction
                        progress = overall()
                    self._emit(
                        "render",
                        StageStatus.PROGRESS,
                        stage_progress=progress,
                        current_shot=shot_id,
                        shot_index=shot_index[shot_id],
                        total_shots=total_shots,
                        data={"shot_status": "rendering", "frames_done": done, "frames_total": total},
                    )

                return callback

            def render_one(job: ShotRenderJob) -> ShotRenderResult:
                shot_id = job.shot.id
                self._emit(
                    "render",
                    StageStatus.PROGRESS,
                    stage_progress=overall(),
                    current_shot=shot_id,
                    shot_index=shot_index[shot_id],
                    total_shots=total_shots,
                    message=f"rendering {shot_id} ({job.frame_count()} frames)",
                    data={"shot_status": "started"},
                )
                last_error: BaseException | None = None
                for attempt in range(1, SHOT_RENDER_ATTEMPTS + 1):
                    try:
                        result = renderer.render_shot(job, make_callback(shot_id))
                    except Exception as error:
                        last_error = error
                        if attempt < SHOT_RENDER_ATTEMPTS:
                            self._emit(
                                "render",
                                StageStatus.PROGRESS,
                                stage_progress=overall(),
                                current_shot=shot_id,
                                shot_index=shot_index[shot_id],
                                total_shots=total_shots,
                                message=f"{shot_id} failed, retrying: {friendly_error(error)[:300]}",
                                data={"shot_status": "retrying", "attempt": attempt},
                            )
                        continue
                    if not Path(result.video_path).exists():
                        last_error = PipelineError(f"{shot_id}: renderer reported success but no video was written")
                        continue
                    return result
                assert last_error is not None
                raise last_error

            pending = [job for job in jobs if job.shot.id not in cached_hits]
            failures: dict[str, str] = {}
            workers = max(1, min(self.config.parallel_shots, len(pending)))
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="storyforge-render") as executor:
                futures: dict[Future[ShotRenderResult], ShotRenderJob] = {
                    executor.submit(render_one, job): job for job in pending
                }
                for future in as_completed(futures):
                    job = futures[future]
                    shot_id = job.shot.id
                    try:
                        result = future.result()
                    except Exception as error:
                        failures[shot_id] = friendly_error(error)
                        self._emit(
                            "render",
                            StageStatus.PROGRESS,
                            stage_progress=overall(),
                            current_shot=shot_id,
                            shot_index=shot_index[shot_id],
                            total_shots=total_shots,
                            message=f"{shot_id} failed: {failures[shot_id][:300]}",
                            data={"shot_status": "failed"},
                        )
                        continue
                    results[shot_id] = result
                    with progress_lock:
                        frames_done[shot_id] = frame_totals[shot_id]
                    self._emit(
                        "render",
                        StageStatus.PROGRESS,
                        stage_progress=overall(),
                        current_shot=shot_id,
                        shot_index=shot_index[shot_id],
                        total_shots=total_shots,
                        artifact=result.video_path,
                        message=f"{shot_id} rendered in {result.render_time_s:.1f}s",
                        data={"shot_status": "completed", "render_time_s": result.render_time_s},
                    )
            if failures:
                details = "; ".join(f"{shot_id}: {message[:400]}" for shot_id, message in sorted(failures.items()))
                raise PipelineError(
                    f"{len(failures)} of {total_shots} shots failed to render after {SHOT_RENDER_ATTEMPTS} attempts "
                    f"(the run is not complete until every shot renders): {details}"
                )
            ordered = {job.shot.id: results[job.shot.id] for job in jobs}
            self.state.save_render_results(ordered)
            self.state.complete(
                self._ckey("render"),
                input_hash,
                [self.paths.render_results_json],
                duration_s=time.monotonic() - started,
                data={"cache_keys": cache_keys},
            )
            rendered = total_shots - len(cached_hits)
            handle.artifact = self.paths.shots_dir
            handle.artifacts.extend(result.video_path for result in ordered.values())
            handle.message = f"{rendered} shots rendered, {len(cached_hits)} cached"
            handle.data = {"total_shots": total_shots, "rendered": rendered, "cached": len(cached_hits)}
            results = ordered
        self.shot_results = results
        self.stage_hashes["render"] = self._render_fingerprint(cache_keys, results)
        return results

    @staticmethod
    def _render_fingerprint(cache_keys: dict[str, str], results: dict[str, ShotRenderResult]) -> str:
        """Hash of cache keys plus the actual shot files (a forced re-render changes downstream hashes)."""
        file_hashes = {shot_id: file_sha256(Path(result.video_path)) for shot_id, result in sorted(results.items())}
        return hash_inputs(cache_keys, file_hashes)

    def _cached_file_stage(
        self,
        name: str,
        input_hash: str,
        output: Path,
        produce: Callable[[], Path],
        message: str,
    ) -> Path:
        checkpoint_key = self._ckey(name)
        entry = self.state.entry(checkpoint_key)
        if (
            self.state.is_fresh(checkpoint_key, input_hash)
            and output.exists()
            and entry is not None
            and entry.data.get("sha256") == file_sha256(output)
        ):
            self._skip(name, "cached", artifact=output)
        else:
            with self._stage(name) as handle:
                started = time.monotonic()
                produced = produce()
                if not Path(produced).exists():
                    raise PipelineError(f"{name} did not produce {self.paths.relative(produced)}")
                self.state.complete(
                    checkpoint_key,
                    input_hash,
                    [produced],
                    duration_s=time.monotonic() - started,
                    data={"sha256": file_sha256(Path(produced))},
                )
                handle.artifact = produced
                handle.artifacts.append(str(produced))
                handle.message = message
        self.stage_hashes[name] = hash_inputs(input_hash, file_sha256(output))
        return output

    def _music_mix_options(self) -> dict[str, float]:
        from storyforge.audio import music_track

        if self.music_source in (None, music_track.PROCEDURAL, music_track.SILENT):
            return {}
        return {
            "music_boost_db": music_track.TRACK_BED_BOOST_DB,
            "duck_ratio": music_track.TRACK_DUCK_RATIO,
            "duck_attack_ms": music_track.TRACK_DUCK_ATTACK_MS,
            "duck_release_ms": music_track.TRACK_DUCK_RELEASE_MS,
            "narration_offset_db": music_track.TRACK_NARRATION_OFFSET_DB,
        }

    def _music_choice(self) -> str:
        from storyforge.audio.music_track import PROCEDURAL, resolve_music_choice

        choice = self.options.music
        # Only the pytest suite defaults to the procedural score (hermetic tests); every real or smoke run,
        # including fixture-LLM runs, uses the music track from assets/music.
        under_pytest = bool(os.environ.get("PYTEST_CURRENT_TEST"))
        if choice is None and under_pytest and not os.environ.get("STORYFORGE_MUSIC_TRACK", "").strip():
            return PROCEDURAL
        try:
            return resolve_music_choice(choice)
        except Exception as error:
            raise PipelineError(str(error)) from error

    def _stage_music(self, project: ProjectSpec, starts: dict[str, float]) -> Path:
        from storyforge.audio.music import generate_music
        from storyforge.audio.music_track import MUSIC_TRACK_VERSION, PROCEDURAL, SILENT, prepare_music_track

        scene = project.scene
        duration = scene.total_duration()
        choice = self._music_choice()
        self.music_source = choice if choice in (PROCEDURAL, SILENT) else Path(choice).name
        if choice not in (PROCEDURAL, SILENT):
            track = Path(choice)
            track_hash = hash_inputs("music_track", track.name, track.stat().st_size, track.stat().st_mtime_ns)
            return self._cached_file_stage(
                "music",
                hash_inputs("music", track_hash, duration, MUSIC_TRACK_VERSION),
                self.paths.music_wav,
                lambda: prepare_music_track(track, duration, self.paths.music_wav),
                f"{duration:.1f}s bed from music track {track.name}",
            )
        if choice == SILENT:
            import numpy as np

            from storyforge.audio.wav import SAMPLE_RATE, write_wav

            return self._cached_file_stage(
                "music",
                hash_inputs("music", "silent", duration),
                self.paths.music_wav,
                lambda: write_wav(self.paths.music_wav, np.zeros((round(duration * SAMPLE_RATE), 2))),
                f"{duration:.1f}s silent music bed",
            )
        twist = next((shot for shot in scene.shots if shot.beat.strip().lower().startswith(("twist", "climax"))), None)
        accents = [starts[twist.id]] if twist is not None else None
        input_hash = hash_inputs("music", scene.audio.music, duration, project.seed, accents)
        return self._cached_file_stage(
            "music",
            input_hash,
            self.paths.music_wav,
            lambda: generate_music(
                scene.audio.music, duration, project.seed, self.paths.music_wav, accent_times=accents
            ),
            f"{duration:.1f}s {scene.audio.music.mood.value} score at {scene.audio.music.tempo_bpm} bpm"
            + (f", twist accent at {accents[0]:.1f}s" if accents else ""),
        )

    def _stage_sfx(self, project: ProjectSpec, starts: dict[str, float]) -> Path:
        from storyforge.audio.sfx import render_sfx_track

        scene = project.scene
        duration = scene.total_duration()
        cues = [
            (shot.id, shot.duration_s, [cue.model_dump(mode="json") for cue in shot.sound_cues]) for shot in scene.shots
        ]
        input_hash = hash_inputs("sfx", cues, starts, duration, project.seed)
        cue_count = sum(len(shot.sound_cues) for shot in scene.shots)
        return self._cached_file_stage(
            "sfx",
            input_hash,
            self.paths.sfx_wav,
            lambda: render_sfx_track(scene, starts, duration, project.seed, self.paths.sfx_wav),
            f"{cue_count} sound cues",
        )

    def _stage_captions(self, project: ProjectSpec, starts: dict[str, float]) -> Path:
        from storyforge.captions.ass import write_ass

        scene = project.scene
        captions = [(shot.id, shot.captions.model_dump(mode="json")) for shot in scene.shots]
        timings = {shot_id: audio.word_timings for shot_id, audio in sorted(self.shot_audio.items())}
        input_hash = hash_inputs("captions", captions, starts, timings, project.render.width, project.render.height)
        segment_count = sum(len(shot.captions.segments) for shot in scene.shots)
        return self._cached_file_stage(
            "captions",
            input_hash,
            self.paths.captions_ass,
            lambda: write_ass(
                scene,
                starts,
                self.paths.captions_ass,
                width=project.render.width,
                height=project.render.height,
                word_timings=self.shot_audio,
            ),
            f"{segment_count} caption segments",
        )

    def _stage_compose(self, project: ProjectSpec, starts: dict[str, float]) -> None:
        from storyforge.audio.mix import mix_audio
        from storyforge.video.compose import compose_final, concat_shots, make_preview

        scene = project.scene
        settings = project.render
        duration = scene.total_duration()
        narration_hashes = {
            shot_id: file_sha256(Path(audio.path))
            for shot_id, audio in sorted(self.shot_audio.items())
            if audio.path and Path(audio.path).exists()
        }
        input_hash = hash_inputs(
            "compose",
            self.stage_hashes.get("render"),
            self.stage_hashes.get("music"),
            self.stage_hashes.get("sfx"),
            self.stage_hashes.get("captions"),
            narration_hashes,
            starts,
            settings,
            scene.audio,
        )
        outputs = [self.paths.final_mp4, self.paths.preview_mp4, self.paths.mix_wav]
        entry = self.state.entry(self._ckey("compose"))
        if (
            self.state.is_fresh(self._ckey("compose"), input_hash)
            and all(path.exists() for path in outputs)
            and entry is not None
            and entry.data.get("final_sha256") == file_sha256(self.paths.final_mp4)
        ):
            self._skip("compose", "cached final video", artifact=self.paths.final_mp4)
            self.stage_hashes["compose"] = input_hash
            return
        with self._stage("compose") as handle:
            started = time.monotonic()
            shot_paths = [Path(self.shot_results[shot.id].video_path) for shot in scene.shots]
            self._emit("compose", StageStatus.PROGRESS, stage_progress=0.05, message="concatenating shots")
            concat_shots(shot_paths, self.paths.concat_mp4, fps=settings.fps)
            narration = sorted(
                (
                    (Path(audio.path), starts[shot_id] + NARRATION_LEAD_IN_S)
                    for shot_id, audio in self.shot_audio.items()
                    if audio.path and shot_id in starts
                ),
                key=lambda item: item[1],
            )
            self._emit("compose", StageStatus.PROGRESS, stage_progress=0.3, message="mixing narration, music and sfx")
            mix_audio(
                narration=narration,
                music_path=self.paths.music_wav,
                sfx_path=self.paths.sfx_wav,
                duration_s=duration,
                out_path=self.paths.mix_wav,
                audio_spec=scene.audio,
                **self._music_mix_options(),
            )
            self._emit("compose", StageStatus.PROGRESS, stage_progress=0.45, message="encoding final video")
            compose_final(
                video_path=self.paths.concat_mp4,
                audio_path=self.paths.mix_wav,
                ass_path=self.paths.captions_ass,
                out_path=self.paths.final_mp4,
                width=settings.width,
                height=settings.height,
                fps=settings.fps,
            )
            self._emit(
                "compose",
                StageStatus.PROGRESS,
                stage_progress=0.85,
                message="encoding preview",
                artifact=self.paths.final_mp4,
            )
            if settings.width <= 720:
                preview_width, preview_height = settings.width, settings.height
            else:
                preview_width, preview_height = 720, 1280
            make_preview(self.paths.final_mp4, self.paths.preview_mp4, width=preview_width, height=preview_height)
            self.state.complete(
                self._ckey("compose"),
                input_hash,
                outputs,
                duration_s=time.monotonic() - started,
                data={"final_sha256": file_sha256(self.paths.final_mp4)},
            )
            handle.artifact = self.paths.final_mp4
            handle.artifacts.extend(str(path) for path in outputs)
            handle.message = f"final.mp4 {settings.width}x{settings.height} {duration:.1f}s"
        self.stage_hashes["compose"] = input_hash

    def _stage_qa(self, project: ProjectSpec, cycle: int) -> QualityReport:
        from storyforge.qa.checks import run_qa

        key = f"qa_{cycle}"
        input_hash = hash_inputs("qa", self.stage_hashes.get("compose"), project.stable_hash())
        if self.state.is_fresh(key, input_hash):
            report = self.state.load_qa(cycle)
            self._skip("qa", f"cached QA ({'passed' if report.passed else 'failed'})", artifact=self.paths.qa_n(cycle))
        else:
            with self._stage("qa") as handle:
                started = time.monotonic()
                report = run_qa(
                    run_dir=self.paths.root,
                    project=project,
                    shot_results=self.shot_results,
                    shot_audio=self.shot_audio,
                    expected_duration_s=project.story.target_duration_s,
                )
                saved = self.state.save_qa(report, cycle)
                self.state.complete(key, input_hash, [saved], duration_s=time.monotonic() - started)
                blocking = report.blocking_issues()
                handle.artifact = saved
                handle.artifacts.append(str(saved))
                handle.message = f"QA {'passed' if report.passed else 'failed'}" + (
                    f": {', '.join(sorted({issue.code for issue in blocking}))}" if blocking else ""
                )
                handle.data = {"passed": report.passed, "blocking_issues": [issue.code for issue in blocking]}
        self.qa_report = report
        return report

    def _produce(self, project: ProjectSpec, cycle: int) -> tuple[ProjectSpec, QualityReport]:
        """narration -> render -> music -> sfx -> captions -> compose -> qa for one project version."""
        self.cycle = cycle
        timed, _ = self._stage_narration(project)
        self._stage_render(timed)
        starts = shot_starts(timed.scene)
        self._stage_music(timed, starts)
        self._stage_sfx(timed, starts)
        self._stage_captions(timed, starts)
        self._stage_compose(timed, starts)
        report = self._stage_qa(timed, cycle)
        return timed, report

    def _stage_qa_repair(self, project: ProjectSpec, report: QualityReport) -> tuple[ProjectSpec, QualityReport]:
        from storyforge.agents.repair import run_repair
        from storyforge.qa.repair_planner import apply_deterministic_fixes, invalidate_shot_cache, plan_qa_repair

        if report.passed:
            self._skip("qa_repair", "QA passed; no repair needed")
            return project, report
        with self._stage("qa_repair") as handle:
            cycle = 0
            notes: list[str] = []
            while not report.passed and cycle < MAX_QA_REPAIR_CYCLES:
                request = plan_qa_repair(report, project, cycle + 1)
                if request is None:
                    notes.append("no repairable QA issues")
                    break
                cycle += 1
                repair_index = self.critic_repairs + cycle
                key = f"qa_repair_{cycle}"
                repaired_path = self.paths.state_dir / f"qa_repaired_project_{cycle}.json"
                input_hash = hash_inputs("qa_repair", cycle, project.stable_hash(), report.stable_hash())
                self._emit(
                    "qa_repair",
                    StageStatus.PROGRESS,
                    stage_progress=(cycle - 1) / MAX_QA_REPAIR_CYCLES,
                    message=(
                        f"cycle {cycle}: {len(request.issues)} issues, shots "
                        f"{', '.join(request.target_shot_ids) or '-'}"
                    ),
                )
                if self.state.is_fresh(key, input_hash) and self.paths.repair_n(repair_index).exists():
                    project = self.state.load_project(repaired_path)
                    result, call, _ = self.state.load_repair(repair_index)
                    method = "cached"
                else:
                    fixed = apply_deterministic_fixes(project, request)
                    if fixed is not None:
                        project, result = fixed
                        call = None
                        method = "deterministic"
                        rerender = self._rerender_only_shots(request, result)
                        if rerender:
                            notes.append(f"cycle {cycle}: re-rendering unchanged shots {', '.join(rerender)}")
                    else:
                        project, result, call = run_repair(self.provider, project=project, request=request)
                        method = "llm"
                    # Every QA target gets a fresh render: a spec-preserving fix (or a repair that left a
                    # target unchanged) would otherwise get the defective cached clip back.
                    invalidate_shot_cache(self.paths.root, list(request.target_shot_ids))
                    self.state.save_repair(repair_index, result, call, request=request, source="qa")
                    self.state.save_project(repaired_path, project)
                    self.state.complete(key, input_hash, [repaired_path, self.paths.repair_n(repair_index)])
                if call is not None:
                    self.model_calls.append(call)
                    self._qa_repair_calls.append(call)
                self.repairs.append(result)
                self._qa_repair_results.append(result)
                self.qa_repairs = cycle
                notes.append(f"cycle {cycle} ({method}): changed {', '.join(result.changed_shot_ids) or 'no shots'}")
                self.alias = "qa_repair"
                self.alias_cycle = cycle
                try:
                    project, report = self._produce(project, cycle)
                finally:
                    self.alias = None
            if not report.passed:
                remaining = sorted({issue.code for issue in report.blocking_issues()})
                self.warnings.append(
                    f"QA still failing after {cycle} repair cycles: {', '.join(remaining) or report.summary}"
                )
            handle.message = "; ".join(notes) or "no repair cycles"
            handle.data = {"cycles": cycle, "qa_passed": report.passed}
        return project, report

    def _stage_production(self, planned: ProjectSpec) -> tuple[ProjectSpec, QualityReport]:
        """Narration through QA repair, skipped as a whole when a previous run already completed it."""
        assert self.renderer is not None and self.tts is not None
        input_hash = hash_inputs(
            "production",
            planned.stable_hash(),
            self._tts_signature(),
            self.renderer.name,
            self.renderer.version,
        )
        entry = self.state.entry("production")
        if (
            entry is not None
            and self.state.is_fresh("production", input_hash)
            and self.paths.final_mp4.exists()
            and entry.data.get("final_sha256") == file_sha256(self.paths.final_mp4)
        ):
            data = entry.data
            timed = self.state.load_project(self.paths.resolve(str(data["project"])))
            shot_audio = load_shot_audio_file(self.paths.resolve(str(data["shot_audio"])))
            self.shot_results = {
                shot_id: ShotRenderResult.model_validate(item) for shot_id, item in data["shot_results"].items()
            }
            report = QualityReport.model_validate(data["qa_report"])
            self.qa_report = report
            for item in data.get("qa_repair_calls", []):
                self.model_calls.append(ModelCallRecord.model_validate(item))
            for item in data.get("qa_repairs", []):
                self.repairs.append(RepairResult.model_validate(item))
            self.qa_repairs = int(data.get("qa_repair_count", 0))
            self.warnings.extend(str(item) for item in data.get("warnings", []))
            self._persist_timed(timed, shot_audio)
            self._finish_narration(timed, shot_audio)
            self.state.save_render_results(self.shot_results)
            artifacts = {
                "narration": self.paths.narration_dir,
                "render": self.paths.shots_dir,
                "music": self.paths.music_wav,
                "sfx": self.paths.sfx_wav,
                "captions": self.paths.captions_ass,
                "compose": self.paths.final_mp4,
                "qa": self.paths.qa_dir,
                "qa_repair": None,
            }
            for name, artifact in artifacts.items():
                self._skip(name, "cached (already complete)", artifact=artifact)
            return timed, report

        warnings_before = len(self.warnings)
        timed, report = self._produce(planned, 0)
        self.project = timed
        timed, report = self._stage_qa_repair(timed, report)
        timed_path = self._cycle_file("project_timed")
        audio_path = self._cycle_file("shot_audio")
        self.state.complete(
            "production",
            input_hash,
            [self.paths.final_mp4, self.paths.preview_mp4, timed_path, audio_path],
            data={
                "final_sha256": file_sha256(self.paths.final_mp4),
                "final_cycle": self.cycle,
                "project": self.paths.relative(timed_path),
                "shot_audio": self.paths.relative(audio_path),
                "shot_results": {
                    shot_id: result.model_dump(mode="json") for shot_id, result in self.shot_results.items()
                },
                "qa_report": report.model_dump(mode="json"),
                "qa_repair_calls": [call.model_dump(mode="json") for call in self._qa_repair_calls],
                "qa_repairs": [result.model_dump(mode="json") for result in self._qa_repair_results],
                "qa_repair_count": self.qa_repairs,
                "warnings": self.warnings[warnings_before:],
            },
        )
        return timed, report

    @staticmethod
    def _rerender_only_shots(request: RepairRequest, result: RepairResult) -> list[str]:
        """Targeted shots whose remedy is a fresh render of an unchanged spec."""
        from storyforge.qa import repair_planner

        rerender_codes = getattr(repair_planner, "RERENDER_CODES", frozenset())
        changed = set(result.changed_shot_ids)
        targets = set(request.target_shot_ids)
        shots = {
            shot_id
            for issue in request.issues
            if issue.code in rerender_codes
            for shot_id in issue.shot_ids
            if shot_id in targets and shot_id not in changed
        }
        return sorted(shots)

    # ------------------------------------------------------------------
    # Finalization
    # ------------------------------------------------------------------
    def _shot_cache_keys(self) -> dict[str, str]:
        return {shot_id: result.cache_key for shot_id, result in self.shot_results.items()}

    def _story_stage_summary(self) -> StoryStageSummary | None:
        """Storyteller facts for manifest.json and metrics.json (None when the run started from a spec)."""
        if self.story_summary is None:
            return None
        summary = dict(self.story_summary)
        if summary.get("has_twist") is None and self.project is not None:
            summary["has_twist"] = self.project.story.beats.has_twist
        return StoryStageSummary.model_validate(summary)

    def _write_reports(self, status: str, error: str | None = None) -> RunMetrics:
        project = self.project
        llm_provider = self.model_calls[0].provider if self.model_calls else self.config.llm_provider
        production_run = self.production_run(llm_provider)
        metrics = build_metrics(
            job_id=self.job_id,
            status=status,
            timer=self.timer,
            project=project,
            seed=project.seed if project is not None else self.options.seed,
            model=project.model if project is not None else self.config.model,
            model_calls=self.model_calls,
            shot_results=self.shot_results,
            tts_provider=self.tts_provider_name(),
            tts_narrator_voice=self.narrator_voice_info()[0],
            voice_pitch_semitones=self.narrator_voice_info()[1],
            tts_speed=round(self.tts.tts_speed(), 3) if self.tts is not None else None,
            music_source=self.music_source,
            critic_repair_count=self.critic_repairs,
            qa_repair_count=self.qa_repairs,
            qa_report=self.qa_report,
            final_path=self.paths.final_mp4,
            llm_provider=llm_provider,
            production_run=production_run,
            story_summary=self._story_stage_summary(),
        )
        write_metrics(metrics, self.paths.metrics_json)
        self.timer.save(self.paths.state_dir / "timings.json")
        renderer = self.renderer
        voices = ", ".join(f"{role}={voice}" for role, voice in self.tts_voices.items()) or None
        manifest = build_manifest(
            paths=self.paths,
            job_id=self.job_id,
            created_at=self.state.checkpoint.created_at,
            updated_at=utc_now(),
            prompt=project.prompt if project is not None else (self.options.prompt or ""),
            seed=project.seed if project is not None else self.options.seed,
            duration_s=project.story.target_duration_s if project is not None else self.options.duration_s,
            quality=project.render.quality.value if project is not None else self.options.quality.value,
            model=project.model if project is not None else self.config.model,
            llm_provider=llm_provider,
            renderer_name=renderer.name if renderer is not None else self.options.renderer,
            renderer_version=renderer.version if renderer is not None else "unknown",
            tts_provider=self.tts_provider_name(),
            tts_voice=voices,
            tts_narrator_voice=self.narrator_voice_info()[0],
            voice_pitch_semitones=self.narrator_voice_info()[1],
            tts_speed=round(self.tts.tts_speed(), 3) if self.tts is not None else None,
            music_source=self.music_source,
            status="succeeded"
            if status in ("succeeded", "planned")
            else ("failed" if status == "failed" else "running"),
            stages=list(self.stage_records.values()),
            model_calls=self.model_calls,
            shot_cache_keys=self._shot_cache_keys(),
            shot_ids=[shot.id for shot in project.scene.shots] if project is not None else [],
            tool_versions=self.tool_versions,
            repairs=self.repairs,
            error=error,
            render_settings=project.render if project is not None else self.options.render_settings(),
            production_run=production_run,
            story=self._story_stage_summary(),
        )
        write_manifest(manifest, self.paths.manifest_json)
        self.state.save_model_calls(self.model_calls)
        return metrics

    def _finalize(self, status: str) -> RunMetrics:
        with self._stage("finalize") as handle:
            metrics = self._write_reports(status)
            handle.artifacts.extend([str(self.paths.manifest_json), str(self.paths.metrics_json)])
            handle.artifact = self.paths.final_mp4 if self.paths.final_mp4.exists() else self.paths.spec_json
            handle.message = f"{status}: tts={self.tts_provider_name()}"
            handle.data = {
                "status": status,
                "final": str(self.paths.final_mp4) if self.paths.final_mp4.exists() else None,
                "preview": str(self.paths.preview_mp4) if self.paths.preview_mp4.exists() else None,
                "qa_passed": self.qa_report.passed if self.qa_report is not None else None,
                "tts_provider": self.tts_provider_name(),
                "tts_voices": dict(self.tts_voices),
                "warnings": list(self.warnings),
            }
        return metrics

    def _outcome(self, success: bool, metrics: RunMetrics | None, error: str | None = None) -> RunOutcome:
        return RunOutcome(
            success=success,
            job_id=self.job_id,
            output_dir=self.paths.root,
            command=self.options.command,
            paths=self.paths.artifact_map(),
            metrics=metrics,
            qa=qa_summary(self.qa_report),
            error=error,
            failed_stage=self.current_stage if not success else None,
            tts_provider=self.tts_provider_name(),
            tts_voices=dict(self.tts_voices),
            warnings=list(self.warnings),
        )

    def _fail(self, error: BaseException) -> RunOutcome:
        message = friendly_error(error)
        failed_stage = self.current_stage
        if id(error) not in self._reported_errors:
            self._reported_errors.add(id(error))
            self._emit(failed_stage, StageStatus.FAILED, message=f"{failed_stage} failed", error=message)
        metrics: RunMetrics | None = None
        try:
            metrics = self._write_reports("failed", error=message)
        except Exception as report_error:
            self.warnings.append(f"could not write failure reports: {friendly_error(report_error)}")
        if failed_stage != "finalize":
            self.emitter.emit(
                "finalize",
                StageStatus.FAILED,
                message=f"run failed during {failed_stage}",
                error=message,
                data={"status": "failed", "failed_stage": failed_stage},
            )
        outcome = self._outcome(False, metrics, message)
        outcome.failed_stage = failed_stage
        return outcome

    def _persist_options(self) -> None:
        atomic_write_json(self.paths.options_json, self.options.to_dict())

    # ------------------------------------------------------------------
    # Entry points
    # ------------------------------------------------------------------
    def _story_to_reviewed(self) -> ProjectSpec:
        draft = self._stage_storyteller()
        story = self._stage_writer(draft)
        planned = self._stage_director(story)
        return self._stage_review(planned)

    def _load_spec_project(self) -> ProjectSpec:
        source = self.options.spec_path or self.paths.spec_json
        source = Path(source)
        if not source.exists():
            raise PipelineError(
                f"spec not found: {source}. Pass --spec path/to/spec.json or an --output directory containing spec.json"
            )
        try:
            project = ProjectSpec.model_validate_json(source.read_text(encoding="utf-8"))
        except ValueError as error:
            raise PipelineError(f"invalid spec {source.name}: {friendly_error(error)[:1500]}") from error
        payload = project.model_dump(mode="json")
        payload["job_id"] = self.job_id
        payload["render"] = self.options.render_settings().model_dump(mode="json")
        return ProjectSpec.model_validate(payload)

    def run(self) -> RunOutcome:
        # Provider retries (timeouts, rate limits) would otherwise only reach stderr, which the web UI shows
        # after the job ends. Forward them as progress events so a stalled stage explains itself live.
        handler = _ProviderNoticeHandler(self)
        provider_logger = logging.getLogger("storyforge.providers")
        provider_logger.addHandler(handler)
        try:
            return self._run()
        finally:
            provider_logger.removeHandler(handler)

    def _run(self) -> RunOutcome:
        self._persist_options()
        command = self.options.command
        try:
            from_spec = command == "render" or self.options.spec_path is not None
            if not from_spec and not self.options.prompt:
                raise PipelineError("--prompt is required (or pass --spec to render an existing spec)")
            self._stage_setup(need_llm=not from_spec)
            if from_spec:
                self.current_stage = "plan"
                reviewed = self._load_spec_project()
                for name in ("storyteller", "writer", "director", "critic", "repair"):
                    self._skip(name, "using existing spec")
            else:
                reviewed = self._story_to_reviewed()
            planned = self._stage_plan(reviewed)
            self.project = planned
            if command == "plan":
                timed, _ = self._stage_narration(planned)
                self.project = timed
                metrics = self._finalize("planned")
                return self._outcome(True, metrics)
            final_project, report = self._stage_production(planned)
            self.project = final_project
            missing = [shot.id for shot in final_project.scene.shots if shot.id not in self.shot_results]
            if missing:
                raise PipelineError(f"shots missing from the final render: {', '.join(missing)}")
            if not self.paths.final_mp4.exists():
                raise PipelineError("final.mp4 was not produced")
            critical = [issue for issue in report.issues if issue.severity == Severity.CRITICAL]
            if critical:
                raise PipelineError(
                    "QA found critical problems with the final video: "
                    + "; ".join(f"{issue.code}: {issue.message}" for issue in critical)[:1500]
                )
            metrics = self._finalize("succeeded")
            return self._outcome(True, metrics)
        except Exception as error:
            return self._fail(error)
        except KeyboardInterrupt:
            self._fail(PipelineError("interrupted by user; run `storyforge resume` to continue"))
            raise


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------


def run_generate(options: GenerateOptions) -> RunOutcome:
    """Prompt (or --spec) to final.mp4 in one invocation."""
    if options.spec_path is not None and options.command == "generate":
        options.command = "render"
    return Pipeline(options).run()


def run_plan(options: GenerateOptions) -> RunOutcome:
    """Writer, director, review and narration timing: produces spec.json/storyboard.json/script.txt."""
    options.command = "plan"
    return Pipeline(options).run()


def run_render(options: GenerateOptions) -> RunOutcome:
    """Render an existing spec (``--spec`` or ``<output>/spec.json``) through to final.mp4."""
    options.command = "render"
    return Pipeline(options).run()


def load_saved_options(output_dir: Path) -> GenerateOptions:
    paths = RunPaths(output_dir, create=False)
    if not paths.options_json.exists():
        raise PipelineError(f"nothing to resume: {paths.options_json} does not exist")
    data = read_json(paths.options_json)
    options = GenerateOptions.from_dict(data)
    options.output_dir = paths.root
    return options


def run_resume(
    output_dir: Path,
    json_events: bool = False,
    *,
    event_stream: TextIO | None = None,
    human_stream: TextIO | None = None,
) -> RunOutcome:
    """Continue a previous run, skipping every stage whose checkpoint is still valid."""
    options = load_saved_options(Path(output_dir))
    options.resume = True
    options.force = False
    options.json_events = json_events
    options.event_stream = event_stream
    options.human_stream = human_stream
    return Pipeline(options).run()


def _rebuild_render_results(state: RunState, project: ProjectSpec) -> dict[str, ShotRenderResult]:
    paths = state.paths
    if paths.render_results_json.exists():
        return state.load_render_results()
    results: dict[str, ShotRenderResult] = {}
    for shot in project.scene.shots:
        stamp = paths.shot_cache(shot.id)
        if stamp.exists():
            results[shot.id] = ShotRenderResult.model_validate_json(stamp.read_text(encoding="utf-8"))
    return results


def run_evaluate(output_dir: Path) -> RunOutcome:
    """Re-run automated QA on an existing run directory and persist the report under qa/."""
    from storyforge.qa.checks import run_qa

    paths = RunPaths(output_dir, create=False)
    if not paths.root.exists():
        raise PipelineError(f"run directory not found: {paths.root}")
    state = RunState.open(paths)
    source = paths.project_json if paths.project_json.exists() else paths.spec_json
    if not source.exists():
        raise PipelineError(f"no spec.json in {paths.root}; run generate or plan first")
    project = state.load_project(source)
    shot_results = _rebuild_render_results(state, project)
    shot_audio = state.load_shot_audio() if paths.shot_audio_json.exists() else {}
    report = run_qa(
        run_dir=paths.root,
        project=project,
        shot_results=shot_results,
        shot_audio=shot_audio,
        expected_duration_s=project.story.target_duration_s,
    )
    atomic_write_json(paths.qa_dir / "evaluate.json", report)
    metrics: RunMetrics | None = None
    if paths.metrics_json.exists():
        try:
            metrics = RunMetrics.model_validate_json(paths.metrics_json.read_text(encoding="utf-8"))
        except ValueError:
            metrics = None
    return RunOutcome(
        success=report.passed,
        job_id=state.job_id,
        output_dir=paths.root,
        command="evaluate",
        paths={**paths.artifact_map(), "evaluation": str(paths.qa_dir / "evaluate.json")},
        metrics=metrics,
        qa=qa_summary(report),
        error=None if report.passed else (report.summary or "QA failed"),
    )


def inspect_run(output_dir: Path) -> dict[str, Any]:
    """Summary of a run directory for ``storyforge inspect`` and the web API."""
    paths = RunPaths(output_dir, create=False)
    if not paths.root.exists():
        raise PipelineError(f"run directory not found: {paths.root}")
    summary: dict[str, Any] = {"output_dir": str(paths.root), "artifacts": {}}
    for name, location in paths.artifact_map().items():
        summary["artifacts"][name] = {"path": location, "exists": Path(location).exists()}
    for key, path in (("manifest", paths.manifest_json), ("metrics", paths.metrics_json)):
        if path.exists():
            try:
                summary[key] = read_json(path)
            except (ValueError, OSError):
                summary[key] = None
    if paths.checkpoint_json.exists():
        try:
            checkpoint = read_json(paths.checkpoint_json)
            summary["job_id"] = checkpoint.get("job_id")
            summary["completed_stages"] = sorted(checkpoint.get("stages", {}).keys())
        except (ValueError, OSError):
            summary["completed_stages"] = []
    if paths.spec_json.exists():
        try:
            project = ProjectSpec.model_validate_json(paths.spec_json.read_text(encoding="utf-8"))
            summary["story"] = {
                "title": project.story.title,
                "logline": project.story.logline,
                "mood": project.story.mood.value,
                "characters": [character.name for character in project.story.characters],
                "shots": len(project.scene.shots),
                "duration_s": project.scene.total_duration(),
                "resolution": f"{project.render.width}x{project.render.height}",
            }
        except ValueError:
            summary["story"] = None
    return json.loads(json.dumps(summary, default=str))
