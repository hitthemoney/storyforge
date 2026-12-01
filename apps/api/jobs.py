"""FIFO job queue with a single background worker that runs the real StoryForge CLI.

Exactly one render runs at a time. The worker launches the CLI with an argv list
(never a shell), reads its NDJSON event stream line by line, persists every event
and keeps the job row's status, progress, stage and shot fields up to date.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from apps.api.db import JobDatabase, JobRow, utc_timestamp
from storyforge.credentials import CredentialError, load_hopscotch_key, project_root, register_secret, sanitize
from storyforge.events import PIPELINE_STAGES, Event

CLI_ENV_VAR = "STORYFORGE_WEB_CLI"
ROOT_ENV_VAR = "STORYFORGE_WEB_ROOT"
DIST_ENV_VAR = "STORYFORGE_WEB_DIST"
STDERR_TAIL_LINES = 40
MAX_EVENT_LINE_BYTES = 1_000_000
TERMINAL_EVENT_STATUSES = frozenset({"completed", "skipped", "failed"})


def default_cli_prefix() -> list[str]:
    return [sys.executable, "-m", "storyforge"]


def cli_prefix_from_env() -> list[str]:
    raw = os.environ.get(CLI_ENV_VAR, "").strip()
    if not raw:
        return default_cli_prefix()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"{CLI_ENV_VAR} must be a JSON array of strings") from error
    if not isinstance(parsed, list) or not parsed or not all(isinstance(item, str) and item for item in parsed):
        raise ValueError(f"{CLI_ENV_VAR} must be a non-empty JSON array of strings")
    return list(parsed)


@dataclass(frozen=True)
class WebSettings:
    data_root: Path
    cli_prefix: list[str]
    project_root: Path
    web_dist: Path
    allowed_origins: list[str] = field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ]
    )
    # One generation at a time: a new job is refused (409) while another is queued or running.
    single_active_job: bool = True

    @property
    def database_path(self) -> Path:
        return self.data_root / "jobs.sqlite3"

    def job_dir(self, job_id: str) -> Path:
        return self.data_root / job_id

    @classmethod
    def from_env(cls) -> WebSettings:
        root = project_root()
        data_root = Path(os.environ.get(ROOT_ENV_VAR, "").strip() or root / "runs" / "web")
        web_dist = Path(os.environ.get(DIST_ENV_VAR, "").strip() or root / "apps" / "web" / "dist")
        return cls(
            data_root=data_root.resolve(),
            cli_prefix=cli_prefix_from_env(),
            project_root=root,
            web_dist=web_dist.resolve(),
        )


def build_command(prefix: list[str], job: JobRow) -> list[str]:
    """Build the CLI argv for a job. Values use ``--flag=value`` so a prompt can never look like an option."""
    output_dir = str(Path(job.output_dir))
    if job.action == "resume":
        return [*prefix, "resume", "--output", output_dir, "--json-events"]
    command = [
        *prefix,
        "generate",
        f"--prompt={job.prompt}",
        "--duration",
        f"{job.duration:g}",
        "--seed",
        str(job.seed),
        "--quality",
        job.quality,
        "--output",
        output_dir,
        "--json-events",
    ]
    options = job.render_options or {}
    if options.get("native_res"):
        command.append("--native-res")
    if options.get("half_fps"):
        command.append("--half-fps")
    if options.get("motion_blur") is False:
        command.append("--no-motion-blur")
    music = options.get("music")
    if isinstance(music, str) and music not in ("", "auto"):
        command.extend(["--music", music_argument(music)])
    samples = options.get("samples")
    if isinstance(samples, int) and not isinstance(samples, bool) and 1 <= samples <= 256:
        command.extend(["--samples", str(samples)])
    if job.model:
        command.append(f"--model={job.model}")
    if job.mood:
        command.extend(["--mood", job.mood])
    if job.action == "retry":
        command.append("--force")
    return command


def parse_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def apply_stage_event(stages: dict[str, dict[str, Any]], event: dict[str, Any]) -> None:
    """Fold one pipeline event into the per-stage status table (status, start, finish, duration)."""
    stage = event.get("stage")
    status = event.get("status")
    if not isinstance(stage, str) or not isinstance(status, str):
        return
    timestamp = event.get("timestamp") if isinstance(event.get("timestamp"), str) else utc_timestamp()
    entry = stages.setdefault(stage, {"name": stage, "status": "pending", "started_at": None})
    if status in ("started", "progress"):
        if entry.get("status") in TERMINAL_EVENT_STATUSES or entry.get("started_at") is None:
            entry["started_at"] = timestamp
            entry["finished_at"] = None
            entry["duration_s"] = None
        entry["status"] = "running"
    elif status in TERMINAL_EVENT_STATUSES:
        entry["status"] = status
        entry["finished_at"] = timestamp
        started = parse_timestamp(entry.get("started_at")) or parse_timestamp(timestamp)
        finished = parse_timestamp(timestamp)
        if started is not None and finished is not None:
            entry["duration_s"] = round(max(0.0, (finished - started).total_seconds()), 3)
    message = event.get("message")
    if isinstance(message, str) and message:
        entry["message"] = message[:300]


def ordered_stages(stages: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    known = [stages[name] for name in PIPELINE_STAGES if name in stages]
    extra = [entry for name, entry in stages.items() if name not in PIPELINE_STAGES]
    return known + extra


def register_hopscotch_secret() -> bool:
    """Register the key with the sanitizer (so it is scrubbed from any stored text). Returns presence only."""
    try:
        secret = load_hopscotch_key()
    except CredentialError:
        return False
    register_secret(secret.reveal())
    return True


class JobManager:
    """Owns the FIFO queue and the single worker thread."""

    def __init__(self, database: JobDatabase, settings: WebSettings) -> None:
        self.database = database
        self.settings = settings
        self._queue: deque[str] = deque()
        self._condition = threading.Condition()
        self._stopping = False
        self._worker: threading.Thread | None = None
        self._active_job_id: str | None = None
        self._active_process: subprocess.Popen[str] | None = None
        self._cancel_requested: set[str] = set()

    # -------------------------------------------------------------- lifecycle

    def start(self) -> None:
        self.database.mark_running_as_interrupted()
        with self._condition:
            for job_id in self.database.queued_job_ids():
                if job_id not in self._queue:
                    self._queue.append(job_id)
            self._stopping = False
        self._worker = threading.Thread(target=self._run_worker, name="storyforge-web-worker", daemon=True)
        self._worker.start()

    def stop(self, timeout_s: float = 10.0) -> None:
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
        process = self._active_process
        if process is not None and process.poll() is None:
            self._terminate(process)
        if self._worker is not None:
            self._worker.join(timeout=timeout_s)
            self._worker = None

    # ------------------------------------------------------------------ queue

    def enqueue(self, job_id: str) -> None:
        with self._condition:
            if job_id not in self._queue:
                self._queue.append(job_id)
            self._condition.notify_all()

    @property
    def active_job_id(self) -> str | None:
        return self._active_job_id

    def queue_length(self) -> int:
        with self._condition:
            return len(self._queue)

    def queue_position(self, job_id: str) -> int | None:
        with self._condition:
            try:
                return list(self._queue).index(job_id) + 1
            except ValueError:
                return None

    def cancel(self, job_id: str) -> bool:
        """Cancel a queued job or terminate the running one. Returns False if the job is not active."""
        with self._condition:
            if job_id in self._queue:
                self._queue.remove(job_id)
                self.database.update_job(job_id, status="cancelled", finished_at=utc_timestamp(), message="Cancelled")
                return True
        if self._active_job_id == job_id and self._active_process is not None:
            self._cancel_requested.add(job_id)
            self._terminate(self._active_process)
            return True
        return False

    @staticmethod
    def _terminate(process: subprocess.Popen[str]) -> None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                process.kill()

    # ----------------------------------------------------------------- worker

    def _next_job(self) -> str | None:
        with self._condition:
            while not self._queue and not self._stopping:
                self._condition.wait(timeout=1.0)
            if self._stopping:
                return None
            return self._queue.popleft()

    def _run_worker(self) -> None:
        while True:
            job_id = self._next_job()
            if job_id is None:
                return
            job = self.database.get_job(job_id)
            if job is None or job.status != "queued":
                continue
            try:
                self._execute(job)
            except Exception as error:  # the worker must survive any single job failure
                self._finish(job, status="failed", error=f"Web worker error: {sanitize(error)}", exit_code=None)
            finally:
                self._active_job_id = None
                self._active_process = None

    def _record(self, job: JobRow, payload: dict[str, Any]) -> None:
        self.database.add_event(job.id, job.attempt, payload)

    def _web_event(self, job: JobRow, stage: str, status: str, message: str, **extra: Any) -> dict[str, Any]:
        latest = self.database.get_job(job.id)
        progress = latest.progress if latest is not None else 0.0
        event = Event(
            job_id=job.id,
            stage=stage,
            status=status,  # type: ignore[arg-type]
            progress=1.0 if status == "completed" else progress,
            message=sanitize(message),
            error=sanitize(extra.pop("error")) if extra.get("error") else None,
            data={"source": "web", "attempt": job.attempt, "action": job.action, **extra},
        )
        return event.model_dump(mode="json")

    def _execute(self, job: JobRow) -> None:
        self._active_job_id = job.id
        output_dir = Path(job.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        command = build_command(self.settings.cli_prefix, job)
        started_at = utc_timestamp()
        stages: dict[str, dict[str, Any]] = {} if job.action != "resume" else dict(job.stages)
        self.database.update_job(
            job.id,
            status="running",
            started_at=started_at,
            finished_at=None,
            error=None,
            exit_code=None,
            message=f"Starting {job.action}",
            stages_json=json.dumps(stages),
            progress=0.0 if job.action != "resume" else job.progress,
        )
        self._record(job, self._web_event(job, "job", "started", f"Attempt {job.attempt}: {job.action} started"))

        environment = dict(os.environ)
        environment["PYTHONUNBUFFERED"] = "1"
        environment["STORYFORGE_WEB_JOB_ID"] = job.id
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                cwd=str(self.settings.project_root),
                env=environment,
                start_new_session=True,
            )
        except OSError as error:
            self._finish(
                job, status="failed", error=f"Could not start the StoryForge CLI: {sanitize(error)}", exit_code=None
            )
            return
        self._active_process = process

        stderr_tail: deque[str] = deque(maxlen=STDERR_TAIL_LINES)
        stderr_thread = threading.Thread(
            target=self._drain_stderr, args=(process, stderr_tail), name=f"stderr-{job.id}", daemon=True
        )
        stderr_thread.start()

        last_failure: str | None = None
        saw_final_completion = False
        assert process.stdout is not None
        for raw_line in process.stdout:
            event = self._parse_event_line(raw_line)
            if event is None:
                if raw_line.strip():
                    stderr_tail.append(sanitize(raw_line.rstrip())[:500])
                continue
            self._record(job, event)
            apply_stage_event(stages, event)
            if event.get("status") == "failed" and event.get("error"):
                last_failure = str(event["error"])
            if event.get("stage") == "finalize" and event.get("status") == "completed":
                saw_final_completion = True
            self._apply_progress(job, event, stages)
        exit_code = process.wait()
        stderr_thread.join(timeout=5)
        tail_text = "\n".join(stderr_tail)
        self.database.update_job(job.id, stderr_tail=tail_text, stages_json=json.dumps(stages))

        if job.id in self._cancel_requested:
            self._cancel_requested.discard(job.id)
            self._finish(job, status="cancelled", error="Cancelled by user. Resume to continue.", exit_code=exit_code)
            return
        if self._stopping:
            self._finish(
                job,
                status="interrupted",
                error="The server stopped during this job. Resume to continue.",
                exit_code=exit_code,
            )
            return
        final_exists = (output_dir / "final.mp4").is_file()
        if exit_code == 0 and (final_exists or saw_final_completion):
            self._finish(job, status="succeeded", error=None, exit_code=exit_code)
            return
        if last_failure:
            error_text = last_failure
        elif exit_code == 0:
            error_text = "The CLI exited without producing final.mp4."
        else:
            last_lines = [line for line in stderr_tail if line.strip()][-6:]
            detail = " | ".join(last_lines) if last_lines else "no error output"
            error_text = f"StoryForge exited with code {exit_code}: {detail}"
        self._finish(job, status="failed", error=error_text[-1500:], exit_code=exit_code)

    @staticmethod
    def _drain_stderr(process: subprocess.Popen[str], tail: deque[str]) -> None:
        if process.stderr is None:
            return
        for line in process.stderr:
            stripped = line.rstrip()
            if stripped:
                tail.append(sanitize(stripped)[:500])

    @staticmethod
    def _parse_event_line(raw_line: str) -> dict[str, Any] | None:
        line = raw_line.strip()
        if not line.startswith("{") or len(line) > MAX_EVENT_LINE_BYTES:
            return None
        try:
            event = Event.model_validate_json(sanitize(line))
        except ValidationError:
            try:
                loose = json.loads(sanitize(line))
            except json.JSONDecodeError:
                return None
            if not isinstance(loose, dict) or not isinstance(loose.get("stage"), str):
                return None
            if not isinstance(loose.get("status"), str):
                return None
            return loose
        return event.model_dump(mode="json")

    def _apply_progress(self, job: JobRow, event: dict[str, Any], stages: dict[str, dict[str, Any]]) -> None:
        updates: dict[str, Any] = {"stages_json": json.dumps(stages)}
        progress = event.get("progress")
        if isinstance(progress, int | float):
            updates["progress"] = max(0.0, min(1.0, float(progress)))
        if isinstance(event.get("stage"), str):
            updates["stage"] = event["stage"]
        message = event.get("message")
        if isinstance(message, str) and message:
            updates["message"] = message[:300]
        if isinstance(event.get("current_shot"), str):
            updates["current_shot"] = event["current_shot"]
        if isinstance(event.get("shot_index"), int):
            updates["shot_index"] = event["shot_index"]
        if isinstance(event.get("total_shots"), int):
            updates["total_shots"] = event["total_shots"]
        self.database.update_job(job.id, **updates)

    def _finish(self, job: JobRow, *, status: str, error: str | None, exit_code: int | None) -> None:
        clean_error = sanitize(error) if error else None
        message = {
            "succeeded": "Job finished",
            "failed": "Job failed",
            "cancelled": "Job cancelled",
            "interrupted": "Job interrupted",
        }.get(status, status)
        event_status = "completed" if status == "succeeded" else "failed"
        # Store the terminal event before flipping the status so SSE readers always see it before "end".
        self._record(
            job,
            self._web_event(
                job, "job", event_status, message, error=clean_error, job_status=status, exit_code=exit_code
            ),
        )
        updates: dict[str, Any] = {
            "status": status,
            "finished_at": utc_timestamp(),
            "error": clean_error,
            "exit_code": exit_code,
            "current_shot": None,
        }
        if status == "succeeded":
            updates["progress"] = 1.0
            updates["message"] = "Story complete"
        self.database.update_job(job.id, **updates)


def music_argument(choice: str) -> str:
    """Map a web music choice to a ``--music`` value. Track names may only refer to files in assets/music."""
    from storyforge.audio.music_track import MUSIC_DIR_NAME, PROCEDURAL, SILENT

    if choice in (PROCEDURAL, SILENT):
        return choice
    name = Path(choice).name
    if name != choice or name.startswith("."):
        raise ValueError("music must be a file name inside assets/music")
    return str(project_root() / MUSIC_DIR_NAME / name)
