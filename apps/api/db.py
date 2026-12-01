"""SQLite persistence for web jobs and their pipeline events.

A single connection guarded by a lock is shared by the request handlers and the
background worker. WAL mode keeps readers (SSE streams) from blocking the writer.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

TERMINAL_STATUSES: frozenset[str] = frozenset({"succeeded", "failed", "interrupted", "cancelled"})
ACTIVE_STATUSES: frozenset[str] = frozenset({"queued", "running"})

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    status TEXT NOT NULL,
    action TEXT NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 1,
    prompt TEXT NOT NULL,
    duration REAL NOT NULL,
    mood TEXT,
    seed INTEGER NOT NULL,
    model TEXT,
    quality TEXT NOT NULL,
    output_dir TEXT NOT NULL,
    progress REAL NOT NULL DEFAULT 0,
    stage TEXT,
    message TEXT NOT NULL DEFAULT '',
    current_shot TEXT,
    shot_index INTEGER,
    total_shots INTEGER,
    error TEXT,
    exit_code INTEGER,
    stderr_tail TEXT NOT NULL DEFAULT '',
    stages_json TEXT NOT NULL DEFAULT '{}',
    queued_seq INTEGER NOT NULL DEFAULT 0,
    render_options TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    attempt INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_job_seq ON events(job_id, seq);
"""


def utc_timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass
class JobRow:
    id: str
    created_at: str
    updated_at: str
    started_at: str | None
    finished_at: str | None
    status: str
    action: str
    attempt: int
    prompt: str
    duration: float
    mood: str | None
    seed: int
    model: str | None
    quality: str
    output_dir: str
    progress: float
    stage: str | None
    message: str
    current_shot: str | None
    shot_index: int | None
    total_shots: int | None
    error: str | None
    exit_code: int | None
    stderr_tail: str
    stages: dict[str, dict[str, Any]] = field(default_factory=dict)
    queued_seq: int = 0
    # Render-speed flags: native_res, half_fps, motion_blur (bool) and samples (int | None).
    render_options: dict[str, Any] = field(default_factory=dict)

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    @property
    def is_active(self) -> bool:
        return self.status in ACTIVE_STATUSES


@dataclass(frozen=True)
class EventRow:
    seq: int
    job_id: str
    attempt: int
    created_at: str
    payload: dict[str, Any]


_JOB_COLUMNS = (
    "id, created_at, updated_at, started_at, finished_at, status, action, attempt, prompt, duration, mood, "
    "seed, model, quality, output_dir, progress, stage, message, current_shot, shot_index, total_shots, "
    "error, exit_code, stderr_tail, stages_json, queued_seq, render_options"
)

_UPDATABLE_COLUMNS: frozenset[str] = frozenset(
    {
        "started_at",
        "finished_at",
        "status",
        "action",
        "attempt",
        "progress",
        "stage",
        "message",
        "current_shot",
        "shot_index",
        "total_shots",
        "error",
        "exit_code",
        "stderr_tail",
        "stages_json",
        "queued_seq",
    }
)


def _row_to_job(row: sqlite3.Row) -> JobRow:
    try:
        stages = json.loads(row["stages_json"] or "{}")
    except json.JSONDecodeError:
        stages = {}
    try:
        render_options = json.loads(row["render_options"] or "{}")
    except json.JSONDecodeError:
        render_options = {}
    return JobRow(
        id=row["id"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        status=row["status"],
        action=row["action"],
        attempt=int(row["attempt"]),
        prompt=row["prompt"],
        duration=float(row["duration"]),
        mood=row["mood"],
        seed=int(row["seed"]),
        model=row["model"],
        quality=row["quality"],
        output_dir=row["output_dir"],
        progress=float(row["progress"]),
        stage=row["stage"],
        message=row["message"] or "",
        current_shot=row["current_shot"],
        shot_index=row["shot_index"],
        total_shots=row["total_shots"],
        error=row["error"],
        exit_code=row["exit_code"],
        stderr_tail=row["stderr_tail"] or "",
        stages=stages if isinstance(stages, dict) else {},
        queued_seq=int(row["queued_seq"]),
        render_options=render_options if isinstance(render_options, dict) else {},
    )


class JobDatabase:
    """Thread-safe wrapper around the jobs SQLite database."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._connection.row_factory = sqlite3.Row
        with self._lock:
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA foreign_keys=ON")
            self._connection.executescript(_SCHEMA)
            columns = {row["name"] for row in self._connection.execute("PRAGMA table_info(jobs)").fetchall()}
            if "render_options" not in columns:
                # Databases created before the render-speed options existed.
                self._connection.execute("ALTER TABLE jobs ADD COLUMN render_options TEXT NOT NULL DEFAULT '{}'")

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                yield self._connection
            except BaseException:
                self._connection.execute("ROLLBACK")
                raise
            self._connection.execute("COMMIT")

    # ------------------------------------------------------------------ jobs

    def create_job(
        self,
        *,
        job_id: str,
        prompt: str,
        duration: float,
        mood: str | None,
        seed: int,
        model: str | None,
        quality: str,
        output_dir: Path,
        render_options: dict[str, Any] | None = None,
    ) -> JobRow:
        now = utc_timestamp()
        options_json = json.dumps(render_options or {}, sort_keys=True)
        with self._transaction() as connection:
            next_seq = self._next_queue_seq(connection)
            connection.execute(
                "INSERT INTO jobs (id, created_at, updated_at, status, action, attempt, prompt, duration, mood, "
                "seed, model, quality, output_dir, queued_seq, render_options) VALUES (?, ?, ?, 'queued', "
                "'generate', 1, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    job_id,
                    now,
                    now,
                    prompt,
                    duration,
                    mood,
                    seed,
                    model,
                    quality,
                    str(output_dir),
                    next_seq,
                    options_json,
                ),
            )
        job = self.get_job(job_id)
        if job is None:
            raise RuntimeError(f"job {job_id} was not persisted")
        return job

    @staticmethod
    def _next_queue_seq(connection: sqlite3.Connection) -> int:
        row = connection.execute("SELECT COALESCE(MAX(queued_seq), 0) + 1 AS next FROM jobs").fetchone()
        return int(row["next"])

    def get_job(self, job_id: str) -> JobRow | None:
        with self._lock:
            row = self._connection.execute(f"SELECT {_JOB_COLUMNS} FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return _row_to_job(row) if row is not None else None

    def list_jobs(self, limit: int = 50) -> list[JobRow]:
        with self._lock:
            rows = self._connection.execute(
                f"SELECT {_JOB_COLUMNS} FROM jobs ORDER BY created_at DESC, id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [_row_to_job(row) for row in rows]

    def queued_job_ids(self) -> list[str]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT id FROM jobs WHERE status = 'queued' ORDER BY queued_seq ASC, created_at ASC"
            ).fetchall()
        return [row["id"] for row in rows]

    def update_job(self, job_id: str, **values: Any) -> None:
        unknown = set(values) - _UPDATABLE_COLUMNS
        if unknown:
            raise ValueError(f"cannot update job columns {sorted(unknown)}")
        if not values:
            return
        assignments = ", ".join(f"{column} = ?" for column in values)
        parameters = [*values.values(), utc_timestamp(), job_id]
        with self._transaction() as connection:
            connection.execute(f"UPDATE jobs SET {assignments}, updated_at = ? WHERE id = ?", parameters)

    def requeue_job(self, job_id: str, *, action: str, new_attempt: bool) -> JobRow | None:
        """Atomically move a terminal job back to the queue. Returns None if it is still active."""
        with self._transaction() as connection:
            row = connection.execute("SELECT status, attempt FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None or row["status"] in ACTIVE_STATUSES:
                return None
            attempt = int(row["attempt"]) + 1 if new_attempt else int(row["attempt"])
            connection.execute(
                "UPDATE jobs SET status = 'queued', action = ?, attempt = ?, queued_seq = ?, error = NULL, "
                "exit_code = NULL, finished_at = NULL, started_at = NULL, stderr_tail = '', message = '', "
                "current_shot = NULL, updated_at = ? WHERE id = ?",
                (action, attempt, self._next_queue_seq(connection), utc_timestamp(), job_id),
            )
        return self.get_job(job_id)

    def mark_running_as_interrupted(self) -> list[str]:
        """Called on startup: any job left running by a dead server becomes resumable."""
        with self._transaction() as connection:
            rows = connection.execute("SELECT id FROM jobs WHERE status = 'running'").fetchall()
            job_ids = [row["id"] for row in rows]
            if job_ids:
                connection.execute(
                    "UPDATE jobs SET status = 'interrupted', finished_at = ?, updated_at = ?, "
                    "error = COALESCE(error, 'The server stopped while this job was running. Resume to continue.') "
                    "WHERE status = 'running'",
                    (utc_timestamp(), utc_timestamp()),
                )
        return job_ids

    def count_by_status(self) -> dict[str, int]:
        with self._lock:
            rows = self._connection.execute("SELECT status, COUNT(*) AS total FROM jobs GROUP BY status").fetchall()
        return {row["status"]: int(row["total"]) for row in rows}

    # ---------------------------------------------------------------- events

    def add_event(self, job_id: str, attempt: int, payload: dict[str, Any]) -> int:
        encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        with self._transaction() as connection:
            cursor = connection.execute(
                "INSERT INTO events (job_id, attempt, created_at, payload) VALUES (?, ?, ?, ?)",
                (job_id, attempt, utc_timestamp(), encoded),
            )
            seq = cursor.lastrowid
        if seq is None:
            raise RuntimeError("event insert did not return a sequence number")
        return int(seq)

    def events_after(self, job_id: str, after_seq: int = 0, limit: int = 500) -> list[EventRow]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT seq, job_id, attempt, created_at, payload FROM events WHERE job_id = ? AND seq > ? "
                "ORDER BY seq ASC LIMIT ?",
                (job_id, after_seq, limit),
            ).fetchall()
        events: list[EventRow] = []
        for row in rows:
            try:
                payload = json.loads(row["payload"])
            except json.JSONDecodeError:
                continue
            events.append(
                EventRow(
                    seq=int(row["seq"]),
                    job_id=row["job_id"],
                    attempt=int(row["attempt"]),
                    created_at=row["created_at"],
                    payload=payload if isinstance(payload, dict) else {},
                )
            )
        return events

    def event_count(self, job_id: str) -> int:
        with self._lock:
            row = self._connection.execute(
                "SELECT COUNT(*) AS total FROM events WHERE job_id = ?", (job_id,)
            ).fetchone()
        return int(row["total"])
