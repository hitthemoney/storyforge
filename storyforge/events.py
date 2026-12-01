"""Newline-delimited JSON progress events shared by the CLI, pipeline and web API."""

from __future__ import annotations

import json
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

from pydantic import BaseModel, ConfigDict, Field

from storyforge.credentials import sanitize
from storyforge.models.enums import StageStatus

PIPELINE_STAGES: list[str] = [
    "setup",
    "storyteller",
    "writer",
    "director",
    "critic",
    "repair",
    "plan",
    "narration",
    "render",
    "music",
    "sfx",
    "captions",
    "compose",
    "qa",
    "qa_repair",
    "finalize",
]


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class Event(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    timestamp: str = Field(default_factory=utc_now)
    stage: str
    status: StageStatus
    progress: float = Field(0.0, ge=0.0, le=1.0, description="Overall job progress 0..1.")
    stage_progress: float | None = Field(None, ge=0.0, le=1.0)
    current_shot: str | None = None
    shot_index: int | None = None
    total_shots: int | None = None
    artifact: str | None = None
    message: str = ""
    error: str | None = None
    data: dict[str, object] = Field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), separators=(",", ":"), ensure_ascii=False)


# Relative weight of each stage in overall progress.
STAGE_WEIGHTS: dict[str, float] = {
    "setup": 0.01,
    "storyteller": 0.06,
    "writer": 0.03,
    "director": 0.06,
    "critic": 0.03,
    "repair": 0.03,
    "plan": 0.01,
    "narration": 0.04,
    "render": 0.6,
    "music": 0.02,
    "sfx": 0.01,
    "captions": 0.01,
    "compose": 0.06,
    "qa": 0.04,
    "qa_repair": 0.02,
    "finalize": 0.01,
}


def overall_progress(stage: str, stage_progress: float) -> float:
    total = sum(STAGE_WEIGHTS.values())
    done = 0.0
    for name in PIPELINE_STAGES:
        if name == stage:
            done += STAGE_WEIGHTS.get(name, 0.0) * max(0.0, min(1.0, stage_progress))
            break
        done += STAGE_WEIGHTS.get(name, 0.0)
    return round(min(1.0, done / total), 4)


class EventEmitter:
    """Thread-safe emitter writing to logs.ndjson and optionally stdout."""

    def __init__(self, job_id: str, log_path: Path | None, stream: TextIO | None = None) -> None:
        self.job_id = job_id
        self.log_path = log_path
        self.stream = stream
        self._lock = threading.Lock()
        self.history: list[Event] = []
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)

    @classmethod
    def for_cli(cls, job_id: str, log_path: Path | None, json_events: bool) -> EventEmitter:
        return cls(job_id, log_path, sys.stdout if json_events else None)

    def emit(
        self,
        stage: str,
        status: StageStatus,
        *,
        stage_progress: float | None = None,
        message: str = "",
        current_shot: str | None = None,
        shot_index: int | None = None,
        total_shots: int | None = None,
        artifact: str | Path | None = None,
        error: object | None = None,
        data: dict[str, object] | None = None,
    ) -> Event:
        if status == StageStatus.COMPLETED or status == StageStatus.SKIPPED:
            effective = 1.0
        elif stage_progress is not None:
            effective = stage_progress
        else:
            effective = 0.0
        event = Event(
            job_id=self.job_id,
            stage=stage,
            status=status,
            progress=overall_progress(stage, effective)
            if stage != "finalize" or status != StageStatus.COMPLETED
            else 1.0,
            stage_progress=stage_progress if stage_progress is not None else (1.0 if effective == 1.0 else None),
            current_shot=current_shot,
            shot_index=shot_index,
            total_shots=total_shots,
            artifact=str(artifact) if artifact is not None else None,
            message=sanitize(message),
            error=sanitize(error) if error is not None else None,
            data=data or {},
        )
        line = event.to_json()
        with self._lock:
            self.history.append(event)
            if self.log_path is not None:
                with self.log_path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
            if self.stream is not None:
                self.stream.write(line + "\n")
                self.stream.flush()
        return event
