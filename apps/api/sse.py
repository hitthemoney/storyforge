"""Server-Sent Events stream of a job's pipeline events.

The stream replays every stored event after ``Last-Event-ID`` (or from the
beginning), then polls SQLite for new events, sends keepalive comments while the
job is quiet and closes with an ``end`` event once the job reaches a terminal state.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from apps.api.db import EventRow, JobDatabase

POLL_INTERVAL_S = 0.4
KEEPALIVE_INTERVAL_S = 15.0
RETRY_MS = 3000


def format_sse(data: dict[str, Any], *, event: str | None = None, event_id: int | None = None) -> str:
    lines: list[str] = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    if event is not None:
        lines.append(f"event: {event}")
    encoded = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    lines.append(f"data: {encoded}")
    return "\n".join(lines) + "\n\n"


def parse_last_event_id(header_value: str | None, query_value: str | None = None) -> int:
    for candidate in (header_value, query_value):
        if candidate is None:
            continue
        stripped = candidate.strip()
        if stripped.isdigit():
            return int(stripped)
    return 0


def _event_message(row: EventRow) -> str:
    return format_sse(
        {"seq": row.seq, "attempt": row.attempt, "event": row.payload}, event="progress", event_id=row.seq
    )


async def job_event_stream(
    database: JobDatabase,
    job_id: str,
    *,
    after_seq: int = 0,
    is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    poll_interval_s: float = POLL_INTERVAL_S,
    keepalive_interval_s: float = KEEPALIVE_INTERVAL_S,
) -> AsyncIterator[str]:
    yield f"retry: {RETRY_MS}\n\n"
    last_seq = after_seq
    last_sent = time.monotonic()
    last_status: str | None = None
    while True:
        job = database.get_job(job_id)
        if job is None:
            yield format_sse({"status": "missing"}, event="end")
            return
        if job.status != last_status:
            last_status = job.status
            yield format_sse(
                {"status": job.status, "attempt": job.attempt, "progress": job.progress, "error": job.error},
                event="status",
            )
            last_sent = time.monotonic()
        rows = database.events_after(job_id, last_seq)
        for row in rows:
            last_seq = row.seq
            yield _event_message(row)
            last_sent = time.monotonic()
        if rows:
            continue
        if job.is_terminal:
            # The worker records the terminal event before switching status; a final read catches any stragglers.
            for row in database.events_after(job_id, last_seq):
                last_seq = row.seq
                yield _event_message(row)
            yield format_sse({"status": job.status, "error": job.error, "last_seq": last_seq}, event="end")
            return
        if is_disconnected is not None and await is_disconnected():
            return
        if time.monotonic() - last_sent >= keepalive_interval_s:
            yield ": keepalive\n\n"
            last_sent = time.monotonic()
        await asyncio.sleep(poll_interval_s)
