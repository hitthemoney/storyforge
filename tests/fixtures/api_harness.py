"""Helpers shared by the web API tests: settings pointing at the fake CLI and polling utilities."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from apps.api.jobs import WebSettings
from apps.api.main import create_app
from storyforge.credentials import project_root

FAKE_CLI = Path(__file__).resolve().parent / "fake_storyforge_cli.py"
TERMINAL = {"succeeded", "failed", "interrupted", "cancelled"}


def fake_settings(tmp_path: Path, web_dist: Path | None = None, *, single_active_job: bool = True) -> WebSettings:
    return WebSettings(
        data_root=(tmp_path / "web").resolve(),
        cli_prefix=[sys.executable, str(FAKE_CLI)],
        project_root=project_root(),
        web_dist=(web_dist or tmp_path / "no-dist").resolve(),
        single_active_job=single_active_job,
    )


@contextmanager
def api_client(
    tmp_path: Path, *, web_dist: Path | None = None, start_worker: bool = True, single_active_job: bool = True
) -> Iterator[TestClient]:
    application = create_app(
        fake_settings(tmp_path, web_dist, single_active_job=single_active_job), start_worker=start_worker
    )
    with TestClient(application) as client:
        yield client


def wait_for_status(
    client: TestClient, job_id: str, statuses: set[str] | None = None, timeout_s: float = 30.0
) -> dict[str, Any]:
    wanted = statuses or TERMINAL
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        response = client.get(f"/api/jobs/{job_id}")
        response.raise_for_status()
        payload = response.json()
        if payload["status"] in wanted:
            return payload
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not reach {sorted(wanted)} within {timeout_s}s")


def parse_sse(text: str) -> list[dict[str, Any]]:
    """Parse an SSE body into a list of {"id", "event", "data"} frames (comments become event "comment")."""
    frames: list[dict[str, Any]] = []
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        frame: dict[str, Any] = {"id": None, "event": "message", "data": None}
        data_lines: list[str] = []
        for line in block.split("\n"):
            if line.startswith(":"):
                frame["event"] = "comment"
            elif line.startswith("id: "):
                frame["id"] = int(line[4:])
            elif line.startswith("event: "):
                frame["event"] = line[7:]
            elif line.startswith("data: "):
                data_lines.append(line[6:])
            elif line.startswith("retry: "):
                frame["event"] = "retry"
        if data_lines:
            frame["data"] = json.loads("\n".join(data_lines))
        frames.append(frame)
    return frames


def job_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "prompt": "In this town, every lie appears as a number above your head",
        "duration": 120,
        "seed": 42,
        "quality": "preview",
    }
    payload.update(overrides)
    return payload
