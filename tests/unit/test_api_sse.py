"""Server-Sent Events tests: ordered replay, Last-Event-ID, live streaming, keepalive and termination."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fixtures"))

from api_harness import api_client, job_payload, parse_sse, wait_for_status

from apps.api.db import JobDatabase
from apps.api.sse import format_sse, job_event_stream, parse_last_event_id


@pytest.fixture(autouse=True)
def _testing_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STORYFORGE_TESTING", "1")
    monkeypatch.delenv("FAKE_CLI_FAIL", raising=False)
    monkeypatch.delenv("FAKE_CLI_LOCK_DIR", raising=False)
    monkeypatch.setenv("FAKE_CLI_DELAY", "0.005")


def _progress_frames(body: str) -> list[dict[str, object]]:
    return [frame for frame in parse_sse(body) if frame["event"] == "progress"]


def test_stream_replays_events_in_order_and_terminates(tmp_path: Path) -> None:
    with api_client(tmp_path) as client:
        job_id = client.post("/api/jobs", json=job_payload()).json()["id"]
        wait_for_status(client, job_id)
        response = client.get(f"/api/jobs/{job_id}/events")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        frames = parse_sse(response.text)
        assert frames[0]["event"] == "retry"
        assert frames[-1]["event"] == "end"
        assert frames[-1]["data"]["status"] == "succeeded"
        progress = _progress_frames(response.text)
        ids = [frame["id"] for frame in progress]
        assert ids == sorted(ids)
        assert len(set(ids)) == len(ids)
        stages = [(frame["data"]["event"]["stage"], frame["data"]["event"]["status"]) for frame in progress]
        assert stages[0] == ("job", "started")
        assert stages[1] == ("setup", "started")
        assert ("render", "progress") in stages
        assert stages[-2] == ("finalize", "completed")
        assert stages[-1] == ("job", "completed")
        render_shots = [
            frame["data"]["event"]["current_shot"]
            for frame in progress
            if frame["data"]["event"]["stage"] == "render" and frame["data"]["event"]["status"] == "progress"
        ]
        assert render_shots == ["shot_01", "shot_02", "shot_03"]


def test_last_event_id_resumes_after_given_sequence(tmp_path: Path) -> None:
    with api_client(tmp_path) as client:
        job_id = client.post("/api/jobs", json=job_payload()).json()["id"]
        wait_for_status(client, job_id)
        all_ids = [frame["id"] for frame in _progress_frames(client.get(f"/api/jobs/{job_id}/events").text)]
        pivot = all_ids[4]
        header_ids = [
            frame["id"]
            for frame in _progress_frames(
                client.get(f"/api/jobs/{job_id}/events", headers={"Last-Event-ID": str(pivot)}).text
            )
        ]
        assert header_ids == all_ids[5:]
        query_ids = [
            frame["id"]
            for frame in _progress_frames(client.get(f"/api/jobs/{job_id}/events?last_event_id={pivot}").text)
        ]
        assert query_ids == all_ids[5:]


def test_live_stream_follows_running_job_until_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLI_DELAY", "0.05")
    with api_client(tmp_path) as client:
        job_id = client.post("/api/jobs", json=job_payload()).json()["id"]
        with client.stream("GET", f"/api/jobs/{job_id}/events") as response:
            body = "".join(response.iter_text())
        frames = parse_sse(body)
        status_frames = [frame["data"]["status"] for frame in frames if frame["event"] == "status"]
        assert status_frames[-1] == "succeeded"
        assert frames[-1]["event"] == "end"
        assert any(frame["data"]["event"]["stage"] == "render" for frame in _progress_frames(body))


def test_stream_for_unknown_job_is_404(tmp_path: Path) -> None:
    with api_client(tmp_path, start_worker=False) as client:
        assert client.get("/api/jobs/nope-nope/events").status_code == 404


def test_keepalive_comment_sent_while_job_is_idle(tmp_path: Path) -> None:
    database = JobDatabase(tmp_path / "jobs.sqlite3")
    database.create_job(
        job_id="idle-job",
        prompt="Idle prompt",
        duration=120,
        mood=None,
        seed=1,
        model=None,
        quality="preview",
        output_dir=tmp_path / "idle-job",
    )

    async def collect() -> list[str]:
        chunks: list[str] = []
        stream = job_event_stream(database, "idle-job", poll_interval_s=0.01, keepalive_interval_s=0.02)
        async for chunk in stream:
            chunks.append(chunk)
            if chunk.startswith(": keepalive"):
                break
        await stream.aclose()
        return chunks

    chunks = asyncio.run(collect())
    assert chunks[0].startswith("retry:")
    assert any(chunk.startswith("event: status") for chunk in chunks)
    assert chunks[-1] == ": keepalive\n\n"
    database.close()


def test_sse_helpers() -> None:
    assert format_sse({"a": 1}, event="progress", event_id=7) == 'id: 7\nevent: progress\ndata: {"a":1}\n\n'
    assert parse_last_event_id("12", None) == 12
    assert parse_last_event_id(None, "5") == 5
    assert parse_last_event_id("abc", None) == 0
