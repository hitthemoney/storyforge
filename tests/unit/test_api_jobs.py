"""FastAPI job lifecycle tests: validation, the one-at-a-time queue, resume, retry and health."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fixtures"))

from api_harness import api_client, fake_settings, job_payload, wait_for_status

from apps.api import jobs as jobs_module
from apps.api.db import JobDatabase, JobRow
from apps.api.jobs import build_command, cli_prefix_from_env
from storyforge.credentials import CredentialError


@pytest.fixture(autouse=True)
def _testing_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STORYFORGE_TESTING", "1")
    monkeypatch.delenv("FAKE_CLI_FAIL", raising=False)
    monkeypatch.delenv("FAKE_CLI_LOCK_DIR", raising=False)
    monkeypatch.setenv("FAKE_CLI_DELAY", "0.005")


@pytest.mark.parametrize(
    "overrides",
    [
        {"prompt": "  "},
        {"prompt": "x" * 601},
        {"duration": 89},
        {"duration": 151},
        {"quality": "ultra"},
        {"mood": "angsty"},
        {"seed": -1},
        {"model": "bad model; rm -rf"},
        {"unexpected": True},
    ],
)
def test_create_job_rejects_invalid_input(tmp_path: Path, overrides: dict[str, object]) -> None:
    with api_client(tmp_path, start_worker=False) as client:
        response = client.post("/api/jobs", json=job_payload(**overrides))
        assert response.status_code == 422
        assert client.get("/api/jobs").json()["jobs"] == []


def test_job_runs_cli_and_reports_progress(tmp_path: Path) -> None:
    with api_client(tmp_path) as client:
        response = client.post(
            "/api/jobs",
            json=job_payload(prompt="--force is not an option here", mood="eerie", model="anthropic/claude-sonnet-5"),
        )
        assert response.status_code == 201
        created = response.json()
        assert created["status"] in {"queued", "running"}
        final = wait_for_status(client, created["id"])
        assert final["status"] == "succeeded", final
        assert final["progress"] == 1.0
        assert final["has_final"] is True
        assert final["title"] == "The Number That Never Changed"
        assert final["story"]["characters"][0]["swatches"][0] == "#c68e6a"
        assert [shot["status"] for shot in final["shots"]] == ["rendered"] * 3
        assert final["shots"][0]["thumbnail"] == "frames/shot_01/frame_0036.png"
        stage_names = [stage["name"] for stage in final["stages"]]
        assert stage_names[:5] == ["setup", "storyteller", "writer", "director", "critic"]
        assert all(stage["duration_s"] is not None for stage in final["stages"])

        argv = json.loads((tmp_path / "web" / created["id"] / "argv.json").read_text(encoding="utf-8"))
        assert argv[0] == "generate"
        assert "--prompt=--force is not an option here" in argv
        assert "--force" not in argv
        assert argv[argv.index("--mood") + 1] == "eerie"
        assert "--model=anthropic/claude-sonnet-5" in argv
        assert "--json-events" in argv
        assert argv[argv.index("--output") + 1] == str(tmp_path / "web" / created["id"])

        listing = client.get("/api/jobs").json()["jobs"]
        assert [job["id"] for job in listing] == [created["id"]]


def test_queue_runs_one_job_at_a_time_in_fifo_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()
    monkeypatch.setenv("FAKE_CLI_LOCK_DIR", str(lock_dir))
    monkeypatch.setenv("FAKE_CLI_DELAY", "0.03")
    with api_client(tmp_path, single_active_job=False) as client:
        job_ids = [client.post("/api/jobs", json=job_payload(seed=seed)).json()["id"] for seed in (1, 2, 3)]
        statuses = [client.get(f"/api/jobs/{job_id}").json() for job_id in job_ids]
        running = [status for status in statuses if status["status"] == "running"]
        assert len(running) <= 1
        assert statuses[2]["status"] == "queued"
        assert statuses[2]["queue_position"] is not None
        health = client.get("/api/health").json()
        assert health["queue_length"] >= 1
        results = [wait_for_status(client, job_id) for job_id in job_ids]
        assert [result["status"] for result in results] == ["succeeded"] * 3
    order = (lock_dir / "order.log").read_text(encoding="utf-8").split()
    assert order == job_ids


def test_second_job_is_refused_while_one_is_active(tmp_path: Path) -> None:
    with api_client(tmp_path, start_worker=False) as client:
        first = client.post("/api/jobs", json=job_payload())
        assert first.status_code == 201
        second = client.post("/api/jobs", json=job_payload(seed=2))
        assert second.status_code == 409
        assert "already generating" in second.json()["detail"]
        assert client.post(f"/api/jobs/{first.json()['id']}/cancel").status_code == 200
        assert client.post("/api/jobs", json=job_payload(seed=3)).status_code == 201


def test_failed_job_reports_sanitized_error_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLI_FAIL", "1")
    with api_client(tmp_path) as client:
        job_id = client.post("/api/jobs", json=job_payload()).json()["id"]
        failed = wait_for_status(client, job_id)
        assert failed["status"] == "failed"
        assert "Blender crashed" in failed["error"]
        assert failed["shots"][0]["status"] == "rendered"
        assert failed["shots"][1]["status"] == "failed"
        assert "simulated render failure" in failed["stderr_tail"]

        monkeypatch.delenv("FAKE_CLI_FAIL")
        resumed = client.post(f"/api/jobs/{job_id}/resume")
        assert resumed.status_code == 202
        assert resumed.json()["attempt"] == 2
        done = wait_for_status(client, job_id)
        assert done["status"] == "succeeded"
        assert done["error"] is None
        argv = json.loads((tmp_path / "web" / job_id / "argv.json").read_text(encoding="utf-8"))
        assert argv == ["resume", "--output", str(tmp_path / "web" / job_id), "--json-events"]


def test_retry_uses_force_and_same_parameters(tmp_path: Path) -> None:
    with api_client(tmp_path) as client:
        job_id = client.post("/api/jobs", json=job_payload(seed=7, duration=105)).json()["id"]
        wait_for_status(client, job_id)
        retried = client.post(f"/api/jobs/{job_id}/retry")
        assert retried.status_code == 202
        assert retried.json()["action"] == "retry"
        done = wait_for_status(client, job_id)
        assert done["status"] == "succeeded"
        assert done["attempt"] == 2
        argv = json.loads((tmp_path / "web" / job_id / "argv.json").read_text(encoding="utf-8"))
        assert argv[0] == "generate"
        assert "--force" in argv
        assert argv[argv.index("--seed") + 1] == "7"
        assert argv[argv.index("--duration") + 1] == "105"


def test_resume_and_retry_conflict_while_active(tmp_path: Path) -> None:
    with api_client(tmp_path, start_worker=False) as client:
        job_id = client.post("/api/jobs", json=job_payload()).json()["id"]
        assert client.post(f"/api/jobs/{job_id}/resume").status_code == 409
        assert client.post(f"/api/jobs/{job_id}/retry").status_code == 409
        assert client.post("/api/jobs/missing-job/retry").status_code == 404
        cancelled = client.post(f"/api/jobs/{job_id}/cancel")
        assert cancelled.status_code == 200
        assert cancelled.json()["status"] == "cancelled"


def test_running_jobs_become_interrupted_after_restart(tmp_path: Path) -> None:
    settings = fake_settings(tmp_path)
    database = JobDatabase(settings.database_path)
    database.create_job(
        job_id="stale-job",
        prompt="An old prompt",
        duration=120,
        mood=None,
        seed=1,
        model=None,
        quality="preview",
        output_dir=settings.job_dir("stale-job"),
    )
    database.update_job("stale-job", status="running")
    database.close()
    with api_client(tmp_path, start_worker=False) as client:
        job = client.get("/api/jobs/stale-job").json()
        assert job["status"] == "interrupted"
        assert "Resume" in job["error"]


def test_health_reports_key_presence_without_leaking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_key = "hs-unit-test-secret-value-0123456789"
    monkeypatch.setenv("HOPSCOTCH_API_KEY", fake_key)
    with api_client(tmp_path, start_worker=False) as client:
        response = client.get("/api/health")
        assert response.status_code == 200
        payload = response.json()
        assert payload["ok"] is True
        assert payload["hopscotch_key_present"] is True
        assert payload["versions"]["storyforge"]
        leaked = fake_key in response.text
        assert not leaked

    def missing_key() -> None:
        raise CredentialError("missing")

    monkeypatch.setattr(jobs_module, "load_hopscotch_key", missing_key)
    with api_client(tmp_path / "second", start_worker=False) as client:
        assert client.get("/api/health").json()["hopscotch_key_present"] is False


def test_cli_prefix_env_and_command_building(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STORYFORGE_WEB_CLI", json.dumps(["python3", "-m", "storyforge"]))
    assert cli_prefix_from_env() == ["python3", "-m", "storyforge"]
    monkeypatch.setenv("STORYFORGE_WEB_CLI", "not json")
    with pytest.raises(ValueError):
        cli_prefix_from_env()
    monkeypatch.delenv("STORYFORGE_WEB_CLI")
    assert cli_prefix_from_env()[1:] == ["-m", "storyforge"]

    job = JobRow(
        id="abcd",
        created_at="",
        updated_at="",
        started_at=None,
        finished_at=None,
        status="queued",
        action="generate",
        attempt=1,
        prompt="A prompt",
        duration=120.0,
        mood=None,
        seed=42,
        model=None,
        quality="final",
        output_dir="/tmp/out",
        progress=0.0,
        stage=None,
        message="",
        current_shot=None,
        shot_index=None,
        total_shots=None,
        error=None,
        exit_code=None,
        stderr_tail="",
    )
    command = build_command(["sf"], job)
    assert command == [
        "sf",
        "generate",
        "--prompt=A prompt",
        "--duration",
        "120",
        "--seed",
        "42",
        "--quality",
        "final",
        "--output",
        "/tmp/out",
        "--json-events",
    ]
