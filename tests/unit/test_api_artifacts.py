"""Artifact listing, download, HTTP Range and path traversal protection tests."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fixtures"))

from api_harness import api_client, job_payload, wait_for_status

from apps.api.artifacts import ArtifactAccessError, normalize_artifact_name, resolve_artifact


@pytest.fixture(autouse=True)
def _testing_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STORYFORGE_TESTING", "1")
    monkeypatch.delenv("FAKE_CLI_FAIL", raising=False)
    monkeypatch.delenv("FAKE_CLI_LOCK_DIR", raising=False)
    monkeypatch.setenv("FAKE_CLI_DELAY", "0.002")


def test_artifact_listing_and_downloads(tmp_path: Path) -> None:
    with api_client(tmp_path) as client:
        job_id = client.post("/api/jobs", json=job_payload()).json()["id"]
        wait_for_status(client, job_id)
        listing = client.get(f"/api/jobs/{job_id}/artifacts").json()
        names = {item["name"]: item for item in listing["artifacts"]}
        for expected in ("final.mp4", "preview.mp4", "spec.json", "storyboard.json", "script.txt", "metrics.json"):
            assert expected in names
        assert "frames/shot_01/frame_0001.png" in names
        assert "argv.json" not in names
        assert names["final.mp4"]["size_bytes"] == 256 * 64
        assert names["final.mp4"]["download_url"].endswith("?download=1")

        inline = client.get(f"/api/jobs/{job_id}/artifacts/final.mp4")
        assert inline.status_code == 200
        assert inline.headers["content-type"] == "video/mp4"
        assert inline.headers["content-disposition"].startswith("inline")
        assert inline.headers["accept-ranges"] == "bytes"

        attachment = client.get(f"/api/jobs/{job_id}/artifacts/final.mp4?download=1")
        assert attachment.headers["content-disposition"].startswith("attachment")
        assert f"{job_id}-final.mp4" in attachment.headers["content-disposition"]

        partial = client.get(f"/api/jobs/{job_id}/artifacts/final.mp4", headers={"Range": "bytes=256-511"})
        assert partial.status_code == 206
        assert partial.headers["content-range"] == f"bytes 256-511/{256 * 64}"
        assert partial.content == bytes(range(256))

        frame = client.get(f"/api/jobs/{job_id}/artifacts/frames/shot_01/frame_0001.png")
        assert frame.status_code == 200
        assert frame.headers["content-type"] == "image/png"

        assert client.get(f"/api/jobs/{job_id}/artifacts/argv.json").status_code == 403
        assert client.get(f"/api/jobs/{job_id}/artifacts/manifest.json").status_code == 404


@pytest.mark.parametrize(
    "raw_path",
    [
        "../jobs.sqlite3",
        "..%2fjobs.sqlite3",
        "%2e%2e/jobs.sqlite3",
        "%2e%2e%2fjobs.sqlite3",
        "%252e%252e%252fjobs.sqlite3",
        "frames/shot_01/%2e%2e/%2e%2e/spec.json",
        "/etc/passwd",
        "%2fetc%2fpasswd",
        "..%5c..%5cjobs.sqlite3",
        "frames/shot_01/frame_0001.png%00.json",
    ],
)
def test_path_traversal_is_rejected(tmp_path: Path, raw_path: str) -> None:
    with api_client(tmp_path) as client:
        job_id = client.post("/api/jobs", json=job_payload()).json()["id"]
        wait_for_status(client, job_id)
        sqlite_bytes = (tmp_path / "web" / "jobs.sqlite3").read_bytes()[:16]
        url = f"http://testserver/api/jobs/{job_id}/artifacts/{raw_path}"
        response = client.get(url)
        assert response.status_code in {400, 403, 404}
        assert sqlite_bytes not in response.content
        assert b"root:" not in response.content


def _raw_asgi_get(application: object, raw_path: str) -> tuple[int, bytes]:
    """Send a request path exactly as given (no client-side dot-segment normalization)."""
    messages: list[dict[str, object]] = []

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict[str, object]) -> None:
        messages.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": raw_path,
        "raw_path": raw_path.encode("latin-1"),
        "root_path": "",
        "query_string": b"",
        "headers": [(b"host", b"testserver")],
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
        "state": dict(application.state._state),
    }
    asyncio.run(application(scope, receive, send))  # type: ignore[operator]
    status = next(int(message["status"]) for message in messages if message["type"] == "http.response.start")
    body = b"".join(bytes(message.get("body", b"")) for message in messages if message["type"] == "http.response.body")
    return status, body


@pytest.mark.parametrize(
    "suffix",
    ["../jobs.sqlite3", "../../web/jobs.sqlite3", "frames/shot_01/../../spec.json", "frames/../../jobs.sqlite3"],
)
def test_raw_dot_segments_are_rejected(tmp_path: Path, suffix: str) -> None:
    with api_client(tmp_path) as client:
        job_id = client.post("/api/jobs", json=job_payload()).json()["id"]
        wait_for_status(client, job_id)
        status, body = _raw_asgi_get(client.app, f"/api/jobs/{job_id}/artifacts/{suffix}")
        assert status in {400, 403, 404}
        assert b"SQLite format" not in body
        assert b"The Number That Never Changed" not in body


def test_symlink_escaping_job_dir_is_rejected(tmp_path: Path) -> None:
    outside = tmp_path / "secret.png"
    outside.write_bytes(b"outside-secret")
    with api_client(tmp_path) as client:
        job_id = client.post("/api/jobs", json=job_payload()).json()["id"]
        wait_for_status(client, job_id)
        job_dir = tmp_path / "web" / job_id
        (job_dir / "frames" / "shot_01" / "evil.png").symlink_to(outside)
        (job_dir / "frames" / "shot_02").rename(job_dir / "frames" / "shot_02_real")
        (job_dir / "frames" / "shot_02").symlink_to(tmp_path, target_is_directory=True)
        response = client.get(f"/api/jobs/{job_id}/artifacts/frames/shot_01/evil.png")
        assert response.status_code == 403
        assert b"outside-secret" not in response.content
        assert client.get(f"/api/jobs/{job_id}/artifacts/frames/shot_02/secret.png").status_code == 403
        listed = [item["name"] for item in client.get(f"/api/jobs/{job_id}/artifacts").json()["artifacts"]]
        assert "frames/shot_01/evil.png" not in listed
        assert not any(name.startswith("frames/shot_02/") for name in listed)


@pytest.mark.parametrize(
    ("raw_name", "status_code"),
    [
        ("../spec.json", 400),
        ("/etc/passwd", 400),
        ("C:/windows/win.ini", 400),
        ("frames\\shot_01\\a.png", 400),
        ("./spec.json", 400),
        ("frames//shot_01/a.png", 400),
        (".env", 400),
        ("state/checkpoint.json", 403),
        ("jobs.sqlite3", 403),
    ],
)
def test_resolve_artifact_rejects_bad_names(tmp_path: Path, raw_name: str, status_code: int) -> None:
    (tmp_path / "spec.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ArtifactAccessError) as caught:
        resolve_artifact(tmp_path, raw_name)
    assert caught.value.status_code == status_code


def test_normalize_artifact_name_accepts_subpaths() -> None:
    assert normalize_artifact_name("frames/shot_01/frame_0001.png") == "frames/shot_01/frame_0001.png"


def test_frontend_is_served_with_spa_fallback(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>StoryForge</title>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log(1);", encoding="utf-8")
    with api_client(tmp_path, web_dist=dist, start_worker=False) as client:
        assert "StoryForge" in client.get("/").text
        assert "StoryForge" in client.get("/jobs/abc").text
        assert client.get("/assets/app.js").text == "console.log(1);"
        missing_api = client.get("/api/does-not-exist")
        assert missing_api.status_code == 404
        assert missing_api.json() == {"detail": "Not found."}
        assert client.get("/api/health").json()["frontend_built"] is True
