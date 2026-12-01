"""End-to-end pipeline run: fixture LLM provider + stub renderer + fixture TTS + real FFmpeg.

Exercises every stage of ``storyforge generate`` at a tiny resolution and checks
every required artifact, NDJSON events, resume, --force, same-seed
reproducibility and that the API key never reaches any output.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from storyforge.events import PIPELINE_STAGES, Event
from storyforge.models.enums import Quality
from storyforge.models.specs import ProjectSpec

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg/ffprobe required"
)

FAKE_KEY = "sk-hopscotch-e2e-SECRET-9f8e7d6c5b4a3210"
PROMPT = "In this town, every lie appears as a number above your head"
WIDTH, HEIGHT, FPS = 180, 320, 12
DURATION_S = 90.0

REQUIRED_ARTIFACTS = (
    "final.mp4",
    "preview.mp4",
    "spec.json",
    "storyboard.json",
    "script.txt",
    "manifest.json",
    "metrics.json",
    "logs.ndjson",
    "captions.ass",
)
REQUIRED_DIRS = ("audio", "shots", "frames")


@dataclass
class RunRecord:
    output: Path
    outcome: object
    events: list[Event]


def _test_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STORYFORGE_TESTING", "1")
    monkeypatch.setenv("STORYFORGE_LLM_PROVIDER", "fixture")
    monkeypatch.setenv("STORYFORGE_TTS_PROVIDER", "fixture")
    monkeypatch.setenv("STORYFORGE_TEST_RESOLUTION", f"{WIDTH}x{HEIGHT}@{FPS}")
    monkeypatch.setenv("STORYFORGE_PARALLEL_SHOTS", "4")
    monkeypatch.setenv("HOPSCOTCH_API_KEY", FAKE_KEY)
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.delenv("STORYFORGE_TTS_URL", raising=False)


def _generate(output: Path, *, force: bool = False) -> RunRecord:
    from storyforge.pipeline.runner import GenerateOptions, run_generate

    stream = io.StringIO()
    options = GenerateOptions(
        prompt=PROMPT,
        duration_s=DURATION_S,
        seed=42,
        quality=Quality.PREVIEW,
        renderer="stub",
        output_dir=output,
        force=force,
        json_events=True,
        event_stream=stream,
    )
    outcome = run_generate(options)
    events = [Event.model_validate_json(line) for line in stream.getvalue().splitlines() if line.strip()]
    return RunRecord(output=output, outcome=outcome, events=events)


def _resume(output: Path) -> RunRecord:
    from storyforge.pipeline.runner import run_resume

    stream = io.StringIO()
    outcome = run_resume(output, True, event_stream=stream)
    events = [Event.model_validate_json(line) for line in stream.getvalue().splitlines() if line.strip()]
    return RunRecord(output=output, outcome=outcome, events=events)


@pytest.fixture(scope="module")
def env() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as patch:
        _test_env(patch)
        yield


@pytest.fixture(scope="module")
def first_run(env: None, tmp_path_factory: pytest.TempPathFactory) -> RunRecord:
    record = _generate(tmp_path_factory.mktemp("e2e") / "story-a")
    assert record.outcome.success, f"pipeline failed: {record.outcome.error}"  # type: ignore[attr-defined]
    return record


def _shot_hashes(output: Path) -> dict[str, str]:
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((output / "shots").glob("shot_[0-9][0-9].mp4"))
    }


def _spec_without_job_id(output: Path) -> dict[str, object]:
    data = json.loads((output / "spec.json").read_text(encoding="utf-8"))
    data.pop("job_id", None)
    return data


def test_every_required_artifact_exists(first_run: RunRecord) -> None:
    output = first_run.output
    for name in REQUIRED_ARTIFACTS:
        path = output / name
        assert path.is_file() and path.stat().st_size > 0, f"missing {name}"
    for name in REQUIRED_DIRS:
        assert (output / name).is_dir(), f"missing {name}/"
    project = ProjectSpec.model_validate_json((output / "spec.json").read_text(encoding="utf-8"))
    shot_ids = [shot.id for shot in project.scene.shots]
    assert len(shot_ids) >= 14
    for shot_id in shot_ids:
        assert (output / "shots" / f"{shot_id}.mp4").exists()
        assert (output / "shots" / f"{shot_id}.cache.json").exists()
        assert (output / "shots" / f"{shot_id}.report.json").exists()
        assert (output / "shots" / "jobs" / f"{shot_id}.json").exists()
        assert len(list((output / "frames" / shot_id).glob("*.png"))) >= 3
    for audio in ("music.wav", "sfx.wav", "mix.wav"):
        assert (output / "audio" / audio).exists(), audio
    assert list((output / "audio" / "narration").glob("*.wav"))
    for state_file in ("writer.json", "director.json", "validator.json", "critic_0.json", "checkpoint.json"):
        assert (output / "state" / state_file).exists(), state_file
    assert (output / "state" / "shot_audio.json").exists()
    assert (output / "state" / "qa_0.json").exists()
    script = (output / "script.txt").read_text(encoding="utf-8")
    assert project.story.title in script and "NARRATOR:" in script


def test_final_video_probes_correctly(first_run: RunRecord) -> None:
    from storyforge.video.probe import ffprobe_media

    project = ProjectSpec.model_validate_json((first_run.output / "spec.json").read_text(encoding="utf-8"))
    info = ffprobe_media(first_run.output / "final.mp4")
    assert (info.width, info.height) == (WIDTH, HEIGHT)
    assert info.has_video and info.has_audio
    assert abs(info.duration_s - project.scene.total_duration()) < 0.6
    assert info.pix_fmt == "yuv420p"
    preview = ffprobe_media(first_run.output / "preview.mp4")
    assert preview.has_video and preview.has_audio


def test_metrics_and_manifest(first_run: RunRecord) -> None:
    metrics = json.loads((first_run.output / "metrics.json").read_text(encoding="utf-8"))
    for key in (
        "total_runtime_s",
        "stage_times_s",
        "shot_render_times_s",
        "model_calls",
        "total_tokens",
        "estimated_cost_usd",
        "tts_provider",
        "render_time_s",
        "repair_count",
        "qa_failures",
        "output_duration_s",
        "output_resolution",
        "seed",
        "model",
        "manual_interventions",
    ):
        assert key in metrics, key
    assert metrics["manual_interventions"] == 0
    assert metrics["seed"] == 42
    assert metrics["output_resolution"] == f"{WIDTH}x{HEIGHT}"
    assert metrics["model_calls"] >= 3
    assert metrics["tts_provider"]
    assert len(metrics["shot_render_times_s"]) == metrics["shot_count"]

    manifest = json.loads((first_run.output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "succeeded"
    assert manifest["renderer"] == "stub"
    assert manifest["llm_provider"] == "fixture"
    assert manifest["seed"] == 42
    assert manifest["tts_provider"]
    assert len(manifest["shot_cache_keys"]) == metrics["shot_count"]
    kinds = {asset["kind"] for asset in manifest["assets"]}
    assert {"final_video", "preview_video", "shot_video", "music", "sfx", "mix"} <= kinds
    assert all(asset["sha256"] and len(asset["sha256"]) == 64 for asset in manifest["assets"])
    assert "python" in manifest["tool_versions"] and "ffmpeg" in manifest["tool_versions"]

    # Storyteller stage (STORYREVISOR.md): one fixture round, editor pass, recorded in both reports.
    assert manifest["story"]["storyteller_rounds"] == 1
    assert manifest["story"]["editor_verdicts"] == ["pass"]
    assert manifest["story"]["accepted"] is True
    assert isinstance(manifest["story"]["has_twist"], bool)
    assert metrics["storyteller_rounds"] == 1 and metrics["story_editor_verdicts"] == ["pass"]
    assert 210 <= metrics["story_word_count"] <= 270
    assert [call["stage"] for call in manifest["model_calls"]][:3] == ["storyteller", "story_editor", "writer"]
    assert metrics["model_calls"] == len(manifest["model_calls"])
    assert "storyteller.system.v1" in manifest["prompts"] and "story_editor.system.v1" in manifest["prompts"]


def test_storyteller_development_notes_are_saved_but_never_narrated(first_run: RunRecord) -> None:
    saved = json.loads((first_run.output / "state" / "storyteller.json").read_text(encoding="utf-8"))
    development = saved["final"]["development"]
    assert len(development["concepts"]) >= 5 and development["causal_chain"] and development["critique"]
    script = (first_run.output / "script.txt").read_text(encoding="utf-8")
    spec = json.loads((first_run.output / "spec.json").read_text(encoding="utf-8"))
    assert spec["story"]["narration"].startswith("In this ")
    assert spec["story"]["narration"] == saved["final"]["narration"]
    for note in [*development["concepts"], *development["critique"], *development["revisions"]]:
        assert note not in script and note not in spec["story"]["narration"]


def test_events_are_valid_ndjson(first_run: RunRecord) -> None:
    events = first_run.events
    assert events
    job_ids = {event.job_id for event in events}
    assert len(job_ids) == 1
    stages = {event.stage for event in events}
    assert stages <= set(PIPELINE_STAGES)
    for stage in (
        "setup",
        "storyteller",
        "writer",
        "director",
        "critic",
        "plan",
        "narration",
        "render",
        "compose",
        "qa",
    ):
        assert stage in stages, stage
    for event in events:
        assert event.timestamp and 0.0 <= event.progress <= 1.0
    render_progress = [event for event in events if event.stage == "render" and event.current_shot]
    assert render_progress
    assert all(event.total_shots and event.shot_index for event in render_progress)
    narration_progress = [event for event in events if event.stage == "narration" and event.current_shot]
    assert narration_progress
    assert any(event.artifact and event.artifact.endswith("final.mp4") for event in events)
    final = events[-1]
    assert final.stage == "finalize" and final.status.value == "completed" and final.progress == 1.0

    log_lines = (first_run.output / "logs.ndjson").read_text(encoding="utf-8").splitlines()
    logged = [json.loads(line) for line in log_lines]
    for item in logged:
        for key in ("job_id", "timestamp", "stage", "status", "progress"):
            assert key in item
    assert len(logged) >= len(events)


def test_api_key_never_written(first_run: RunRecord) -> None:
    needle = FAKE_KEY.encode("utf-8")
    for path in first_run.output.rglob("*"):
        if path.is_file():
            assert needle not in path.read_bytes(), f"key leaked into {path}"
    serialized = json.dumps(first_run.outcome.to_dict())  # type: ignore[attr-defined]
    assert FAKE_KEY not in serialized


def test_resume_skips_completed_stages(first_run: RunRecord) -> None:
    before = _shot_hashes(first_run.output)
    record = _resume(first_run.output)
    assert record.outcome.success, record.outcome.error  # type: ignore[attr-defined]
    statuses: dict[str, set[str]] = {}
    for event in record.events:
        statuses.setdefault(event.stage, set()).add(event.status.value)
    for stage in (
        "storyteller",
        "writer",
        "director",
        "critic",
        "narration",
        "render",
        "music",
        "sfx",
        "captions",
        "compose",
    ):
        assert "skipped" in statuses.get(stage, set()), (stage, statuses.get(stage))
        assert "started" not in statuses.get(stage, set()), stage
    assert {event.job_id for event in record.events} == {first_run.events[0].job_id}
    assert _shot_hashes(first_run.output) == before


def test_same_seed_is_reproducible_and_force_reruns(
    first_run: RunRecord, tmp_path_factory: pytest.TempPathFactory
) -> None:
    second = _generate(tmp_path_factory.mktemp("e2e-repro") / "story-b")
    assert second.outcome.success, second.outcome.error  # type: ignore[attr-defined]
    assert _spec_without_job_id(second.output) == _spec_without_job_id(first_run.output)
    first_hashes = _shot_hashes(first_run.output)
    assert first_hashes and _shot_hashes(second.output) == first_hashes

    stale = second.output / "state" / "stale-marker.json"
    stale.write_text("{}", encoding="utf-8")
    forced = _generate(second.output, force=True)
    assert forced.outcome.success, forced.outcome.error  # type: ignore[attr-defined]
    assert not stale.exists(), "--force must clear previous state"
    for stage in ("storyteller", "writer"):
        statuses = {event.status.value for event in forced.events if event.stage == stage}
        assert "started" in statuses and "skipped" not in statuses, stage
    rendered = [
        event for event in forced.events if event.stage == "render" and event.data.get("shot_status") == "completed"
    ]
    assert len(rendered) == len(first_hashes)
    assert _shot_hashes(second.output) == first_hashes


def test_inspect_and_evaluate_commands(first_run: RunRecord, capsys: pytest.CaptureFixture[str]) -> None:
    from storyforge.cli import main

    assert main(["inspect", "--output", str(first_run.output), "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["artifacts"]["final"]["exists"]
    assert summary["story"]["shots"] >= 14
    assert "writer" in summary["completed_stages"]

    assert main(["inspect", "--output", str(first_run.output)]) == 0
    assert "Artifacts:" in capsys.readouterr().out

    code = main(["evaluate", "--output", str(first_run.output), "--json"])
    report = json.loads(capsys.readouterr().out)
    assert code == (0 if report["passed"] else 1)
    assert (first_run.output / "qa" / "evaluate.json").exists()
    assert report.get("checks")
