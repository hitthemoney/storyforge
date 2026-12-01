"""Run layout, atomic persistence, checkpoints, job ids and --force cleanup."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

from storyforge.credentials import register_secret
from storyforge.models.enums import Severity
from storyforge.models.reports import ModelCallRecord, QualityIssue, QualityReport
from storyforge.pipeline.state import (
    RUN_LAYOUT_ENTRIES,
    RunPaths,
    RunState,
    atomic_write_json,
    clear_run_directory,
    hash_inputs,
    load_checkpoint,
    make_job_id,
    read_json,
    sanitize_payload,
)


def test_run_paths_layout_creates_directories(tmp_path: Path) -> None:
    paths = RunPaths(tmp_path / "run")
    for directory in (
        paths.audio_dir,
        paths.narration_dir,
        paths.shots_dir,
        paths.jobs_dir,
        paths.frames_dir,
        paths.state_dir,
        paths.qa_dir,
    ):
        assert directory.is_dir()
    assert paths.final_mp4.name == "final.mp4"
    assert paths.preview_mp4.name == "preview.mp4"
    assert paths.spec_json.name == "spec.json"
    assert paths.storyboard_json.name == "storyboard.json"
    assert paths.script_txt.name == "script.txt"
    assert paths.manifest_json.name == "manifest.json"
    assert paths.metrics_json.name == "metrics.json"
    assert paths.logs_ndjson.name == "logs.ndjson"
    assert paths.captions_ass.name == "captions.ass"
    assert paths.music_wav == paths.root / "audio" / "music.wav"
    assert paths.sfx_wav == paths.root / "audio" / "sfx.wav"
    assert paths.mix_wav == paths.root / "audio" / "mix.wav"
    assert paths.narration_wav("shot_03") == paths.root / "audio" / "narration" / "shot_03.wav"
    assert paths.shot_video("shot_03") == paths.root / "shots" / "shot_03.mp4"
    assert paths.shot_cache("shot_03") == paths.root / "shots" / "shot_03.cache.json"
    assert paths.shot_report("shot_03") == paths.root / "shots" / "shot_03.report.json"
    assert paths.shot_job("shot_03") == paths.root / "shots" / "jobs" / "shot_03.json"
    assert paths.shot_frames("shot_03") == paths.root / "frames" / "shot_03"
    assert paths.critic_n(1) == paths.root / "state" / "critic_1.json"
    assert paths.repair_n(2) == paths.root / "state" / "repair_2.json"
    assert paths.qa_n(0) == paths.root / "state" / "qa_0.json"
    assert paths.checkpoint_json == paths.root / "state" / "checkpoint.json"
    assert paths.relative(paths.final_mp4) == "final.mp4"


def test_atomic_write_json_replaces_without_leaving_temp_files(tmp_path: Path) -> None:
    target = tmp_path / "state" / "data.json"
    atomic_write_json(target, {"value": 1})
    atomic_write_json(target, {"value": 2})
    assert read_json(target) == {"value": 2}
    assert [path.name for path in target.parent.iterdir()] == ["data.json"]


def test_hash_inputs_is_stable_and_sensitive() -> None:
    report = QualityReport(source="validator", passed=True)
    assert hash_inputs("a", 1, report) == hash_inputs("a", 1, report)
    assert hash_inputs("a", 1) != hash_inputs("a", 2)
    assert hash_inputs({"b": 1, "a": 2}) == hash_inputs({"a": 2, "b": 1})


def test_checkpoint_freshness_requires_matching_hash_and_artifacts(tmp_path: Path) -> None:
    paths = RunPaths(tmp_path / "run")
    state = RunState.open(paths)
    artifact = paths.state_dir / "writer.json"
    artifact.write_text("{}", encoding="utf-8")
    state.complete("writer", "hash-1", [artifact], data={"note": "x"})

    reloaded = RunState.open(paths)
    assert reloaded.is_fresh("writer", "hash-1")
    assert not reloaded.is_fresh("writer", "hash-2")
    assert not reloaded.is_fresh("director", "hash-1")
    assert reloaded.entry("writer") is not None
    assert reloaded.entry("writer").artifacts == ["state/writer.json"]  # type: ignore[union-attr]

    artifact.unlink()
    assert not reloaded.is_fresh("writer", "hash-1")

    reloaded.invalidate("writer")
    assert load_checkpoint(paths).stages == {}  # type: ignore[union-attr]


def test_job_id_is_stable_across_reopen_and_valid_for_project_spec(tmp_path: Path) -> None:
    paths = RunPaths(tmp_path / "Full Story!")
    first = RunState.open(paths).job_id
    second = RunState.open(paths).job_id
    assert first == second
    assert re.fullmatch(r"[A-Za-z0-9_-]{4,64}", first)
    assert first.startswith("full-story-")
    fixed = make_job_id(Path("runs/acceptance-story"), datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC))
    assert fixed == "acceptance-story-20260102030405"


def test_typed_intermediates_round_trip(tmp_path: Path) -> None:
    paths = RunPaths(tmp_path / "run")
    state = RunState.open(paths)
    report = QualityReport(
        source="critic",
        passed=False,
        issues=[QualityIssue(code="weak_ending", severity=Severity.ERROR, message="Ending is abrupt.")],
    )
    call = ModelCallRecord(stage="critic", provider="fixture", model="fixture/deterministic")
    state.save_critic(report, call, 0)
    loaded_report, loaded_call = state.load_critic(0)
    assert loaded_report == report
    assert loaded_call == call
    state.save_validator(QualityReport(source="validator", passed=True), 0)
    assert state.load_validator().passed
    assert paths.validator_n(0).exists()
    state.save_qa(QualityReport(source="qa", passed=True), 0)
    assert state.load_qa(0).passed
    assert state.latest_qa_index() == 0
    assert (paths.qa_dir / "qa_0.json").exists()
    state.save_model_calls([call])
    assert state.load_model_calls() == [call]


def test_clear_run_directory_removes_only_owned_entries(tmp_path: Path) -> None:
    paths = RunPaths(tmp_path / "run")
    paths.final_mp4.write_bytes(b"video")
    paths.shot_video("shot_01").write_bytes(b"shot")
    paths.logs_ndjson.write_text("{}\n", encoding="utf-8")
    RunState.open(paths)
    unrelated = paths.root / "notes.txt"
    unrelated.write_text("keep me", encoding="utf-8")

    removed = clear_run_directory(paths)
    assert "final.mp4" in removed and "state" in removed and "shots" in removed
    assert not paths.final_mp4.exists()
    assert not paths.shot_video("shot_01").exists()
    assert not paths.checkpoint_json.exists()
    assert not paths.logs_ndjson.exists()
    assert unrelated.exists()
    assert paths.shots_dir.is_dir()
    assert set(RUN_LAYOUT_ENTRIES) >= {"final.mp4", "preview.mp4", "audio", "shots", "frames"}


def test_sanitize_payload_removes_registered_secret() -> None:
    secret = "sfk-test-ZZZ-sanitize-secret-value-123"
    register_secret(secret)
    cleaned = sanitize_payload({"a": [f"token {secret}"], "b": {"c": secret}, "n": 3})
    assert secret not in repr(cleaned)
    assert cleaned["n"] == 3
