"""CLI argument validation, production guards, JSON event output and doctor/inspect commands."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from storyforge.cli import build_parser, main
from storyforge.config import find_blender
from storyforge.events import Event

FAKE_KEY = "sk-hopscotch-test-NEVER-PRINT-0123456789abcdef"


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOPSCOTCH_API_KEY", FAKE_KEY)
    monkeypatch.delenv("STORYFORGE_TESTING", raising=False)
    monkeypatch.delenv("STORYFORGE_LLM_PROVIDER", raising=False)


@pytest.mark.parametrize("duration", ["89", "151", "60", "abc", "-5"])
def test_duration_out_of_range_is_rejected(duration: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["generate", "--prompt", "A town of lies", "--duration", duration])
    assert excinfo.value.code == 2
    assert "duration" in capsys.readouterr().err


@pytest.mark.parametrize("duration", ["90", "105", "120", "135", "150", "112.5"])
def test_duration_in_range_is_accepted(duration: str) -> None:
    args = build_parser().parse_args(["generate", "--prompt", "A town of lies", "--duration", duration])
    assert 90 <= args.duration <= 150


def test_defaults_match_spec() -> None:
    args = build_parser().parse_args(["generate", "--prompt", "A town of lies"])
    assert args.duration == 120.0
    assert args.seed == 42
    assert args.quality == "final"
    assert args.renderer == "voxel"
    assert not args.json_events and not args.resume and not args.force


@pytest.mark.parametrize(
    "argv",
    [
        ["generate", "--prompt", "A town", "--quality", "ultra"],
        ["generate", "--prompt", "A town", "--renderer", "roblox"],
        ["generate", "--prompt", "A town", "--seed", "-1"],
        ["generate", "--prompt", "A town", "--mood", "silly"],
        ["generate", "--prompt", "x"],
        ["resume"],
        ["serve", "--port", "70000"],
        ["frobnicate"],
    ],
)
def test_invalid_arguments_exit_with_usage_error(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(argv)
    assert excinfo.value.code == 2


def test_every_subcommand_exists() -> None:
    parser = build_parser()
    for argv in (
        ["generate", "--prompt", "abc def"],
        ["plan", "--prompt", "abc def"],
        ["render", "--spec", "spec.json"],
        ["resume", "--output", "runs/x"],
        ["inspect", "--output", "runs/x"],
        ["evaluate", "--output", "runs/x"],
        ["doctor", "--ping", "--json"],
        ["serve", "--host", "127.0.0.1", "--port", "8000"],
    ):
        assert parser.parse_args(argv).command == argv[0]


def test_generate_without_prompt_fails_cleanly(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["generate", "--output", str(tmp_path / "run")])
    assert code == 2
    assert "--prompt" in capsys.readouterr().err


def test_production_guard_refuses_stub_renderer(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "guard-stub"
    code = main(["generate", "--prompt", "A town of lies", "--renderer", "stub", "--output", str(output)])
    captured = capsys.readouterr()
    assert code == 1
    assert "production runs require" in captured.err
    assert FAKE_KEY not in captured.err + captured.out
    events = [json.loads(line) for line in (output / "logs.ndjson").read_text(encoding="utf-8").splitlines()]
    assert events[-1]["status"] == "failed"
    assert events[-1]["stage"] == "finalize"
    assert any(event["stage"] == "setup" and event["status"] == "failed" for event in events)
    assert not (output / "final.mp4").exists()
    for name in ("manifest.json", "metrics.json", "logs.ndjson"):
        assert FAKE_KEY not in (output / name).read_text(encoding="utf-8")


def test_production_guard_refuses_fixture_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("STORYFORGE_LLM_PROVIDER", "fixture")
    code = main(["generate", "--prompt", "A town of lies", "--output", str(tmp_path / "guard-fixture")])
    captured = capsys.readouterr()
    assert code == 1
    assert "production runs require the Hopscotch provider" in captured.err


def test_missing_key_gives_setup_instructions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("HOPSCOTCH_API_KEY", raising=False)
    monkeypatch.setattr("storyforge.pipeline.runner.hopscotch_key_present", lambda: False)
    code = main(["plan", "--prompt", "A town of lies", "--output", str(tmp_path / "no-key")])
    assert code == 1
    assert "HOPSCOTCH_API_KEY" in capsys.readouterr().err


def test_json_events_stdout_is_only_ndjson(tmp_path: Path) -> None:
    env = {**os.environ, "HOPSCOTCH_API_KEY": FAKE_KEY}
    env.pop("STORYFORGE_TESTING", None)
    env.pop("STORYFORGE_LLM_PROVIDER", None)
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "storyforge",
            "generate",
            "--prompt",
            "A town of lies",
            "--renderer",
            "stub",
            "--output",
            str(tmp_path / "json-run"),
            "--json-events",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 1
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    assert lines, completed.stderr
    events = [Event.model_validate_json(line) for line in lines]
    for event in events:
        assert event.job_id and event.timestamp and event.stage
        assert 0.0 <= event.progress <= 1.0
    assert events[-1].status.value == "failed"
    assert events[-1].error and "production runs require" in events[-1].error
    assert "production runs require" in completed.stderr
    assert FAKE_KEY not in completed.stdout + completed.stderr


def test_inspect_missing_run_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["inspect", "--output", str(tmp_path / "missing")]) == 1
    assert "not found" in capsys.readouterr().err


def test_resume_without_state_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "empty").mkdir()
    assert main(["resume", "--output", str(tmp_path / "empty")]) == 2
    assert "nothing to resume" in capsys.readouterr().err


def test_doctor_json_never_prints_key(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code = main(["doctor", "--json", "--output-root", str(tmp_path / "runs")])
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    names = {check["name"] for check in report["checks"]}
    assert {"python", "blender", "ffmpeg", "ffprobe", "hopscotch key", "output dir"} <= names
    key_check = next(check for check in report["checks"] if check["name"] == "hopscotch key")
    assert key_check["detail"] == "found (environment)"
    assert FAKE_KEY not in captured.out + captured.err
    assert code in (0, 1)


def test_doctor_table_output(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    main(["doctor", "--output-root", str(tmp_path / "runs")])
    out = capsys.readouterr().out
    assert "CHECK" in out and "hopscotch key" in out
    assert FAKE_KEY not in out


@pytest.mark.skipif(find_blender() is None, reason="Blender is required")
def test_production_guard_refuses_fixture_tts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from storyforge.audio.tts import FixtureTTS

    monkeypatch.setattr("storyforge.audio.tts.select_tts_provider", lambda **_: FixtureTTS())
    code = main(["plan", "--prompt", "A town of lies", "--output", str(tmp_path / "guard-tts")])
    captured = capsys.readouterr()
    assert code == 1
    assert "production runs require a real TTS provider" in captured.err
