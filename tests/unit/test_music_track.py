"""User-supplied background music: selection order, preparation, CLI and web API plumbing."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fixtures"))

from api_harness import api_client, job_payload

from storyforge.audio import music_track
from storyforge.audio.music_track import (
    PROCEDURAL,
    SILENT,
    MusicTrackError,
    default_track,
    list_tracks,
    prepare_music_track,
    resolve_music_choice,
)
from storyforge.audio.wav import write_wav
from storyforge.video.probe import ffprobe_media


def _tone(path: Path, seconds: float) -> Path:
    times = np.arange(round(seconds * 48000)) / 48000.0
    mono = 0.2 * np.sin(2 * np.pi * 220.0 * times)
    return write_wav(path, np.stack([mono, mono], axis=1))


@pytest.fixture
def music_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.delenv("STORYFORGE_MUSIC_TRACK", raising=False)
    monkeypatch.setattr(music_track, "project_root", lambda: tmp_path)
    (tmp_path / "assets" / "music").mkdir(parents=True)
    return tmp_path


def test_no_tracks_falls_back_to_procedural(music_root: Path) -> None:
    assert default_track() is None
    assert list_tracks() == []
    assert resolve_music_choice() == PROCEDURAL


def test_named_default_track_wins(music_root: Path) -> None:
    music_dir = music_root / "assets" / "music"
    _tone(music_dir / "aaa.wav", 0.5)
    named = _tone(music_dir / "numbers-instrumental-loop.mp3.wav", 0.5)
    named.rename(music_dir / "numbers-instrumental-loop.mp3")
    assert default_track() == music_dir / "numbers-instrumental-loop.mp3"
    assert [path.name for path in list_tracks()] == ["aaa.wav", "numbers-instrumental-loop.mp3"]


def test_any_track_in_folder_is_used_when_named_default_missing(music_root: Path) -> None:
    track = _tone(music_root / "assets" / "music" / "bed.wav", 0.5)
    assert resolve_music_choice() == str(track.resolve())


def test_explicit_choice_and_env_override(music_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _tone(music_root / "assets" / "music" / "bed.wav", 0.5)
    other = _tone(music_root / "other.wav", 0.5)
    assert resolve_music_choice("procedural") == PROCEDURAL
    assert resolve_music_choice("NONE") == SILENT
    assert resolve_music_choice("other.wav") == str(other.resolve())
    monkeypatch.setenv("STORYFORGE_MUSIC_TRACK", "procedural")
    assert resolve_music_choice() == PROCEDURAL
    assert resolve_music_choice(str(other)) == str(other.resolve())


def test_missing_track_is_a_clear_error(music_root: Path) -> None:
    with pytest.raises(MusicTrackError, match="not found"):
        resolve_music_choice("missing.mp3")


@pytest.mark.parametrize(("source_s", "target_s"), [(6.0, 3.5), (1.5, 4.25)])
def test_prepared_bed_has_exact_length(tmp_path: Path, source_s: float, target_s: float) -> None:
    track = _tone(tmp_path / "track.wav", source_s)
    out = prepare_music_track(track, target_s, tmp_path / "music.wav")
    media = ffprobe_media(out)
    assert media.duration_s == pytest.approx(target_s, abs=0.01)
    assert media.audio_codec == "pcm_s16le"


def test_cli_accepts_music_flag() -> None:
    from storyforge.cli import _options_from_args, build_parser

    args = build_parser().parse_args(["generate", "--prompt", "A town of lies", "--music", "procedural"])
    assert args.music == "procedural"
    assert _options_from_args(args, "generate", None).music == "procedural"


def test_api_music_listing_and_validation(tmp_path: Path, music_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from apps.api import jobs as jobs_module

    monkeypatch.setenv("STORYFORGE_TESTING", "1")
    monkeypatch.setenv("FAKE_CLI_DELAY", "0.005")
    monkeypatch.setattr(jobs_module, "project_root", lambda: music_root)
    _tone(music_root / "assets" / "music" / "bed.wav", 0.5)
    with api_client(tmp_path / "api", start_worker=False) as client:
        listing = client.get("/api/music").json()
        assert listing == {"tracks": [{"name": "bed.wav", "default": True}], "default": "bed.wav"}
        assert client.post("/api/jobs", json=job_payload(music="../secret.mp3")).status_code == 422
        assert client.post("/api/jobs", json=job_payload(music="nope.mp3")).status_code == 422
        created = client.post("/api/jobs", json=job_payload(music="bed.wav"))
        assert created.status_code == 201, created.text
        assert created.json()["music"] == "bed.wav"


def test_build_command_passes_music_track_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from apps.api import jobs as jobs_module
    from apps.api.db import JobDatabase

    monkeypatch.setattr(jobs_module, "project_root", lambda: tmp_path)
    database = JobDatabase(tmp_path / "jobs.sqlite3")
    job = database.create_job(
        job_id="job_music",
        prompt="A town of lies",
        duration=120.0,
        mood=None,
        seed=42,
        model=None,
        quality="final",
        output_dir=tmp_path / "out",
        render_options={"music": "bed.wav"},
    )
    command = jobs_module.build_command(["sf"], job)
    assert command[command.index("--music") + 1] == str(tmp_path / "assets" / "music" / "bed.wav")
    database.close()
