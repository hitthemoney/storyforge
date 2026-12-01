"""Complete acceptance-style run: Hopscotch + Blender + real TTS at final quality (slow, opt-in).

Run with ``pytest -m full tests/integration/test_full_story.py``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from storyforge.config import find_blender
from storyforge.credentials import hopscotch_key_present

pytestmark = [pytest.mark.full, pytest.mark.network, pytest.mark.blender]

ACCEPTANCE_PROMPT = (
    "In this town, every lie appears as a number above your head, "
    "but one quiet child is born with a number that never changes"
)


@pytest.mark.skipif(find_blender() is None, reason="Blender is required")
@pytest.mark.skipif(not hopscotch_key_present(), reason="Hopscotch key is required")
def test_full_story_acceptance_command() -> None:
    root = Path(__file__).resolve().parents[2]
    output = root / "runs" / "test-full-story"
    env = {key: value for key, value in os.environ.items() if key not in ("STORYFORGE_TESTING",)}
    env.pop("STORYFORGE_LLM_PROVIDER", None)
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "storyforge",
            "generate",
            "--prompt",
            ACCEPTANCE_PROMPT,
            "--duration",
            "120",
            "--seed",
            "42",
            "--quality",
            "final",
            "--output",
            str(output),
            "--json-events",
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=4 * 3600,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    events = [json.loads(line) for line in completed.stdout.splitlines() if line.strip()]
    assert events[-1]["stage"] == "finalize" and events[-1]["status"] == "completed"
    for name in (
        "final.mp4",
        "preview.mp4",
        "spec.json",
        "storyboard.json",
        "script.txt",
        "manifest.json",
        "metrics.json",
        "logs.ndjson",
    ):
        assert (output / name).exists(), name
    for directory in ("audio", "shots", "frames"):
        assert (output / directory).is_dir(), directory

    from storyforge.video.probe import ffprobe_media

    info = ffprobe_media(output / "final.mp4")
    assert (info.width, info.height) == (1080, 1920)
    assert info.has_video and info.has_audio
    assert 90.0 <= info.duration_s <= 150.0
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["manual_interventions"] == 0
    assert 14 <= metrics["shot_count"] <= 48
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["renderer"] == "voxel"
    assert manifest["llm_provider"] != "fixture"
    assert "fixture" not in (manifest["tts_provider"] or "")
