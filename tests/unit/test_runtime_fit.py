"""Natural-pace runtime fitting and .env loading."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import storyforge.pipeline.runner as runner_module
from storyforge.config import load_dotenv_file
from storyforge.credentials import sanitize
from storyforge.models.specs import (
    DEFAULT_DURATION_S,
    MAX_DURATION_S,
    MAX_SHOTS,
    MIN_DURATION_S,
    SHOT_ID_PATTERN,
    preferred_word_range,
    shot_target_range,
    word_target_range,
)


def test_duration_range_is_ninety_to_one_fifty() -> None:
    assert (MIN_DURATION_S, DEFAULT_DURATION_S, MAX_DURATION_S) == (90, 120, 150)


def test_word_band_scales_at_natural_pace() -> None:
    # STORYREVISOR.md IV: 280-360 words for 120 s (prefer 300-350), scaled linearly with duration.
    assert word_target_range(120) == (280, 360)
    assert word_target_range(90) == (210, 270)
    assert word_target_range(150) == (350, 450)
    assert preferred_word_range(120) == (300, 350)
    assert preferred_word_range(90) == (225, 262)
    assert preferred_word_range(150) == (375, 438)


@pytest.mark.parametrize("duration", [90, 105, 120, 135, 150])
def test_shot_band_scales_with_duration(duration: int) -> None:
    low, high = shot_target_range(duration)
    assert low <= high <= MAX_SHOTS
    # REVISE2: roughly one shot every 3-3.5 seconds (35-40 shots for 120 s, ~45 for 150 s).
    assert duration / 3.5 - 1 <= low and high <= duration / 3.0


def test_max_shot_ids_fit_the_pattern() -> None:
    import re

    assert re.match(SHOT_ID_PATTERN, f"shot_{MAX_SHOTS:02d}")


def test_adaptive_narration_speed_up_is_gone() -> None:
    for name in (
        "adapted_narration_rate",
        "NARRATION_RATE_PASSES",
        "MAX_NARRATION_RATE_WPM",
        "DURATION_OVERRUN_TOLERANCE",
    ):
        assert not hasattr(runner_module, name)


def test_dotenv_does_not_override_and_hides_secrets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\nexport STORYFORGE_TEST_A=alpha\nSTORYFORGE_TEST_B='beta'\n"
        "STORYFORGE_TEST_API_KEY=zz-secret-value-123\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("STORYFORGE_TEST_B", "preset")
    monkeypatch.delenv("STORYFORGE_TEST_A", raising=False)
    monkeypatch.delenv("STORYFORGE_TEST_API_KEY", raising=False)
    loaded = load_dotenv_file([env_file])
    assert "STORYFORGE_TEST_A" in loaded and "STORYFORGE_TEST_B" not in loaded
    assert os.environ["STORYFORGE_TEST_A"] == "alpha"
    assert os.environ["STORYFORGE_TEST_B"] == "preset"
    assert "zz-secret-value-123" not in sanitize("leak zz-secret-value-123")
    monkeypatch.delenv("STORYFORGE_TEST_A", raising=False)
    monkeypatch.delenv("STORYFORGE_TEST_API_KEY", raising=False)
