"""Unit tests for the QA media helpers in ``storyforge.qa.frames``."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
from test_qa_support import HEIGHT, SHIRT_COLOR, WIDTH, write_keyframe

from storyforge.qa import frames


def _solid(hex_color: str, factor: float = 1.0, size: int = 20) -> np.ndarray:
    rgb = np.array(frames.hex_to_rgb(hex_color), dtype=np.float32) * factor
    return np.broadcast_to(np.clip(rgb, 0.0, 1.0), (size, size, 3)).copy()


def test_pair_intervals_handles_unterminated_start() -> None:
    pairs = [
        ("lavfi.black_start", 1.0),
        ("lavfi.black_end", 2.0),
        ("lavfi.black_start", 5.0),
    ]
    intervals = frames._pair_intervals(pairs, "lavfi.black_start", "lavfi.black_end", 8.0)
    assert [(item.start_s, item.end_s) for item in intervals] == [(1.0, 2.0), (5.0, 8.0)]


def test_interval_clipping() -> None:
    interval = frames.Interval(0.0, 3.0)
    assert interval.clipped(0.3, 10.0) == frames.Interval(0.3, 3.0)
    assert interval.clipped(4.0, 10.0) is None


def test_color_presence_tolerates_lighting_changes() -> None:
    assert frames.color_presence_fraction(_solid(SHIRT_COLOR), SHIRT_COLOR) == pytest.approx(1.0)
    assert frames.color_presence_fraction(_solid(SHIRT_COLOR, 0.6), SHIRT_COLOR) > 0.9
    assert frames.color_presence_fraction(_solid("#d64545"), SHIRT_COLOR) == 0.0
    assert frames.color_presence_fraction(_solid("#808080"), SHIRT_COLOR) == 0.0


def test_neutral_target_colors_compare_on_lightness() -> None:
    assert frames.color_presence_fraction(_solid("#333333"), "#333333") == pytest.approx(1.0)
    assert frames.color_presence_fraction(_solid("#3a7bd5"), "#333333") == 0.0


def test_magenta_and_luma_statistics() -> None:
    image = _solid("#202020")
    image[:2, :, :] = frames.hex_to_rgb("#ff00ff")
    assert frames.magenta_fraction(image) == pytest.approx(0.1)
    assert frames.mean_luma(_solid("#000000")) == 0.0
    assert frames.blown_out_fraction(_solid("#ffffff")) == 1.0


def test_crop_normalized_and_frame_numbers() -> None:
    image = np.zeros((100, 50, 3), dtype=np.float32)
    assert frames.crop_normalized(image, 0.2, 0.1, 0.6, 0.5).shape == (40, 20, 3)
    assert frames.crop_normalized(image, 0.5, 0.5, 0.5, 0.5).size == 0
    assert frames.frame_number_from_name(Path("shot_03_frame_0042.png")) == 42
    assert frames.frame_number_from_name(Path("middle.png")) is None


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg is required")
def test_decode_png_through_ffmpeg(tmp_path: Path) -> None:
    keyframe = tmp_path / "frame_0001.png"
    write_keyframe(keyframe)
    assert frames.png_dimensions(keyframe) == (WIDTH, HEIGHT)
    rgb = frames.decode_png(keyframe, work_dir=tmp_path / "work", max_width=90)
    assert rgb.shape == (160, 90, 3)
    region = frames.crop_normalized(rgb, 0.4, 0.4, 0.6, 0.7)
    assert frames.color_presence_fraction(region, SHIRT_COLOR) > 0.9


def test_png_dimensions_rejects_other_files(tmp_path: Path) -> None:
    bogus = tmp_path / "frame.png"
    bogus.write_bytes(b"not a png at all, definitely not")
    with pytest.raises(frames.QAMediaError):
        frames.png_dimensions(bogus)
