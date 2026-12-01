"""Caption chunking, timing and ASS layout tests."""

from __future__ import annotations

import itertools
import re
from pathlib import Path

from storyforge.audio.base import ShotAudio, SpokenSegment, WordTiming
from storyforge.audio.tts import estimate_word_timings
from storyforge.captions.ass import (
    CAPTION_SAFE_ZONE,
    EMPHASIS_COLOURS,
    boxes_inside_safe_zone,
    build_caption_segments,
    caption_layout_boxes,
    caption_layout_fractions,
    display_tokens,
    write_ass,
)
from storyforge.models.enums import CameraPreset, StoryMood
from storyforge.models.specs import (
    MAX_CAPTION_CHARS,
    AudioSpec,
    CameraSpec,
    DialogueLine,
    MusicSpec,
    SceneSpec,
    ShotSpec,
    count_words,
)

NARRATION_LINES = [
    "In this town, every lie floats above your head as a glowing number.",
    "Mira learned the rule before she could even read.",
    "Small lies make small numbers. Big lies burn bright red.",
    "Her mother's number blinked whenever she said everything was fine.",
    "At school, the teacher's number climbed during every single lesson.",
    "Nobody talked about it, because talking about it meant admitting your own.",
    "Then the new kid arrived, and his head was completely empty.",
    "No number. Not even a zero.",
    "The whole class stared, waiting for him to slip.",
    "He never did, not once, not even when they pushed him.",
    "Mira followed him home, desperate to understand his secret.",
    "And there, beneath the streetlight, she finally saw it.",
    "Her own number had been glowing the entire time.",
    "She had been lying to herself, every day, about being happy.",
    "So she said the truest thing she knew.",
    "And for the first time, her number disappeared.",
]


def make_scene(dialogue_shot: int | None = 8) -> SceneSpec:
    shots: list[ShotSpec] = []
    beats = ["hook", "rule", "rule", "setup"] + ["escalation"] * 6 + ["twist"] * 4 + ["ending"] * 2
    for index, narration in enumerate(NARRATION_LINES, start=1):
        actors = ["mira", "kid"] if index == dialogue_shot else ["mira"]
        dialogue = (
            [DialogueLine(actor_id="kid", text="Why is everyone staring at me?")] if index == dialogue_shot else []
        )
        shots.append(
            ShotSpec.model_validate(
                {
                    "id": f"shot_{index:02d}",
                    "sequence": index,
                    "beat": beats[index - 1],
                    "description": "A test shot.",
                    "duration_s": 4.5 if index != dialogue_shot else 6.5,
                    "location_id": "street",
                    "actor_ids": actors,
                    "actions": [{"actor_id": actor, "clip": "idle", "expression": "neutral"} for actor in actors],
                    "camera": CameraSpec(preset=CameraPreset.STATIC_MEDIUM).model_dump(),
                    "narration": narration,
                    "dialogue": [line.model_dump() for line in dialogue],
                    "emphasized_words": ["lie", "number", "empty"],
                }
            )
        )
    return SceneSpec(shots=shots, audio=AudioSpec(music=MusicSpec(mood=StoryMood.EERIE)))


def fake_audio(scene: SceneSpec) -> dict[str, ShotAudio]:
    audio: dict[str, ShotAudio] = {}
    for shot in scene.shots:
        narration_s = count_words(shot.narration) / 2.8
        timings = estimate_word_timings(shot.narration, narration_s)
        segments = [SpokenSegment(speaker="narrator", text=shot.narration, start_s=0.0, end_s=narration_s)]
        end = narration_s
        for line in shot.dialogue:
            start = end + 0.22
            line_s = count_words(line.text) / 2.8
            timings += estimate_word_timings(line.text, line_s, lead_s=start)
            segments.append(SpokenSegment(speaker=line.actor_id, text=line.text, start_s=start, end_s=start + line_s))
            end = start + line_s
        audio[shot.id] = ShotAudio(
            shot_id=shot.id, path=None, duration_s=end, provider="fixture", segments=segments, word_timings=timings
        )
    return audio


def shot_starts(scene: SceneSpec) -> dict[str, float]:
    starts: dict[str, float] = {}
    cursor = 0.0
    for shot in scene.shots:
        starts[shot.id] = cursor
        cursor += shot.duration_s
    return starts


def test_segments_have_three_to_eight_words_and_cover_narration() -> None:
    scene = make_scene()
    captioned = build_caption_segments(scene, fake_audio(scene))
    for shot in captioned.shots:
        segments = shot.captions.segments
        assert segments, shot.id
        for segment in segments:
            words = count_words(segment.text)
            assert 1 <= words <= 8
            assert len(segment.text) <= MAX_CAPTION_CHARS
            assert 0.0 <= segment.start_s < segment.end_s <= shot.duration_s
        caption_words = " ".join(segment.text for segment in segments)
        assert count_words(caption_words) == count_words(shot.spoken_text())
        short = [segment for segment in segments if count_words(segment.text) < 3]
        assert len(short) <= 1, [segment.text for segment in segments]


def test_segments_never_overlap_and_follow_word_timings() -> None:
    scene = make_scene()
    audio = fake_audio(scene)
    captioned = build_caption_segments(scene, audio, lead_in_s=0.25)
    for shot in captioned.shots:
        segments = shot.captions.segments
        for previous, current in itertools.pairwise(segments):
            assert current.start_s >= previous.end_s - 1e-6
        first_word = audio[shot.id].word_timings[0]
        assert segments[0].start_s == 0.0
        assert segments[0].start_s <= 0.25 + first_word.start_s
        if len(segments) > 1:
            second_word = audio[shot.id].word_timings[count_words(segments[0].text)]
            assert abs(segments[1].start_s - (0.25 + second_word.start_s)) < 0.01


def test_emphasized_words_are_carried_over() -> None:
    scene = make_scene()
    captioned = build_caption_segments(scene, fake_audio(scene))
    first = captioned.shots[0].captions.segments
    emphasized = [word for segment in first for word in segment.emphasized_words]
    assert "lie" in emphasized
    assert "number" in emphasized


def test_dialogue_segments_do_not_merge_with_narration() -> None:
    scene = make_scene(dialogue_shot=8)
    captioned = build_caption_segments(scene, fake_audio(scene))
    texts = [segment.text for segment in captioned.shot("shot_08").captions.segments]
    assert any("staring" in text for text in texts)
    for text in texts:
        assert not ("zero" in text and "Why" in text)


def test_missing_audio_falls_back_to_estimated_timing() -> None:
    scene = make_scene()
    captioned = build_caption_segments(scene, {})
    for shot in captioned.shots:
        assert shot.captions.segments
        assert shot.captions.segments[-1].end_s <= shot.duration_s


def test_write_ass_layout_timing_and_style(tmp_path: Path) -> None:
    scene = build_caption_segments(make_scene(), fake_audio(make_scene()))
    starts = shot_starts(scene)
    ass_path = write_ass(scene, starts, tmp_path / "captions.ass", width=1080, height=1920)
    content = ass_path.read_text(encoding="utf-8")
    assert "PlayResX: 1080" in content and "PlayResY: 1920" in content
    assert "Arial Black" in content
    assert "\\fad(" in content and "\\t(" in content and "\\k" in content
    assert any(colour in content for colour in EMPHASIS_COLOURS)
    for forbidden in ("AI", "generated", "StoryForge", "watermark"):
        dialogue_text = "\n".join(line for line in content.splitlines() if line.startswith("Dialogue:"))
        plain = re.sub(r"\{[^}]*\}", "", dialogue_text)
        assert forbidden.lower() not in re.sub(r"[^a-z ]", " ", plain.lower()).split()
    events = [line for line in content.splitlines() if line.startswith("Dialogue:")]
    total_segments = sum(len(shot.captions.segments) for shot in scene.shots)
    assert len(events) == total_segments
    boxes = caption_layout_boxes(ass_path)
    assert len(boxes) == len(events)
    for previous, current in itertools.pairwise(boxes):
        assert current[0] >= previous[1] - 1e-6
    first_shot = scene.shots[0]
    assert abs(boxes[0][0] - (starts[first_shot.id] + first_shot.captions.segments[0].start_s)) < 0.011
    second_shot = scene.shots[1]
    second_start = starts[second_shot.id] + second_shot.captions.segments[0].start_s
    assert any(abs(box[0] - second_start) < 0.011 for box in boxes)
    assert "Style: Dialogue" in content and ",Dialogue,," in content


def test_captions_inside_safe_zone_lower_middle(tmp_path: Path) -> None:
    scene = build_caption_segments(make_scene(), fake_audio(make_scene()))
    for width, height in ((1080, 1920), (720, 1280)):
        ass_path = write_ass(scene, shot_starts(scene), tmp_path / f"c_{width}.ass", width=width, height=height)
        assert boxes_inside_safe_zone(ass_path)
        for _start, _end, x0, y0, x1, y1 in caption_layout_fractions(ass_path):
            assert CAPTION_SAFE_ZONE["left"] <= x0 < x1 <= CAPTION_SAFE_ZONE["right"]
            assert CAPTION_SAFE_ZONE["top"] <= y0 < y1 <= CAPTION_SAFE_ZONE["bottom"]
            assert 0.64 <= y1 <= 0.72


def test_long_segment_wraps_to_two_lines(tmp_path: Path) -> None:
    scene = make_scene()
    shot = scene.shots[0]
    long_segment = {
        "text": "Everybody remembered extraordinary moments",
        "start_s": 0.3,
        "end_s": 3.0,
        "emphasized_words": [],
    }
    updated = ShotSpec.model_validate(
        {**shot.model_dump(), "captions": {"style": "storyforge_bold", "segments": [long_segment]}}
    )
    scene = SceneSpec.model_validate(
        {**scene.model_dump(), "shots": [updated.model_dump()] + [s.model_dump() for s in scene.shots[1:]]}
    )
    ass_path = write_ass(scene, shot_starts(scene), tmp_path / "long.ass", width=1080, height=1920)
    first_event = next(line for line in ass_path.read_text().splitlines() if line.startswith("Dialogue:"))
    assert first_event.count("\\N") == 1
    assert boxes_inside_safe_zone(ass_path)


def test_word_timings_model_roundtrip() -> None:
    timing = WordTiming(word="lie", start_s=0.1, end_s=0.3)
    assert timing.end_s > timing.start_s


def test_opening_quote_attaches_to_the_next_word() -> None:
    tokens = [display for display, _word in display_tokens('She grabbed his sleeve. "We have to warn them."')]
    assert tokens == ["She", "grabbed", "his", "sleeve.", '"We', "have", "to", "warn", 'them."']
    assert all(any(char.isalnum() for char in token) for token in tokens)
    assert [display for display, _word in display_tokens("well...(maybe) yes")] == ["well...(", "maybe)", "yes"]
