"""REVISE2 pace and voice: TTS speed, tighter gaps, faster cuts, first line < 1 s, emotion-aware delivery."""

from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from storyforge.agents.drafts import ShotDraft
from storyforge.audio import tts
from storyforge.audio.base import (
    DEFAULT_TTS_SPEED,
    ShotAudio,
    VoiceProfile,
    WordTiming,
    effective_speed,
    parse_tts_speed,
)
from storyforge.audio.delivery import (
    DELIVERY_PARAMS,
    LIMITER_CEILING,
    NARRATION_DELIVERY_STRENGTH,
    coerce_delivery,
    delivery_filters,
    delivery_params,
    delivery_text,
)
from storyforge.audio.kokoro import KOKORO_NARRATOR_VOICE, KokoroTTS
from storyforge.audio.tts import (
    FixtureTTS,
    MacSayTTS,
    OpenAICompatibleTTS,
    _cache_key,
    apply_pitch_shift,
    assign_voices,
    dialogue_delivery,
    narration_delivery,
    say_rate_wpm,
    synthesize_shot,
    synthesize_shot_audio,
    tts_signature,
    voice_filter_chain,
    with_delivery,
)
from storyforge.audio.wav import read_wav, write_wav
from storyforge.captions.ass import YELL_COLOUR, build_caption_segments, write_ass
from storyforge.models.enums import CameraPreset, Delivery, Expression, Severity, StoryMood
from storyforge.models.specs import (
    MAX_FINAL_SHOT_DURATION_S,
    MAX_SHOT_DURATION_S,
    MAX_SHOTS,
    SECONDS_PER_SHOT_MAX,
    SECONDS_PER_SHOT_MIN,
    WORDS_PER_SECOND_MAX,
    WORDS_PER_SECOND_MIN,
    WORDS_PER_SECOND_TARGET,
    AudioSpec,
    CameraSpec,
    DialogueLine,
    MusicSpec,
    SceneSpec,
    ShotSpec,
    shot_target_range,
)
from storyforge.qa import checks
from storyforge.timing import (
    FADE_IN_S,
    FINAL_HOLD_S,
    FIRST_LINE_DEADLINE_S,
    MAX_NARRATION_WORDS_PER_SHOT,
    NARRATION_LEAD_IN_S,
    NARRATION_TAIL_S,
)
from tests.unit.test_audio_tts import CAST


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in (
        "STORYFORGE_TTS_SPEED",
        "STORYFORGE_VOICE_PITCH",
        "STORYFORGE_KOKORO_VOICE",
        "STORYFORGE_TTS_URL",
        "STORYFORGE_TTS_MODEL",
        "STORYFORGE_TTS_VOICE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("STORYFORGE_KOKORO_DIR", str(tmp_path / "no-kokoro"))
    monkeypatch.setenv("STORYFORGE_TESTING", "1")


def _shot(index: int, **overrides: object) -> ShotSpec:
    actors = overrides.pop("actors", ["mira", "theo"])
    expressions = overrides.pop("expressions", {})
    data: dict[str, object] = {
        "id": f"shot_{index:02d}",
        "sequence": index,
        "beat": "setup",
        "description": "Test.",
        "duration_s": 3.0,
        "location_id": "street",
        "actor_ids": actors,
        "actions": [
            {"actor_id": actor, "clip": "idle", "expression": expressions.get(actor, "neutral")}  # type: ignore[union-attr]
            for actor in actors  # type: ignore[union-attr]
        ],
        "camera": CameraSpec(preset=CameraPreset.CLOSE_UP).model_dump(),
        "narration": f"Line number {index}, spoken clearly.",
    }
    data.update(overrides)
    return ShotSpec.model_validate(data)


def _scene(shots: list[ShotSpec]) -> SceneSpec:
    padded = list(shots)
    while len(padded) < 14:
        padded.append(_shot(len(padded) + 1))
    return SceneSpec(shots=padded, audio=AudioSpec(music=MusicSpec(mood=StoryMood.EERIE)))


# ---------------------------------------------------------------------------
# Speed
# ---------------------------------------------------------------------------


def test_tts_speed_default_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    assert pytest.approx(1.1) == DEFAULT_TTS_SPEED
    assert KokoroTTS().tts_speed() == pytest.approx(1.1)
    assert MacSayTTS().tts_speed() == pytest.approx(1.1)
    monkeypatch.setenv("STORYFORGE_TTS_SPEED", "1.25")
    assert KokoroTTS().tts_speed() == pytest.approx(1.25)
    monkeypatch.setenv("STORYFORGE_TTS_SPEED", "fast")
    assert KokoroTTS().tts_speed() == pytest.approx(1.1)
    assert parse_tts_speed("9") == 2.0
    assert parse_tts_speed("0.1") == 0.5
    assert parse_tts_speed("-1") is None
    assert parse_tts_speed("") is None
    assert parse_tts_speed("inf") is None


def test_speed_reaches_every_voice_and_pitch_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    voices = assign_voices(KokoroTTS(), CAST)
    assert all(profile.speed == pytest.approx(1.1) for profile in voices.values())
    assert voices["narrator"].pitch_semitones == 1.0  # female protagonist -> af_heart +1 st
    monkeypatch.setenv("STORYFORGE_TTS_SPEED", "1.0")
    assert assign_voices(KokoroTTS(), CAST)["narrator"].pitch_semitones == 1.0


def test_provider_speed_mapping() -> None:
    voice = VoiceProfile(role="narrator", voice_id="af_sarah", rate_wpm=170, speed=1.1)
    assert effective_speed(voice) == pytest.approx(1.1)
    assert effective_speed(voice.model_copy(update={"speed": 1.9}), 0.7, 1.2) == pytest.approx(1.2)
    assert say_rate_wpm(voice) == 187
    assert say_rate_wpm(voice.model_copy(update={"speed": 0.88})) == 150


def test_kokoro_and_openai_receive_the_speed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from storyforge.audio import kokoro

    calls: list[float] = []

    def fake_samples(text: str, voice: str, *, speed: float = 1.0) -> tuple[np.ndarray, int]:
        calls.append(speed)
        return 0.2 * np.sin(np.arange(24000) / 10.0), 24000

    monkeypatch.setattr(kokoro, "kokoro_synthesize_samples", fake_samples)
    voice = VoiceProfile(role="narrator", voice_id="af_sarah", speed=1.1)
    KokoroTTS().synthesize("Hello.", voice, tmp_path / "k.wav")
    assert calls == [pytest.approx(1.1)]

    payloads: list[dict[str, object]] = []

    class _Response:
        content = write_wav(tmp_path / "o.wav", np.zeros(4800), 48000).read_bytes()

    def fake_post(url: str, **kwargs: object) -> _Response:
        payloads.append(kwargs["payload"])  # type: ignore[arg-type]
        return _Response()

    monkeypatch.setenv("STORYFORGE_TTS_URL", "http://localhost:8880/v1")
    monkeypatch.setattr(tts, "_post_with_retries", fake_post)
    OpenAICompatibleTTS().synthesize("Hello.", voice, tmp_path / "out.wav")
    assert payloads[0]["speed"] == pytest.approx(1.1)


def test_cache_key_and_signature_include_speed_and_delivery(monkeypatch: pytest.MonkeyPatch) -> None:
    voice = VoiceProfile(role="narrator", voice_id="af_sarah", speed=1.1)
    base = _cache_key([("narrator", "Hi.", voice)], KokoroTTS())
    assert base != _cache_key([("narrator", "Hi.", voice.model_copy(update={"speed": 1.0}))], KokoroTTS())
    yelled = voice.model_copy(update={"delivery": Delivery.YELL})
    assert base != _cache_key([("narrator", "Hi.", yelled)], KokoroTTS())
    milder = yelled.model_copy(update={"delivery_strength": 0.5})
    assert _cache_key([("narrator", "Hi.", yelled)], KokoroTTS()) != _cache_key(
        [("narrator", "Hi.", milder)], KokoroTTS()
    )
    first = tts_signature(KokoroTTS())
    assert "|speed=1.100" in first
    monkeypatch.setenv("STORYFORGE_TTS_SPEED", "1.2")
    assert tts_signature(KokoroTTS()) != first


def test_fixture_speech_is_faster_at_higher_speed(tmp_path: Path) -> None:
    provider = FixtureTTS()
    text = "Every lie floats above your head, and nobody looks up."
    slow = provider.voice_for("narrator", 0).model_copy(update={"speed": 1.0})
    fast = slow.model_copy(update={"speed": 1.1})
    slow_audio = synthesize_shot(provider, "slow", [("narrator", text, slow)], tmp_path / "a")
    fast_audio = synthesize_shot(provider, "fast", [("narrator", text, fast)], tmp_path / "b")
    assert fast_audio.duration_s < slow_audio.duration_s * 0.95


def test_manifest_and_metrics_record_tts_speed() -> None:
    from storyforge.models.reports import RunManifest, RunMetrics

    assert "tts_speed" in RunManifest.model_fields
    assert "tts_speed" in RunMetrics.model_fields


def test_kokoro_default_narrator_is_the_measured_most_expressive_voice() -> None:
    assert KOKORO_NARRATOR_VOICE == "af_sarah"
    assert KokoroTTS().narrator_pitch_semitones() == 0.0


# ---------------------------------------------------------------------------
# Timing constants and shot lengths
# ---------------------------------------------------------------------------


def test_tight_gap_constants() -> None:
    assert pytest.approx(0.1) == NARRATION_LEAD_IN_S
    assert pytest.approx(0.2) == NARRATION_TAIL_S
    assert pytest.approx(1.6) == FINAL_HOLD_S
    assert FIRST_LINE_DEADLINE_S == 1.0
    # The opening line (lead-in + the ~40 ms trim pad) starts well before 1 s even under the fade-in.
    assert NARRATION_LEAD_IN_S + tts.TRIM_KEEP_S < FIRST_LINE_DEADLINE_S
    assert max(NARRATION_LEAD_IN_S, FADE_IN_S) < FIRST_LINE_DEADLINE_S


def test_cut_rhythm_constants() -> None:
    assert (SECONDS_PER_SHOT_MIN, SECONDS_PER_SHOT_MAX) == (3.0, 3.5)
    assert MAX_SHOT_DURATION_S == 6.0
    assert MAX_FINAL_SHOT_DURATION_S == 8.0
    assert 10 <= MAX_NARRATION_WORDS_PER_SHOT <= 12
    low, high = shot_target_range(120)
    assert low >= 34 and high <= 40
    assert shot_target_range(150)[1] >= 45
    assert MAX_SHOTS >= 45


def test_word_band_lands_near_the_requested_runtime() -> None:
    """Model a 120 s story at the measured Kokoro pace and check it lands inside the duration band."""
    spoken_wps = 3.47  # measured words/s of Kokoro speech at speed 1.1 (docs/voice-and-pacing.md)
    for duration in (90, 120, 150):
        shots = (shot_target_range(duration)[0] + shot_target_range(duration)[1]) / 2
        gaps = shots * (NARRATION_LEAD_IN_S + NARRATION_TAIL_S) + FINAL_HOLD_S
        for wps in (WORDS_PER_SECOND_MIN, WORDS_PER_SECOND_TARGET, WORDS_PER_SECOND_MAX):
            natural = duration * wps / spoken_wps + gaps
            # Retiming pads short stories up to 40%, never compresses long ones: stay under 150 s.
            assert natural <= 150
            assert natural * 1.4 >= duration
        assert duration * WORDS_PER_SECOND_TARGET / spoken_wps + gaps == pytest.approx(duration * 0.89, rel=0.05)


def test_final_shot_may_exceed_six_seconds_but_validation_warns_on_others() -> None:
    long_final = _shot(14, duration_s=7.5)
    long_middle = _shot(5, duration_s=7.0)
    assert long_final.duration_s == 7.5 and long_middle.duration_s == 7.0
    with pytest.raises(ValueError):
        _shot(3, duration_s=MAX_FINAL_SHOT_DURATION_S + 0.5)


def test_validator_flags_long_non_final_shots_as_pacing_warnings() -> None:
    from storyforge.agents.director import run_director
    from storyforge.agents.writer import run_writer
    from storyforge.models import ProjectSpec, RenderSettings
    from storyforge.pipeline.planner import build_scene
    from storyforge.pipeline.validation import validate_project
    from storyforge.providers.fixture import FixtureProvider

    prompt = "In this town, every lie appears as a number above your head"
    story, _ = run_writer(FixtureProvider(), prompt=prompt, duration_s=120, seed=4)
    draft, _ = run_director(FixtureProvider(), story=story, duration_s=120, seed=4)
    scene = build_scene(story, draft, duration_s=120, seed=4)
    shots = list(scene.shots)
    shots[2] = shots[2].model_copy(update={"duration_s": 7.0})
    project = ProjectSpec(
        job_id="job_pace",
        prompt=prompt,
        seed=4,
        model="fixture",
        story=story,
        scene=scene.model_copy(update={"shots": shots}),
        render=RenderSettings(),
    )
    report = validate_project(project)
    issues = [issue for issue in report.issues if issue.code == "shot_long_for_pace"]
    assert issues and issues[0].severity == Severity.WARNING and issues[0].shot_ids == [shots[2].id]
    assert all(issue.code != "shot_too_long" for issue in report.issues)
    assert all(len(shot.narration.split()) <= 2 * MAX_NARRATION_WORDS_PER_SHOT for shot in scene.shots)


# ---------------------------------------------------------------------------
# First line within one second
# ---------------------------------------------------------------------------


def _audio(shot_id: str, first_word_s: float = 0.04) -> ShotAudio:
    return ShotAudio(
        shot_id=shot_id,
        path=None,
        duration_s=1.5,
        provider="fixture",
        word_timings=[WordTiming(word="Line", start_s=first_word_s, end_s=first_word_s + 0.3)],
    )


def _opening_state(scene: SceneSpec, audio: dict[str, ShotAudio]) -> SimpleNamespace:
    project = SimpleNamespace(scene=scene)
    return SimpleNamespace(project=project, shot_audio=audio, collector=checks._Collector())


def test_first_narration_starts_before_one_second() -> None:
    scene = _scene([_shot(1)])
    audio = {"shot_01": _audio("shot_01")}
    start = checks.first_narration_start_s(SimpleNamespace(scene=scene), audio)  # type: ignore[arg-type]
    assert start == pytest.approx(NARRATION_LEAD_IN_S + 0.04)
    state = _opening_state(scene, audio)
    checks._check_opening_line(state)  # type: ignore[arg-type]
    assert not state.collector.issues
    assert state.collector.details["first_narration_start_s"] == pytest.approx(0.14)


def test_late_opening_line_is_a_warning() -> None:
    scene = _scene([_shot(1, narration=""), _shot(2)])
    audio = {"shot_02": _audio("shot_02")}
    state = _opening_state(scene, audio)
    checks._check_opening_line(state)  # type: ignore[arg-type]
    issue = state.collector.issues[0]
    assert issue.code == "opening_line_late" and issue.severity == Severity.WARNING
    assert state.collector.details["first_narration_start_s"] == pytest.approx(3.0 + 0.14)


def test_opening_line_check_is_registered_in_run_qa() -> None:
    import inspect

    assert "opening_line_early" in inspect.getsource(checks.run_qa)


# ---------------------------------------------------------------------------
# Delivery
# ---------------------------------------------------------------------------


def test_delivery_parameter_table() -> None:
    yell = DELIVERY_PARAMS[Delivery.YELL]
    assert (yell.speed, yell.pitch_semitones, yell.gain_db) == (1.12, 1.5, 5.0)
    assert yell.saturate and yell.compress and yell.exclaim
    sad = DELIVERY_PARAMS[Delivery.SAD]
    assert (sad.speed, sad.pitch_semitones, sad.gain_db) == (0.88, -1.0, -3.0)
    assert DELIVERY_PARAMS[Delivery.ANGRY].speed == 1.08 and DELIVERY_PARAMS[Delivery.ANGRY].gain_db == 3.0
    assert DELIVERY_PARAMS[Delivery.EXCITED].pitch_semitones == 1.0
    assert DELIVERY_PARAMS[Delivery.WHISPER].highpass_hz > 0 and DELIVERY_PARAMS[Delivery.WHISPER].gain_db == -4.0
    assert DELIVERY_PARAMS[Delivery.AFRAID].tremolo_depth > 0
    assert DELIVERY_PARAMS[Delivery.COLD].speed == 0.95
    assert set(DELIVERY_PARAMS) == set(Delivery)
    assert DELIVERY_PARAMS[Delivery.NEUTRAL].neutral


def test_delivery_strength_scales_toward_neutral() -> None:
    half = delivery_params(Delivery.YELL, NARRATION_DELIVERY_STRENGTH)
    assert half.speed == pytest.approx(1.06)
    assert half.pitch_semitones == pytest.approx(0.75)
    assert half.gain_db == pytest.approx(2.5)
    assert not half.saturate and not half.exclaim
    assert delivery_params(Delivery.SAD, 0.0).neutral
    assert coerce_delivery("SHOUT") == Delivery.NEUTRAL
    assert coerce_delivery("Yell") == Delivery.YELL


def test_delivery_filter_construction() -> None:
    assert delivery_filters(delivery_params(Delivery.NEUTRAL)) == []
    yell = delivery_filters(delivery_params(Delivery.YELL))
    assert yell[0].startswith("acompressor=")
    assert "volume=+5.00dB" in yell
    assert any(item.startswith("asoftclip=type=tanh") for item in yell)
    assert yell[-1] == f"alimiter=limit={LIMITER_CEILING}:level=0:attack=3:release=60"
    sad = delivery_filters(delivery_params(Delivery.SAD))
    assert sad == ["lowpass=f=5200:p=2", "volume=-3.00dB"]
    whisper = delivery_filters(delivery_params(Delivery.WHISPER))
    assert whisper[0] == "highpass=f=320:p=2" and "volume=-4.00dB" in whisper
    assert not any(item.startswith("alimiter") for item in whisper)
    afraid = delivery_filters(delivery_params(Delivery.AFRAID))
    assert afraid == ["tremolo=f=6.00:d=0.180"]
    chain = voice_filter_chain(3.0, 48000, yell, rubberband=True)
    assert chain.startswith("asetrate=") and chain.endswith(yell[-1])
    assert voice_filter_chain(0.0, 48000, [], rubberband=True) == ""


def test_yelled_text_ends_with_an_exclamation_and_punctuation_is_kept() -> None:
    yell = delivery_params(Delivery.YELL)
    assert delivery_text("Get out of the house.", yell) == "Get out of the house!"
    assert delivery_text("Run", yell) == "Run!"
    assert delivery_text('"Stop."', yell) == '"Stop!"'
    assert delivery_text("Who's there?", yell) == "Who's there?"
    neutral = delivery_params(Delivery.NEUTRAL)
    text = "Don't open it — whatever you hear... don't! Why?"
    assert delivery_text(text, neutral) == text


def test_with_delivery_adjusts_speed_and_pitch() -> None:
    narrator = VoiceProfile(role="narrator", voice_id="af_sarah", speed=1.1, pitch_semitones=2.0)
    assert with_delivery(narrator, Delivery.NEUTRAL) is narrator
    yelled = with_delivery(narrator, Delivery.YELL)
    assert yelled.speed == pytest.approx(1.1 * 1.12, abs=1e-3)
    assert yelled.pitch_semitones == pytest.approx(3.5)
    assert yelled.delivery == Delivery.YELL and yelled.delivery_strength == 1.0
    sad = with_delivery(narrator, Delivery.SAD, NARRATION_DELIVERY_STRENGTH)
    assert sad.speed == pytest.approx(1.1 * 0.94, abs=1e-3)
    assert sad.pitch_semitones == pytest.approx(1.5)


def test_narration_and_dialogue_delivery_fallbacks() -> None:
    explicit = _shot(1, narration_delivery="afraid")
    assert narration_delivery(explicit) == Delivery.AFRAID
    acted = _shot(2, expressions={"mira": "crying", "theo": "sad"})
    assert narration_delivery(acted) == Delivery.SAD
    assert narration_delivery(_shot(3)) == Delivery.NEUTRAL
    line = DialogueLine(actor_id="theo", text="Leave her alone.")
    angry = _shot(4, expressions={"theo": Expression.ANGRY.value}, dialogue=[line.model_dump()])
    assert dialogue_delivery(angry, angry.dialogue[0]) == Delivery.ANGRY
    tagged = DialogueLine(actor_id="theo", text="Run!", delivery="yell")
    assert dialogue_delivery(angry, tagged) == Delivery.YELL


def test_specs_without_delivery_stay_valid() -> None:
    line = DialogueLine.model_validate({"actor_id": "theo", "text": "Nobody lies here."})
    assert line.delivery == Delivery.NEUTRAL
    shot = _shot(1)
    assert shot.narration_delivery == Delivery.NEUTRAL
    legacy = shot.model_dump(mode="json")
    legacy.pop("narration_delivery")
    for item in legacy["dialogue"]:
        item.pop("delivery", None)
    assert ShotSpec.model_validate(legacy).narration_delivery == Delivery.NEUTRAL
    draft = ShotDraft.model_validate(
        {
            "beat": "hook",
            "description": "A girl at the gate.",
            "location_id": "street",
            "narration": "It begins.",
            "camera": {"preset": "close_up"},
            "dialogue": [{"actor_id": "mira", "text": "Hello?"}],
        }
    )
    assert draft.narration_delivery == Delivery.NEUTRAL and draft.dialogue[0].delivery == Delivery.NEUTRAL
    with pytest.raises(ValueError):
        DialogueLine.model_validate({"actor_id": "theo", "text": "Hi.", "delivery": "sing"})


def test_shot_synthesis_applies_delivery(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: list[tuple[str, str, float, float]] = []
    original = FixtureTTS.synthesize

    def spy(self: FixtureTTS, text: str, voice: VoiceProfile, out_path: Path):  # type: ignore[no-untyped-def]
        seen.append((voice.role, text, voice.speed, voice.pitch_semitones))
        return original(self, text, voice, out_path)

    filter_chains: list[list[str] | None] = []

    def fake_shift(source: Path, destination: Path, semitones: float, filters: list[str] | None = None) -> Path:
        filter_chains.append(filters)
        samples, rate = read_wav(source)
        write_wav(destination, samples[:, 0], rate)
        return destination

    monkeypatch.setattr(FixtureTTS, "synthesize", spy)
    monkeypatch.setattr(tts, "apply_pitch_shift", fake_shift)
    yell = DialogueLine(actor_id="theo", text="Get away from the well.", delivery="yell")
    shots = [_shot(1, narration_delivery="sad", dialogue=[yell.model_dump()])]
    audio = synthesize_shot_audio(FixtureTTS(), _scene(shots), CAST, tmp_path)
    narrator_call = next(call for call in seen if call[0] == "narrator")
    theo_call = next(call for call in seen if call[0] == "theo")
    assert narrator_call[2] == pytest.approx(1.1 * 0.94, abs=1e-3)
    assert theo_call[1] == "Get away from the well!"
    assert theo_call[2] == pytest.approx(1.1 * 1.12, abs=1e-3)
    assert theo_call[3] == pytest.approx(1.5)
    assert any(chain and "volume=+5.00dB" in chain for chain in filter_chains)
    # Captions and segments keep the original text; durations come from the processed audio.
    segments = audio["shot_01"].segments
    assert segments[1].text == "Get away from the well."
    assert audio["shot_01"].duration_s == pytest.approx(segments[-1].end_s, abs=0.01)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs FFmpeg")
def test_delivery_processing_keeps_sample_count_and_changes_level(tmp_path: Path) -> None:
    rate = 48000
    tone = 0.2 * np.sin(2 * np.pi * 220.0 * np.arange(int(1.0 * rate)) / rate)
    source = write_wav(tmp_path / "tone.wav", tone, rate)
    loud = apply_pitch_shift(source, tmp_path / "loud.wav", 0.0, delivery_filters(delivery_params(Delivery.YELL)))
    soft = apply_pitch_shift(source, tmp_path / "soft.wav", 0.0, delivery_filters(delivery_params(Delivery.SAD)))
    loud_samples, _ = read_wav(loud)
    soft_samples, _ = read_wav(soft)
    assert loud_samples.shape[0] == tone.size == soft_samples.shape[0]
    rms = lambda samples: float(np.sqrt(np.mean(np.square(samples))))  # noqa: E731
    assert rms(loud_samples) > rms(tone) * 1.3
    assert rms(soft_samples) < rms(tone) * 0.8
    assert float(np.max(np.abs(loud_samples))) <= LIMITER_CEILING + 0.02


def test_yelled_dialogue_captions_are_emphasized(tmp_path: Path) -> None:
    yell = DialogueLine(actor_id="theo", text="Get away from the well!", delivery="yell")
    calm = DialogueLine(actor_id="theo", text="It is only water.")
    shots = [
        _shot(1, dialogue=[yell.model_dump()], duration_s=5.0),
        _shot(2, dialogue=[calm.model_dump()], duration_s=5.0),
    ]
    scene = _scene(shots)
    audio = {}
    for shot in scene.shots:
        timings = tts.estimate_word_timings(shot.spoken_text(), 2.5)
        audio[shot.id] = ShotAudio(shot_id=shot.id, duration_s=2.5, provider="fixture", word_timings=timings)
    scene = build_caption_segments(scene, audio)
    starts: dict[str, float] = {}
    cursor = 0.0
    for shot in scene.shots:
        starts[shot.id] = cursor
        cursor += shot.duration_s
    content = write_ass(scene, starts, tmp_path / "c.ass", width=1080, height=1920).read_text(encoding="utf-8")
    yelled = [line for line in content.splitlines() if line.startswith("Dialogue:") and "well" in line]
    calm_lines = [line for line in content.splitlines() if line.startswith("Dialogue:") and "water" in line]
    assert yelled and YELL_COLOUR in yelled[0]
    assert calm_lines and YELL_COLOUR not in calm_lines[0]
