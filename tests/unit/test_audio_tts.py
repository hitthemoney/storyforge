"""TTS provider selection, ElevenLabs with mocked HTTP, fixture synthesis, caching and macOS say."""

from __future__ import annotations

import base64
import itertools
import json
import shutil
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from storyforge.audio import tts
from storyforge.audio.base import TTSError, VoiceProfile
from storyforge.audio.tts import (
    ElevenLabsTTS,
    FixtureTTS,
    MacSayTTS,
    OpenAICompatibleTTS,
    assign_voices,
    estimate_word_timings,
    select_tts_provider,
    synthesize_shot_audio,
    word_timings_from_alignment,
)
from storyforge.audio.wav import read_wav
from storyforge.models.enums import (
    BodyBuild,
    CameraPreset,
    CharacterRole,
    FaceStyle,
    HairStyle,
    StoryMood,
)
from storyforge.models.specs import (
    AudioSpec,
    BodyProportions,
    CameraSpec,
    CharacterSpec,
    ClothingPalette,
    HairSpec,
    MusicSpec,
    SceneSpec,
    ShotSpec,
)

FAKE_KEY = "el-test-key-0123456789abcdef"
TTS_ENV = ("ELEVENLABS_API_KEY", "STORYFORGE_TTS_URL", "STORYFORGE_TTS_PROVIDER", "STORYFORGE_TTS_API_KEY")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in (*TTS_ENV, "STORYFORGE_VOICE_PITCH", "STORYFORGE_TTS_MODEL", "STORYFORGE_TTS_VOICE"):
        monkeypatch.delenv(name, raising=False)
    # Hermetic: never pick up real local Kokoro models or probe a real TTS server.
    monkeypatch.setenv("STORYFORGE_KOKORO_DIR", str(tmp_path / "no-kokoro"))
    monkeypatch.setattr(OpenAICompatibleTTS, "reachable", lambda self, timeout_s=3.0: self.available())


def character(character_id: str, role: CharacterRole, build: BodyBuild, hint: str) -> CharacterSpec:
    return CharacterSpec(
        id=character_id,
        name=character_id.title(),
        role=role,
        description=f"{character_id} test character",
        proportions=BodyProportions(build=build),
        skin_color="#c68642",
        clothing=ClothingPalette(shirt="#3355aa", pants="#222222", shoes="#111111"),
        hair=HairSpec(style=HairStyle.SHORT, color="#332211"),
        face_style=FaceStyle.ROUND_EYES,
        voice_hint=hint,
    )


CAST = [
    character("mira", CharacterRole.PROTAGONIST, BodyBuild.CHILD, "young girl"),
    character("theo", CharacterRole.SUPPORTING, BodyBuild.ADULT, "gruff man"),
    character("nana", CharacterRole.SUPPORTING, BodyBuild.ELDER, "kind old woman"),
]


def make_scene() -> SceneSpec:
    shots = []
    for index in range(1, 15):
        dialogue = [{"actor_id": "theo", "text": "Nobody lies here."}] if index == 3 else []
        actors = ["mira", "theo"] if index == 3 else ["mira"]
        shots.append(
            ShotSpec.model_validate(
                {
                    "id": f"shot_{index:02d}",
                    "sequence": index,
                    "beat": "setup",
                    "description": "Test.",
                    "duration_s": 3.0,
                    "location_id": "street",
                    "actor_ids": actors,
                    "actions": [{"actor_id": actor, "clip": "idle", "expression": "neutral"} for actor in actors],
                    "camera": CameraSpec(preset=CameraPreset.CLOSE_UP).model_dump(),
                    "narration": "" if index == 14 else f"Line number {index}, spoken clearly.",
                    "dialogue": dialogue,
                }
            )
        )
    return SceneSpec(shots=shots, audio=AudioSpec(music=MusicSpec(mood=StoryMood.EERIE)))


def test_selection_prefers_elevenlabs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ELEVENLABS_API_KEY", FAKE_KEY)
    monkeypatch.setenv("STORYFORGE_TTS_URL", "https://tts.example.test/v1")
    provider = select_tts_provider()
    assert isinstance(provider, ElevenLabsTTS)
    assert provider.production
    assert FAKE_KEY not in repr(provider.__dict__.get("name"))


def test_selection_openai_compatible_second(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STORYFORGE_TTS_URL", "https://tts.example.test/v1")
    assert isinstance(select_tts_provider(), OpenAICompatibleTTS)


def test_selection_falls_back_to_say_then_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MacSayTTS, "available", lambda self: True)
    assert isinstance(select_tts_provider(), MacSayTTS)
    monkeypatch.setattr(MacSayTTS, "available", lambda self: False)
    with pytest.raises(TTSError):
        select_tts_provider()
    with pytest.raises(TTSError):
        select_tts_provider(testing=True)
    monkeypatch.setenv("STORYFORGE_TESTING", "1")
    assert isinstance(select_tts_provider(testing=True), FixtureTTS)


def test_fixture_never_selected_in_production(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STORYFORGE_TESTING", raising=False)
    with pytest.raises(TTSError):
        select_tts_provider(preferred="fixture")
    with pytest.raises(TTSError):
        select_tts_provider(testing=True, preferred="fixture")
    monkeypatch.setenv("STORYFORGE_TESTING", "1")
    assert isinstance(select_tts_provider(testing=True, preferred="fixture"), FixtureTTS)
    monkeypatch.setenv("STORYFORGE_TTS_PROVIDER", "fixture")
    assert isinstance(select_tts_provider(testing=True), FixtureTTS)


def test_unknown_or_unavailable_preference_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(TTSError):
        select_tts_provider(preferred="nonsense")
    with pytest.raises(TTSError):
        select_tts_provider(preferred="elevenlabs")


def test_estimated_word_timings_are_monotonic_and_fill_duration() -> None:
    timings = estimate_word_timings("Small lies, small numbers. Big lies burn bright!", 3.0, lead_s=0.5)
    assert [timing.word for timing in timings] == ["Small", "lies", "small", "numbers", "Big", "lies", "burn", "bright"]
    for previous, current in itertools.pairwise(timings):
        assert current.start_s >= previous.end_s - 1e-6
    assert timings[0].start_s == pytest.approx(0.5)
    assert timings[-1].end_s == pytest.approx(3.5, abs=0.01)
    pause_after_comma = timings[2].start_s - timings[1].end_s
    assert pause_after_comma > 0.05


def test_alignment_to_word_timings() -> None:
    text = "Hi there, Mira."
    starts = [index * 0.1 for index in range(len(text))]
    ends = [value + 0.1 for value in starts]
    timings = word_timings_from_alignment(list(text), starts, ends)
    assert [timing.word for timing in timings] == ["Hi", "there", "Mira"]
    assert timings[1].start_s == pytest.approx(0.3)
    assert timings[1].end_s == pytest.approx(0.8)


def _mp3_bytes(tmp_path: Path) -> bytes:
    mp3 = tmp_path / "tone.mp3"
    subprocess.run(
        [
            shutil.which("ffmpeg") or "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:duration=1.2",
            "-ar",
            "44100",
            str(mp3),
        ],
        check=True,
    )
    return mp3.read_bytes()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs FFmpeg")
def test_elevenlabs_with_timestamps_mocked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    audio = base64.b64encode(_mp3_bytes(tmp_path)).decode()
    text = "Every lie glows."
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["key"] = request.headers.get("xi-api-key")
        seen["body"] = json.loads(request.content)
        starts = [index * 0.07 for index in range(len(text))]
        return httpx.Response(
            200,
            json={
                "audio_base64": audio,
                "alignment": {
                    "characters": list(text),
                    "character_start_times_seconds": starts,
                    "character_end_times_seconds": [value + 0.07 for value in starts],
                },
            },
        )

    real_client = httpx.Client
    monkeypatch.setattr(
        tts.httpx, "Client", lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs)
    )
    provider = ElevenLabsTTS(api_key=FAKE_KEY)
    voice = provider.voice_for("narrator", 0)
    result = provider.synthesize(text, voice, tmp_path / "out.wav")
    assert "/with-timestamps" in str(seen["url"]) and voice.voice_id in str(seen["url"])
    assert seen["key"] == FAKE_KEY
    assert seen["body"]["text"] == text  # type: ignore[index]
    samples, rate = read_wav(tmp_path / "out.wav")
    assert rate == 48000 and samples.shape[1] == 1
    assert result.duration_s == pytest.approx(1.2, abs=0.1)
    assert result.word_timings is not None
    assert [timing.word for timing in result.word_timings] == ["Every", "lie", "glows"]


def test_elevenlabs_errors_are_sanitized(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text=f"invalid api key {request.headers.get('xi-api-key')}")

    real_client = httpx.Client
    monkeypatch.setattr(
        tts.httpx, "Client", lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs)
    )
    provider = ElevenLabsTTS(api_key=FAKE_KEY)
    with pytest.raises(TTSError) as caught:
        provider.synthesize("Hello there.", provider.voice_for("narrator", 0), tmp_path / "x.wav")
    assert FAKE_KEY not in str(caught.value)
    assert "401" in str(caught.value)


def test_voice_assignment_is_distinct_and_deterministic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STORYFORGE_TESTING", "1")
    for provider in (FixtureTTS(), ElevenLabsTTS(api_key=FAKE_KEY), OpenAICompatibleTTS()):
        first = assign_voices(provider, CAST)
        second = assign_voices(provider, CAST)
        assert first == second
        voice_ids = [profile.voice_id for profile in first.values()]
        assert len(set(voice_ids)) == len(voice_ids), provider.name


def test_fixture_shot_audio_and_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("STORYFORGE_TESTING", "1")
    provider = FixtureTTS()
    scene = make_scene()
    out_dir = tmp_path / "audio" / "narration"
    results = synthesize_shot_audio(provider, scene, CAST, out_dir, narration_rate_wpm=170)
    assert set(results) == {shot.id for shot in scene.shots}
    assert results["shot_14"].path is None
    for shot in scene.shots[:13]:
        audio = results[shot.id]
        assert audio.path == str(out_dir / f"{shot.id}.wav")
        samples, rate = read_wav(Path(audio.path))
        assert rate == 48000 and samples.shape[1] == 1
        assert audio.duration_s == pytest.approx(samples.shape[0] / rate, abs=1e-3)
        assert audio.provider == "fixture"
        assert len(audio.word_timings) == len(shot.spoken_text().replace(",", "").replace(".", "").split())
        assert audio.word_timings[-1].end_s <= audio.duration_s + 1e-6
    dialogue_shot = results["shot_03"]
    assert [segment.speaker for segment in dialogue_shot.segments] == ["narrator", "theo"]
    assert dialogue_shot.segments[1].start_s >= dialogue_shot.segments[0].end_s + 0.1

    def explode(self: FixtureTTS, text: str, voice: VoiceProfile, out_path: Path) -> None:
        raise AssertionError("cache miss: synthesis should not run again")

    monkeypatch.setattr(FixtureTTS, "synthesize", explode)
    cached = synthesize_shot_audio(provider, scene, CAST, out_dir, narration_rate_wpm=170)
    assert cached == results


def test_fixture_refuses_outside_tests(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("STORYFORGE_TESTING", raising=False)
    with pytest.raises(TTSError):
        synthesize_shot_audio(FixtureTTS(), make_scene(), CAST, tmp_path)


@pytest.mark.skipif(sys.platform != "darwin" or shutil.which("say") is None, reason="needs macOS say")
def test_macos_say_integration(tmp_path: Path) -> None:
    provider = MacSayTTS()
    assert provider.available()
    narrator = provider.voice_for("narrator", 0)
    assert narrator.voice_id in provider.voices()
    voices = assign_voices(provider, CAST)
    assert len({profile.voice_id for profile in voices.values()}) == len(voices)
    result = provider.synthesize("Every lie appears above your head.", narrator, tmp_path / "say.wav")
    samples, rate = read_wav(tmp_path / "say.wav")
    assert rate == 48000 and samples.shape[1] == 1
    assert 1.0 < result.duration_s < 6.0
    assert float(abs(samples).max()) > 0.05


def test_aligned_timings_snap_clauses_to_pauses() -> None:
    import numpy as np

    from storyforge.audio.tts import aligned_word_timings, detect_pauses

    rate = 48000
    tone = 0.4 * np.sin(2 * np.pi * 180 * np.arange(int(1.0 * rate)) / rate)
    gap = np.zeros(int(0.2 * rate))
    samples = np.concatenate([tone, gap, tone[: int(0.6 * rate)]])
    pauses = detect_pauses(samples, rate)
    assert len(pauses) == 1
    assert pauses[0][0] == pytest.approx(1.0, abs=0.02)
    timings = aligned_word_timings("Short opening words here, then two.", samples, rate, lead_s=1.0)
    assert [timing.word for timing in timings][-2:] == ["then", "two"]
    assert timings[3].end_s == pytest.approx(2.0, abs=0.02)
    assert timings[4].start_s == pytest.approx(2.2, abs=0.02)
