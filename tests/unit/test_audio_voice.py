"""Narrator voice: provider order with local Kokoro, pitch shifting, voice casting and manifest fields."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from storyforge.audio import kokoro, tts
from storyforge.audio.base import VoiceProfile, parse_pitch_semitones
from storyforge.audio.kokoro import (
    KOKORO_MODEL_FILE,
    KOKORO_VOICES_FILE,
    KokoroTTS,
    kokoro_models_present,
    kokoro_voice_for,
)
from storyforge.audio.tts import (
    ElevenLabsTTS,
    FixtureTTS,
    MacSayTTS,
    OpenAICompatibleTTS,
    _cache_key,
    apply_pitch_shift,
    assign_voices,
    pick_say_narrator,
    pitch_filter,
    protagonist_gender,
    select_tts_provider,
    synthesize_shot,
    tts_signature,
)
from storyforge.audio.wav import read_wav, write_wav
from storyforge.models.reports import RunManifest, RunMetrics
from storyforge.pipeline.manifest import build_manifest
from storyforge.pipeline.state import RunPaths

ROOT = Path(__file__).resolve().parents[2]
VOICE_ENV = (
    "ELEVENLABS_API_KEY",
    "ELEVENLABS_VOICE_ID",
    "STORYFORGE_TTS_URL",
    "STORYFORGE_TTS_PROVIDER",
    "STORYFORGE_TTS_API_KEY",
    "STORYFORGE_TTS_MODEL",
    "STORYFORGE_TTS_VOICE",
    "STORYFORGE_VOICE_PITCH",
    "STORYFORGE_SAY_VOICE",
    "STORYFORGE_KOKORO_VOICE",
    "STORYFORGE_TTS_SPEED",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in VOICE_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("STORYFORGE_KOKORO_DIR", str(tmp_path / "no-kokoro"))
    monkeypatch.setattr(OpenAICompatibleTTS, "reachable", lambda self, timeout_s=3.0: self.available())


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"sf_script_{name}", ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _fake_models(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / KOKORO_MODEL_FILE).open("wb") as handle:
        handle.truncate(2_000_000)
    (directory / KOKORO_VOICES_FILE).write_bytes(b"voices")


# ---------------------------------------------------------------------------
# Provider selection
# ---------------------------------------------------------------------------


def test_provider_order_elevenlabs_openai_kokoro_say_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(KokoroTTS, "available", lambda self: True)
    monkeypatch.setattr(MacSayTTS, "available", lambda self: True)
    monkeypatch.setenv("ELEVENLABS_API_KEY", "el-test-key-0123456789abcdef")
    monkeypatch.setenv("STORYFORGE_TTS_URL", "http://localhost:8880/v1")
    assert isinstance(select_tts_provider(), ElevenLabsTTS)
    monkeypatch.delenv("ELEVENLABS_API_KEY")
    assert isinstance(select_tts_provider(), OpenAICompatibleTTS)
    monkeypatch.delenv("STORYFORGE_TTS_URL")
    assert isinstance(select_tts_provider(), KokoroTTS)
    monkeypatch.setattr(KokoroTTS, "available", lambda self: False)
    assert isinstance(select_tts_provider(), MacSayTTS)
    monkeypatch.setattr(MacSayTTS, "available", lambda self: False)
    monkeypatch.setenv("STORYFORGE_TESTING", "1")
    assert isinstance(select_tts_provider(testing=True), FixtureTTS)


def test_unreachable_server_falls_back_but_forced_choice_does_not(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(KokoroTTS, "available", lambda self: True)
    monkeypatch.setattr(OpenAICompatibleTTS, "reachable", lambda self, timeout_s=3.0: False)
    monkeypatch.setenv("STORYFORGE_TTS_URL", "http://localhost:8880/v1")
    assert isinstance(select_tts_provider(), KokoroTTS)
    assert isinstance(select_tts_provider(preferred="openai"), OpenAICompatibleTTS)
    assert isinstance(select_tts_provider(preferred="kokoro"), KokoroTTS)


def test_kokoro_availability_needs_package_and_model_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    model_dir = tmp_path / "kokoro"
    monkeypatch.setenv("STORYFORGE_KOKORO_DIR", str(model_dir))
    monkeypatch.setattr(kokoro, "kokoro_package_installed", lambda: True)
    assert not kokoro_models_present()
    assert not KokoroTTS().available()
    _fake_models(model_dir)
    assert kokoro_models_present()
    assert KokoroTTS().available()
    monkeypatch.setattr(kokoro, "kokoro_package_installed", lambda: False)
    assert not KokoroTTS().available()


def test_kokoro_dir_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STORYFORGE_KOKORO_DIR")
    assert kokoro.kokoro_dir() == Path.home() / ".cache" / "storyforge" / "kokoro"


def test_openai_compatible_defaults_to_kokoro(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STORYFORGE_TTS_URL", "http://localhost:8880/v1")
    provider = OpenAICompatibleTTS()
    assert provider.model == "kokoro"
    assert provider.voice_for("narrator", 0).voice_id == "af_sarah"
    assert provider.voice_for("theo", 1, "gruff man").voice_id.startswith(("am_", "bm_"))
    monkeypatch.setenv("STORYFORGE_TTS_MODEL", "tts-1-hd")
    other = OpenAICompatibleTTS()
    assert other.voice_for("narrator", 0).voice_id == "fable"


def test_kokoro_synthesize_writes_native_rate_and_pipeline_resamples(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rate = kokoro.KOKORO_SAMPLE_RATE
    tone = 0.3 * np.sin(2 * np.pi * 220 * np.arange(int(1.2 * rate)) / rate)
    calls: list[tuple[str, str, float]] = []

    def fake_samples(text: str, voice: str, *, speed: float = 1.0) -> tuple[np.ndarray, int]:
        calls.append((text, voice, speed))
        return tone, rate

    monkeypatch.setattr(kokoro, "kokoro_synthesize_samples", fake_samples)
    provider = KokoroTTS()
    voice = provider.voice_for("narrator", 0)
    result = provider.synthesize("A calm line.", voice, tmp_path / "k.wav")
    assert result.sample_rate == rate and result.provider == "kokoro"
    assert calls == [("A calm line.", "af_sarah", 1.0)]
    audio = synthesize_shot(provider, "shot_01", [("narrator", "A calm line.", voice)], tmp_path / "shots")
    samples, out_rate = read_wav(Path(audio.path or ""))
    assert out_rate == 48000 and samples.shape[1] == 1
    assert audio.duration_s == pytest.approx(1.2, abs=0.1)


# ---------------------------------------------------------------------------
# Pitch
# ---------------------------------------------------------------------------


def test_pitch_filter_construction() -> None:
    # The clean resample method is used even when rubberband is available (listening tests).
    assert pitch_filter(4, 48000, rubberband=True) == "asetrate=60476.210,aresample=48000,atempo=0.793701"
    fallback = pitch_filter(4, 48000, rubberband=False)
    assert fallback == "asetrate=60476.210,aresample=48000,atempo=0.793701"
    assert pitch_filter(-12, 24000, rubberband=False) == "asetrate=12000.000,aresample=24000,atempo=2.000000"


def test_pitch_defaults_per_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STORYFORGE_TTS_URL", "http://localhost:8880/v1")
    assert KokoroTTS().narrator_pitch_semitones() == 0.0
    assert OpenAICompatibleTTS().narrator_pitch_semitones() == 0.0
    assert MacSayTTS().narrator_pitch_semitones() == 4.0
    assert ElevenLabsTTS(api_key="x" * 20).narrator_pitch_semitones() == 0.0
    assert FixtureTTS().narrator_pitch_semitones() == 0.0
    monkeypatch.setenv("STORYFORGE_TTS_MODEL", "tts-1-hd")
    assert OpenAICompatibleTTS().narrator_pitch_semitones() == 4.0


def test_pitch_env_override_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    assert parse_pitch_semitones("+3") == 3.0
    assert parse_pitch_semitones("-1.5") == -1.5
    assert parse_pitch_semitones("40") == 12.0
    assert parse_pitch_semitones("") is None
    assert parse_pitch_semitones("high") is None
    assert parse_pitch_semitones("nan") is None
    monkeypatch.setenv("STORYFORGE_VOICE_PITCH", "3")
    assert KokoroTTS().narrator_pitch_semitones() == 3.0
    assert ElevenLabsTTS(api_key="x" * 20).narrator_pitch_semitones() == 3.0
    monkeypatch.setenv("STORYFORGE_VOICE_PITCH", "0")
    assert MacSayTTS().narrator_pitch_semitones() == 0.0
    monkeypatch.setenv("STORYFORGE_VOICE_PITCH", "oops")
    assert MacSayTTS().narrator_pitch_semitones() == 4.0


def _dominant_hz(samples: np.ndarray, rate: int) -> float:
    mono = samples[:, 0]
    spectrum = np.abs(np.fft.rfft(mono * np.hanning(mono.size)))
    return float(np.fft.rfftfreq(mono.size, 1.0 / rate)[int(np.argmax(spectrum))])


@pytest.mark.parametrize("rubberband", [True, False])
def test_apply_pitch_shift_keeps_duration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, rubberband: bool) -> None:
    if rubberband and not tts.ffmpeg_has_rubberband():
        pytest.skip("this FFmpeg has no rubberband filter")
    monkeypatch.setattr(tts, "ffmpeg_has_rubberband", lambda: rubberband)
    rate = 48000
    tone = 0.4 * np.sin(2 * np.pi * 200.0 * np.arange(int(1.5 * rate)) / rate)
    source = write_wav(tmp_path / "tone.wav", tone, rate)
    shifted = apply_pitch_shift(source, tmp_path / "shifted.wav", 4.0)
    samples, out_rate = read_wav(shifted)
    assert out_rate == rate
    assert samples.shape[0] == tone.size
    assert _dominant_hz(samples, rate) == pytest.approx(200.0 * 2 ** (4 / 12), rel=0.03)


def test_narrator_pitch_applied_in_shot_and_timings_unchanged(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("STORYFORGE_TESTING", "1")
    provider = FixtureTTS()
    text = "Every lie floats, and nobody looks up."
    plain = provider.voice_for("narrator", 0)
    pitched = plain.model_copy(update={"pitch_semitones": 3.0})
    flat = synthesize_shot(provider, "flat", [("narrator", text, plain)], tmp_path / "a")
    high = synthesize_shot(provider, "high", [("narrator", text, pitched)], tmp_path / "b")
    # Tempo is preserved: only the light silence trim can differ by a few milliseconds.
    assert high.duration_s == pytest.approx(flat.duration_s, abs=0.05)
    assert len(high.word_timings) == len(flat.word_timings)
    for shifted, original in zip(high.word_timings, flat.word_timings, strict=True):
        assert shifted.word == original.word
        assert shifted.start_s == pytest.approx(original.start_s, abs=0.05)
        assert shifted.end_s <= high.duration_s + 1e-6
    assert Path(high.path or "").read_bytes() != Path(flat.path or "").read_bytes()


def test_cache_key_includes_provider_voice_and_pitch() -> None:
    voice = VoiceProfile(role="narrator", voice_id="af_heart", pitch_semitones=2.0)
    base = _cache_key([("narrator", "Hello.", voice)], KokoroTTS())
    assert base != _cache_key([("narrator", "Hello.", voice.model_copy(update={"pitch_semitones": 3.0}))], KokoroTTS())
    assert base != _cache_key([("narrator", "Hello.", voice.model_copy(update={"voice_id": "af_sky"}))], KokoroTTS())
    assert base != _cache_key([("narrator", "Hello.", voice)], FixtureTTS())


def test_tts_signature_tracks_pitch(monkeypatch: pytest.MonkeyPatch) -> None:
    first = tts_signature(KokoroTTS())
    assert first == "kokoro|af_sarah|pitch=+0.000|speed=1.100|narrator=by-protagonist"
    monkeypatch.setenv("STORYFORGE_VOICE_PITCH", "4")
    assert tts_signature(KokoroTTS()) != first


# ---------------------------------------------------------------------------
# Voice casting
# ---------------------------------------------------------------------------


def test_assign_voices_pitches_only_the_narrator(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.unit.test_audio_tts import CAST

    voices = assign_voices(KokoroTTS(), CAST)
    # Mira (a girl) is the protagonist, so the narrator is af_heart +1 st.
    assert voices["narrator"].voice_id == "af_heart"
    assert voices["narrator"].pitch_semitones == 1.0
    assert all(profile.pitch_semitones == 0.0 for role, profile in voices.items() if role != "narrator")
    assert len({profile.voice_id for profile in voices.values()}) == len(voices)
    assert voices == assign_voices(KokoroTTS(), CAST)
    assert voices["mira"].voice_id in ("af_sky", "af_nicole")
    assert voices["theo"].voice_id.startswith(("am_", "bm_"))


def test_kokoro_voice_mapping_is_deterministic() -> None:
    hints = ["young girl", "gruff man", "kind old woman", "", "boy", "teacher"]
    first = [kokoro_voice_for(f"c{i}", i + 1, hint) for i, hint in enumerate(hints)]
    second = [kokoro_voice_for(f"c{i}", i + 1, hint) for i, hint in enumerate(hints)]
    assert first == second
    assert all(voice in kokoro.KOKORO_ENGLISH_VOICES for voice in first)
    assert "af_sarah" not in first
    assert kokoro_voice_for("x", 1, "boy child") == "am_puck"
    assert kokoro_voice_for("narrator", 0) == "af_sarah"
    assert kokoro_voice_for("x", 1, "", narrator_voice="af_bella") != "af_bella"


def test_say_narrator_prefers_young_natural_voices() -> None:
    installed = ("Albert", "Daniel", "Junior", "Samantha", "Kathy", "Fred")
    assert pick_say_narrator(installed) == "Samantha"
    assert pick_say_narrator((*installed, "Ava (Premium)")) == "Ava (Premium)"
    assert pick_say_narrator((*installed, "Evan (Enhanced)", "Serena (Premium)")) == "Serena (Premium)"
    assert pick_say_narrator(installed, "Junior") == "Junior"
    assert pick_say_narrator(installed, "Nonexistent") == "Samantha"
    assert pick_say_narrator(("Junior", "Fred")) != "Junior"


def test_elevenlabs_default_narrator_is_stock_and_overridable(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = ElevenLabsTTS(api_key="x" * 20)
    assert provider.voice_for("narrator", 0).voice_id == tts.ELEVENLABS_NARRATOR_VOICE
    monkeypatch.setenv("ELEVENLABS_VOICE_ID", "customStockVoice01")
    assert ElevenLabsTTS(api_key="x" * 20).voice_for("narrator", 0).voice_id == "customStockVoice01"


# ---------------------------------------------------------------------------
# Manifest / metrics
# ---------------------------------------------------------------------------


def test_manifest_and_metrics_record_voice(tmp_path: Path) -> None:
    manifest = build_manifest(
        paths=RunPaths(tmp_path / "run"),
        job_id="job",
        created_at="t0",
        updated_at="t1",
        prompt="p",
        seed=1,
        duration_s=60.0,
        quality="preview",
        model="m",
        llm_provider="fixture",
        renderer_name="stub",
        renderer_version="1",
        tts_provider="kokoro",
        tts_voice="narrator=af_heart",
        status="succeeded",
        stages=[],
        model_calls=[],
        shot_cache_keys={},
        shot_ids=[],
        tool_versions={},
        repairs=[],
        tts_narrator_voice="af_heart",
        voice_pitch_semitones=2.0,
    )
    dumped = manifest.model_dump(mode="json")
    assert dumped["tts_provider"] == "kokoro"
    assert dumped["tts_narrator_voice"] == "af_heart"
    assert dumped["voice_pitch_semitones"] == 2.0
    legacy = {key: value for key, value in dumped.items() if key not in ("tts_narrator_voice", "voice_pitch_semitones")}
    assert RunManifest.model_validate(legacy).voice_pitch_semitones is None
    metrics = RunMetrics(job_id="j", status="ok", total_runtime_s=1.0, seed=1, model="m", voice_pitch_semitones=4.0)
    assert metrics.model_dump()["voice_pitch_semitones"] == 4.0
    assert metrics.tts_narrator_voice is None


# ---------------------------------------------------------------------------
# Scripts
# ---------------------------------------------------------------------------


def test_setup_kokoro_is_idempotent_and_verifies_size(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    setup = _load_script("setup_kokoro")
    target = tmp_path / "models"
    target.mkdir()
    for name, size in setup.MODEL_FILES.items():
        with (target / name).open("wb") as handle:
            handle.truncate(size)

    def no_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("must not download files that are already present")

    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    assert setup.main(["--dir", str(target)]) == 0

    class ShortResponse:
        def __init__(self) -> None:
            self.headers = {"Content-Length": "4"}
            self.chunks = [b"abcd", b""]

        def read(self, size: int) -> bytes:
            return self.chunks.pop(0)

        def __enter__(self) -> ShortResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(urllib.request, "urlopen", lambda *args, **kwargs: ShortResponse())
    with pytest.raises(RuntimeError):
        setup.download("voices-v1.0.bin", setup.MODEL_FILES["voices-v1.0.bin"], tmp_path / "fresh")
    assert not (tmp_path / "fresh" / "voices-v1.0.bin").exists()


def test_kokoro_server_speech_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    server_module = _load_script("kokoro_server")
    rate = 24000
    monkeypatch.setattr(
        server_module,
        "kokoro_synthesize_samples",
        lambda text, voice, *, speed=1.0: (0.2 * np.sin(np.arange(rate) / 10.0), rate),
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), server_module.KokoroHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/v1/audio/speech"
        body = json.dumps({"model": "kokoro", "input": "hi", "voice": "af_heart", "response_format": "wav"})
        request = urllib.request.Request(url, data=body.encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=10) as response:
            data = response.read()
            assert response.headers["Content-Type"] == "audio/wav"
        assert data[:4] == b"RIFF" and len(data) == 44 + rate * 2
        bad = urllib.request.Request(url, data=b'{"input": ""}', headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(bad, timeout=10)
        assert error.value.code == 400
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# Real Kokoro (opt-in: pytest -m kokoro)
# ---------------------------------------------------------------------------


@pytest.mark.kokoro
def test_real_kokoro_synthesis(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("STORYFORGE_KOKORO_DIR")
    provider = KokoroTTS()
    if not provider.available():
        pytest.skip("kokoro-onnx or its model files are not installed (make voice-setup)")
    voices = assign_voices(provider, [])
    audio = synthesize_shot(
        provider,
        "real",
        [("narrator", "In this town, every lie floats above your head.", voices["narrator"])],
        tmp_path,
    )
    samples, rate = read_wav(Path(audio.path or ""))
    assert rate == 48000
    assert 1.5 < audio.duration_s < 6.0
    rms = float(np.sqrt(np.mean(np.square(samples))))
    assert 0.01 < rms < 0.5


def test_narrator_matches_protagonist_gender(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.unit.test_audio_tts import CAST

    boy = [
        character.model_copy(update={"description": "A quiet boy who never lies.", "voice_hint": "young boy"})
        if character.id == "mira"
        else character
        for character in CAST
    ]
    assert protagonist_gender(CAST) == "female"
    assert protagonist_gender(boy) == "male"
    narrator = assign_voices(KokoroTTS(), boy)["narrator"]
    assert (narrator.voice_id, narrator.pitch_semitones) == ("am_puck", 0.0)
    assert all(
        profile.voice_id != "am_puck" for role, profile in assign_voices(KokoroTTS(), boy).items() if role != "narrator"
    )
    monkeypatch.setenv("STORYFORGE_KOKORO_VOICE", "af_bella")
    assert assign_voices(KokoroTTS(), boy)["narrator"].voice_id == "af_bella"
    monkeypatch.delenv("STORYFORGE_KOKORO_VOICE")
    monkeypatch.setenv("STORYFORGE_VOICE_PITCH", "2")
    assert assign_voices(KokoroTTS(), CAST)["narrator"].pitch_semitones == 2.0
