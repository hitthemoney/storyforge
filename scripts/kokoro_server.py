"""Tiny local OpenAI-compatible TTS server backed by Kokoro (``kokoro-onnx``), no Docker needed.

Usage::

    .venv/bin/python scripts/kokoro_server.py [--host 127.0.0.1] [--port 8880]
    export STORYFORGE_TTS_URL=http://localhost:8880/v1

Endpoints:
    POST /v1/audio/speech  {"model": "kokoro", "input": "...", "voice": "af_heart",
                            "response_format": "wav", "speed": 1.0}
    GET  /v1/models, GET /v1/audio/voices, GET /health

``response_format`` may be wav (default), pcm (raw 16-bit 24 kHz mono), or mp3/flac/opus/aac
(transcoded with FFmpeg). Requires ``pip install -e '.[kokoro]'`` and ``make voice-setup``.
The server binds to localhost by default and loads the model once at startup.
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import tempfile
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from storyforge.audio.base import TTSError
from storyforge.audio.kokoro import (
    KOKORO_NARRATOR_VOICE,
    kokoro_models_present,
    kokoro_package_installed,
    kokoro_synthesize_samples,
    load_kokoro,
)

MAX_INPUT_CHARS = 4096
TRANSCODED_FORMATS = {"mp3": "audio/mpeg", "flac": "audio/flac", "opus": "audio/ogg", "aac": "audio/aac"}


def wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    pcm = np.round(np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.tobytes())
    return buffer.getvalue()


def transcode(wav_data: bytes, response_format: str) -> bytes:
    from storyforge.video.ffmpeg import resolve_tool

    with tempfile.TemporaryDirectory(prefix="sf_kokoro_srv_") as temp_dir:
        source = Path(temp_dir) / "speech.wav"
        source.write_bytes(wav_data)
        target = Path(temp_dir) / f"speech.{'ogg' if response_format == 'opus' else response_format}"
        argv = [resolve_tool("ffmpeg"), "-hide_banner", "-nostdin", "-y", "-loglevel", "error", "-i", str(source)]
        if response_format == "opus":
            argv += ["-c:a", "libopus"]
        argv.append(str(target))
        completed = subprocess.run(argv, capture_output=True, text=True, timeout=120, check=False)
        if completed.returncode != 0 or not target.exists():
            raise TTSError(f"ffmpeg could not encode {response_format}")
        return target.read_bytes()


class KokoroHandler(BaseHTTPRequestHandler):
    server_version = "StoryForgeKokoro/1.0"

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: object) -> None:
        self._send(status, json.dumps(payload).encode("utf-8"), "application/json")

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": {"message": message, "type": "invalid_request_error"}})

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0].rstrip("/")
        if path in ("/health", "/v1/health"):
            self._json(200, {"status": "ok"})
        elif path == "/v1/models":
            self._json(200, {"object": "list", "data": [{"id": "kokoro", "object": "model", "owned_by": "local"}]})
        elif path == "/v1/audio/voices":
            self._json(200, {"voices": sorted(load_kokoro().get_voices())})
        else:
            self._error(404, "not found")

    def do_POST(self) -> None:
        if self.path.split("?", 1)[0].rstrip("/") != "/v1/audio/speech":
            self._error(404, "not found")
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError):
            self._error(400, "request body must be JSON")
            return
        if not isinstance(payload, dict):
            self._error(400, "request body must be a JSON object")
            return
        text = str(payload.get("input") or "").strip()
        if not text:
            self._error(400, "'input' is required")
            return
        if len(text) > MAX_INPUT_CHARS:
            self._error(400, f"'input' is longer than {MAX_INPUT_CHARS} characters")
            return
        voice = str(payload.get("voice") or KOKORO_NARRATOR_VOICE)
        response_format = str(payload.get("response_format") or "wav").lower()
        try:
            speed = float(np.clip(float(payload.get("speed") or 1.0), 0.5, 2.0))
        except (TypeError, ValueError):
            self._error(400, "'speed' must be a number")
            return
        if response_format not in ("wav", "pcm", *TRANSCODED_FORMATS):
            self._error(400, f"unsupported response_format '{response_format}'")
            return
        try:
            samples, sample_rate = kokoro_synthesize_samples(text, voice, speed=speed)
            data = wav_bytes(samples, sample_rate)
            if response_format == "wav":
                self._send(200, data, "audio/wav")
            elif response_format == "pcm":
                self._send(200, data[44:], "audio/pcm")
            else:
                self._send(200, transcode(data, response_format), TRANSCODED_FORMATS[response_format])
        except TTSError as error:
            self._error(500, str(error))

    def log_message(self, format: str, *args: object) -> None:
        sys.stderr.write(f"[kokoro] {self.address_string()} {format % args}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local OpenAI-compatible Kokoro TTS server for StoryForge.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8880)
    args = parser.parse_args(argv)
    if not kokoro_package_installed():
        print("error: kokoro-onnx is not installed; run: .venv/bin/pip install -e '.[kokoro]'", file=sys.stderr)
        return 1
    if not kokoro_models_present():
        print("error: Kokoro model files are missing; run: make voice-setup", file=sys.stderr)
        return 1
    load_kokoro()
    server = ThreadingHTTPServer((args.host, args.port), KokoroHandler)
    print(f"Kokoro TTS listening on http://{args.host}:{args.port}/v1 (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
