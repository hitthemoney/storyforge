"""Environment diagnostics for ``storyforge doctor``.

Credentials are only ever reported as present/missing with their source; the
key value is never printed, logged or returned.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from storyforge.config import StoryForgeConfig, find_blender, find_tool
from storyforge.credentials import CredentialError, load_hopscotch_key, register_secret, sanitize

CheckStatus = Literal["ok", "warn", "fail"]

REQUIRED_FFMPEG_FILTERS: tuple[str, ...] = (
    "ass",
    "loudnorm",
    "sidechaincompress",
    "blackdetect",
    "freezedetect",
    "silencedetect",
)
MIN_PYTHON = (3, 12)


@dataclass
class DoctorCheck:
    name: str
    status: CheckStatus
    detail: str
    required: bool = True
    data: dict[str, object] = field(default_factory=dict)


@dataclass
class DoctorReport:
    checks: list[DoctorCheck]

    @property
    def ok(self) -> bool:
        return all(check.status != "fail" for check in self.checks if check.required)

    def to_dict(self) -> dict[str, object]:
        return {"ok": self.ok, "checks": [asdict(check) for check in self.checks]}


def _run_version(argv: list[str], timeout_s: float = 60.0) -> tuple[bool, str]:
    try:
        completed = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, sanitize(str(error))
    output = ((completed.stdout or "") + "\n" + (completed.stderr or "")).strip()
    first = next((line.strip() for line in output.splitlines() if line.strip()), "")
    return completed.returncode == 0, sanitize(first)[:200]


def check_python() -> DoctorCheck:
    version = platform.python_version()
    if sys.version_info[:2] >= MIN_PYTHON:
        return DoctorCheck("python", "ok", f"Python {version} ({sys.executable})")
    return DoctorCheck("python", "fail", f"Python {version}; StoryForge requires >= 3.12")


def check_blender() -> DoctorCheck:
    blender = find_blender()
    if not blender:
        return DoctorCheck(
            "blender",
            "fail",
            "Blender not found; install Blender 4.2+ or set BLENDER_PATH",
        )
    ok, line = _run_version([blender, "--background", "--factory-startup", "--version"], timeout_s=120.0)
    if not ok:
        return DoctorCheck("blender", "fail", f"{blender}: could not run ({line})")
    return DoctorCheck("blender", "ok", f"{line} at {blender}", data={"path": blender})


def ffmpeg_filters(ffmpeg: str) -> set[str]:
    try:
        completed = subprocess.run(
            [ffmpeg, "-hide_banner", "-filters"], capture_output=True, text=True, timeout=60, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return set()
    names: set[str] = set()
    for line in completed.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and re.fullmatch(r"[A-Z.|]{2,4}", parts[0]):
            names.add(parts[1])
    return names


def check_ffmpeg() -> list[DoctorCheck]:
    checks: list[DoctorCheck] = []
    ffmpeg = find_tool("ffmpeg")
    if not ffmpeg:
        checks.append(DoctorCheck("ffmpeg", "fail", "ffmpeg not found on PATH (brew install ffmpeg)"))
    else:
        ok, line = _run_version([ffmpeg, "-hide_banner", "-version"])
        checks.append(DoctorCheck("ffmpeg", "ok" if ok else "fail", f"{line} at {ffmpeg}", data={"path": ffmpeg}))
        available = ffmpeg_filters(ffmpeg)
        missing = [name for name in REQUIRED_FFMPEG_FILTERS if name not in available]
        if missing:
            checks.append(
                DoctorCheck(
                    "ffmpeg filters",
                    "fail",
                    f"missing filters: {', '.join(missing)} (ffmpeg needs libass for captions)",
                )
            )
        else:
            checks.append(DoctorCheck("ffmpeg filters", "ok", ", ".join(REQUIRED_FFMPEG_FILTERS)))
    ffprobe = find_tool("ffprobe")
    if not ffprobe:
        checks.append(DoctorCheck("ffprobe", "fail", "ffprobe not found on PATH"))
    else:
        ok, line = _run_version([ffprobe, "-hide_banner", "-version"])
        checks.append(DoctorCheck("ffprobe", "ok" if ok else "fail", f"{line} at {ffprobe}"))
    return checks


def check_node() -> list[DoctorCheck]:
    checks: list[DoctorCheck] = []
    node = shutil.which("node")
    if not node:
        checks.append(
            DoctorCheck("node", "warn", "Node.js not found (needed only to build the web UI)", required=False)
        )
    else:
        ok, line = _run_version([node, "--version"])
        checks.append(DoctorCheck("node", "ok" if ok else "warn", f"Node {line} at {node}", required=False))
    for manager in ("pnpm", "npm"):
        path = shutil.which(manager)
        if path:
            ok, line = _run_version([path, "--version"])
            checks.append(
                DoctorCheck("package manager", "ok" if ok else "warn", f"{manager} {line} at {path}", required=False)
            )
            break
    else:
        checks.append(DoctorCheck("package manager", "warn", "neither pnpm nor npm found", required=False))
    return checks


def check_hopscotch_key() -> DoctorCheck:
    try:
        secret = load_hopscotch_key()
    except CredentialError:
        return DoctorCheck(
            "hopscotch key",
            "fail",
            "missing: set HOPSCOTCH_API_KEY or put the key on the first line of private/secrets/API_KEY.txt",
        )
    register_secret(secret.reveal())
    source = "environment" if secret.source == "environment" else secret.source.removeprefix("file:")
    return DoctorCheck("hopscotch key", "ok", f"found ({source})")


def check_claude_cli() -> DoctorCheck:
    """Reported only when STORYFORGE_LLM_PROVIDER=claude_cli: the TEST-ONLY Claude Code CLI provider."""
    from storyforge.providers.claude_cli import claude_cli_version, resolve_claude_binary, resolve_claude_model

    binary = resolve_claude_binary()
    if not binary:
        return DoctorCheck(
            "llm provider",
            "fail",
            "claude_cli (test-only) selected but the Claude Code CLI was not found "
            "(put `claude` on PATH or set STORYFORGE_CLAUDE_CLI_PATH)",
        )
    version = claude_cli_version(binary) or "version unknown"
    return DoctorCheck(
        "llm provider",
        "warn",
        f"test-only provider selected: claude_cli ({version}, model {resolve_claude_model()}); "
        "runs are not production/acceptance runs",
        required=False,
        data={"provider": "claude_cli", "binary": binary, "version": version, "test_only": True},
    )


def check_kokoro() -> DoctorCheck:
    """Local Kokoro TTS (kokoro-onnx package + model files). Optional: WARN when missing, never FAIL."""
    from storyforge.audio.kokoro import kokoro_dir, kokoro_models_present, kokoro_package_installed

    package = kokoro_package_installed()
    models = kokoro_models_present()
    if package and models:
        return DoctorCheck("kokoro tts", "ok", f"kokoro-onnx installed, models in {kokoro_dir()}", required=False)
    missing = []
    if not package:
        missing.append("kokoro-onnx not installed (pip install -e '.[kokoro]')")
    if not models:
        missing.append(f"model files missing in {kokoro_dir()} (make voice-setup)")
    return DoctorCheck("kokoro tts", "warn", "optional: " + "; ".join(missing), required=False)


def check_tts_server(url: str, *, timeout_s: float = 3.0) -> DoctorCheck:
    """Reachability of the OpenAI-compatible TTS server (any HTTP response counts as reachable)."""
    import httpx

    target = url.strip().rstrip("/")
    try:
        response = httpx.get(f"{target}/models", timeout=timeout_s)
    except httpx.HTTPError as error:
        return DoctorCheck(
            "tts server",
            "warn",
            sanitize(f"{target} not reachable ({type(error).__name__}); falling back to the next provider"),
            required=False,
        )
    return DoctorCheck(
        "tts server", "ok", sanitize(f"{target} reachable (HTTP {response.status_code})"), required=False
    )


def check_optional_tts() -> list[DoctorCheck]:
    checks: list[DoctorCheck] = []
    if os.environ.get("ELEVENLABS_API_KEY", "").strip():
        checks.append(DoctorCheck("elevenlabs key", "ok", "found (environment)", required=False))
    else:
        checks.append(
            DoctorCheck(
                "elevenlabs key", "warn", "not set (optional; local Kokoro or macOS say is used)", required=False
            )
        )
    tts_url = os.environ.get("STORYFORGE_TTS_URL", "").strip()
    if tts_url:
        checks.append(DoctorCheck("openai-compatible tts", "ok", "STORYFORGE_TTS_URL configured", required=False))
        checks.append(check_tts_server(tts_url))
    kokoro = check_kokoro()
    checks.append(kokoro)
    say = shutil.which("say")
    if say:
        checks.append(DoctorCheck("macos say", "ok", f"available at {say}", required=False))
    else:
        checks.append(DoctorCheck("macos say", "warn", "not available", required=False))
    pitch = os.environ.get("STORYFORGE_VOICE_PITCH", "").strip()
    checks.append(
        DoctorCheck(
            "narrator pitch",
            "ok",
            f"STORYFORGE_VOICE_PITCH={pitch} semitones"
            if pitch
            else "provider default (+2 Kokoro, +4 say, 0 ElevenLabs)",
            required=False,
        )
    )
    speed = os.environ.get("STORYFORGE_TTS_SPEED", "").strip()
    checks.append(
        DoctorCheck(
            "speech speed",
            "ok",
            f"STORYFORGE_TTS_SPEED={speed}" if speed else "default 1.1 (STORYFORGE_TTS_SPEED)",
            required=False,
        )
    )
    if not say and kokoro.status != "ok" and not os.environ.get("ELEVENLABS_API_KEY", "").strip() and not tts_url:
        checks.append(DoctorCheck("tts", "fail", "no production TTS provider available"))
    return checks


def check_output_dir(output_root: Path) -> DoctorCheck:
    try:
        output_root.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=output_root, prefix=".doctor-", delete=True) as handle:
            handle.write(b"ok")
    except OSError as error:
        return DoctorCheck("output dir", "fail", f"{output_root} is not writable: {sanitize(str(error))}")
    usage = shutil.disk_usage(output_root)
    free_gb = usage.free / 1e9
    status: CheckStatus = "ok" if free_gb >= 2.0 else "warn"
    return DoctorCheck("output dir", status, f"{output_root} writable, {free_gb:.1f} GB free")


def check_ping(config: StoryForgeConfig) -> DoctorCheck:
    try:
        from storyforge.providers.hopscotch import HopscotchProvider

        provider = HopscotchProvider(config)
        started = time.monotonic()
        record = provider.ping()
        latency = record.latency_s or (time.monotonic() - started)
    except Exception as error:
        return DoctorCheck("hopscotch ping", "fail", sanitize(str(error))[:300] or type(error).__name__)
    if not record.success:
        return DoctorCheck("hopscotch ping", "fail", sanitize(record.error or "ping failed")[:300])
    return DoctorCheck(
        "hopscotch ping",
        "ok",
        f"ok ({record.model}, {latency:.2f}s)",
        data={"latency_s": round(latency, 3), "model": record.model},
    )


def run_doctor(*, ping: bool = False, output_root: Path | None = None) -> DoctorReport:
    config = StoryForgeConfig.from_env()
    checks: list[DoctorCheck] = [check_python(), check_blender()]
    checks.extend(check_ffmpeg())
    checks.extend(check_node())
    checks.append(check_hopscotch_key())
    if config.llm_provider.strip().lower() == "claude_cli":
        checks.append(check_claude_cli())
    checks.extend(check_optional_tts())
    checks.append(check_output_dir(output_root or (Path.cwd() / "runs")))
    checks.append(DoctorCheck("model", "ok", f"{config.model} via {config.base_url}", required=False))
    if ping:
        checks.append(check_ping(config))
    return DoctorReport(checks)


def format_table(report: DoctorReport) -> str:
    symbols = {"ok": "OK", "warn": "WARN", "fail": "FAIL"}
    name_width = max(len(check.name) for check in report.checks)
    lines = [f"{'CHECK'.ljust(name_width)}  STATUS  DETAIL", f"{'-' * name_width}  ------  {'-' * 40}"]
    for check in report.checks:
        lines.append(f"{check.name.ljust(name_width)}  {symbols[check.status]:<6}  {sanitize(check.detail)}")
    lines.append("")
    lines.append("All required checks passed." if report.ok else "Some required checks failed.")
    return "\n".join(lines)
