"""Runtime configuration resolved from environment variables and CLI flags."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from storyforge.credentials import project_root

DEFAULT_MODEL = "anthropic/claude-sonnet-5"
DEFAULT_BASE_URL = "https://api.hopscotchlabs.ai/v1"
# The director writes ~40 shots in one response (often 3-5 min); a shorter timeout makes every attempt
# time out and retry, wasting ~15 min before the run fails.
DEFAULT_TIMEOUT_S = 600.0
DEFAULT_MAX_RETRIES = 4

BLENDER_CANDIDATES = [
    "/Applications/Blender.app/Contents/MacOS/Blender",
    "/Applications/Blender.app/Contents/MacOS/blender",
    "/usr/local/bin/blender",
    "/opt/homebrew/bin/blender",
    "/usr/bin/blender",
]


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def resolve_model(cli_model: str | None = None) -> str:
    return (cli_model or os.environ.get("HOPSCOTCH_MODEL", "").strip() or DEFAULT_MODEL).strip()


def resolve_base_url() -> str:
    return os.environ.get("HOPSCOTCH_BASE_URL", "").strip() or DEFAULT_BASE_URL


def find_blender() -> str | None:
    explicit = os.environ.get("BLENDER_PATH", "").strip() or os.environ.get("BLENDER", "").strip()
    if explicit and Path(explicit).exists():
        return explicit
    on_path = shutil.which("blender")
    if on_path:
        return on_path
    for candidate in BLENDER_CANDIDATES:
        if Path(candidate).exists():
            return candidate
    return None


def find_tool(name: str) -> str | None:
    explicit = os.environ.get(f"{name.upper()}_PATH", "").strip()
    if explicit and Path(explicit).exists():
        return explicit
    return shutil.which(name)


def testing_mode() -> bool:
    """True only inside the test suite. Enables fixture providers and the stub renderer."""
    return os.environ.get("STORYFORGE_TESTING", "").strip() == "1"


@dataclass(frozen=True)
class ModelPricing:
    input_per_mtok_usd: float
    output_per_mtok_usd: float


def model_pricing() -> ModelPricing:
    """Estimated pricing; override with HOPSCOTCH_PRICE_INPUT_PER_MTOK / HOPSCOTCH_PRICE_OUTPUT_PER_MTOK."""
    return ModelPricing(
        input_per_mtok_usd=_env_float("HOPSCOTCH_PRICE_INPUT_PER_MTOK", 3.0),
        output_per_mtok_usd=_env_float("HOPSCOTCH_PRICE_OUTPUT_PER_MTOK", 15.0),
    )


@dataclass(frozen=True)
class StoryForgeConfig:
    model: str = DEFAULT_MODEL
    base_url: str = DEFAULT_BASE_URL
    timeout_s: float = DEFAULT_TIMEOUT_S
    max_retries: int = DEFAULT_MAX_RETRIES
    llm_provider: str = "hopscotch"
    tts_provider: str | None = None
    blender_path: str | None = None
    ffmpeg_path: str | None = None
    ffprobe_path: str | None = None
    root: Path = field(default_factory=project_root)
    parallel_shots: int = 2

    @classmethod
    def from_env(cls, model: str | None = None) -> StoryForgeConfig:
        provider = os.environ.get("STORYFORGE_LLM_PROVIDER", "hopscotch").strip() or "hopscotch"
        return cls(
            model=resolve_model(model),
            base_url=resolve_base_url(),
            timeout_s=_env_float("HOPSCOTCH_TIMEOUT_S", DEFAULT_TIMEOUT_S),
            max_retries=_env_int("HOPSCOTCH_MAX_RETRIES", DEFAULT_MAX_RETRIES),
            llm_provider=provider,
            tts_provider=os.environ.get("STORYFORGE_TTS_PROVIDER", "").strip() or None,
            blender_path=find_blender(),
            ffmpeg_path=find_tool("ffmpeg"),
            ffprobe_path=find_tool("ffprobe"),
            parallel_shots=max(1, _env_int("STORYFORGE_PARALLEL_SHOTS", 2)),
        )


def load_dotenv_file(paths: list[Path] | None = None) -> list[str]:
    """Load ``KEY=VALUE`` lines from ``.env`` (cwd, then project root) without overriding the environment.

    Returns the names (never the values) of variables that were set. Values of credential
    variables are registered with the sanitizer so they can never appear in logs or errors.
    """
    from storyforge.credentials import register_secret

    candidates = paths if paths is not None else [Path.cwd() / ".env", project_root() / ".env"]
    loaded: list[str] = []
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        try:
            lines = resolved.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            name, _, value = line.partition("=")
            name = name.strip()
            value = value.strip().strip("\"'")
            if not name.isidentifier() or not value or os.environ.get(name, "").strip():
                continue
            os.environ[name] = value
            if "KEY" in name or "TOKEN" in name or "SECRET" in name:
                register_secret(value)
            loaded.append(name)
    return loaded
