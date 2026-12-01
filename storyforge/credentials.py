"""Credential loading. Keys are never printed, logged, persisted or sent to the frontend."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

ENV_KEY_NAME = "HOPSCOTCH_API_KEY"
KEY_FILE_NAME = "API_KEY.txt"
# Preferred location: a git-ignored private folder, so the key never sits loose in the project root.
SECRETS_SUBDIR = Path("private") / "secrets"

SETUP_INSTRUCTIONS = (
    "Hopscotch API key not found. Set the HOPSCOTCH_API_KEY environment variable, or put the key "
    "on the first line of private/secrets/API_KEY.txt (preferred) or API_KEY.txt, in the project root "
    "or the current working directory. Both locations are git-ignored."
)


class CredentialError(RuntimeError):
    """Raised when credentials are missing. The message never includes a key."""


@dataclass(frozen=True)
class Secret:
    """Wrapper that never reveals its value through repr/str."""

    _value: str = field(repr=False)
    source: str = "unknown"

    def reveal(self) -> str:
        return self._value

    def __repr__(self) -> str:
        return f"Secret(source={self.source!r}, value='***')"

    def __str__(self) -> str:
        return "***"


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _key_file_candidates(extra_dirs: list[Path] | None = None) -> list[Path]:
    directories: list[Path] = list(extra_dirs or [])
    directories.extend([Path.cwd(), project_root()])
    seen: set[Path] = set()
    candidates: list[Path] = []
    for directory in directories:
        resolved = directory.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        candidates.append(resolved / SECRETS_SUBDIR / KEY_FILE_NAME)
        candidates.append(resolved / KEY_FILE_NAME)
    return candidates


def _first_nonempty_line(path: Path) -> str | None:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return None


def load_hopscotch_key(
    environ: dict[str, str] | None = None,
    search_dirs: list[Path] | None = None,
) -> Secret:
    """Load the key from ``HOPSCOTCH_API_KEY`` first, then the first nonempty line of API_KEY.txt."""
    env = os.environ if environ is None else environ
    env_value = env.get(ENV_KEY_NAME, "").strip()
    if env_value:
        return Secret(env_value, source="environment")
    for candidate in _key_file_candidates(search_dirs):
        if candidate.is_file():
            value = _first_nonempty_line(candidate)
            if value:
                return Secret(value, source=f"file:{candidate.name}")
    raise CredentialError(SETUP_INSTRUCTIONS)


def hopscotch_key_present(environ: dict[str, str] | None = None, search_dirs: list[Path] | None = None) -> bool:
    try:
        load_hopscotch_key(environ, search_dirs)
    except CredentialError:
        return False
    return True


_SECRET_CACHE: list[str] = []


def register_secret(value: str) -> None:
    if value and value not in _SECRET_CACHE:
        _SECRET_CACHE.append(value)


_GENERIC_KEY_PATTERNS = [
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{8,}"),
    re.compile(r"(?i)(api[_-]?key[\"'=:\s]+)[A-Za-z0-9._\-]{8,}"),
    re.compile(r"\b(sk|hs|hk|pk)[-_][A-Za-z0-9._\-]{12,}\b"),
]


def sanitize(text: object) -> str:
    """Remove any registered secret and anything that looks like a bearer token or API key."""
    message = str(text)
    for secret in _SECRET_CACHE:
        message = message.replace(secret, "***")
    for pattern in _GENERIC_KEY_PATTERNS:
        if pattern.groups:
            message = pattern.sub(lambda match: (match.group(1) if match.lastindex else "") + "***", message)
        else:
            message = pattern.sub("***", message)
    return message
