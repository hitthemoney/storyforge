"""Thin, safe wrappers around the FFmpeg and ffprobe command-line tools.

Every invocation uses an argv list (never a shell) and a timeout. Failures raise
``MediaError`` carrying a sanitized tail of stderr so secrets and very long logs
never leak into events or reports.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from storyforge.config import find_tool
from storyforge.credentials import sanitize

STDERR_TAIL_LINES = 25
STDERR_TAIL_CHARS = 3000
DEFAULT_FFMPEG_TIMEOUT_S = 1800.0
DEFAULT_FFPROBE_TIMEOUT_S = 120.0

_FALLBACK_LOCATIONS: dict[str, list[str]] = {
    "ffmpeg": ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"],
    "ffprobe": ["/opt/homebrew/bin/ffprobe", "/usr/local/bin/ffprobe", "/usr/bin/ffprobe"],
}


class MediaError(RuntimeError):
    """A media tool failed; the message is already sanitized."""

    def __init__(self, message: str, *, tool: str = "ffmpeg", returncode: int | None = None) -> None:
        super().__init__(sanitize(message))
        self.tool = tool
        self.returncode = returncode


def resolve_tool(tool: str) -> str:
    """Locate ``ffmpeg``/``ffprobe`` (honouring ``FFMPEG_PATH``/``FFPROBE_PATH``) or raise ``MediaError``."""
    found = find_tool(tool)
    if found:
        return found
    for candidate in _FALLBACK_LOCATIONS.get(tool, []):
        if Path(candidate).exists():
            return candidate
    raise MediaError(f"{tool} was not found. Install FFmpeg (e.g. 'brew install ffmpeg') or set {tool.upper()}_PATH.")


def stderr_tail(stderr: str | None) -> str:
    """Return the last meaningful lines of a tool's stderr, sanitized and bounded."""
    if not stderr:
        return ""
    lines = [line for line in stderr.strip().splitlines() if line.strip()]
    tail = "\n".join(lines[-STDERR_TAIL_LINES:])
    if len(tail) > STDERR_TAIL_CHARS:
        tail = tail[-STDERR_TAIL_CHARS:]
    return sanitize(tail)


def _run(argv: list[str], *, timeout_s: float, tool: str) -> subprocess.CompletedProcess[str]:
    try:
        completed = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired as error:
        stderr = error.stderr.decode("utf-8", "replace") if isinstance(error.stderr, bytes) else error.stderr
        raise MediaError(
            f"{tool} timed out after {timeout_s:.0f}s: {stderr_tail(stderr)}",
            tool=tool,
        ) from None
    except OSError as error:
        raise MediaError(f"could not start {tool}: {error}", tool=tool) from None
    if completed.returncode != 0:
        raise MediaError(
            f"{tool} failed with exit code {completed.returncode}: {stderr_tail(completed.stderr)}",
            tool=tool,
            returncode=completed.returncode,
        )
    return completed


def run_ffmpeg(
    args: list[str],
    *,
    timeout_s: float = DEFAULT_FFMPEG_TIMEOUT_S,
    tool: str = "ffmpeg",
) -> subprocess.CompletedProcess[str]:
    """Run ``tool`` with ``args`` (the binary is resolved and prepended).

    For ``ffmpeg`` the flags ``-hide_banner -nostdin -y`` are prepended so runs are
    non-interactive and always overwrite their outputs.
    """
    if not all(isinstance(arg, str) for arg in args):
        raise MediaError(f"{tool} arguments must all be strings", tool=tool)
    binary = resolve_tool(tool)
    prefix = ["-hide_banner", "-nostdin", "-y"] if tool == "ffmpeg" else ["-hide_banner"]
    return _run([binary, *prefix, *args], timeout_s=timeout_s, tool=tool)


def run_ffprobe(args: list[str], *, timeout_s: float = DEFAULT_FFPROBE_TIMEOUT_S) -> subprocess.CompletedProcess[str]:
    """Run ffprobe with ``args``."""
    return run_ffmpeg(args, timeout_s=timeout_s, tool="ffprobe")


def escape_filter_path(path: Path | str) -> str:
    """Escape a filesystem path for use as an option value inside an FFmpeg filtergraph.

    Two levels apply: the option-value level (``\\``, ``'`` and ``:`` are special) and
    the filtergraph level (``\\``, ``'``, ``[``, ``]``, ``,`` and ``;`` are special).
    The value is escaped for the first level and then for the second, so it can be
    placed unquoted after ``filename=``.
    """
    text = str(path)
    level_one = ""
    for character in text:
        if character in "\\':":
            level_one += "\\" + character
        else:
            level_one += character
    level_two = ""
    for character in level_one:
        if character in "\\'[],;":
            level_two += "\\" + character
        else:
            level_two += character
    return level_two
