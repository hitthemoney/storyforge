"""Download the Kokoro TTS model files used by StoryForge's local narrator voice.

Usage::

    .venv/bin/python scripts/setup_kokoro.py [--dir PATH] [--force]

Files come from the kokoro-onnx GitHub release ``model-files-v1.0`` (Apache-2.0)
and are stored in ``$STORYFORGE_KOKORO_DIR`` (default ``~/.cache/storyforge/kokoro``).
The script is idempotent: files that already exist with the expected size are kept.
Only the Python standard library is used, so it runs before ``kokoro-onnx`` is installed.
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request
from pathlib import Path

RELEASE_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
# Published sizes of the release assets, in bytes. A file is accepted when it matches exactly.
MODEL_FILES: dict[str, int] = {
    "kokoro-v1.0.onnx": 325_532_387,
    "voices-v1.0.bin": 28_214_398,
}
CHUNK_BYTES = 1 << 20


def default_dir() -> Path:
    configured = os.environ.get("STORYFORGE_KOKORO_DIR", "").strip()
    return Path(configured).expanduser() if configured else Path.home() / ".cache" / "storyforge" / "kokoro"


def _progress(name: str, done: int, total: int) -> None:
    if total > 0:
        percent = 100.0 * done / total
        sys.stderr.write(f"\r  {name}: {done / 1e6:7.1f} / {total / 1e6:.1f} MB ({percent:5.1f}%)")
    else:
        sys.stderr.write(f"\r  {name}: {done / 1e6:7.1f} MB")
    sys.stderr.flush()


def download(name: str, expected_size: int, target_dir: Path, *, force: bool = False) -> Path:
    """Download one release asset into ``target_dir`` unless a correctly sized copy exists."""
    destination = target_dir / name
    if not force and destination.exists() and destination.stat().st_size == expected_size:
        print(f"  {name}: already present ({expected_size / 1e6:.1f} MB)")
        return destination
    target_dir.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(f"{RELEASE_URL}/{name}", headers={"User-Agent": "storyforge-setup"})
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as handle:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = response.read(CHUNK_BYTES)
            if not chunk:
                break
            handle.write(chunk)
            done += len(chunk)
            _progress(name, done, total)
    sys.stderr.write("\n")
    size = partial.stat().st_size
    if size != expected_size:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"{name}: downloaded {size} bytes, expected {expected_size}")
    partial.replace(destination)
    print(f"  {name}: downloaded ({size / 1e6:.1f} MB)")
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download Kokoro TTS model files for StoryForge.")
    parser.add_argument("--dir", type=Path, default=None, help="target directory (default: STORYFORGE_KOKORO_DIR)")
    parser.add_argument("--force", action="store_true", help="re-download even if the files exist")
    args = parser.parse_args(argv)
    target_dir = (args.dir or default_dir()).expanduser()
    print(f"Kokoro model directory: {target_dir}")
    try:
        for name, size in MODEL_FILES.items():
            download(name, size, target_dir, force=args.force)
    except (OSError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    try:
        import kokoro_onnx  # noqa: F401
    except ImportError:
        print("Note: the kokoro-onnx package is not installed; run: .venv/bin/pip install -e '.[kokoro]'")
    print("Kokoro is ready. StoryForge will use it automatically when no ElevenLabs key or TTS URL is set.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
