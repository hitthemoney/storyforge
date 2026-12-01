"""Safe access to the files a job writes into its run directory.

Only an explicit allowlist of artifact paths can be listed or downloaded, and every
requested path is resolved and checked to stay inside the job directory, so
``..`` segments, encoded traversal, absolute paths and escaping symlinks are rejected.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

TOP_LEVEL_ARTIFACTS: dict[str, str] = {
    "final.mp4": "video",
    "preview.mp4": "video",
    "spec.json": "json",
    "storyboard.json": "json",
    "script.txt": "text",
    "manifest.json": "json",
    "metrics.json": "json",
    "logs.ndjson": "log",
    "captions.ass": "captions",
}

_PATTERN_ARTIFACTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^frames/shot_[0-9]{2}/[A-Za-z0-9_.-]{1,80}\.(png|jpg|jpeg|webp)$"), "keyframe"),
    (re.compile(r"^qa/[A-Za-z0-9_.-]{1,80}\.(png|jpg|jpeg|webp)$"), "qa_image"),
    (re.compile(r"^qa/[A-Za-z0-9_.-]{1,80}\.json$"), "qa_report"),
    (re.compile(r"^shots/shot_[0-9]{2}\.mp4$"), "shot_video"),
    (re.compile(r"^shots/shot_[0-9]{2}\.report\.json$"), "shot_report"),
    (re.compile(r"^audio/(mix|music|sfx)\.wav$"), "audio"),
]

MEDIA_TYPES: dict[str, str] = {
    ".mp4": "video/mp4",
    ".json": "application/json",
    ".txt": "text/plain; charset=utf-8",
    ".ndjson": "application/x-ndjson",
    ".ass": "text/plain; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".wav": "audio/wav",
}

_SHOT_ID_RE = re.compile(r"^shot_([0-9]{2})$")


class ArtifactAccessError(Exception):
    """Raised for any artifact name that is not allowed or does not exist."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class ArtifactEntry:
    name: str
    kind: str
    size_bytes: int
    modified_at: str
    media_type: str


def artifact_kind(relative_name: str) -> str | None:
    if relative_name in TOP_LEVEL_ARTIFACTS:
        return TOP_LEVEL_ARTIFACTS[relative_name]
    for pattern, kind in _PATTERN_ARTIFACTS:
        if pattern.match(relative_name):
            return kind
    return None


def media_type_for(path: Path) -> str:
    return MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")


def normalize_artifact_name(raw_name: str) -> str:
    """Validate the textual form of a requested artifact path and return it in canonical posix form."""
    if not raw_name or len(raw_name) > 300:
        raise ArtifactAccessError("Invalid artifact name.", 400)
    if "\x00" in raw_name or "\\" in raw_name or "%" in raw_name:
        raise ArtifactAccessError("Invalid artifact name.", 400)
    if raw_name.startswith("/") or re.match(r"^[A-Za-z]:", raw_name):
        raise ArtifactAccessError("Absolute artifact paths are not allowed.", 400)
    parts = raw_name.split("/")
    if any(part in ("..", ".", "") for part in parts):
        raise ArtifactAccessError("Path traversal is not allowed.", 400)
    if any(part.startswith(".") for part in parts):
        raise ArtifactAccessError("Hidden files are not served.", 400)
    return "/".join(parts)


def resolve_artifact(job_dir: Path, raw_name: str) -> Path:
    """Return the real path of an allowed artifact inside ``job_dir`` or raise ArtifactAccessError."""
    name = normalize_artifact_name(raw_name)
    if artifact_kind(name) is None:
        raise ArtifactAccessError("This file is not a downloadable artifact.", 403)
    root = job_dir.resolve()
    candidate = root.joinpath(*name.split("/"))
    try:
        resolved = candidate.resolve(strict=True)
    except (FileNotFoundError, NotADirectoryError):
        raise ArtifactAccessError("Artifact not found.", 404) from None
    except (OSError, RuntimeError):
        raise ArtifactAccessError("Artifact could not be resolved.", 400) from None
    if not resolved.is_relative_to(root):
        raise ArtifactAccessError("Artifact path escapes the job directory.", 403)
    if not resolved.is_file():
        raise ArtifactAccessError("Artifact not found.", 404)
    return resolved


def _entry(root: Path, path: Path) -> ArtifactEntry | None:
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    if not resolved.is_relative_to(root) or not resolved.is_file():
        return None
    relative = path.relative_to(root).as_posix()
    kind = artifact_kind(relative)
    if kind is None:
        return None
    stat = resolved.stat()
    return ArtifactEntry(
        name=relative,
        kind=kind,
        size_bytes=stat.st_size,
        modified_at=datetime.fromtimestamp(stat.st_mtime, UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
        media_type=media_type_for(resolved),
    )


def list_artifacts(job_dir: Path) -> list[ArtifactEntry]:
    """List every allowed artifact that currently exists for a job."""
    if not job_dir.is_dir():
        return []
    root = job_dir.resolve()
    entries: list[ArtifactEntry] = []
    for name in TOP_LEVEL_ARTIFACTS:
        entry = _entry(root, root / name)
        if entry is not None:
            entries.append(entry)
    globs = ["qa/*", "frames/shot_*/*", "shots/shot_*.mp4", "shots/shot_*.report.json", "audio/*.wav"]
    for pattern in globs:
        for path in sorted(root.glob(pattern)):
            entry = _entry(root, path)
            if entry is not None:
                entries.append(entry)
    return entries


# --------------------------------------------------------------------- shots


def shot_keyframes(job_dir: Path, shot_id: str) -> list[str]:
    frames_dir = job_dir / "frames" / shot_id
    if not frames_dir.is_dir():
        return []
    names: list[str] = []
    for path in sorted(frames_dir.iterdir()):
        relative = f"frames/{shot_id}/{path.name}"
        if path.is_file() and artifact_kind(relative) == "keyframe":
            names.append(relative)
    return names


def shot_disk_state(job_dir: Path, shot_id: str, attempt_started_epoch: float | None) -> str | None:
    """Return "rendered" or "cached" when the shot's video exists on disk, else None."""
    video = job_dir / "shots" / f"{shot_id}.mp4"
    marker = job_dir / "shots" / f"{shot_id}.cache.json"
    if not video.is_file():
        return None
    reference = marker if marker.is_file() else video
    if attempt_started_epoch is not None and reference.stat().st_mtime < attempt_started_epoch - 1.0:
        return "cached"
    return "rendered"


def discovered_shot_ids(job_dir: Path) -> list[str]:
    """Shot ids known from the storyboard or from files on disk, sorted by sequence."""
    shot_ids: set[str] = set()
    storyboard = read_json_object(job_dir / "storyboard.json")
    if storyboard is not None:
        for shot in storyboard.get("shots", []) or []:
            if isinstance(shot, dict) and isinstance(shot.get("id"), str) and _SHOT_ID_RE.match(shot["id"]):
                shot_ids.add(shot["id"])
    for directory, pattern in ((job_dir / "frames", "shot_*"), (job_dir / "shots", "shot_*.mp4")):
        if directory.is_dir():
            for path in directory.glob(pattern):
                stem = path.name.split(".")[0]
                if _SHOT_ID_RE.match(stem):
                    shot_ids.add(stem)
    return sorted(shot_ids)


# --------------------------------------------------------------- summaries


def read_json_object(path: Path, max_bytes: int = 8_000_000) -> dict[str, Any] | None:
    try:
        if not path.is_file() or path.stat().st_size > max_bytes:
            return None
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return loaded if isinstance(loaded, dict) else None


def _text(value: Any, limit: int = 600) -> str:
    return str(value)[:limit] if isinstance(value, str | int | float) else ""


def _character_summary(character: dict[str, Any]) -> dict[str, Any]:
    clothing = character.get("clothing") if isinstance(character.get("clothing"), dict) else {}
    hair = character.get("hair") if isinstance(character.get("hair"), dict) else {}
    swatches = [
        color
        for color in (
            character.get("skin_color"),
            clothing.get("shirt"),
            clothing.get("jacket"),
            clothing.get("pants"),
            hair.get("color"),
            clothing.get("accent"),
        )
        if isinstance(color, str) and re.match(r"^#[0-9a-fA-F]{6}$", color)
    ]
    palette = {
        slot: value
        for slot, value in (
            ("skin", character.get("skin_color")),
            ("shirt", clothing.get("shirt")),
            ("pants", clothing.get("pants")),
            ("shoes", clothing.get("shoes")),
            ("jacket", clothing.get("jacket")),
            ("accent", clothing.get("accent")),
            ("hair", hair.get("color")),
        )
        if isinstance(value, str) and re.match(r"^#[0-9a-fA-F]{6}$", value)
    }
    return {
        "id": _text(character.get("id"), 40),
        "name": _text(character.get("name"), 60),
        "palette": palette,
        "role": _text(character.get("role"), 30),
        "description": _text(character.get("description"), 300),
        "swatches": swatches,
        "hair_style": _text(hair.get("style"), 30),
        "accessories": [_text(item, 30) for item in character.get("accessories", []) or [] if isinstance(item, str)],
    }


def _shot_summary(shot: dict[str, Any], locations: dict[str, str], names: dict[str, str]) -> dict[str, Any]:
    camera = shot.get("camera") if isinstance(shot.get("camera"), dict) else {}
    dialogue = [
        {
            "speaker": names.get(_text(line.get("actor_id"), 40), _text(line.get("actor_id"), 40)),
            "text": _text(line.get("text"), 120),
        }
        for line in shot.get("dialogue", []) or []
        if isinstance(line, dict)
    ]
    location_id = _text(shot.get("location_id"), 40)
    duration = shot.get("duration_s")
    return {
        "id": _text(shot.get("id"), 16),
        "sequence": shot.get("sequence") if isinstance(shot.get("sequence"), int) else None,
        "beat": _text(shot.get("beat"), 24),
        "description": _text(shot.get("description"), 300),
        "duration_s": float(duration) if isinstance(duration, int | float) else None,
        "location": locations.get(location_id, location_id),
        "camera_preset": _text(camera.get("preset"), 40),
        "lighting_mood": _text(shot.get("lighting_mood"), 40),
        "narration": _text(shot.get("narration"), 500),
        "dialogue": dialogue,
        "actors": [names.get(actor, actor) for actor in shot.get("actor_ids", []) or [] if isinstance(actor, str)],
    }


def story_summary(job_dir: Path) -> dict[str, Any] | None:
    """Build a frontend-safe story summary from spec.json, falling back to intermediate state files."""
    spec = read_json_object(job_dir / "spec.json")
    story: dict[str, Any] | None = None
    scene: dict[str, Any] | None = None
    if spec is not None:
        story = spec.get("story") if isinstance(spec.get("story"), dict) else None
        scene = spec.get("scene") if isinstance(spec.get("scene"), dict) else None
    if story is None:
        writer_state = read_json_object(job_dir / "state" / "writer.json")
        if writer_state is not None:
            nested = writer_state.get("story")
            story = nested if isinstance(nested, dict) else (writer_state if "title" in writer_state else None)
    if scene is None:
        scene = read_json_object(job_dir / "storyboard.json")
    if story is None and scene is None:
        return None
    story = story or {}
    characters = [item for item in story.get("characters", []) or [] if isinstance(item, dict)]
    locations_raw = [item for item in story.get("locations", []) or [] if isinstance(item, dict)]
    location_names = {_text(item.get("id"), 40): _text(item.get("name"), 60) for item in locations_raw}
    character_names = {_text(item.get("id"), 40): _text(item.get("name"), 60) for item in characters}
    beats_raw = story.get("beats") if isinstance(story.get("beats"), dict) else {}
    beats: list[dict[str, str]] = []
    for key in ("hook", "rule", "setup", "escalation", "twist", "ending"):
        value = beats_raw.get(key)
        if isinstance(value, list):
            for index, item in enumerate(value, start=1):
                beats.append({"name": f"escalation {index}", "text": _text(item, 400)})
        elif isinstance(value, str):
            beats.append({"name": key, "text": _text(value, 400)})
    shots_raw = [item for item in (scene or {}).get("shots", []) or [] if isinstance(item, dict)]
    return {
        "title": _text(story.get("title"), 120),
        "logline": _text(story.get("logline"), 300),
        "premise": _text(story.get("premise"), 400),
        "mood": _text(story.get("mood"), 30),
        "theme": _text(story.get("theme"), 120),
        "beats": beats,
        "characters": [_character_summary(item) for item in characters],
        "locations": [
            {"id": _text(item.get("id"), 40), "name": _text(item.get("name"), 60), "kind": _text(item.get("kind"), 30)}
            for item in locations_raw
        ],
        "shots": [_shot_summary(item, location_names, character_names) for item in shots_raw],
        "narration_words": len(re.findall(r"[A-Za-z0-9']+", _text(story.get("narration"), 4000))),
    }


def output_metrics(job_dir: Path) -> dict[str, Any] | None:
    """Selected fields from metrics.json that are useful to show next to the video."""
    metrics = read_json_object(job_dir / "metrics.json")
    if metrics is None:
        return None
    keys = (
        "status",
        "total_runtime_s",
        "render_time_s",
        "output_duration_s",
        "output_resolution",
        "shot_count",
        "narration_words",
        "model_calls",
        "total_tokens",
        "estimated_cost_usd",
        "tts_provider",
        "repair_count",
        "qa_passed",
        "qa_failures",
        "manual_interventions",
    )
    return {key: metrics[key] for key in keys if key in metrics}
