"""Internal run manifest (manifest.json).

Records models, providers, prompt template hashes, seeds, generated assets with
sha256 digests, shot cache keys, tool versions and repairs. It is never rendered
into the media, and every string is sanitized so credentials can never appear.
"""

from __future__ import annotations

import hashlib
import platform
import re
import subprocess
from pathlib import Path
from typing import Any

from storyforge.config import find_blender, find_tool
from storyforge.credentials import sanitize
from storyforge.models.reports import (
    AssetRecord,
    ModelCallRecord,
    RepairResult,
    RunManifest,
    StageRecord,
    StoryStageSummary,
)
from storyforge.models.specs import RenderSettings
from storyforge.pipeline.state import RunPaths, atomic_write_json, file_sha256, sanitize_payload

_VERSION_RE = re.compile(r"(\d+\.\d+(?:\.\d+)?)")


def prompt_template_hashes() -> dict[str, str]:
    """sha256 of every prompt template exposed by ``storyforge.agents.prompts.PROMPT_TEMPLATES``."""
    try:
        from storyforge.agents import prompts
    except ImportError:
        return {}
    templates = getattr(prompts, "PROMPT_TEMPLATES", None)
    if not isinstance(templates, dict):
        return {}
    hashes: dict[str, str] = {}
    for name, template in sorted(templates.items(), key=lambda item: str(item[0])):
        text = template if isinstance(template, str) else repr(template)
        hashes[str(name)] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return hashes


def _first_line_version(argv: list[str], timeout_s: float = 60.0) -> str | None:
    try:
        completed = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    output = (completed.stdout or "") + "\n" + (completed.stderr or "")
    for line in output.splitlines():
        stripped = line.strip()
        if stripped:
            return sanitize(stripped)[:160]
    return None


def ffmpeg_version() -> str | None:
    ffmpeg = find_tool("ffmpeg")
    return _first_line_version([ffmpeg, "-hide_banner", "-version"]) if ffmpeg else None


def ffprobe_version() -> str | None:
    ffprobe = find_tool("ffprobe")
    return _first_line_version([ffprobe, "-hide_banner", "-version"]) if ffprobe else None


def blender_version(blender_path: str | None = None) -> str | None:
    blender = blender_path or find_blender()
    if not blender:
        return None
    return _first_line_version([blender, "--background", "--factory-startup", "--version"], timeout_s=120.0)


def short_version(line: str | None) -> str | None:
    if not line:
        return None
    match = _VERSION_RE.search(line)
    return match.group(1) if match else line


def collect_tool_versions(*, include_blender: bool, blender_path: str | None = None) -> dict[str, str]:
    versions: dict[str, str] = {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
    }
    try:
        from storyforge import __version__

        versions["storyforge"] = __version__
    except ImportError:
        pass
    for name, value in (("ffmpeg", ffmpeg_version()), ("ffprobe", ffprobe_version())):
        if value:
            versions[name] = value
    if include_blender:
        value = blender_version(blender_path)
        if value:
            versions["blender"] = value
    return versions


def _asset(paths: RunPaths, kind: str, path: Path, generator: str, seed: int | None) -> AssetRecord | None:
    if not path.exists() or not path.is_file():
        return None
    return AssetRecord(
        kind=kind,
        path=paths.relative(path),
        sha256=file_sha256(path),
        bytes=path.stat().st_size,
        generator=generator,
        seed=seed,
    )


def collect_assets(
    paths: RunPaths,
    *,
    seed: int,
    shot_ids: list[str],
    renderer_name: str,
    tts_provider: str | None,
) -> list[AssetRecord]:
    candidates: list[tuple[str, Path, str, int | None]] = [
        ("final_video", paths.final_mp4, "ffmpeg", None),
        ("preview_video", paths.preview_mp4, "ffmpeg", None),
        ("spec", paths.spec_json, "planner", seed),
        ("storyboard", paths.storyboard_json, "planner", seed),
        ("script", paths.script_txt, "planner", None),
        ("captions", paths.captions_ass, "captions", None),
        ("music", paths.music_wav, "procedural_music", seed),
        ("sfx", paths.sfx_wav, "procedural_sfx", seed),
        ("mix", paths.mix_wav, "ffmpeg", None),
    ]
    for shot_id in shot_ids:
        candidates.append(("shot_video", paths.shot_video(shot_id), renderer_name, seed))
        candidates.append(("narration", paths.narration_wav(shot_id), tts_provider or "tts", None))
    assets: list[AssetRecord] = []
    for kind, path, generator, asset_seed in candidates:
        record = _asset(paths, kind, path, generator, asset_seed)
        if record is not None:
            assets.append(record)
    return assets


def render_mode_fields(settings: RenderSettings | None) -> dict[str, Any]:
    """Render resolution, output resolution, upscale, rendered/output fps, samples and motion blur."""
    if settings is None:
        return {}
    return dict(settings.summary())


def build_manifest(
    *,
    paths: RunPaths,
    job_id: str,
    created_at: str,
    updated_at: str,
    prompt: str,
    seed: int,
    duration_s: float,
    quality: str,
    model: str,
    llm_provider: str,
    renderer_name: str,
    renderer_version: str,
    tts_provider: str | None,
    tts_voice: str | None,
    status: str,
    stages: list[StageRecord],
    model_calls: list[ModelCallRecord],
    shot_cache_keys: dict[str, str],
    shot_ids: list[str],
    tool_versions: dict[str, str],
    repairs: list[RepairResult],
    error: str | None = None,
    tts_narrator_voice: str | None = None,
    voice_pitch_semitones: float | None = None,
    tts_speed: float | None = None,
    music_source: str | None = None,
    render_settings: RenderSettings | None = None,
    production_run: bool | None = None,
    story: StoryStageSummary | None = None,
) -> RunManifest:
    render_mode = render_mode_fields(render_settings)
    return RunManifest(
        **render_mode,
        job_id=job_id,
        created_at=created_at,
        updated_at=updated_at,
        prompt=prompt,
        seed=seed,
        duration_s=duration_s,
        quality=quality,
        model=model,
        llm_provider=llm_provider,
        production_run=production_run,
        renderer=renderer_name,
        renderer_version=renderer_version,
        tts_provider=tts_provider,
        tts_voice=tts_voice,
        tts_narrator_voice=tts_narrator_voice,
        voice_pitch_semitones=voice_pitch_semitones,
        tts_speed=tts_speed,
        music_source=music_source,
        status=status,  # type: ignore[arg-type]
        stages=stages,
        model_calls=model_calls,
        prompts=prompt_template_hashes(),
        shot_cache_keys=dict(sorted(shot_cache_keys.items())),
        assets=collect_assets(
            paths,
            seed=seed,
            shot_ids=shot_ids,
            renderer_name=renderer_name,
            tts_provider=tts_provider,
        ),
        tool_versions=tool_versions,
        repairs=repairs,
        story=story,
        error=sanitize(error) if error else None,
    )


def write_manifest(manifest: RunManifest, path: Path) -> Path:
    """Write the manifest with every string sanitized (credentials can never be persisted)."""
    return atomic_write_json(path, sanitize_payload(manifest.model_dump(mode="json")))
