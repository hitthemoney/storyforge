"""Print an ffprobe and QA summary for a finished run directory.

Usage: .venv/bin/python scripts/verify_run.py runs/acceptance-story
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from storyforge.models.specs import ProjectSpec, count_words
from storyforge.video.probe import ffprobe_media

REQUIRED_ARTIFACTS = [
    "final.mp4",
    "preview.mp4",
    "spec.json",
    "storyboard.json",
    "script.txt",
    "manifest.json",
    "metrics.json",
    "logs.ndjson",
    "audio",
    "shots",
    "frames",
]


def summarize(run_dir: Path) -> dict[str, object]:
    missing = [name for name in REQUIRED_ARTIFACTS if not (run_dir / name).exists()]
    summary: dict[str, object] = {"run_dir": str(run_dir), "missing_artifacts": missing}
    if (run_dir / "final.mp4").exists():
        final = ffprobe_media(run_dir / "final.mp4")
        summary["final"] = {
            "resolution": f"{final.width}x{final.height}",
            "duration_s": round(final.duration_s, 3),
            "fps": final.fps,
            "video_codec": final.video_codec,
            "audio_codec": final.audio_codec,
            "pix_fmt": final.pix_fmt,
            "frames": final.frame_count,
        }
    if (run_dir / "preview.mp4").exists():
        preview = ffprobe_media(run_dir / "preview.mp4")
        summary["preview"] = {"resolution": f"{preview.width}x{preview.height}", "duration_s": preview.duration_s}
    if (run_dir / "spec.json").exists():
        project = ProjectSpec.model_validate_json((run_dir / "spec.json").read_text(encoding="utf-8"))
        rendered = sorted(path.stem for path in (run_dir / "shots").glob("shot_*.mp4"))
        summary["story"] = {
            "title": project.story.title,
            "shots_planned": len(project.scene.shots),
            "shots_rendered": len(rendered),
            "narration_words": count_words(project.story.narration),
            "planned_duration_s": project.scene.total_duration(),
            "characters": [character.name for character in project.story.characters],
        }
    if (run_dir / "metrics.json").exists():
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        keys = ["status", "qa_passed", "qa_failures", "repair_count", "tts_provider", "model_calls", "total_tokens"]
        summary["metrics"] = {key: metrics.get(key) for key in keys}
        summary["metrics"]["estimated_cost_usd"] = metrics.get("estimated_cost_usd")
        summary["metrics"]["manual_interventions"] = metrics.get("manual_interventions")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    summary = summarize(args.run_dir)
    print(json.dumps(summary, indent=4))
    return 1 if summary["missing_artifacts"] else 0


if __name__ == "__main__":
    sys.exit(main())
