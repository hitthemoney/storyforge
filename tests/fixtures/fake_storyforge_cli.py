"""Fake StoryForge CLI used by the web API tests.

It accepts the same ``generate`` / ``resume`` arguments as the real CLI, prints a
short sequence of valid NDJSON events on stdout and writes small dummy artifacts.

Environment knobs:
    FAKE_CLI_DELAY     seconds to sleep between events (default 0.01)
    FAKE_CLI_SHOTS     number of shots to "render" (default 3)
    FAKE_CLI_FAIL      "1" to fail during the render stage
    FAKE_CLI_LOCK_DIR  directory where a lock file proves only one job runs at a time
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from storyforge.events import EventEmitter
from storyforge.models.enums import StageStatus

PNG_BYTES = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082"
)


def parse_arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="fake-storyforge")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate")
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--duration", type=float, default=120.0)
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--quality", default="preview")
    generate.add_argument("--output", required=True)
    generate.add_argument("--json-events", action="store_true")
    generate.add_argument("--model")
    generate.add_argument("--mood")
    generate.add_argument("--force", action="store_true")
    resume = commands.add_parser("resume")
    resume.add_argument("--output", required=True)
    resume.add_argument("--json-events", action="store_true")
    return parser.parse_args(argv)


def write_spec(output: Path, prompt: str, shot_count: int) -> None:
    character = {
        "id": "mira",
        "name": "Mira",
        "role": "protagonist",
        "description": "A quiet child.",
        "skin_color": "#c68e6a",
        "clothing": {"shirt": "#3a6ea5", "pants": "#2b2b3a", "shoes": "#111111"},
        "hair": {"style": "bob", "color": "#2a1a10"},
        "accessories": [],
    }
    shots = [
        {
            "id": f"shot_{index:02d}",
            "sequence": index,
            "beat": "hook" if index == 1 else ("ending" if index == shot_count else "escalation"),
            "description": f"Shot {index}",
            "duration_s": 3.0,
            "location_id": "plaza",
            "actor_ids": ["mira"],
            "camera": {"preset": "static_medium"},
            "narration": f"Narration line {index}.",
            "dialogue": [],
        }
        for index in range(1, shot_count + 1)
    ]
    spec = {
        "story": {
            "title": "The Number That Never Changed",
            "logline": "A child whose number never moves.",
            "premise": prompt,
            "mood": "mysterious",
            "beats": {
                "hook": "Numbers glow.",
                "rule": "Every lie adds one.",
                "setup": "Mira is quiet.",
                "escalation": ["Lies spread.", "The town panics."],
                "twist": "Her number is zero.",
                "ending": "The town learns honesty.",
            },
            "characters": [character],
            "locations": [{"id": "plaza", "name": "Town Plaza", "kind": "town_plaza"}],
            "narration": "Narration words here.",
        },
        "scene": {"shots": shots},
    }
    (output / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    (output / "storyboard.json").write_text(json.dumps({"shots": shots}), encoding="utf-8")


def main(argv: list[str]) -> int:
    arguments = parse_arguments(argv)
    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    delay = float(os.environ.get("FAKE_CLI_DELAY", "0.01"))
    shot_count = int(os.environ.get("FAKE_CLI_SHOTS", "3"))
    (output / "argv.json").write_text(json.dumps(argv), encoding="utf-8")

    lock_path: Path | None = None
    lock_dir = os.environ.get("FAKE_CLI_LOCK_DIR", "").strip()
    if lock_dir:
        lock_path = Path(lock_dir) / "active.lock"
        try:
            descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            print("another fake job is already running", file=sys.stderr)
            return 3
        os.close(descriptor)
        with (Path(lock_dir) / "order.log").open("a", encoding="utf-8") as handle:
            handle.write(output.name + "\n")

    emitter = EventEmitter.for_cli("fake-job", output / "logs.ndjson", json_events=arguments.json_events)
    try:
        print("this human log line is not JSON", file=sys.stderr)
        emitter.emit("setup", StageStatus.STARTED, message=f"{arguments.command} starting")
        emitter.emit("setup", StageStatus.COMPLETED)
        for stage in ("storyteller", "writer", "director", "critic"):
            time.sleep(delay)
            emitter.emit(stage, StageStatus.STARTED)
            time.sleep(delay)
            emitter.emit(stage, StageStatus.COMPLETED, message=f"{stage} done")
        write_spec(output, getattr(arguments, "prompt", "resumed prompt"), shot_count)
        emitter.emit("render", StageStatus.STARTED, total_shots=shot_count)
        for index in range(1, shot_count + 1):
            shot_id = f"shot_{index:02d}"
            time.sleep(delay)
            emitter.emit(
                "render",
                StageStatus.PROGRESS,
                stage_progress=(index - 1) / shot_count,
                current_shot=shot_id,
                shot_index=index,
                total_shots=shot_count,
                message=f"Rendering {shot_id}",
            )
            if os.environ.get("FAKE_CLI_FAIL") == "1" and index == 2:
                emitter.emit(
                    "render",
                    StageStatus.FAILED,
                    current_shot=shot_id,
                    shot_index=index,
                    total_shots=shot_count,
                    error="Blender crashed while rendering shot_02",
                )
                print("Traceback: simulated render failure", file=sys.stderr)
                return 2
            shots_dir = output / "shots"
            frames_dir = output / "frames" / shot_id
            shots_dir.mkdir(exist_ok=True)
            frames_dir.mkdir(parents=True, exist_ok=True)
            (shots_dir / f"{shot_id}.mp4").write_bytes(b"\x00" * 64)
            (shots_dir / f"{shot_id}.cache.json").write_text("{}", encoding="utf-8")
            for frame in ("frame_0001.png", "frame_0036.png", "frame_0072.png"):
                (frames_dir / frame).write_bytes(PNG_BYTES)
        emitter.emit("render", StageStatus.COMPLETED, total_shots=shot_count)
        final_bytes = bytes(range(256)) * 64
        (output / "final.mp4").write_bytes(final_bytes)
        (output / "preview.mp4").write_bytes(final_bytes[:4096])
        (output / "script.txt").write_text("Narration words here.\n", encoding="utf-8")
        (output / "metrics.json").write_text(
            json.dumps({"status": "succeeded", "shot_count": shot_count}), encoding="utf-8"
        )
        emitter.emit("compose", StageStatus.COMPLETED, artifact=str(output / "final.mp4"))
        emitter.emit("finalize", StageStatus.COMPLETED, artifact=str(output / "final.mp4"), message="Story complete")
        return 0
    finally:
        if lock_path is not None:
            lock_path.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
