"""StoryForge command-line interface.

``storyforge generate`` runs the complete prompt-to-final-MP4 pipeline. With
``--json-events`` stdout carries only NDJSON progress events; human-readable
output always goes to stderr.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

from storyforge import __version__
from storyforge.credentials import sanitize
from storyforge.events import Event
from storyforge.models.enums import Quality, StageStatus, StoryMood
from storyforge.models.specs import DEFAULT_DURATION_S, MAX_DURATION_S, MIN_DURATION_S

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
RENDERER_ENV_VAR = "STORYFORGE_RENDERER"


def default_renderer() -> str:
    """The voxel renderer, unless the test suite (STORYFORGE_TESTING=1) selects the stub through the environment."""
    from storyforge.config import testing_mode

    requested = os.environ.get(RENDERER_ENV_VAR, "").strip().lower()
    if requested == "stub" and testing_mode():
        return "stub"
    return "voxel"


# ---------------------------------------------------------------------------
# Argument types
# ---------------------------------------------------------------------------


def duration_arg(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"duration must be a number of seconds, got {raw!r}") from error
    if not MIN_DURATION_S <= value <= MAX_DURATION_S:
        raise argparse.ArgumentTypeError(f"duration must be between {MIN_DURATION_S} and {MAX_DURATION_S} seconds")
    return value


def seed_arg(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"seed must be an integer, got {raw!r}") from error
    if not 0 <= value <= 2**31 - 1:
        raise argparse.ArgumentTypeError("seed must be between 0 and 2147483647")
    return value


def prompt_arg(raw: str) -> str:
    stripped = raw.strip()
    if not 3 <= len(stripped) <= 600:
        raise argparse.ArgumentTypeError("prompt must be 3-600 characters")
    return stripped


def samples_arg(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError("--samples must be a whole number") from None
    if not 1 <= value <= 256:
        raise argparse.ArgumentTypeError("--samples must be between 1 and 256")
    return value


def port_arg(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"port must be an integer, got {raw!r}") from error
    if not 1 <= value <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return value


def default_output_dir() -> Path:
    return Path("runs") / f"story-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}"


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def _add_pipeline_options(parser: argparse.ArgumentParser, *, with_prompt: bool, with_spec: bool) -> None:
    if with_prompt:
        parser.add_argument("--prompt", type=prompt_arg, help="One-sentence story premise.")
        parser.add_argument(
            "--duration",
            type=duration_arg,
            default=float(DEFAULT_DURATION_S),
            help=f"Target story length in seconds ({MIN_DURATION_S}-{MAX_DURATION_S}, default {DEFAULT_DURATION_S}).",
        )
        parser.add_argument("--seed", type=seed_arg, default=42, help="Random seed (default 42).")
        parser.add_argument("--model", default=None, help="Hopscotch model id (default HOPSCOTCH_MODEL or Sonnet).")
        parser.add_argument(
            "--mood",
            choices=[mood.value for mood in StoryMood],
            default=None,
            help=(
                "Story mood. Omitted: the storyteller picks a dark mood (eerie, tense, melancholy, mysterious, "
                "ominous; eerie by default). heartwarming, whimsical and triumphant are used only when requested "
                "here, and still carry tragedy, a paradox or an uncanny loop."
            ),
        )
    if with_spec:
        parser.add_argument("--spec", type=Path, default=None, help="Existing spec.json to render.")
    parser.add_argument(
        "--quality",
        choices=[quality.value for quality in Quality],
        default=Quality.FINAL.value,
        help="final = 1080x1920 output, preview = 720x1280 (default final).",
    )
    speed = parser.add_argument_group(
        "render speed",
        "Default final render: Blender renders 720x1280 at 24 fps, 16 Eevee samples, motion blur on; FFmpeg "
        "upscales to 1080x1920 (lanczos) before burning captions. --native-res --samples 32 reproduces the old "
        "full-quality render. --half-fps is an opt-in speed mode.",
    )
    speed.add_argument(
        "--native-res",
        action="store_true",
        help="Render natively at the output resolution (1080x1920 for final) instead of upscaling from 720x1280.",
    )
    speed.add_argument(
        "--half-fps",
        action="store_true",
        help="Opt-in speed mode: render 12 fps and show each frame twice in the 24 fps output (about 2x faster).",
    )
    speed.add_argument(
        "--full-fps",
        action="store_true",
        dest="full_fps_compat",
        help="Render all 24 fps. This is the default; the flag is kept for compatibility.",
    )
    speed.add_argument(
        "--music",
        default=None,
        metavar="TRACK",
        help="Background music: a track path, 'procedural' or 'none' (default: STORYFORGE_MUSIC_TRACK, "
        "else the first track in assets/music, else the procedural score).",
    )
    speed.add_argument(
        "--samples",
        type=samples_arg,
        default=None,
        metavar="N",
        help="Eevee render samples, 1-256 (default 16 for final, 12 for preview).",
    )
    speed.add_argument(
        "--no-motion-blur",
        dest="motion_blur",
        action="store_false",
        help="Turn motion blur off (on by default for final renders).",
    )
    parser.add_argument(
        "--renderer",
        choices=["voxel", "stub"],
        default=default_renderer(),
        help="Renderer (stub: tests only; STORYFORGE_RENDERER=stub is honoured only when STORYFORGE_TESTING=1).",
    )
    parser.add_argument("--output", type=Path, default=None, help="Run directory (default runs/story-<timestamp>).")
    parser.add_argument("--resume", action="store_true", help="Reuse completed stages from a previous run.")
    parser.add_argument("--force", action="store_true", help="Delete previous artifacts and caches, then rerun.")
    parser.add_argument("--json-events", action="store_true", help="Write only NDJSON progress events to stdout.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="storyforge",
        description="Generate complete vertical voxel-world stories from one premise.",
    )
    parser.add_argument("--version", action="version", version=f"storyforge {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    generate = subparsers.add_parser("generate", help="Run the complete prompt-to-final-MP4 pipeline.")
    _add_pipeline_options(generate, with_prompt=True, with_spec=True)

    plan = subparsers.add_parser("plan", help="Write the story, storyboard and timed spec without rendering.")
    _add_pipeline_options(plan, with_prompt=True, with_spec=False)

    render = subparsers.add_parser("render", help="Render an existing spec.json through to final.mp4.")
    _add_pipeline_options(render, with_prompt=False, with_spec=True)

    resume = subparsers.add_parser("resume", help="Resume an interrupted or failed run.")
    resume.add_argument("--output", type=Path, required=True, help="Run directory to resume.")
    resume.add_argument("--json-events", action="store_true", help="Write only NDJSON progress events to stdout.")

    inspect = subparsers.add_parser("inspect", help="Summarize a run directory.")
    inspect.add_argument("--output", type=Path, required=True, help="Run directory.")
    inspect.add_argument("--json", action="store_true", help="Print JSON.")

    evaluate = subparsers.add_parser("evaluate", help="Re-run automated QA on a run directory.")
    evaluate.add_argument("--output", type=Path, required=True, help="Run directory.")
    evaluate.add_argument("--json", action="store_true", help="Print the QA report as JSON.")

    doctor = subparsers.add_parser("doctor", help="Check the local environment.")
    doctor.add_argument("--ping", action="store_true", help="Make a minimal Hopscotch request.")
    doctor.add_argument("--json", action="store_true", help="Print JSON.")
    doctor.add_argument("--output-root", type=Path, default=None, help="Output root to test (default ./runs).")

    serve = subparsers.add_parser("serve", help="Start the web demo (FastAPI + built React UI).")
    serve.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1).")
    serve.add_argument("--port", type=port_arg, default=8000, help="Port (default 8000).")
    serve.add_argument("--reload", action="store_true", help="Auto-reload on code changes (development).")
    return parser


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def _stderr(message: str = "") -> None:
    sys.stderr.write(message + "\n")
    sys.stderr.flush()


@contextmanager
def json_event_stdout(enabled: bool) -> Iterator[TextIO | None]:
    """Reserve the real stdout for NDJSON events; anything else written to stdout goes to stderr.

    File descriptor 1 is redirected to stderr for the duration so that even child
    processes or third-party prints cannot corrupt the event stream.
    """
    if not enabled:
        yield None
        return
    sys.stdout.flush()
    try:
        stdout_fd = sys.stdout.fileno()
        stderr_fd = sys.stderr.fileno()
    except (AttributeError, OSError, io.UnsupportedOperation):
        yield sys.stdout
        return
    saved_fd = os.dup(stdout_fd)
    events = os.fdopen(saved_fd, "w", buffering=1, encoding="utf-8", closefd=False)
    original_stdout = sys.stdout
    os.dup2(stderr_fd, stdout_fd)
    sys.stdout = sys.stderr
    try:
        yield events
    finally:
        events.flush()
        sys.stdout = original_stdout
        os.dup2(saved_fd, stdout_fd)
        events.close()
        os.close(saved_fd)


def _emit_unstarted_failure(stream: TextIO | None, message: str) -> None:
    if stream is None:
        return
    event = Event(
        job_id="unstarted",
        stage="setup",
        status=StageStatus.FAILED,
        message="run could not start",
        error=sanitize(message),
        data={"status": "failed"},
    )
    stream.write(event.to_json() + "\n")
    stream.flush()


def print_outcome(outcome: Any) -> None:
    """Human summary on stderr."""
    _stderr("")
    if outcome.success:
        _stderr(f"StoryForge {outcome.command} succeeded  (job {outcome.job_id})")
    else:
        stage = f" during {outcome.failed_stage}" if outcome.failed_stage else ""
        _stderr(f"StoryForge {outcome.command} FAILED{stage}  (job {outcome.job_id})")
        if outcome.error:
            _stderr(f"  error: {sanitize(outcome.error)}")
    metrics = outcome.metrics
    if metrics is not None:
        if metrics.output_duration_s is not None:
            _stderr(
                f"  video: {metrics.output_resolution}, {metrics.output_duration_s:.2f}s, {metrics.shot_count} shots"
            )
        elif metrics.shot_count:
            _stderr(f"  plan: {metrics.shot_count} shots, {metrics.narration_words} narration words")
        cost = f", est. ${metrics.estimated_cost_usd:.4f}" if metrics.estimated_cost_usd is not None else ""
        _stderr(
            f"  model: {metrics.model} ({metrics.model_calls} calls, {metrics.total_tokens} tokens{cost}); "
            f"repairs: {metrics.critic_repair_count} review + {metrics.qa_repair_count} QA; "
            f"runtime {metrics.total_runtime_s:.1f}s"
        )
    if outcome.tts_provider:
        voices = ", ".join(f"{role}={voice}" for role, voice in outcome.tts_voices.items())
        _stderr(f"  voice provider: {outcome.tts_provider}" + (f" ({voices})" if voices else ""))
    if outcome.qa is not None:
        status = "passed" if outcome.qa.get("passed") else "did not pass"
        _stderr(f"  QA {status}" + (f": {outcome.qa.get('summary')}" if outcome.qa.get("summary") else ""))
        if not outcome.qa.get("passed"):
            for issue in outcome.qa.get("issues", [])[:12]:
                if issue["severity"] in ("error", "critical", "warning"):
                    _stderr(f"    - [{issue['severity']}] {issue['code']}: {issue['message']}")
    for warning in outcome.warnings:
        _stderr(f"  limitation: {warning}")
    if outcome.success or Path(outcome.paths.get("final", "")).exists():
        for name in ("final", "preview", "spec", "storyboard", "script", "manifest", "metrics", "logs"):
            location = outcome.paths.get(name)
            if location and Path(location).exists():
                _stderr(f"  {name + ':':<12}{location}")
    if not outcome.success and outcome.command != "evaluate":
        _stderr(f"  resume with: storyforge resume --output {outcome.output_dir}")


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def _options_from_args(args: argparse.Namespace, command: str, event_stream: TextIO | None) -> Any:
    from storyforge.pipeline.runner import GenerateOptions, load_saved_options

    output = args.output
    prompt = getattr(args, "prompt", None)
    spec = getattr(args, "spec", None)
    if command in ("generate", "plan") and args.resume and output is not None and prompt is None and spec is None:
        options = load_saved_options(output)
        options.command = command if options.command != "render" else "render"
        options.resume = True
        options.force = args.force
        options.json_events = args.json_events
        options.event_stream = event_stream
        return options
    if output is None:
        output = spec.parent if command == "render" and spec is not None else default_output_dir()
    mood = getattr(args, "mood", None)
    return GenerateOptions(
        prompt=prompt,
        spec_path=spec,
        duration_s=getattr(args, "duration", float(DEFAULT_DURATION_S)),
        seed=getattr(args, "seed", 42),
        quality=Quality(args.quality),
        renderer=args.renderer,
        native_res=bool(getattr(args, "native_res", False)),
        half_fps=bool(getattr(args, "half_fps", False)),
        music=getattr(args, "music", None),
        samples=getattr(args, "samples", None),
        motion_blur=bool(getattr(args, "motion_blur", True)),
        model=getattr(args, "model", None),
        mood=StoryMood(mood) if mood else None,
        output_dir=output,
        resume=args.resume,
        force=args.force,
        json_events=args.json_events,
        command=command,
        event_stream=event_stream,
    )


def _run_pipeline_command(args: argparse.Namespace) -> int:
    from storyforge.pipeline.runner import PipelineError, run_generate, run_plan, run_render, run_resume

    command = args.command
    with json_event_stdout(args.json_events) as event_stream:
        try:
            if command == "resume":
                outcome = run_resume(args.output, args.json_events, event_stream=event_stream)
            else:
                if command == "generate" and args.prompt is None and args.spec is None and not args.resume:
                    raise PipelineError("generate needs --prompt (or --spec to render an existing spec)")
                if command == "plan" and args.prompt is None and not args.resume:
                    raise PipelineError("plan needs --prompt")
                if command == "render" and args.spec is None and args.output is None:
                    raise PipelineError("render needs --spec spec.json or --output with an existing spec.json")
                options = _options_from_args(args, command, event_stream)
                if command == "plan":
                    outcome = run_plan(options)
                elif command == "render":
                    outcome = run_render(options)
                else:
                    outcome = run_generate(options)
        except PipelineError as error:
            message = sanitize(str(error))
            _emit_unstarted_failure(event_stream, message)
            _stderr(f"storyforge {command}: error: {message}")
            return EXIT_USAGE
    print_outcome(outcome)
    return EXIT_OK if outcome.success else EXIT_FAILED


def _cmd_inspect(args: argparse.Namespace) -> int:
    from storyforge.pipeline.runner import PipelineError, inspect_run

    try:
        summary = inspect_run(args.output)
    except PipelineError as error:
        _stderr(f"storyforge inspect: error: {sanitize(str(error))}")
        return EXIT_FAILED
    if args.json:
        sys.stdout.write(json.dumps(summary, indent=2) + "\n")
        return EXIT_OK
    lines = [f"Run: {summary['output_dir']}"]
    if summary.get("job_id"):
        lines.append(f"Job: {summary['job_id']}")
    story = summary.get("story")
    if story:
        lines.append(f"Story: {story['title']} ({story['mood']}) - {story['logline']}")
        lines.append(
            f"Shots: {story['shots']}  Duration: {story['duration_s']:.2f}s  Resolution: {story['resolution']}"
        )
        lines.append(f"Characters: {', '.join(story['characters'])}")
    manifest = summary.get("manifest") or {}
    if manifest:
        lines.append(
            f"Status: {manifest.get('status')}  Model: {manifest.get('model')}  Renderer: {manifest.get('renderer')}"
            f"  TTS: {manifest.get('tts_provider')}"
        )
        if manifest.get("tts_narrator_voice"):
            pitch = manifest.get("voice_pitch_semitones")
            pitch_text = f" (pitch {pitch:+g} st)" if isinstance(pitch, int | float) else ""
            lines.append(f"Narrator voice: {manifest.get('tts_narrator_voice')}{pitch_text}")
    metrics = summary.get("metrics") or {}
    if metrics:
        lines.append(
            f"Runtime: {metrics.get('total_runtime_s')}s  QA passed: {metrics.get('qa_passed')}  "
            f"Repairs: {metrics.get('repair_count')}  Output: {metrics.get('output_resolution')} "
            f"{metrics.get('output_duration_s')}s"
        )
    if summary.get("completed_stages"):
        lines.append(f"Checkpointed stages: {', '.join(summary['completed_stages'])}")
    lines.append("Artifacts:")
    for name, info in summary["artifacts"].items():
        lines.append(f"  {'[x]' if info['exists'] else '[ ]'} {name:<11}{info['path']}")
    sys.stdout.write("\n".join(lines) + "\n")
    return EXIT_OK


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from storyforge.pipeline.runner import PipelineError, run_evaluate

    try:
        outcome = run_evaluate(args.output)
    except PipelineError as error:
        _stderr(f"storyforge evaluate: error: {sanitize(str(error))}")
        return EXIT_FAILED
    except Exception as error:
        _stderr(f"storyforge evaluate: error: {sanitize(str(error)) or type(error).__name__}")
        return EXIT_FAILED
    if args.json:
        sys.stdout.write(json.dumps(outcome.qa, indent=2) + "\n")
    else:
        qa = outcome.qa or {}
        sys.stdout.write(f"QA {'PASSED' if qa.get('passed') else 'FAILED'}: {qa.get('summary', '')}\n")
        for name, passed in sorted((qa.get("checks") or {}).items()):
            sys.stdout.write(f"  {'ok  ' if passed else 'FAIL'} {name}\n")
        for issue in qa.get("issues", []):
            shots = f" [{', '.join(issue['shot_ids'])}]" if issue["shot_ids"] else ""
            sys.stdout.write(f"  - {issue['severity']}: {issue['code']}{shots}: {issue['message']}\n")
        sys.stdout.write(f"Report: {outcome.paths.get('evaluation')}\n")
    return EXIT_OK if outcome.success else EXIT_FAILED


def _cmd_doctor(args: argparse.Namespace) -> int:
    from storyforge.doctor import format_table, run_doctor

    report = run_doctor(ping=args.ping, output_root=args.output_root)
    if args.json:
        sys.stdout.write(json.dumps(report.to_dict(), indent=2) + "\n")
    else:
        sys.stdout.write(format_table(report) + "\n")
    return EXIT_OK if report.ok else EXIT_FAILED


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        _stderr("storyforge serve: uvicorn is not installed (pip install -e .)")
        return EXIT_FAILED
    _stderr(f"StoryForge web demo on http://{args.host}:{args.port}")
    uvicorn.run("apps.api.main:app", host=args.host, port=args.port, reload=args.reload, log_level="info")
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    from storyforge.config import load_dotenv_file

    load_dotenv_file()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command in ("generate", "plan", "render", "resume"):
            return _run_pipeline_command(args)
        if args.command == "inspect":
            return _cmd_inspect(args)
        if args.command == "evaluate":
            return _cmd_evaluate(args)
        if args.command == "doctor":
            return _cmd_doctor(args)
        if args.command == "serve":
            return _cmd_serve(args)
    except KeyboardInterrupt:
        _stderr("interrupted")
        return 130
    parser.error(f"unknown command {args.command}")
    return EXIT_USAGE


if __name__ == "__main__":
    raise SystemExit(main())
