"""Run the 10-prompt StoryForge benchmark through the real CLI.

Each prompt is executed as its own ``python -m storyforge`` subprocess (``plan`` for
``--mode plan``, ``generate --quality preview|final`` otherwise) into
``<output>/<id>/``. After every run the benchmark reads the run directory
(``spec.json``, ``metrics.json``, ``manifest.json``, ``state/*.json``) and records
completion status, runtime, story duration, shot count, narration words, the
validator/critic/QA verdicts, repairs, model usage and estimated cost in
``<output>/results.json``.

Usage::

    python -m benchmarks.run_benchmark --mode plan --output runs/benchmark --concurrency 4
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROMPTS = Path(__file__).resolve().parent / "prompts.json"
MODES = ("plan", "preview", "final")
DEFAULT_TIMEOUT_S = {"plan": 3600.0, "preview": 4 * 3600.0, "final": 8 * 3600.0}
# Mirrors storyforge.models.specs.DEFAULT_DURATION_S (stories run 90-150 s).
DEFAULT_DURATION_S = 120.0
LOGS_DIRNAME = "_logs"
RESULTS_FILENAME = "results.json"
BLOCKING_SEVERITIES = ("error", "critical")
# Same tokenization as storyforge.models.specs.count_words.
_WORD_RE = re.compile(r"[A-Za-z0-9']+(?:[-’][A-Za-z0-9']+)*")


@dataclass(frozen=True)
class BenchmarkPrompt:
    id: str
    prompt: str


@dataclass(frozen=True)
class BenchmarkConfig:
    mode: str
    output: Path
    duration_s: float
    seed: int
    timeout_s: float | None
    resume: bool


# ---------------------------------------------------------------------------
# Prompt loading
# ---------------------------------------------------------------------------


def load_prompts(path: Path) -> tuple[list[BenchmarkPrompt], dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    prompts = [BenchmarkPrompt(id=str(item["id"]), prompt=str(item["prompt"])) for item in data["prompts"]]
    ids = [prompt.id for prompt in prompts]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate prompt ids in {path}")
    meta = {key: value for key, value in data.items() if key != "prompts"}
    return prompts, meta


def select_prompts(prompts: list[BenchmarkPrompt], ids: str | None, limit: int | None) -> list[BenchmarkPrompt]:
    selected = prompts
    if ids:
        wanted = [item.strip() for item in ids.split(",") if item.strip()]
        known = {prompt.id for prompt in prompts}
        unknown = [item for item in wanted if item not in known]
        if unknown:
            raise ValueError(f"unknown prompt ids: {', '.join(unknown)}")
        selected = [prompt for prompt in prompts if prompt.id in wanted]
    if limit is not None:
        selected = selected[: max(0, limit)]
    return selected


# ---------------------------------------------------------------------------
# CLI invocation
# ---------------------------------------------------------------------------


def build_command(prompt: BenchmarkPrompt, config: BenchmarkConfig) -> list[str]:
    """The argv of the real StoryForge CLI for one benchmark prompt (never a shell string)."""
    run_dir = config.output / prompt.id
    argv = [sys.executable, "-m", "storyforge"]
    if config.mode == "plan":
        argv.append("plan")
    else:
        argv.extend(["generate", "--quality", config.mode])
    argv.extend(
        [
            "--prompt",
            prompt.prompt,
            "--duration",
            f"{config.duration_s:g}",
            "--seed",
            str(config.seed),
            "--output",
            str(run_dir),
            "--resume" if config.resume else "--force",
            "--json-events",
        ]
    )
    return argv


def parse_events(text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def summarize_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Final status, failed stage and error message from the NDJSON event stream."""
    failed = [event for event in events if event.get("status") == "failed"]
    finalize = [event for event in events if event.get("stage") == "finalize"]
    summary: dict[str, Any] = {"event_count": len(events), "failed_stage": None, "error": None, "final_status": None}
    if finalize:
        data = finalize[-1].get("data") or {}
        summary["final_status"] = data.get("status")
        if data.get("failed_stage"):
            summary["failed_stage"] = data["failed_stage"]
        summary["warnings"] = list(data.get("warnings") or [])
    if failed:
        first = next((event for event in failed if event.get("stage") != "finalize"), failed[0])
        summary["failed_stage"] = summary["failed_stage"] or first.get("stage")
        summary["error"] = first.get("error") or first.get("message")
    return summary


# ---------------------------------------------------------------------------
# Run-directory collection
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _count_words(text: str) -> int:
    return len(_WORD_RE.findall(text or ""))


def _report_summary(report: dict[str, Any] | None) -> dict[str, Any] | None:
    """``{passed, blocking_codes, issue_count}`` for a serialized QualityReport."""
    if not isinstance(report, dict):
        return None
    issues = report.get("issues") or []
    blocking = sorted({str(issue.get("code")) for issue in issues if issue.get("severity") in BLOCKING_SEVERITIES})
    failed_checks = sorted(str(name) for name, passed in (report.get("checks") or {}).items() if not passed)
    summary: dict[str, Any] = {
        "passed": bool(report.get("passed")),
        "blocking_codes": blocking,
        "issue_count": len(issues),
    }
    if failed_checks:
        summary["failed_checks"] = failed_checks
    return summary


def _indexed_files(state_dir: Path, prefix: str) -> list[Path]:
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d+)\.json$")
    found: list[tuple[int, Path]] = []
    if state_dir.is_dir():
        for path in state_dir.iterdir():
            match = pattern.match(path.name)
            if match:
                found.append((int(match.group(1)), path))
    return [path for _, path in sorted(found)]


def _usage_from_calls(calls: list[dict[str, Any]]) -> dict[str, Any]:
    tokens = 0
    prompt_tokens = 0
    completion_tokens = 0
    cost: float | None = None
    for call in calls:
        prompt_tokens += int(call.get("prompt_tokens") or 0)
        completion_tokens += int(call.get("completion_tokens") or 0)
        if call.get("total_tokens") is not None:
            tokens += int(call["total_tokens"])
        else:
            tokens += int(call.get("prompt_tokens") or 0) + int(call.get("completion_tokens") or 0)
        if call.get("estimated_cost_usd") is not None:
            cost = (cost or 0.0) + float(call["estimated_cost_usd"])
    return {
        "model_calls": len(calls),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": tokens,
        "estimated_cost_usd": round(cost, 6) if cost is not None else None,
    }


def collect_run(run_dir: Path, mode: str) -> dict[str, Any]:
    """Everything the report needs, read from one run directory's artifacts."""
    state_dir = run_dir / "state"
    spec = _read_json(run_dir / "spec.json")
    metrics = _read_json(run_dir / "metrics.json")
    manifest = _read_json(run_dir / "manifest.json")
    collected: dict[str, Any] = {
        "spec_exists": isinstance(spec, dict),
        "final_exists": (run_dir / "final.mp4").exists(),
        "preview_exists": (run_dir / "preview.mp4").exists(),
    }

    shots: list[dict[str, Any]] = []
    if isinstance(spec, dict):
        shots = list((spec.get("scene") or {}).get("shots") or [])
        story = spec.get("story") or {}
        collected["title"] = story.get("title")
        collected["mood"] = story.get("mood")
        collected["target_duration_s"] = story.get("target_duration_s")
        collected["characters"] = len(story.get("characters") or [])
        collected["locations"] = len(story.get("locations") or [])
        collected["story_duration_s"] = round(sum(float(shot.get("duration_s") or 0.0) for shot in shots), 3)
        collected["shots"] = len(shots)
        collected["narration_words"] = sum(_count_words(str(shot.get("narration") or "")) for shot in shots)
        collected["dialogue_lines"] = sum(len(shot.get("dialogue") or []) for shot in shots)
        collected["model"] = spec.get("model")

    if isinstance(metrics, dict):
        collected["pipeline_status"] = metrics.get("status")
        collected["pipeline_runtime_s"] = metrics.get("total_runtime_s")
        collected["stage_times_s"] = metrics.get("stage_times_s") or {}
        collected["tts_provider"] = metrics.get("tts_provider")
        collected["output_duration_s"] = metrics.get("output_duration_s")
        collected["output_resolution"] = metrics.get("output_resolution")
        collected["model"] = metrics.get("model") or collected.get("model")
        if metrics.get("shot_count"):
            collected["shots"] = metrics["shot_count"]
            collected["narration_words"] = metrics.get("narration_words")
        usage = {
            key: metrics.get(key)
            for key in ("model_calls", "prompt_tokens", "completion_tokens", "total_tokens", "estimated_cost_usd")
        }
        repairs = {
            "critic": int(metrics.get("critic_repair_count") or 0),
            "qa": int(metrics.get("qa_repair_count") or 0),
        }
    else:
        calls = _read_json(state_dir / "model_calls.json")
        if not isinstance(calls, list) and isinstance(manifest, dict):
            calls = manifest.get("model_calls")
        usage = _usage_from_calls(calls if isinstance(calls, list) else [])
        repair_sources = [
            (_read_json(path) or {}).get("source", "critic") for path in _indexed_files(state_dir, "repair")
        ]
        repairs = {
            "critic": sum(1 for source in repair_sources if source != "qa"),
            "qa": sum(1 for source in repair_sources if source == "qa"),
        }
    repairs["total"] = repairs["critic"] + repairs["qa"]
    collected["usage"] = usage
    collected["repairs"] = repairs

    if isinstance(manifest, dict):
        collected["manifest_status"] = manifest.get("status")
        calls = manifest.get("model_calls") or []
        collected["model_call_stages"] = [str(call.get("stage")) for call in calls]
        collected["failed_model_calls"] = sum(1 for call in calls if call.get("success") is False)
        collected["model_attempts"] = sum(int(call.get("attempts") or 1) for call in calls)

    validators = _indexed_files(state_dir, "validator")
    critics = _indexed_files(state_dir, "critic")
    collected["review_rounds"] = len(critics)
    collected["validator_initial"] = _report_summary(_read_json(validators[0])) if validators else None
    collected["validator"] = _report_summary(_read_json(state_dir / "validator.json"))
    if collected["validator"] is None and validators:
        collected["validator"] = _report_summary(_read_json(validators[-1]))
    collected["critic_initial"] = _report_summary((_read_json(critics[0]) or {}).get("report")) if critics else None
    collected["critic"] = _report_summary((_read_json(critics[-1]) or {}).get("report")) if critics else None
    collected["plan_validation"] = _report_summary(_read_json(state_dir / "plan_validation.json"))
    qa_reports = _indexed_files(state_dir, "qa")
    collected["qa_cycles"] = len(qa_reports)
    collected["qa"] = _report_summary(_read_json(qa_reports[-1])) if qa_reports else None
    return collected


def classify(mode: str, exit_code: int | None, timed_out: bool, collected: dict[str, Any]) -> str:
    if timed_out:
        return "timeout"
    if exit_code is None:
        return "error"
    if exit_code != 0:
        return "failed"
    if mode == "plan":
        return "completed" if collected.get("spec_exists") else "failed"
    return "completed" if collected.get("final_exists") else "failed"


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


def run_one(prompt: BenchmarkPrompt, config: BenchmarkConfig) -> dict[str, Any]:
    run_dir = config.output / prompt.id
    logs_dir = config.output / LOGS_DIRNAME
    logs_dir.mkdir(parents=True, exist_ok=True)
    events_path = logs_dir / f"{prompt.id}.events.ndjson"
    stderr_path = logs_dir / f"{prompt.id}.stderr.log"
    argv = build_command(prompt, config)
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    started = time.monotonic()
    exit_code: int | None = None
    timed_out = False
    launch_error: str | None = None
    try:
        with events_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
            completed = subprocess.run(
                argv,
                stdout=stdout,
                stderr=stderr,
                stdin=subprocess.DEVNULL,
                cwd=REPO_ROOT,
                timeout=config.timeout_s,
                check=False,
            )
        exit_code = completed.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
    except OSError as error:
        launch_error = f"{type(error).__name__}: {error}"
    wall = round(time.monotonic() - started, 3)
    events = parse_events(events_path.read_text(encoding="utf-8")) if events_path.exists() else []
    event_summary = summarize_events(events)
    collected = collect_run(run_dir, config.mode)
    status = classify(config.mode, exit_code, timed_out, collected)
    error = launch_error or event_summary.get("error")
    if timed_out:
        error = f"timed out after {config.timeout_s:g}s"
    return {
        "id": prompt.id,
        "prompt": prompt.prompt,
        "command": "plan" if config.mode == "plan" else "generate",
        "status": status,
        "exit_code": exit_code,
        "started_at": started_at,
        "wall_runtime_s": wall,
        "failed_stage": event_summary.get("failed_stage") if status != "completed" else None,
        "error": error if status != "completed" else None,
        "warnings": event_summary.get("warnings", []),
        "event_count": event_summary.get("event_count", 0),
        "run_dir": str(run_dir),
        **collected,
    }


def _aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [item for item in results if item.get("status") == "completed"]
    runtimes = [float(item["wall_runtime_s"]) for item in results if item.get("wall_runtime_s") is not None]
    durations = [float(item["story_duration_s"]) for item in completed if item.get("story_duration_s") is not None]
    costs = [
        item["usage"]["estimated_cost_usd"]
        for item in results
        if (item.get("usage") or {}).get("estimated_cost_usd") is not None
    ]
    return {
        "prompts": len(results),
        "completed": len(completed),
        "completion_rate": round(len(completed) / len(results), 4) if results else 0.0,
        "mean_runtime_s": round(statistics.fmean(runtimes), 3) if runtimes else None,
        "median_runtime_s": round(statistics.median(runtimes), 3) if runtimes else None,
        "mean_story_duration_s": round(statistics.fmean(durations), 3) if durations else None,
        "total_model_calls": sum(int((item.get("usage") or {}).get("model_calls") or 0) for item in results),
        "total_tokens": sum(int((item.get("usage") or {}).get("total_tokens") or 0) for item in results),
        "total_cost_usd": round(sum(float(cost) for cost in costs), 6) if costs else None,
    }


class ResultsWriter:
    """Thread-safe incremental writer for ``results.json`` (rewritten after each finished prompt)."""

    def __init__(self, path: Path, header: dict[str, Any], order: Sequence[str]) -> None:
        self.path = path
        self.header = header
        self.order = list(order)
        self.results: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def add(self, result: dict[str, Any]) -> None:
        with self._lock:
            self.results[result["id"]] = result
            self._write(finished=False)

    def finish(self) -> dict[str, Any]:
        with self._lock:
            return self._write(finished=True)

    def _write(self, *, finished: bool) -> dict[str, Any]:
        ordered = [self.results[key] for key in self.order if key in self.results]
        payload = {
            **self.header,
            "finished_at": datetime.now(UTC).isoformat(timespec="seconds") if finished else None,
            "complete": finished and len(ordered) == len(self.order),
            "aggregate": _aggregate(ordered),
            "results": ordered,
        }
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)
        return payload


def run_benchmark(
    prompts: list[BenchmarkPrompt], config: BenchmarkConfig, *, concurrency: int, meta: dict[str, Any]
) -> dict[str, Any]:
    config.output.mkdir(parents=True, exist_ok=True)
    header = {
        "schema_version": 1,
        "mode": config.mode,
        "command": "plan" if config.mode == "plan" else f"generate --quality {config.mode}",
        "duration_s": config.duration_s,
        "seed": config.seed,
        "concurrency": concurrency,
        "timeout_s": config.timeout_s,
        "prompt_set_version": meta.get("version"),
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": sys.platform,
    }
    writer = ResultsWriter(config.output / RESULTS_FILENAME, header, [prompt.id for prompt in prompts])
    writer._write(finished=False)
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = {pool.submit(run_one, prompt, config): prompt for prompt in prompts}
        for future in as_completed(futures):
            prompt = futures[future]
            try:
                result = future.result()
            except Exception as error:
                result = {
                    "id": prompt.id,
                    "prompt": prompt.prompt,
                    "status": "error",
                    "exit_code": None,
                    "wall_runtime_s": None,
                    "error": f"benchmark harness error: {type(error).__name__}: {error}",
                    "usage": {},
                    "repairs": {},
                }
            writer.add(result)
            sys.stderr.write(
                f"[benchmark] {result['id']}: {result['status']} in {result.get('wall_runtime_s') or 0:.0f}s"
                + (f" ({result.get('failed_stage')}: {str(result.get('error'))[:160]})" if result.get("error") else "")
                + "\n"
            )
            sys.stderr.flush()
    return writer.finish()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the StoryForge 10-prompt benchmark through the real CLI.")
    parser.add_argument("--mode", choices=MODES, default="plan", help="plan, or generate at preview/final quality.")
    parser.add_argument("--output", type=Path, default=Path("runs/benchmark"), help="Benchmark output directory.")
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS, help="Prompt set JSON.")
    parser.add_argument("--concurrency", type=int, default=1, help="Prompts run in parallel (default 1).")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N prompts.")
    parser.add_argument("--ids", default=None, help="Comma-separated prompt ids to run.")
    parser.add_argument("--duration", type=float, default=None, help="Override the prompt set's target duration.")
    parser.add_argument("--seed", type=int, default=None, help="Override the prompt set's seed.")
    parser.add_argument("--timeout", type=float, default=None, help="Per-prompt timeout in seconds (0 = none).")
    parser.add_argument("--resume", action="store_true", help="Pass --resume instead of --force to each run.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    prompts, meta = load_prompts(args.prompts)
    selected = select_prompts(prompts, args.ids, args.limit)
    if not selected:
        sys.stderr.write("no prompts selected\n")
        return 2
    timeout = DEFAULT_TIMEOUT_S[args.mode] if args.timeout is None else (args.timeout or None)
    config = BenchmarkConfig(
        mode=args.mode,
        output=args.output.expanduser().resolve(),
        duration_s=float(args.duration if args.duration is not None else meta.get("duration_s", DEFAULT_DURATION_S)),
        seed=int(args.seed if args.seed is not None else meta.get("seed", 42)),
        timeout_s=timeout,
        resume=args.resume,
    )
    sys.stderr.write(
        f"[benchmark] {len(selected)} prompts, mode={config.mode}, concurrency={args.concurrency}, "
        f"output={config.output}\n"
    )
    payload = run_benchmark(selected, config, concurrency=args.concurrency, meta=meta)
    aggregate = payload["aggregate"]
    sys.stderr.write(
        f"[benchmark] done: {aggregate['completed']}/{aggregate['prompts']} completed; "
        f"results in {config.output / RESULTS_FILENAME}\n"
    )
    return 0 if aggregate["completed"] == aggregate["prompts"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
