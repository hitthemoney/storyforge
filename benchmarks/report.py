"""Render ``<benchmark>/results.json`` as a Markdown report.

Usage::

    python -m benchmarks.report --input runs/benchmark --output docs/benchmark-report.md
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

RESULTS_FILENAME = "results.json"


def load_results(input_path: Path) -> dict[str, Any]:
    path = input_path / RESULTS_FILENAME if input_path.is_dir() else input_path
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _num(value: Any, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    return f"{float(value):,.{digits}f}"


def _cost(value: Any) -> str:
    return "n/a" if value is None else f"${float(value):.4f}"


def _verdict(summary: dict[str, Any] | None) -> str:
    if not summary:
        return "-"
    if summary.get("passed"):
        return "pass"
    codes = summary.get("blocking_codes") or summary.get("failed_checks") or []
    return f"fail ({len(codes)})" if codes else "fail"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _repairs(item: dict[str, Any]) -> str:
    repairs = item.get("repairs") or {}
    if not repairs:
        return "n/a"
    total = int(repairs.get("total", int(repairs.get("critic") or 0) + int(repairs.get("qa") or 0)))
    if repairs.get("qa"):
        return f"{total} ({repairs.get('critic', 0)}+{repairs.get('qa', 0)} QA)"
    return str(total)


def _rate(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "n/a"
    return f"{numerator}/{denominator} ({100.0 * numerator / denominator:.0f}%)"


# ---------------------------------------------------------------------------
# Aggregates
# ---------------------------------------------------------------------------


def compute_aggregates(results: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [item for item in results if item.get("status") == "completed"]
    runtimes = [float(item["wall_runtime_s"]) for item in results if item.get("wall_runtime_s") is not None]
    completed_runtimes = [float(item["wall_runtime_s"]) for item in completed if item.get("wall_runtime_s") is not None]
    durations = [float(item["story_duration_s"]) for item in completed if item.get("story_duration_s") is not None]
    within_target = sum(
        1
        for item in completed
        if item.get("story_duration_s") is not None
        and item.get("target_duration_s")
        and abs(float(item["story_duration_s"]) - float(item["target_duration_s"]))
        <= 0.1 * float(item["target_duration_s"])
    )
    shots = [int(item["shots"]) for item in completed if item.get("shots") is not None]
    words = [int(item["narration_words"]) for item in completed if item.get("narration_words") is not None]
    usages = [item.get("usage") or {} for item in results]
    costs = [float(usage["estimated_cost_usd"]) for usage in usages if usage.get("estimated_cost_usd") is not None]
    repairs = [int((item.get("repairs") or {}).get("total") or 0) for item in completed]

    def judged(key: str) -> tuple[int, int]:
        summaries = [item.get(key) for item in completed if item.get(key)]
        return sum(1 for summary in summaries if summary.get("passed")), len(summaries)

    blocking = Counter()
    for item in results:
        for key in ("validator", "critic", "qa"):
            summary = item.get(key) or {}
            if not summary.get("passed"):
                blocking.update(f"{key}:{code}" for code in summary.get("blocking_codes") or [])
    return {
        "prompts": len(results),
        "completed": len(completed),
        "completion_rate": len(completed) / len(results) if results else 0.0,
        "status_counts": dict(Counter(str(item.get("status")) for item in results)),
        "mean_runtime_s": statistics.fmean(runtimes) if runtimes else None,
        "median_runtime_s": statistics.median(runtimes) if runtimes else None,
        "max_runtime_s": max(runtimes) if runtimes else None,
        "mean_completed_runtime_s": statistics.fmean(completed_runtimes) if completed_runtimes else None,
        "mean_story_duration_s": statistics.fmean(durations) if durations else None,
        "min_story_duration_s": min(durations) if durations else None,
        "max_story_duration_s": max(durations) if durations else None,
        "within_10pct_of_target": (within_target, len(durations)),
        "mean_shots": statistics.fmean(shots) if shots else None,
        "mean_words": statistics.fmean(words) if words else None,
        "validator": judged("validator"),
        "critic": judged("critic"),
        "qa": judged("qa"),
        "runs_with_repairs": sum(1 for count in repairs if count > 0),
        "total_repairs": sum(repairs),
        "total_model_calls": sum(int(usage.get("model_calls") or 0) for usage in usages),
        "total_tokens": sum(int(usage.get("total_tokens") or 0) for usage in usages),
        "total_cost_usd": sum(costs) if costs else None,
        "mean_cost_usd": statistics.fmean(costs) if costs else None,
        "runs_with_cost": len(costs),
        "remaining_blocking": blocking.most_common(),
    }


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def render_report(data: dict[str, Any]) -> str:
    results: list[dict[str, Any]] = list(data.get("results") or [])
    agg = compute_aggregates(results)
    mode = data.get("mode", "plan")
    lines: list[str] = ["# StoryForge benchmark report", ""]
    lines.append(
        f"Mode: **{mode}** (`storyforge {data.get('command', mode)}`), target duration "
        f"{_num(data.get('duration_s'), 0)} s, seed {data.get('seed', 'n/a')}, concurrency "
        f"{data.get('concurrency', 'n/a')}. Started {data.get('started_at', 'n/a')}, finished "
        f"{data.get('finished_at') or 'not finished'}."
    )
    if not data.get("complete", True):
        lines.extend(["", "> This results file is incomplete: not every selected prompt has finished."])
    lines.extend(["", "## Summary", ""])
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    status_counts = ", ".join(f"{name} {count}" for name, count in sorted(agg["status_counts"].items()))
    rows = [
        ("Completion rate", f"{_rate(agg['completed'], agg['prompts'])}" + (f" - {status_counts}" if results else "")),
        ("Mean wall runtime", f"{_num(agg['mean_runtime_s'])} s"),
        ("Median wall runtime", f"{_num(agg['median_runtime_s'])} s"),
        ("Max wall runtime", f"{_num(agg['max_runtime_s'])} s"),
        ("Mean story duration (completed)", f"{_num(agg['mean_story_duration_s'], 2)} s"),
        (
            "Story duration range",
            f"{_num(agg['min_story_duration_s'], 2)} - {_num(agg['max_story_duration_s'], 2)} s",
        ),
        ("Story duration within 10% of target", _rate(*agg["within_10pct_of_target"])),
        ("Mean shots / narration words", f"{_num(agg['mean_shots'])} / {_num(agg['mean_words'])}"),
        ("Validator passed (final)", _rate(*agg["validator"])),
        ("Continuity critic passed (final)", _rate(*agg["critic"])),
        ("Automated QA passed", _rate(*agg["qa"]) if agg["qa"][1] else "not run in this mode"),
        ("Runs needing repair", f"{agg['runs_with_repairs']} ({agg['total_repairs']} repair iterations)"),
        ("Model calls / tokens", f"{agg['total_model_calls']:,} / {agg['total_tokens']:,}"),
        (
            "Estimated cost",
            f"{_cost(agg['total_cost_usd'])} total, {_cost(agg['mean_cost_usd'])} mean"
            + (f" ({agg['runs_with_cost']} runs priced)" if agg["runs_with_cost"] != agg["prompts"] else ""),
        ),
    ]
    lines.extend(f"| {name} | {_cell(value)} |" for name, value in rows)

    lines.extend(["", "## Per prompt", ""])
    header = (
        "| ID | Status | Runtime (s) | Story (s) | Shots | Words | Validator | Critic | QA | Repairs "
        "| Model calls | Tokens | Cost |"
    )
    lines.append(header)
    lines.append("|---|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|")
    for item in results:
        usage = item.get("usage") or {}
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{item.get('id')}`",
                    str(item.get("status")),
                    _num(item.get("wall_runtime_s")),
                    _num(item.get("story_duration_s"), 2),
                    _num(item.get("shots")),
                    _num(item.get("narration_words")),
                    _verdict(item.get("validator")),
                    _verdict(item.get("critic")),
                    _verdict(item.get("qa")),
                    _repairs(item),
                    _num(usage.get("model_calls")),
                    _num(usage.get("total_tokens")),
                    _cost(usage.get("estimated_cost_usd")),
                ]
            )
            + " |"
        )

    lines.extend(["", "## Stories", ""])
    for item in results:
        title = item.get("title") or "(no story produced)"
        extra = []
        if item.get("characters") is not None:
            extra.append(f"{item['characters']} characters")
        if item.get("locations") is not None:
            extra.append(f"{item['locations']} locations")
        if item.get("dialogue_lines") is not None:
            extra.append(f"{item['dialogue_lines']} dialogue lines")
        if item.get("tts_provider"):
            extra.append(f"TTS {item['tts_provider']}")
        suffix = f" ({', '.join(extra)})" if extra else ""
        lines.append(f"- `{item.get('id')}` - *{_cell(str(item.get('prompt', '')))}* -> **{_cell(title)}**{suffix}")

    issue_lines: list[str] = []
    for item in results:
        parts: list[str] = []
        for key, label in (
            ("validator_initial", "validator (first pass)"),
            ("critic_initial", "critic (first pass)"),
            ("validator", "validator (final)"),
            ("critic", "critic (final)"),
            ("qa", "QA"),
        ):
            summary = item.get(key) or {}
            codes = summary.get("blocking_codes") or []
            if (codes and not summary.get("passed", False)) or (codes and key.endswith("_initial")):
                parts.append(f"{label}: {', '.join(f'`{code}`' for code in codes)}")
        if item.get("status") != "completed":
            stage = item.get("failed_stage") or "unknown stage"
            error = str(item.get("error") or "no error message").strip()
            parts.append(f"**{item.get('status')}** at `{stage}` (exit {item.get('exit_code')}): {_cell(error[:400])}")
        for warning in item.get("warnings") or []:
            parts.append(f"warning: {_cell(str(warning)[:300])}")
        if parts:
            issue_lines.append(f"- `{item.get('id')}`: " + "; ".join(parts))
    lines.extend(["", "## Failures, blocking issues and warnings", ""])
    lines.extend(issue_lines or ["None."])
    if agg["remaining_blocking"]:
        lines.extend(["", "Unresolved blocking issue codes across runs (final reports):", ""])
        lines.extend(f"- `{code}`: {count}" for code, count in agg["remaining_blocking"])

    lines.extend(["", "## Methodology", ""])
    cli = "plan" if mode == "plan" else f"generate --quality {mode}"
    concurrency = data.get("concurrency")
    parallel = f", with {concurrency} prompts running concurrently" if concurrency else ""
    artifact = "`spec.json`" if mode == "plan" else "`final.mp4`"
    methodology = [
        "Each prompt in `benchmarks/prompts.json` was run by `benchmarks/run_benchmark.py` as a separate",
        f"subprocess of the real CLI (`python -m storyforge {cli} --json-events`) with the same target duration",
        "and seed, writing to `<output>/<id>/`.",
        f"Runtime is wall-clock time of the subprocess as measured by the harness{parallel}, so it includes",
        "provider latency and contention between parallel runs.",
        "Story duration is the sum of the planned shot durations in `spec.json` after narration timing; shots and",
        "narration words come from the same spec.",
        "Validator and critic columns show the final review round (after up to two automatic repair iterations);",
        "`fail (n)` means n distinct blocking (error/critical) issue codes remained.",
        "Repairs count critic/validator repair iterations plus QA repair cycles.",
        "Model calls, tokens and estimated cost come from `metrics.json` (per-call token usage reported by the LLM",
        "provider). Cost is the provider-reported cost when the response carries one, otherwise tokens priced at the",
        "configured rate (default $3 / $15 per million input / output tokens, `HOPSCOTCH_PRICE_*_PER_MTOK`), so it",
        "is an estimate, not an invoice; `n/a` means no usage was reported.",
        f"A run is `completed` when the CLI exited 0 and produced {artifact}.",
    ]
    lines.append(" ".join(methodology))
    if mode == "plan":
        lines.append("")
        lines.append(
            "Plan mode stops before rendering, so it measures the writer, director, deterministic planner, "
            "validator, continuity critic, repair loop and narration timing (TTS) only; automated video QA does "
            "not run and is shown as `-`."
        )
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render a StoryForge benchmark results.json as Markdown.")
    parser.add_argument(
        "--input", type=Path, default=Path("runs/benchmark"), help="Benchmark directory or results.json."
    )
    parser.add_argument("--output", type=Path, default=Path("docs/benchmark-report.md"), help="Markdown file to write.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        data = load_results(args.input)
    except (OSError, ValueError) as error:
        sys.stderr.write(f"could not read benchmark results from {args.input}: {error}\n")
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_report(data), encoding="utf-8")
    sys.stderr.write(f"wrote {args.output}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
