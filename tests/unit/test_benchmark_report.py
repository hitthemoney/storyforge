"""Benchmark harness and report generation with synthetic results and run directories (no model calls)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from benchmarks import report as bench_report
from benchmarks.run_benchmark import (
    BenchmarkConfig,
    BenchmarkPrompt,
    build_command,
    classify,
    collect_run,
    load_prompts,
    select_prompts,
    summarize_events,
)


def _result(
    prompt_id: str,
    status: str,
    runtime: float,
    duration: float | None,
    *,
    critic_passed: bool = True,
    cost: float | None = 0.05,
    repairs: int = 0,
) -> dict[str, Any]:
    completed = status == "completed"
    return {
        "id": prompt_id,
        "prompt": f"Premise for {prompt_id} | with a pipe",
        "status": status,
        "exit_code": 0 if completed else 1,
        "wall_runtime_s": runtime,
        "story_duration_s": duration,
        "target_duration_s": 60,
        "shots": 16 if completed else None,
        "narration_words": 150 if completed else None,
        "title": f"Story {prompt_id}" if completed else None,
        "validator": {"passed": True, "blocking_codes": [], "issue_count": 0} if completed else None,
        "critic": (
            {"passed": critic_passed, "blocking_codes": [] if critic_passed else ["continuity_prop"], "issue_count": 1}
            if completed
            else None
        ),
        "critic_initial": {"passed": False, "blocking_codes": ["pacing_gap"], "issue_count": 1} if repairs else None,
        "qa": None,
        "repairs": {"critic": repairs, "qa": 0, "total": repairs},
        "usage": {"model_calls": 3 + 2 * repairs, "total_tokens": 20000, "estimated_cost_usd": cost},
        "failed_stage": None if completed else "director",
        "error": None if completed else "Hopscotch request timed out",
        "warnings": [],
    }


def _synthetic() -> dict[str, Any]:
    return {
        "mode": "plan",
        "command": "plan",
        "duration_s": 60,
        "seed": 42,
        "concurrency": 4,
        "started_at": "2026-11-13T00:00:00+00:00",
        "finished_at": "2026-11-13T01:00:00+00:00",
        "complete": True,
        "results": [
            _result("alpha", "completed", 300.0, 59.5),
            _result("beta", "completed", 500.0, 61.0, critic_passed=False, repairs=2),
            _result("gamma", "failed", 100.0, None, cost=None),
        ],
    }


def test_aggregates_from_synthetic_results() -> None:
    agg = bench_report.compute_aggregates(_synthetic()["results"])
    assert agg["prompts"] == 3
    assert agg["completed"] == 2
    assert abs(agg["completion_rate"] - 2 / 3) < 1e-9
    assert agg["median_runtime_s"] == 300.0
    assert abs(agg["mean_runtime_s"] - 300.0) < 1e-9
    assert abs(agg["mean_story_duration_s"] - 60.25) < 1e-9
    assert agg["within_10pct_of_target"] == (2, 2)
    assert agg["critic"] == (1, 2)
    assert agg["validator"] == (2, 2)
    assert agg["qa"] == (0, 0)
    assert abs(agg["total_cost_usd"] - 0.10) < 1e-9
    assert agg["runs_with_cost"] == 2
    assert agg["total_repairs"] == 2
    assert ("critic:continuity_prop", 1) in agg["remaining_blocking"]


def test_report_markdown_contains_table_aggregates_failures_and_methodology() -> None:
    text = bench_report.render_report(_synthetic())
    assert text.startswith("# StoryForge benchmark report")
    assert "| Completion rate | 2/3 (67%)" in text
    assert "## Per prompt" in text
    assert "| `alpha` | completed | 300.0 | 59.50 | 16 | 150 | pass | pass | - | 0 | 3 | 20,000 | $0.0500 |" in text
    assert "| `beta` | completed | 500.0 | 61.00 | 16 | 150 | pass | fail (1) | - | 2 |" in text
    assert "| `gamma` | failed |" in text and "n/a" in text
    assert "**failed** at `director` (exit 1): Hopscotch request timed out" in text
    assert "critic (first pass): `pacing_gap`" in text
    assert "Premise for alpha \\| with a pipe" in text
    assert "## Methodology" in text and "Plan mode stops before rendering" in text
    assert "$0.1000 total" in text


def test_report_cli_writes_file(tmp_path: Path) -> None:
    bench_dir = tmp_path / "bench"
    bench_dir.mkdir()
    (bench_dir / "results.json").write_text(json.dumps(_synthetic()), encoding="utf-8")
    output = tmp_path / "docs" / "report.md"
    assert bench_report.main(["--input", str(bench_dir), "--output", str(output)]) == 0
    assert "## Summary" in output.read_text(encoding="utf-8")


def test_report_handles_empty_and_incomplete_results() -> None:
    text = bench_report.render_report({"mode": "preview", "complete": False, "results": []})
    assert "incomplete" in text
    assert "| Completion rate | n/a |" in text
    assert "None." in text


def test_build_command_uses_real_cli_argv(tmp_path: Path) -> None:
    prompt = BenchmarkPrompt(id="p1", prompt="A forest that repeats secrets")
    plan = build_command(prompt, BenchmarkConfig("plan", tmp_path, 120.0, 42, None, False))
    assert plan[:4] == [sys.executable, "-m", "storyforge", "plan"]
    assert plan[-1] == "--json-events" and "--force" in plan
    assert plan[plan.index("--output") + 1] == str(tmp_path / "p1")
    final = build_command(prompt, BenchmarkConfig("final", tmp_path, 120.0, 7, None, True))
    assert final[3:6] == ["generate", "--quality", "final"]
    assert "--resume" in final and final[final.index("--seed") + 1] == "7"


def test_prompt_set_has_ten_unique_prompts() -> None:
    prompts, meta = load_prompts(Path(__file__).resolve().parents[2] / "benchmarks" / "prompts.json")
    assert len(prompts) == 10
    assert meta["duration_s"] == 120
    assert [item.id for item in select_prompts(prompts, "forest_echo,shadow_debt", None)] == [
        "shadow_debt",
        "forest_echo",
    ]
    assert len(select_prompts(prompts, None, 3)) == 3


def test_collect_run_reads_spec_metrics_and_state(tmp_path: Path) -> None:
    run = tmp_path / "run"
    state = run / "state"
    state.mkdir(parents=True)
    shots = [{"duration_s": 3.5, "narration": "One two three.", "dialogue": []} for _ in range(4)]
    spec = {"model": "m", "story": {"title": "T", "target_duration_s": 60, "characters": [{}], "locations": []}}
    spec["scene"] = {"shots": shots}
    (run / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    issue = {"code": "word_count", "severity": "error"}
    (state / "validator_0.json").write_text(json.dumps({"passed": False, "issues": [issue]}), encoding="utf-8")
    (state / "validator.json").write_text(json.dumps({"passed": True, "issues": []}), encoding="utf-8")
    critic = {"report": {"passed": True, "issues": [{"code": "minor", "severity": "warning"}]}}
    (state / "critic_0.json").write_text(json.dumps(critic), encoding="utf-8")
    (state / "critic_1.json").write_text(json.dumps(critic), encoding="utf-8")
    (state / "repair_1.json").write_text(json.dumps({"source": "critic"}), encoding="utf-8")
    calls = [{"prompt_tokens": 10, "completion_tokens": 5, "estimated_cost_usd": 0.01}] * 4
    (state / "model_calls.json").write_text(json.dumps(calls), encoding="utf-8")

    collected = collect_run(run, "plan")
    assert collected["story_duration_s"] == 14.0
    assert collected["shots"] == 4
    assert collected["narration_words"] == 12
    assert collected["validator_initial"] == {"passed": False, "blocking_codes": ["word_count"], "issue_count": 1}
    assert collected["validator"]["passed"] is True
    assert collected["critic"]["blocking_codes"] == []
    assert collected["review_rounds"] == 2
    assert collected["repairs"] == {"critic": 1, "qa": 0, "total": 1}
    assert collected["usage"]["model_calls"] == 4
    assert collected["usage"]["total_tokens"] == 60
    assert abs(collected["usage"]["estimated_cost_usd"] - 0.04) < 1e-9
    assert collected["qa"] is None
    assert classify("plan", 0, False, collected) == "completed"
    assert classify("final", 0, False, collected) == "failed"
    assert classify("plan", 1, False, collected) == "failed"
    assert classify("plan", None, True, collected) == "timeout"

    (run / "metrics.json").write_text(
        json.dumps(
            {
                "status": "planned",
                "total_runtime_s": 12.5,
                "model_calls": 5,
                "total_tokens": 900,
                "estimated_cost_usd": 0.2,
                "critic_repair_count": 2,
                "qa_repair_count": 1,
                "shot_count": 4,
                "narration_words": 13,
            }
        ),
        encoding="utf-8",
    )
    with_metrics = collect_run(run, "plan")
    assert with_metrics["usage"]["model_calls"] == 5
    assert with_metrics["repairs"] == {"critic": 2, "qa": 1, "total": 3}
    assert with_metrics["narration_words"] == 13


def test_summarize_events_extracts_failure() -> None:
    events = [
        {"stage": "writer", "status": "completed"},
        {"stage": "director", "status": "failed", "error": "bad storyboard"},
        {"stage": "finalize", "status": "failed", "data": {"status": "failed", "failed_stage": "director"}},
    ]
    summary = summarize_events(events)
    assert summary["failed_stage"] == "director"
    assert summary["error"] == "bad storyboard"
    assert summary["final_status"] == "failed"
    assert summarize_events([])["event_count"] == 0
