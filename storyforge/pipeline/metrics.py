"""Run metrics (metrics.json): timings, model usage, cost, TTS provider, repairs and QA results."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from storyforge.models.enums import Severity
from storyforge.models.reports import ModelCallRecord, QualityReport, RunMetrics, StoryStageSummary
from storyforge.models.specs import ProjectSpec, count_words
from storyforge.pipeline.state import atomic_write_json, sanitize_payload
from storyforge.renderers.base import ShotRenderResult


@dataclass
class StageTimer:
    """Wall-clock time per stage, accumulated across resumed invocations of the same run.

    ``prior_*`` hold the totals recorded by earlier invocations (``state/timings.json``)
    so a resumed run reports the real total work, not just the final resume.
    """

    started_monotonic: float = field(default_factory=time.monotonic)
    stage_times_s: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    prior_runtime_s: float = 0.0
    prior_stage_times_s: dict[str, float] = field(default_factory=dict)
    prior_invocations: int = 0

    @classmethod
    def resume_from(cls, timings_path: Path) -> StageTimer:
        timer = cls()
        if not timings_path.exists():
            return timer
        try:
            data = json.loads(timings_path.read_text(encoding="utf-8"))
            timer.prior_runtime_s = float(data.get("total_runtime_s", 0.0))
            timer.prior_stage_times_s = {str(key): float(value) for key, value in data.get("stage_times_s", {}).items()}
            timer.prior_invocations = int(data.get("invocations", 0))
        except (ValueError, OSError, AttributeError):
            return cls()
        return timer

    def add(self, stage: str, seconds: float) -> None:
        self.stage_times_s[stage] += max(0.0, seconds)

    def elapsed(self) -> float:
        """Total runtime including earlier invocations."""
        return self.prior_runtime_s + (time.monotonic() - self.started_monotonic)

    def snapshot(self) -> dict[str, float]:
        merged: dict[str, float] = dict(self.prior_stage_times_s)
        for stage, seconds in self.stage_times_s.items():
            merged[stage] = merged.get(stage, 0.0) + seconds
        return {stage: round(seconds, 3) for stage, seconds in merged.items()}

    def save(self, timings_path: Path) -> None:
        atomic_write_json(
            timings_path,
            {
                "total_runtime_s": round(self.elapsed(), 3),
                "stage_times_s": self.snapshot(),
                "invocations": self.prior_invocations + 1,
            },
        )


def summarize_model_calls(calls: Iterable[ModelCallRecord]) -> dict[str, float | int | None]:
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    cost: float | None = None
    count = 0
    for call in calls:
        count += 1
        prompt_tokens += call.prompt_tokens or 0
        completion_tokens += call.completion_tokens or 0
        if call.total_tokens is not None:
            total_tokens += call.total_tokens
        else:
            total_tokens += (call.prompt_tokens or 0) + (call.completion_tokens or 0)
        if call.estimated_cost_usd is not None:
            cost = (cost or 0.0) + call.estimated_cost_usd
    return {
        "model_calls": count,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "estimated_cost_usd": round(cost, 6) if cost is not None else None,
    }


def qa_failure_codes(report: QualityReport | None) -> list[str]:
    if report is None:
        return []
    return sorted(
        {issue.code for issue in report.issues if issue.severity in (Severity.ERROR, Severity.CRITICAL)}
        | {name for name, passed in report.checks.items() if not passed}
    )


def probe_output(final_path: Path) -> tuple[float | None, str | None]:
    """Duration and WxH of the final video via ffprobe (None when it cannot be read)."""
    if not final_path.exists():
        return None, None
    try:
        from storyforge.video.probe import ffprobe_media

        info = ffprobe_media(final_path)
    except Exception:
        return None, None
    return round(float(info.duration_s), 3), f"{info.width}x{info.height}"


def render_mode_metrics(project: ProjectSpec | None, shot_results: dict[str, ShotRenderResult]) -> dict[str, object]:
    """Render-mode facts plus measured seconds per rendered frame (freshly rendered shots only)."""
    if project is None:
        return {}
    settings = project.render
    fields: dict[str, object] = {key: value for key, value in settings.summary().items() if key != "output_resolution"}
    durations = {shot.id: shot.duration_s for shot in project.scene.shots}
    rendered_frames = sum(settings.rendered_frames(duration) for duration in durations.values())
    fresh = [result for result in shot_results.values() if not result.cached and result.shot_id in durations]
    fresh_frames = sum(settings.rendered_frames(durations[result.shot_id]) for result in fresh)
    fresh_time = sum(result.render_time_s for result in fresh)
    fields["rendered_frames"] = rendered_frames
    fields["seconds_per_rendered_frame"] = round(fresh_time / fresh_frames, 3) if fresh_frames else None
    return fields


def build_metrics(
    *,
    job_id: str,
    status: str,
    timer: StageTimer,
    project: ProjectSpec | None,
    seed: int,
    model: str,
    model_calls: list[ModelCallRecord],
    shot_results: dict[str, ShotRenderResult],
    tts_provider: str | None,
    critic_repair_count: int,
    qa_repair_count: int,
    qa_report: QualityReport | None,
    final_path: Path,
    tts_narrator_voice: str | None = None,
    voice_pitch_semitones: float | None = None,
    tts_speed: float | None = None,
    music_source: str | None = None,
    llm_provider: str | None = None,
    production_run: bool | None = None,
    story_summary: StoryStageSummary | None = None,
) -> RunMetrics:
    usage = summarize_model_calls(model_calls)
    shot_times = {shot_id: round(result.render_time_s, 3) for shot_id, result in sorted(shot_results.items())}
    output_duration, output_resolution = probe_output(final_path)
    stage_times = timer.snapshot()
    narration_words = 0
    shot_count = 0
    if project is not None:
        shot_count = len(project.scene.shots)
        narration_words = sum(count_words(shot.narration) for shot in project.scene.shots)
    return RunMetrics(
        **render_mode_metrics(project, shot_results),  # type: ignore[arg-type]
        job_id=job_id,
        status=status,
        total_runtime_s=round(timer.elapsed(), 3),
        stage_times_s=stage_times,
        shot_render_times_s=shot_times,
        render_time_s=round(stage_times.get("render", 0.0), 3),
        model_calls=int(usage["model_calls"] or 0),
        prompt_tokens=int(usage["prompt_tokens"] or 0),
        completion_tokens=int(usage["completion_tokens"] or 0),
        total_tokens=int(usage["total_tokens"] or 0),
        estimated_cost_usd=usage["estimated_cost_usd"],  # type: ignore[arg-type]
        tts_provider=tts_provider,
        tts_narrator_voice=tts_narrator_voice,
        voice_pitch_semitones=voice_pitch_semitones,
        tts_speed=tts_speed,
        music_source=music_source,
        repair_count=critic_repair_count + qa_repair_count,
        critic_repair_count=critic_repair_count,
        qa_repair_count=qa_repair_count,
        qa_failures=qa_failure_codes(qa_report),
        qa_passed=bool(qa_report.passed) if qa_report is not None else False,
        output_duration_s=output_duration,
        output_resolution=output_resolution,
        shot_count=shot_count,
        narration_words=narration_words,
        storyteller_rounds=story_summary.storyteller_rounds if story_summary is not None else 0,
        story_editor_verdicts=list(story_summary.editor_verdicts) if story_summary is not None else [],
        story_word_count=story_summary.final_word_count if story_summary is not None else None,
        story_has_twist=(
            story_summary.has_twist
            if story_summary is not None
            else (project.story.beats.has_twist if project is not None else None)
        ),
        seed=seed,
        model=model,
        llm_provider=llm_provider,
        production_run=production_run,
        manual_interventions=0,
    )


def write_metrics(metrics: RunMetrics, path: Path) -> Path:
    return atomic_write_json(path, sanitize_payload(metrics.model_dump(mode="json")))
