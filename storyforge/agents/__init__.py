"""Language-model agents: writer, storyboard director, continuity critic and repair editor.

Each agent sends versioned prompts (``storyforge.agents.prompts``) through an
``LLMProvider`` and receives only Pydantic-validated data (``storyforge.agents.drafts``).
"""

from __future__ import annotations

from storyforge.models.reports import ModelCallRecord


def _sum_optional(values: list[int | None]) -> int | None:
    present = [value for value in values if value is not None]
    return sum(present) if present else None


def merge_call_records(records: list[ModelCallRecord]) -> ModelCallRecord:
    """Combine the records of several calls made by one stage into a single record."""
    if not records:
        raise ValueError("merge_call_records needs at least one record")
    if len(records) == 1:
        return records[0]
    costs = [record.estimated_cost_usd for record in records if record.estimated_cost_usd is not None]
    last = records[-1]
    return ModelCallRecord(
        stage=last.stage,
        provider=last.provider,
        model=last.model,
        attempts=sum(record.attempts for record in records),
        success=all(record.success for record in records),
        prompt_tokens=_sum_optional([record.prompt_tokens for record in records]),
        completion_tokens=_sum_optional([record.completion_tokens for record in records]),
        total_tokens=_sum_optional([record.total_tokens for record in records]),
        estimated_cost_usd=round(sum(costs), 6) if costs else None,
        latency_s=round(sum(record.latency_s for record in records), 3),
        prompt_sha256=last.prompt_sha256,
        response_id=last.response_id,
        error=last.error,
    )


__all__ = ["merge_call_records"]
