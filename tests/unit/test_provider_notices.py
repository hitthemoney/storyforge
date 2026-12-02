"""Provider retry warnings reach the progress stream, so the web UI can explain a stalled stage live."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

from storyforge.events import EventEmitter
from storyforge.models.enums import StageStatus
from storyforge.pipeline.runner import _ProviderNoticeHandler


def test_provider_warning_becomes_progress_event(tmp_path: Path) -> None:
    emitter = EventEmitter("job", tmp_path / "logs.ndjson")
    pipeline = SimpleNamespace(emitter=emitter, current_stage="director")
    handler = _ProviderNoticeHandler(pipeline)  # type: ignore[arg-type]
    logger = logging.getLogger("storyforge.providers.hopscotch")
    logger.addHandler(handler)
    try:
        logger.warning("hopscotch transient failure (%s); retry %d/%d in %.1fs", "request timed out", 1, 4, 1.2)
        logger.info("not forwarded")
    finally:
        logger.removeHandler(handler)
    assert len(emitter.history) == 1
    event = emitter.history[0]
    assert event.stage == "director"
    assert event.status == StageStatus.PROGRESS
    assert "retry 1/4" in event.message


def test_broken_emitter_never_breaks_the_model_call() -> None:
    def explode(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("boom")

    pipeline = SimpleNamespace(emitter=SimpleNamespace(emit=explode), current_stage="writer")
    handler = _ProviderNoticeHandler(pipeline)  # type: ignore[arg-type]
    handler.emit(logging.LogRecord("storyforge.providers", logging.WARNING, __file__, 1, "retry", None, None))
