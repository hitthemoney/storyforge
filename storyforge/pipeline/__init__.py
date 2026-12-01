"""Pipeline orchestration: planning, validation, run state, resume, manifest and metrics.

The orchestrator lives in ``storyforge.pipeline.runner`` (imported lazily by the
CLI and web API so that importing this package stays lightweight).
"""
