"""Renderer adapters: ``voxel`` (Blender, production) and ``stub`` (tests only)."""

from storyforge.renderers.base import (
    ActorScreenBox,
    ProgressCallback,
    Renderer,
    RendererError,
    RendererStatus,
    ShotRenderJob,
    ShotRenderReport,
    ShotRenderResult,
    get_renderer,
)

__all__ = [
    "ActorScreenBox",
    "ProgressCallback",
    "Renderer",
    "RendererError",
    "RendererStatus",
    "ShotRenderJob",
    "ShotRenderReport",
    "ShotRenderResult",
    "get_renderer",
]
