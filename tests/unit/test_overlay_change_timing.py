"""A changing number shows its end value by the time the caption naming that value appears."""

from __future__ import annotations

from storyforge.models.enums import AnimationClip, CameraPreset, Expression, OverlayAnimation, OverlayKind
from storyforge.models.specs import (
    ActorActionSpec,
    CameraSpec,
    CaptionSegment,
    CaptionSpec,
    OverlaySpec,
    SceneSpec,
    ShotSpec,
)
from storyforge.pipeline.overlay_ledger import (
    CHANGE_CAPTION_LEAD_S,
    align_change_timing,
    align_scene_change_timing,
    caption_change_deadline,
)


def _shot(
    narration: str, segments: list[tuple[str, float, float]], overlay: OverlaySpec, duration: float = 3.8333
) -> ShotSpec:
    return ShotSpec(
        id="shot_38",
        sequence=38,
        beat="ending",
        description="Her mother in the dark.",
        duration_s=duration,
        location_id="bedroom",
        actor_ids=["the_mother"],
        actions=[ActorActionSpec(actor_id="the_mother", clip=AnimationClip.SAD, expression=Expression.SAD)],
        camera=CameraSpec(preset=CameraPreset.CLOSE_UP),
        narration=narration,
        captions=CaptionSpec(
            segments=[CaptionSegment(text=text, start_s=start, end_s=end) for text, start, end in segments]
        ),
        overlays=[overlay],
    )


def _count(start: str, end: str, start_fraction: float = 0.3) -> OverlaySpec:
    return OverlaySpec(
        kind=OverlayKind.FLOATING_NUMBER,
        actor_id="the_mother",
        text=start,
        end_text=end,
        color="#ff3b3b",
        animation=OverlayAnimation.COUNT_UP,
        start_fraction=start_fraction,
    )


GLOWED = [('"She is good," her mother told', 0.0, 1.536), ("the dark. The 14 glowed.", 1.536, 3.813)]


def test_count_completes_before_the_caption_naming_the_new_value() -> None:
    shot = _shot('"She is good," her mother told the dark. The 14 glowed.', GLOWED, _count("13", "14"))
    aligned = align_change_timing(shot)
    overlay = aligned.overlays[0]
    assert (overlay.text, overlay.end_text) == ("13", "14")
    assert overlay.change_at is not None
    # The renderer's last swap lands no later than the caption showing "14" (default was ~80 % of the shot).
    assert overlay.change_at * shot.duration_s <= 1.536 - CHANGE_CAPTION_LEAD_S + 1e-3
    # The 13 is still on screen for a moment before it turns.
    assert overlay.change_at - overlay.start_fraction >= 0.1
    assert align_change_timing(aligned) == aligned


def test_caption_that_counts_along_keeps_the_count_while_it_is_up() -> None:
    """ "each night. 10. 11. 12." counts while the caption is up, so the default timing stays."""
    segments = [("Her mother's number climbed", 0.0, 1.802), ("each night. 10. 11. 12.", 1.802, 4.313)]
    overlay = _count("9", "12")
    assert caption_change_deadline(overlay, [CaptionSegment(text=t, start_s=a, end_s=b) for t, a, b in segments]) == (
        4.313
    )
    shot = _shot("Her mother's number climbed each night. 10. 11. 12.", segments, overlay, duration=4.3333)
    assert align_change_timing(shot) is shot


def test_shots_whose_captions_never_name_the_value_are_untouched() -> None:
    segments = [("Then she whispered,", 0.0, 1.09), ('"You never took it."', 1.09, 2.397)]
    shot = _shot('Then she whispered, "You never took it."', segments, _count("12", "13", 0.5), duration=2.4167)
    assert align_change_timing(shot) is shot
    scene = SceneSpec.model_construct(shots=[shot])  # a full scene needs 14+ shots; only .shots is read
    assert align_scene_change_timing(scene) is scene


def test_number_words_in_captions_count_too() -> None:
    segments = [("She lied once more.", 0.0, 1.2), ("Fourteen, it read.", 1.2, 2.6)]
    shot = _shot("She lied once more. Fourteen, it read.", segments, _count("13", "14", 0.1), duration=3.0)
    overlay = align_change_timing(shot).overlays[0]
    assert overlay.change_at is not None and overlay.change_at * 3.0 <= 1.2
