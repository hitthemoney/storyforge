"""Shared world conventions used by the planner and the Blender renderer.

World: Blender units, Z up, floor at z = 0. The default camera sits at -Y looking
toward +Y, so +X is screen-right. An actor with ``rotation_deg`` 0 faces -Y
(toward the default camera); +90 faces +X (screen-right); 180 faces away.

The acting area is |x| <= STAGE_HALF_WIDTH and -2.0 <= y <= 2.6. Environment
builders must keep that area free of furniture so actors never intersect props.
"""

from __future__ import annotations

import math

from storyforge.models.enums import BodyBuild, Facing, StagePosition
from storyforge.models.specs import CharacterSpec

STAGE_HALF_WIDTH = 3.2
STAGE_MIN_Y = -2.0
STAGE_MAX_Y = 2.6

# Base rest height (top of head) of a character with build ADULT and height 1.0.
BASE_CHARACTER_HEIGHT = 1.9

BUILD_HEIGHT_FACTORS: dict[BodyBuild, float] = {
    BodyBuild.CHILD: 0.68,
    BodyBuild.TEEN: 0.88,
    BodyBuild.ADULT: 1.0,
    BodyBuild.ELDER: 0.95,
    BodyBuild.BROAD: 1.02,
    BodyBuild.SLIM: 1.0,
}

BUILD_WIDTH_FACTORS: dict[BodyBuild, float] = {
    BodyBuild.CHILD: 0.85,
    BodyBuild.TEEN: 0.92,
    BodyBuild.ADULT: 1.0,
    BodyBuild.ELDER: 1.0,
    BodyBuild.BROAD: 1.2,
    BodyBuild.SLIM: 0.86,
}

STAGE_POSITIONS: dict[StagePosition, tuple[float, float]] = {
    StagePosition.FAR_LEFT: (-2.6, 0.3),
    StagePosition.LEFT: (-1.3, 0.0),
    StagePosition.CENTER: (0.0, 0.0),
    StagePosition.RIGHT: (1.3, 0.0),
    StagePosition.FAR_RIGHT: (2.6, 0.3),
    StagePosition.BACKGROUND_LEFT: (-1.6, 2.0),
    StagePosition.BACKGROUND_CENTER: (0.0, 2.2),
    StagePosition.BACKGROUND_RIGHT: (1.6, 2.0),
    StagePosition.FOREGROUND_LEFT: (-0.9, -1.3),
    StagePosition.FOREGROUND_RIGHT: (0.9, -1.3),
}

FACING_ROTATIONS: dict[Facing, float] = {
    Facing.CAMERA: 0.0,
    Facing.RIGHT: 90.0,
    Facing.LEFT: -90.0,
    Facing.AWAY: 180.0,
}


def character_height(character: CharacterSpec) -> float:
    """World-space height of the top of the character's head at rest."""
    build_factor = BUILD_HEIGHT_FACTORS[character.proportions.build]
    return round(BASE_CHARACTER_HEIGHT * build_factor * character.proportions.height, 4)


def character_width(character: CharacterSpec) -> float:
    return round(0.9 * BUILD_WIDTH_FACTORS[character.proportions.build] * character.proportions.width, 4)


def head_center_height(character: CharacterSpec) -> float:
    """Approximate world-space z of the head center (used for close-ups and overlays)."""
    height = character_height(character)
    head_size = 0.5 * character.proportions.head_scale * BUILD_HEIGHT_FACTORS[character.proportions.build] ** 0.5
    return round(height - head_size / 2.0, 4)


def rotation_toward(from_xy: tuple[float, float], to_xy: tuple[float, float]) -> float:
    """``rotation_deg`` that makes an actor at ``from_xy`` face ``to_xy``."""
    dx = to_xy[0] - from_xy[0]
    dy = to_xy[1] - from_xy[1]
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return 0.0
    # Facing direction for rotation theta is (sin theta, -cos theta).
    return round(math.degrees(math.atan2(dx, -dy)), 3)
