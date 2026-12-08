"""Closed vocabularies shared by the language-model schemas, planner and renderer.

Every value here must be supported by the Blender renderer. Adding a value
requires implementing it in ``renderer/scripts/sf_blender``.
"""

from __future__ import annotations

from enum import StrEnum


class Quality(StrEnum):
    PREVIEW = "preview"
    FINAL = "final"


class StoryMood(StrEnum):
    EERIE = "eerie"
    HEARTWARMING = "heartwarming"
    TENSE = "tense"
    WHIMSICAL = "whimsical"
    MELANCHOLY = "melancholy"
    TRIUMPHANT = "triumphant"
    MYSTERIOUS = "mysterious"
    OMINOUS = "ominous"


class CharacterRole(StrEnum):
    PROTAGONIST = "protagonist"
    SUPPORTING = "supporting"
    ANTAGONIST = "antagonist"
    EXTRA = "extra"


class BodyBuild(StrEnum):
    CHILD = "child"
    TEEN = "teen"
    ADULT = "adult"
    ELDER = "elder"
    BROAD = "broad"
    SLIM = "slim"


class HairStyle(StrEnum):
    BALD = "bald"
    BUZZ = "buzz"
    SHORT = "short"
    SPIKY = "spiky"
    BOB = "bob"
    LONG = "long"
    PONYTAIL = "ponytail"
    BUN = "bun"
    CURLY = "curly"
    MOHAWK = "mohawk"


class FaceStyle(StrEnum):
    ROUND_EYES = "round_eyes"
    SQUARE_EYES = "square_eyes"
    SLEEPY_EYES = "sleepy_eyes"
    WIDE_EYES = "wide_eyes"
    FRECKLED = "freckled"
    BEARDED = "bearded"


class Expression(StrEnum):
    NEUTRAL = "neutral"
    HAPPY = "happy"
    SAD = "sad"
    ANGRY = "angry"
    SURPRISED = "surprised"
    AFRAID = "afraid"
    WORRIED = "worried"
    DETERMINED = "determined"
    CRYING = "crying"
    SMIRK = "smirk"
    CONFUSED = "confused"


class Accessory(StrEnum):
    GLASSES = "glasses"
    HAT = "hat"
    CAP = "cap"
    BACKPACK = "backpack"
    SCARF = "scarf"
    BOW = "bow"
    HEADPHONES = "headphones"
    BADGE = "badge"
    APRON = "apron"
    WHITE_COAT = "white_coat"
    CROWN = "crown"


class LocationKind(StrEnum):
    CLASSROOM = "classroom"
    BEDROOM = "bedroom"
    TOWN_STREET = "town_street"
    FOREST = "forest"
    TOWN_PLAZA = "town_plaza"
    STORE = "store"
    HOSPITAL = "hospital"
    CUSTOM_ROOM = "custom_room"


class TimeOfDay(StrEnum):
    DAY = "day"
    DUSK = "dusk"
    NIGHT = "night"


class AnimationClip(StrEnum):
    IDLE = "idle"
    BREATHE = "breathe"
    WALK = "walk"
    RUN = "run"
    TURN = "turn"
    LOOK_LEFT = "look_left"
    LOOK_RIGHT = "look_right"
    POINT = "point"
    WAVE = "wave"
    SURPRISE = "surprise"
    AFRAID = "afraid"
    ANGRY = "angry"
    SAD = "sad"
    CRY = "cry"
    RECOIL = "recoil"
    FALL = "fall"
    SIT = "sit"
    STAND = "stand"
    HUG = "hug"
    REACH = "reach"
    CELEBRATE = "celebrate"


# Clips that move the actor's root between the start and end transforms.
LOCOMOTION_CLIPS: frozenset[AnimationClip] = frozenset({AnimationClip.WALK, AnimationClip.RUN})


class CameraPreset(StrEnum):
    ESTABLISHING_WIDE = "establishing_wide"
    STATIC_MEDIUM = "static_medium"
    CLOSE_UP = "close_up"
    REACTION_CLOSE_UP = "reaction_close_up"
    SLOW_PUSH_IN = "slow_push_in"
    PULL_BACK = "pull_back"
    TRACKING = "tracking"
    ORBIT = "orbit"
    OVERHEAD = "overhead"
    LOW_ANGLE_REVEAL = "low_angle_reveal"
    OVER_THE_SHOULDER = "over_the_shoulder"
    FAST_DRAMATIC_REVEAL = "fast_dramatic_reveal"


class LightingMood(StrEnum):
    WARM_DAY = "warm_day"
    COOL_DAY = "cool_day"
    GOLDEN_HOUR = "golden_hour"
    NIGHT = "night"
    SUSPENSE = "suspense"
    DRAMATIC = "dramatic"
    DREAMY = "dreamy"
    CLINICAL = "clinical"


class OverlayKind(StrEnum):
    FLOATING_NUMBER = "floating_number"
    FLOATING_TEXT = "floating_text"
    ICON = "icon"
    RULE_GLOW = "rule_glow"
    SPARKLES = "sparkles"
    SHATTER = "shatter"
    SHADOW_DOUBLE = "shadow_double"


class OverlayIcon(StrEnum):
    HEART = "heart"
    EXCLAMATION = "exclamation"
    QUESTION = "question"
    SKULL = "skull"
    STAR = "star"
    LOCK = "lock"
    EYE = "eye"
    CLOCK = "clock"


class OverlayAnimation(StrEnum):
    POP = "pop"
    PULSE = "pulse"
    FLICKER = "flicker"
    RISE = "rise"
    SPIN = "spin"
    STEADY = "steady"
    COUNT_UP = "count_up"
    GLITCH = "glitch"


class SoundCue(StrEnum):
    WHOOSH = "whoosh"
    POP = "pop"
    CHIME = "chime"
    HEARTBEAT = "heartbeat"
    RUMBLE = "rumble"
    FOOTSTEPS = "footsteps"
    DOOR = "door"
    GLITCH = "glitch"
    GASP_STING = "gasp_sting"
    CROWD_MURMUR = "crowd_murmur"
    BELL = "bell"
    WIND = "wind"
    TICK = "tick"
    IMPACT = "impact"
    SPARKLE = "sparkle"


class StagePosition(StrEnum):
    """Coarse blocking slots the director chooses; the planner converts them to transforms."""

    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"
    FAR_LEFT = "far_left"
    FAR_RIGHT = "far_right"
    BACKGROUND_LEFT = "background_left"
    BACKGROUND_CENTER = "background_center"
    BACKGROUND_RIGHT = "background_right"
    FOREGROUND_LEFT = "foreground_left"
    FOREGROUND_RIGHT = "foreground_right"


class Facing(StrEnum):
    CAMERA = "camera"
    LEFT = "left"
    RIGHT = "right"
    AWAY = "away"
    TOWARD_SUBJECT = "toward_subject"


class Delivery(StrEnum):
    """How a line is spoken. Maps to TTS speed, pitch, gain and light dynamics (``storyforge.audio.delivery``)."""

    NEUTRAL = "neutral"
    YELL = "yell"
    WHISPER = "whisper"
    SAD = "sad"
    AFRAID = "afraid"
    ANGRY = "angry"
    EXCITED = "excited"
    COLD = "cold"


class Severity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class StageStatus(StrEnum):
    STARTED = "started"
    PROGRESS = "progress"
    COMPLETED = "completed"
    SKIPPED = "skipped"
    FAILED = "failed"
