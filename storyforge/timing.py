"""Shared narration timing constants.

Every module that places speech inside a shot (planner retiming, caption timing, the
audio mix in the runner and QA's overflow checks) must agree on where speech starts and
how much air follows it. They all import these values instead of repeating literals.
"""

from __future__ import annotations

NARRATION_LEAD_IN_S = 0.1
"""Seconds between a shot's first frame and the start of its narration audio (REVISE2: tight pace)."""

NARRATION_TAIL_S = 0.2
"""Minimum seconds of air after a shot's spoken audio before the cut."""

FINAL_HOLD_S = 1.6
"""Extra seconds the last shot holds after its narration for a deliberate ending."""

FADE_IN_S = 0.25
"""Opening fade from black applied by composition."""

FADE_OUT_S = 0.9
"""Closing fade to black applied by composition."""

FIRST_LINE_DEADLINE_S = 1.0
"""The opening narration line must start before this many seconds into the video (REVISE2)."""

MAX_NARRATION_WORDS_PER_SHOT = 12
"""Upper bound on narration words per shot so spoken audio fits the ~3-3.5 s cut rhythm
(12 words at the measured ~3.7 words/s of Kokoro speech at speed 1.1 is ~3.2 s)."""
