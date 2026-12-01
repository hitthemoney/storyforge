"""Caption segmentation from narration word timings and styled, animated ASS subtitles.

Captions are bold white Arial Black with a thick dark outline and soft shadow,
3-8 words per segment, at most two lines, centered and anchored in the
lower-middle of the frame (baseline ~69% of the height) so they stay inside
``CAPTION_SAFE_ZONE`` and clear of social-media interface areas. Each segment
pops in, words light up karaoke-style as they are spoken, and emphasized words
are colored yellow or cyan. Captions only ever contain narration and dialogue.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from storyforge.audio.base import ShotAudio, WordTiming
from storyforge.models.enums import Delivery
from storyforge.models.specs import (
    MAX_CAPTION_CHARS,
    MAX_CAPTION_WORDS,
    CaptionSegment,
    CaptionSpec,
    SceneSpec,
    ShotSpec,
    tokenize_words,
)
from storyforge.timing import NARRATION_LEAD_IN_S

# The right edge stays clear of the like/comment/share column used by vertical-video apps.
CAPTION_SAFE_ZONE: dict[str, float] = {"top": 0.12, "bottom": 0.78, "left": 0.08, "right": 0.86}

FONT_NAME = "Arial Black"
FONT_SIZE_AT_1080 = 84.0
MIN_FONT_SIZE_AT_1080 = 56.0
OUTLINE_AT_1080 = 8.0
SHADOW_AT_1080 = 4.0
BASELINE_FRACTION = 0.69
TEXT_WIDTH_FRACTION = 0.72
CENTER_X_FRACTION = 0.47
CHAR_WIDTH_EM = 0.62
LINE_HEIGHT_EM = 1.18
MAX_LINES = 2

TARGET_MIN_WORDS = 3
SOFT_MAX_CHARS = 30
MIN_SEGMENT_S = 0.45
MERGE_GAP_S = 0.35
TAIL_HOLD_S = 0.35
CAPTION_PREROLL_S = 0.1
FIRST_CAPTION_SNAP_S = 0.6

# ASS colours are &HAABBGGRR.
WHITE = "&H00FFFFFF"
UNSPOKEN = "&H00D2D2D2"
OUTLINE = "&H00141414"
SHADOW = "&H8C000000"
DIALOGUE_WHITE = "&H00FFF2DC"
DIALOGUE_UNSPOKEN = "&H00D8CDBA"
EMPHASIS_COLOURS = ("&H0000D7FF", "&H00FFE600")
YELL_COLOUR = "&H0000E6FF"
YELL_UNSPOKEN = "&H0080D8F0"
YELL_SCALE = 1.12
"""Yelled dialogue (``delivery: yell``) is drawn larger and in yellow."""

_TOKEN_RE = re.compile(r"[A-Za-z0-9']+(?:[-’][A-Za-z0-9']+)*")
_BREAK_PUNCTUATION = ".!?;:,…—–"


@dataclass(frozen=True)
class CaptionWord:
    display: str
    word: str
    start_s: float
    end_s: float


def _normalize(word: str) -> str:
    return re.sub(r"[^a-z0-9']", "", word.lower().replace("’", "'"))


def display_tokens(text: str) -> list[tuple[str, str]]:
    """Split text into (display token with attached punctuation, bare word) pairs."""
    matches = list(_TOKEN_RE.finditer(text))
    starts: list[int] = []
    for index, match in enumerate(matches):
        # Opening punctuation (a quote, bracket) right before a word belongs to that word, not the
        # previous one: 'sleeve. "We' -> ['sleeve.', '"We'], never a stray '"' caption token.
        start = match.start()
        floor = matches[index - 1].end() if index > 0 else 0
        while start > floor and not text[start - 1].isspace() and not text[start - 1].isalnum():
            start -= 1
        if index > 0 and (start == floor or not text[start - 1].isspace()):
            start = match.start()
        if index == 0:
            prefix = text[:start].strip()
            start = start - len(prefix) if prefix and not prefix[-1].isalnum() else start
        starts.append(start)
    tokens: list[tuple[str, str]] = []
    for index, match in enumerate(matches):
        end = starts[index + 1] if index + 1 < len(matches) else len(text)
        display = text[starts[index] : end].strip()
        display = re.sub(r"\s+", " ", display)
        tokens.append((display, match.group(0)))
    return tokens


def _estimate_timings(text: str, start_s: float, end_s: float) -> list[WordTiming]:
    words = tokenize_words(text)
    if not words:
        return []
    weights = [1.6 + len(word) * 0.75 for word in words]
    scale = max(0.05, end_s - start_s) / sum(weights)
    timings: list[WordTiming] = []
    cursor = start_s
    for word, weight in zip(words, weights, strict=True):
        timings.append(WordTiming(word=word, start_s=cursor, end_s=cursor + weight * scale))
        cursor += weight * scale
    return timings


def _utterances(shot: ShotSpec) -> list[tuple[str, str]]:
    utterances: list[tuple[str, str]] = []
    if shot.narration.strip():
        utterances.append(("narrator", shot.narration.strip()))
    for line in shot.dialogue:
        if line.text.strip():
            utterances.append((line.actor_id, line.text.strip()))
    return utterances


def _words_for_shot(shot: ShotSpec, audio: ShotAudio | None, lead_in_s: float) -> list[list[CaptionWord]]:
    """Caption words grouped by utterance, with times relative to the shot start."""
    utterances = _utterances(shot)
    if not utterances:
        return []
    timings = list(audio.word_timings) if audio is not None else []
    total_words = sum(len(tokenize_words(text)) for _speaker, text in utterances)
    usable = len(timings) == total_words and total_words > 0
    groups: list[list[CaptionWord]] = []
    cursor = 0
    if not usable:
        speech_end = (
            audio.duration_s
            if audio is not None and audio.duration_s > 0
            else max(0.5, shot.duration_s - lead_in_s - 0.3)
        )
        segments = audio.segments if audio is not None and len(audio.segments) == len(utterances) else []
        timings = []
        if segments:
            for segment in segments:
                timings.extend(_estimate_timings(segment.text, segment.start_s, segment.end_s))
        else:
            joined = " ".join(text for _speaker, text in utterances)
            timings = _estimate_timings(joined, 0.0, speech_end)
    for _speaker, text in utterances:
        group: list[CaptionWord] = []
        for display, word in display_tokens(text):
            if cursor >= len(timings):
                break
            timing = timings[cursor]
            cursor += 1
            group.append(
                CaptionWord(
                    display=display,
                    word=word,
                    start_s=lead_in_s + timing.start_s,
                    end_s=lead_in_s + max(timing.end_s, timing.start_s + 0.05),
                )
            )
        if group:
            groups.append(group)
    return groups


def _joined(words: list[CaptionWord]) -> str:
    return " ".join(word.display for word in words)


def chunk_words(words: list[CaptionWord]) -> list[list[CaptionWord]]:
    """Greedy chunking into 3-8 word groups, preferring punctuation breaks and short lines."""
    chunks: list[list[CaptionWord]] = []
    current: list[CaptionWord] = []
    for index, word in enumerate(words):
        candidate = [*current, word]
        too_long = len(_joined(candidate)) > MAX_CAPTION_CHARS or len(candidate) > MAX_CAPTION_WORDS
        soft_long = len(_joined(candidate)) > SOFT_MAX_CHARS and len(current) >= TARGET_MIN_WORDS
        if current and (too_long or soft_long):
            chunks.append(current)
            candidate = [word]
        current = candidate
        remaining = len(words) - index - 1
        ends_clause = word.display[-1:] in _BREAK_PUNCTUATION
        if ends_clause and len(current) >= TARGET_MIN_WORDS and (remaining == 0 or remaining >= TARGET_MIN_WORDS):
            chunks.append(current)
            current = []
    if current:
        chunks.append(current)
    return _rebalance(chunks)


def _fits(words: list[CaptionWord]) -> bool:
    return len(words) <= MAX_CAPTION_WORDS and len(_joined(words)) <= MAX_CAPTION_CHARS


def _rebalance(chunks: list[list[CaptionWord]]) -> list[list[CaptionWord]]:
    """Merge or rebalance chunks shorter than three words with a neighbour where possible."""
    changed = True
    while changed and len(chunks) > 1:
        changed = False
        for index, chunk in enumerate(chunks):
            if len(chunk) >= TARGET_MIN_WORDS:
                continue
            if index > 0 and _fits(chunks[index - 1] + chunk):
                chunks[index - 1] = chunks[index - 1] + chunk
                del chunks[index]
                changed = True
                break
            if index + 1 < len(chunks) and _fits(chunk + chunks[index + 1]):
                chunks[index + 1] = chunk + chunks[index + 1]
                del chunks[index]
                changed = True
                break
            neighbour = index - 1 if index > 0 else index + 1
            pool = chunks[neighbour] + chunk if neighbour < index else chunk + chunks[neighbour]
            if len(pool) >= 2 * TARGET_MIN_WORDS:
                split = len(pool) // 2
                first, second = pool[:split], pool[split:]
                if _fits(first) and _fits(second):
                    low, high = sorted((index, neighbour))
                    chunks[low], chunks[high] = first, second
                    changed = True
                    break
    return chunks


def _segment_emphasis(words: list[CaptionWord], emphasized: list[str]) -> list[str]:
    wanted = {_normalize(word) for phrase in emphasized for word in phrase.split() if _normalize(word)}
    found: list[str] = []
    for word in words:
        if _normalize(word.word) in wanted and word.word not in found:
            found.append(word.word)
    return found


def _segments_for_shot(shot: ShotSpec, audio: ShotAudio | None, lead_in_s: float) -> list[CaptionSegment]:
    groups = _words_for_shot(shot, audio, lead_in_s)
    timed: list[tuple[list[CaptionWord], float, float]] = []
    for group in groups:
        for chunk in chunk_words(group):
            timed.append((chunk, chunk[0].start_s, chunk[-1].end_s + TAIL_HOLD_S))
    limit = shot.duration_s - 0.02
    segments: list[CaptionSegment] = []
    for index, (chunk, start, end) in enumerate(timed):
        next_start = timed[index + 1][1] if index + 1 < len(timed) else limit
        if next_start - end < MERGE_GAP_S:
            end = next_start
        end = min(end, next_start, limit)
        if index == 0:
            start = 0.0 if start <= FIRST_CAPTION_SNAP_S else start - CAPTION_PREROLL_S
        start = max(0.0, min(start, limit - MIN_SEGMENT_S))
        if segments and start < segments[-1].end_s:
            start = segments[-1].end_s
        end = max(end, start + MIN_SEGMENT_S)
        if index + 1 < len(timed):
            end = min(end, max(next_start, start + 0.05))
        end = min(end, shot.duration_s)
        if end - start < 0.05:
            continue
        segments.append(
            CaptionSegment(
                text=_joined(chunk),
                start_s=round(start, 3),
                end_s=round(end, 3),
                emphasized_words=_segment_emphasis(chunk, shot.emphasized_words),
            )
        )
    return segments


def build_caption_segments(
    scene: SceneSpec,
    shot_audio: dict[str, ShotAudio],
    *,
    lead_in_s: float = NARRATION_LEAD_IN_S,
) -> SceneSpec:
    """Return a copy of ``scene`` whose shots carry caption segments timed to the narration."""
    shots: list[ShotSpec] = []
    for shot in scene.shots:
        segments = _segments_for_shot(shot, shot_audio.get(shot.id), lead_in_s)
        captions = CaptionSpec(style=shot.captions.style, segments=segments)
        shots.append(ShotSpec.model_validate({**shot.model_dump(), "captions": captions.model_dump()}))
    return SceneSpec.model_validate({**scene.model_dump(), "shots": [shot.model_dump() for shot in shots]})


# ---------------------------------------------------------------------------
# ASS writer
# ---------------------------------------------------------------------------


def _ass_time(seconds: float) -> str:
    centiseconds = max(0, round(seconds * 100))
    hours, remainder = divmod(centiseconds, 360000)
    minutes, remainder = divmod(remainder, 6000)
    secs, cs = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " ")


def wrap_lines(text: str, font_size: float, max_width: float) -> tuple[list[str], float]:
    """Wrap into at most two balanced lines; shrink the font if needed. Returns (lines, font size)."""
    words = text.split()
    per_char = font_size * CHAR_WIDTH_EM
    if len(text) * per_char <= max_width or len(words) < 2:
        lines = [text]
    else:
        best_split = 1
        best_score = float("inf")
        for split in range(1, len(words)):
            first = " ".join(words[:split])
            second = " ".join(words[split:])
            score = max(len(first), len(second)) + 0.01 * abs(len(first) - len(second))
            if score < best_score:
                best_score = score
                best_split = split
        lines = [" ".join(words[:best_split]), " ".join(words[best_split:])]
    longest = max(len(line) for line in lines)
    size = font_size
    if longest * size * CHAR_WIDTH_EM > max_width:
        size = max(font_size * MIN_FONT_SIZE_AT_1080 / FONT_SIZE_AT_1080, max_width / (longest * CHAR_WIDTH_EM))
    return lines[:MAX_LINES], size


def _speaker_for_segment(shot: ShotSpec, segment: CaptionSegment) -> str:
    words = [_normalize(word) for word in tokenize_words(segment.text)]
    narration_words = [_normalize(word) for word in tokenize_words(shot.narration)]

    def contains(sequence: list[str]) -> bool:
        size = len(words)
        return any(sequence[i : i + size] == words for i in range(0, len(sequence) - size + 1))

    if words and contains(narration_words):
        return "narrator"
    for line in shot.dialogue:
        if words and contains([_normalize(word) for word in tokenize_words(line.text)]):
            return line.actor_id
    return "narrator"


@dataclass
class _EmphasisCycle:
    index: int = 0

    def next(self) -> str:
        colour = EMPHASIS_COLOURS[self.index % len(EMPHASIS_COLOURS)]
        self.index += 1
        return colour


def _karaoke_text(
    segment: CaptionSegment,
    lines: list[str],
    word_starts: list[float],
    duration_s: float,
    *,
    spoken: str,
    unspoken: str,
    emphasis: _EmphasisCycle,
) -> str:
    """Build the karaoke-tagged text: each word switches from ``unspoken`` to ``spoken`` colour."""
    emphasized = {_normalize(word) for word in segment.emphasized_words}
    pieces: list[str] = []
    word_index = 0
    total_words = sum(len(line.split()) for line in lines)
    for line_number, line in enumerate(lines):
        line_tokens = line.split()
        for token_index, token in enumerate(line_tokens):
            if word_index + 1 < total_words and word_index + 1 < len(word_starts):
                length_s = word_starts[word_index + 1] - word_starts[word_index]
            else:
                length_s = duration_s - (word_starts[word_index] if word_index < len(word_starts) else 0.0)
            length_cs = max(1, round(length_s * 100))
            bare = _normalize(token)
            if bare and bare in emphasized:
                colour = emphasis.next()
                pieces.append(f"{{\\k{length_cs}\\1c{colour}&\\2c{colour}&}}{_escape_ass_text(token)}")
                pieces.append(f"{{\\1c{spoken}&\\2c{unspoken}&}}")
            else:
                pieces.append(f"{{\\k{length_cs}}}{_escape_ass_text(token)}")
            if token_index + 1 < len(line_tokens):
                pieces.append(" ")
            word_index += 1
        if line_number + 1 < len(lines):
            pieces.append("\\N")
    return "".join(pieces)


def _word_starts(segment: CaptionSegment, timings: list[float] | None) -> list[float]:
    """Word start offsets relative to the segment start (estimated by character length)."""
    words = segment.text.split()
    if timings and len(timings) == len(words):
        return [max(0.0, value) for value in timings]
    speak_s = max(0.1, (segment.end_s - segment.start_s) - TAIL_HOLD_S)
    weights = [1.6 + len(word) * 0.75 for word in words]
    scale = speak_s / sum(weights)
    starts: list[float] = []
    cursor = 0.0
    for weight in weights:
        starts.append(cursor)
        cursor += weight * scale
    return starts


def write_ass(
    scene: SceneSpec,
    shot_starts: dict[str, float],
    out_path: Path,
    *,
    width: int,
    height: int,
    word_timings: dict[str, ShotAudio] | None = None,
    lead_in_s: float = NARRATION_LEAD_IN_S,
) -> Path:
    """Write the styled ASS file for every caption segment. Times are ``shot_start + segment time``.

    ``word_timings`` (optional shot audio) makes the karaoke highlight follow real word timings.
    """
    scale = width / 1080.0
    font_size = FONT_SIZE_AT_1080 * scale
    outline = OUTLINE_AT_1080 * scale
    shadow = SHADOW_AT_1080 * scale
    margin_side = round(width * (1.0 - TEXT_WIDTH_FRACTION) / 2.0)
    baseline_y = round(height * BASELINE_FRACTION)
    margin_v = height - baseline_y
    center_x = round(width * CENTER_X_FRACTION)
    max_text_width = width * TEXT_WIDTH_FRACTION

    header = [
        "[Script Info]",
        "; StoryForge captions",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "YCbCr Matrix: TV.709",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding",
        f"Style: Narration,{FONT_NAME},{font_size:.0f},{WHITE},{UNSPOKEN},{OUTLINE},{SHADOW},-1,0,0,0,100,100,"
        f"1,0,1,{outline:.1f},{shadow:.1f},2,{margin_side},{margin_side},{margin_v},1",
        f"Style: Dialogue,{FONT_NAME},{font_size * 0.94:.0f},{DIALOGUE_WHITE},{DIALOGUE_UNSPOKEN},{OUTLINE},"
        f"{SHADOW},-1,-1,0,0,100,100,1,0,1,{outline:.1f},{shadow:.1f},2,{margin_side},{margin_side},{margin_v},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    raw_events: list[tuple[int, int, ShotSpec, CaptionSegment]] = []
    for shot in scene.shots:
        if shot.id not in shot_starts:
            continue
        shot_start = shot_starts[shot.id]
        for segment in shot.captions.segments:
            start_cs = round((shot_start + segment.start_s) * 100)
            end_cs = round((shot_start + min(segment.end_s, shot.duration_s)) * 100)
            raw_events.append((start_cs, end_cs, shot, segment))
    raw_events.sort(key=lambda item: item[0])

    emphasis = _EmphasisCycle()
    lines_out: list[str] = []
    for index, (start_cs, end_cs, shot, segment) in enumerate(raw_events):
        if index + 1 < len(raw_events):
            end_cs = min(end_cs, raw_events[index + 1][0])
        if end_cs - start_cs < 5:
            continue
        speaker = _speaker_for_segment(shot, segment)
        is_dialogue = speaker != "narrator"
        yelled = is_dialogue and any(
            line.actor_id == speaker and line.delivery == Delivery.YELL for line in shot.dialogue
        )
        style_name = "Dialogue" if is_dialogue else "Narration"
        base_size = font_size * (0.94 if is_dialogue else 1.0) * (YELL_SCALE if yelled else 1.0)
        lines, size = wrap_lines(segment.text, base_size, max_text_width)
        duration_s = (end_cs - start_cs) / 100.0
        starts = _segment_word_starts(segment, shot, word_timings, lead_in_s)
        text = _karaoke_text(
            segment,
            lines,
            starts,
            duration_s,
            spoken=YELL_COLOUR if yelled else (DIALOGUE_WHITE if is_dialogue else WHITE),
            unspoken=YELL_UNSPOKEN if yelled else (DIALOGUE_UNSPOKEN if is_dialogue else UNSPOKEN),
            emphasis=emphasis,
        )
        yell_colours = f"\\1c{YELL_COLOUR}&\\2c{YELL_UNSPOKEN}&" if yelled else ""
        prefix = (
            f"{{\\an2\\pos({center_x},{baseline_y})\\fs{size:.0f}\\fad(90,70){yell_colours}"
            f"\\fscx86\\fscy86\\t(0,140,\\fscx100\\fscy100)}}"
        )
        lines_out.append(
            f"Dialogue: 0,{_ass_time(start_cs / 100)},{_ass_time(end_cs / 100)},{style_name},,0,0,0,,{prefix}{text}"
        )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(header + lines_out) + "\n", encoding="utf-8")
    return out


def _segment_word_starts(
    segment: CaptionSegment, shot: ShotSpec, audio_by_shot: dict[str, ShotAudio] | None, lead_in_s: float
) -> list[float]:
    """Find the real word start times for ``segment`` in the shot audio, if available."""
    words = segment.text.split()
    if audio_by_shot is None or shot.id not in audio_by_shot:
        return _word_starts(segment, None)
    timings = audio_by_shot[shot.id].word_timings
    targets = [_normalize(word) for word in words]
    absolute = [(_normalize(timing.word), lead_in_s + timing.start_s) for timing in timings]
    for index in range(0, len(absolute) - len(targets) + 1):
        window = absolute[index : index + len(targets)]
        if [word for word, _time in window] == targets and abs(window[0][1] - segment.start_s) < 0.6:
            return [time - segment.start_s for _word, time in window]
    return _word_starts(segment, None)


# ---------------------------------------------------------------------------
# Layout estimation for QA
# ---------------------------------------------------------------------------

_DIALOGUE_LINE = re.compile(r"^Dialogue:\s*(.*)$")
_STYLE_LINE = re.compile(r"^Style:\s*(.*)$")
_POS = re.compile(r"\\pos\(\s*([-0-9.]+)\s*,\s*([-0-9.]+)\s*\)")
_FONT_SIZE = re.compile(r"\\fs([0-9.]+)")
_OVERRIDE = re.compile(r"\{[^}]*\}")


def _parse_ass_time(value: str) -> float:
    hours, minutes, seconds = value.strip().split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _play_res(text: str) -> tuple[int, int]:
    width_match = re.search(r"^PlayResX:\s*(\d+)", text, re.MULTILINE)
    height_match = re.search(r"^PlayResY:\s*(\d+)", text, re.MULTILINE)
    return (
        int(width_match.group(1)) if width_match else 1080,
        int(height_match.group(1)) if height_match else 1920,
    )


def caption_layout_boxes(ass_path: Path) -> list[tuple[float, float, float, float, float, float]]:
    """Estimated caption boxes ``(start_s, end_s, x0, y0, x1, y1)`` in pixels of the ASS PlayRes.

    Width is estimated as ``font_size * characters * 0.62`` per line; the outline is included.
    """
    content = Path(ass_path).read_text(encoding="utf-8")
    width, height = _play_res(content)
    styles: dict[str, tuple[float, float, int, int]] = {}
    boxes: list[tuple[float, float, float, float, float, float]] = []
    for raw_line in content.splitlines():
        style_match = _STYLE_LINE.match(raw_line)
        if style_match:
            fields = [field.strip() for field in style_match.group(1).split(",")]
            if len(fields) >= 22:
                styles[fields[0]] = (float(fields[2]), float(fields[16]), int(fields[18]), int(fields[21]))
            continue
        dialogue_match = _DIALOGUE_LINE.match(raw_line)
        if not dialogue_match:
            continue
        fields = dialogue_match.group(1).split(",", 9)
        if len(fields) < 10:
            continue
        start_s = _parse_ass_time(fields[1])
        end_s = _parse_ass_time(fields[2])
        font_size, outline, _alignment, margin_v = styles.get(
            fields[3].strip(), (FONT_SIZE_AT_1080, OUTLINE_AT_1080, 2, 0)
        )
        text = fields[9]
        size_match = _FONT_SIZE.search(text)
        if size_match:
            font_size = float(size_match.group(1))
        position = _POS.search(text)
        anchor_x, anchor_y = (
            (float(position.group(1)), float(position.group(2))) if position else (width / 2.0, height - margin_v)
        )
        plain = _OVERRIDE.sub("", text)
        lines = [line for line in plain.split("\\N")]
        longest = max((len(line) for line in lines), default=0)
        box_width = longest * font_size * CHAR_WIDTH_EM + 2 * outline
        box_height = len(lines) * font_size * LINE_HEIGHT_EM + 2 * outline
        boxes.append(
            (
                start_s,
                end_s,
                anchor_x - box_width / 2.0,
                anchor_y - box_height + outline,
                anchor_x + box_width / 2.0,
                anchor_y + outline,
            )
        )
    return boxes


def caption_layout_fractions(ass_path: Path) -> list[tuple[float, float, float, float, float, float]]:
    """``caption_layout_boxes`` normalized to fractions of the frame (comparable to ``CAPTION_SAFE_ZONE``)."""
    content = Path(ass_path).read_text(encoding="utf-8")
    width, height = _play_res(content)
    return [
        (start, end, x0 / width, y0 / height, x1 / width, y1 / height)
        for start, end, x0, y0, x1, y1 in caption_layout_boxes(ass_path)
    ]


def boxes_inside_safe_zone(ass_path: Path) -> bool:
    """True when every estimated caption box lies inside ``CAPTION_SAFE_ZONE``."""
    zone = CAPTION_SAFE_ZONE
    return all(
        x0 >= zone["left"] and x1 <= zone["right"] and y0 >= zone["top"] and y1 <= zone["bottom"]
        for _start, _end, x0, y0, x1, y1 in caption_layout_fractions(ass_path)
    )
