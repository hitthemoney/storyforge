"""Writer agent (the adapter): storyteller narration -> complete, validated ``StorySpec``.

The storyteller (``storyforge.agents.storyteller``) writes the story under STORYREVISOR.md. The
writer no longer writes or rewrites it: it reads the final narration and returns the structured
production data (logline, theme, beats, cast, locations). The narration is preserved verbatim
except minimal camera edits (the rule's visible number as digits); a normalized-token similarity
below ``MIN_NARRATION_FIDELITY`` or a lost "In this" opening triggers one corrective retry, and
the storyteller narration is then forced into the output.
"""

from __future__ import annotations

import colorsys
import difflib
import logging
import re

from pydantic import ValidationError

from storyforge.agents import merge_call_records
from storyforge.agents.drafts import WriterOutput
from storyforge.agents.prompts import (
    MOOD_INSTRUCTIONS,
    PROMPT_VERSION,
    character_vocabulary,
    correction_block,
    mood_contract,
    render_template,
)
from storyforge.agents.storyteller import OPENING, StoryDraft, develop_story
from storyforge.models.enums import CharacterRole, StoryMood
from storyforge.models.reports import ModelCallRecord
from storyforge.models.specs import (
    MAX_DURATION_S,
    MIN_DURATION_S,
    CharacterSpec,
    ClothingPalette,
    StorySpec,
    count_words,
)
from storyforge.pipeline.validation import invented_place_names
from storyforge.providers.base import LLMProvider, ProviderError
from storyforge.tone import resolve_story_mood

logger = logging.getLogger(__name__)

WRITER_TEMPERATURE = 0.3
WRITER_MAX_TOKENS = 16000
MIN_SHIRT_COLOR_DISTANCE = 70.0
MIN_NARRATION_FIDELITY = 0.97
"""Normalized-token similarity the adapter's narration must keep to the storyteller's narration."""

_FIDELITY_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    return int(value[1:3], 16), int(value[3:5], 16), int(value[5:7], 16)


def color_distance(first: str, second: str) -> float:
    r1, g1, b1 = _hex_to_rgb(first)
    r2, g2, b2 = _hex_to_rgb(second)
    return float(((r1 - r2) ** 2 + (g1 - g2) ** 2 + (b1 - b2) ** 2) ** 0.5)


def _rotate_hue(value: str, degrees: float) -> str:
    red, green, blue = (channel / 255.0 for channel in _hex_to_rgb(value))
    hue, lightness, saturation = colorsys.rgb_to_hls(red, green, blue)
    saturation = max(saturation, 0.45)
    lightness = min(max(lightness, 0.3), 0.65)
    hue = (hue + degrees / 360.0) % 1.0
    red, green, blue = colorsys.hls_to_rgb(hue, lightness, saturation)
    return f"#{round(red * 255):02x}{round(green * 255):02x}{round(blue * 255):02x}"


def ensure_distinct_shirts(characters: list[CharacterSpec]) -> list[CharacterSpec]:
    """Deterministically shift the hue of any shirt that is too close to an earlier character's shirt."""
    result: list[CharacterSpec] = []
    for character in characters:
        shirt = character.clothing.shirt
        steps = 0
        while any(color_distance(shirt, other.clothing.shirt) < MIN_SHIRT_COLOR_DISTANCE for other in result):
            steps += 1
            shirt = _rotate_hue(character.clothing.shirt, 47.0 * steps)
            if steps > 12:
                break
        if shirt != character.clothing.shirt:
            clothing = ClothingPalette.model_validate({**character.clothing.model_dump(mode="json"), "shirt": shirt})
            character = CharacterSpec.model_validate({**character.model_dump(mode="json"), "clothing": clothing})
        result.append(character)
    return result


def _normalize_cast(output: WriterOutput) -> list[CharacterSpec]:
    characters: list[CharacterSpec] = []
    for character in output.characters:
        if character.role == CharacterRole.PROTAGONIST and character.id != output.protagonist_id:
            data = character.model_dump(mode="json")
            data["role"] = CharacterRole.SUPPORTING.value
            character = CharacterSpec.model_validate(data)
        characters.append(character)
    return ensure_distinct_shirts(characters)


def normalized_tokens(text: str) -> list[str]:
    """Lowercase alphanumeric tokens (punctuation and case are ignored by the fidelity check)."""
    return _FIDELITY_TOKEN_RE.findall(text.lower().replace("’", "").replace("'", ""))


def narration_fidelity(source: str, candidate: str) -> float:
    """Similarity (0..1) of two narrations over normalized tokens."""
    first, second = normalized_tokens(source), normalized_tokens(candidate)
    if not first and not second:
        return 1.0
    return difflib.SequenceMatcher(None, first, second, autojunk=False).ratio()


def adapter_narration_problems(source: str, candidate: str) -> list[str]:
    """Why the adapter's narration is not an acceptable verbatim copy of the storyteller's narration."""
    problems: list[str] = []
    source_text = " ".join(source.split())
    candidate_text = " ".join(candidate.split())
    if source_text.startswith(OPENING) and not candidate_text.startswith(OPENING):
        problems.append('The narration must still start with the exact words "In this", as the storyteller wrote it.')
    fidelity = narration_fidelity(source_text, candidate_text)
    if fidelity < MIN_NARRATION_FIDELITY:
        problems.append(
            f"The narration was rewritten (similarity {fidelity:.2f} to the original; at least "
            f"{MIN_NARRATION_FIDELITY:.2f} is required). Copy the <narration> verbatim: only the rule's visible "
            "number may become digits."
        )
    return problems


def story_from_output(
    output: WriterOutput,
    *,
    prompt: str,
    duration_s: float,
    mood: StoryMood | None,
    draft: StoryDraft | None = None,
) -> StorySpec:
    """Deterministic conversion of adapter output into a ``StorySpec`` (raises ``ValidationError``).

    With a storyteller ``draft`` its title and (already tone-resolved) mood win. Otherwise the
    writer may only pick a dark mood by itself (``storyforge.tone.AUTO_MOODS``); an uplifting
    choice the user did not ask for is coerced to the default mood and logged.
    """
    drafted = draft.mood if draft is not None else output.mood
    final_mood, coerced = resolve_story_mood(requested=mood, drafted=drafted, premise=prompt)
    if coerced:
        logger.info("writer mood: %s", coerced)
    title = draft.title if draft is not None else output.title
    return StorySpec(
        title=title.strip(),
        premise=" ".join(prompt.split())[:400],
        logline=output.logline.strip(),
        mood=final_mood,
        theme=output.theme.strip(),
        beats=output.beats,
        protagonist_id=output.protagonist_id,
        characters=_normalize_cast(output),
        locations=output.locations,
        narration=" ".join(output.narration.split()),
        target_duration_s=duration_s,
    )


def story_problems(output: WriterOutput) -> tuple[list[str], bool]:
    """Structural problems of the adapter output: (problems, hard_failure). Hard failures make it unusable."""
    problems: list[str] = []
    hard = False
    problems.extend(style_problems(output))
    ids = [character.id for character in output.characters]
    if output.protagonist_id not in ids:
        hard = True
        problems.append(f"protagonist_id {output.protagonist_id!r} is not one of the character ids {ids}.")
    else:
        protagonist = next(character for character in output.characters if character.id == output.protagonist_id)
        if protagonist.role != CharacterRole.PROTAGONIST:
            hard = True
            problems.append(f"Character {protagonist.id!r} is the protagonist_id and must have role 'protagonist'.")
    if len(set(ids)) != len(ids):
        hard = True
        problems.append("Character ids must be unique.")
    location_ids = [location.id for location in output.locations]
    if len(set(location_ids)) != len(location_ids):
        hard = True
        problems.append("Location ids must be unique.")
    for index, character in enumerate(output.characters):
        for other in output.characters[:index]:
            if color_distance(character.clothing.shirt, other.clothing.shirt) < MIN_SHIRT_COLOR_DISTANCE:
                problems.append(
                    f"{character.id} and {other.id} have shirt colors that are too similar; use clearly "
                    "contrasting colors."
                )
            if character.appearance_fingerprint() == other.appearance_fingerprint():
                problems.append(f"{character.id} and {other.id} look identical; give each a distinct appearance.")
    return problems, hard


def style_problems(output: WriterOutput) -> list[str]:
    """Adapter style problems: invented proper nouns in location names (the narration itself is not rewritten)."""
    problems: list[str] = []
    for phrase in invented_place_names(" . ".join(location.name for location in output.locations)):
        problems.append(
            f"{phrase!r} is an invented place name; location names must be generic place nouns "
            '("The town square", "The river bank", "The school").'
        )
    return problems


def build_writer_prompts(
    *, prompt: str, duration_s: float, mood: StoryMood | None, draft: StoryDraft, feedback: str = ""
) -> tuple[str, str]:
    """Adapter prompts: the storyteller's title, mood and narration are passed in tagged blocks."""
    story_mood = StoryMood(mood) if mood is not None else draft.mood
    _, moods = mood_contract(prompt, story_mood)
    system_prompt = render_template(f"writer.system.{PROMPT_VERSION}")
    user_prompt = render_template(
        f"writer.user.{PROMPT_VERSION}",
        premise=" ".join(prompt.split()),
        title=draft.title,
        mood=story_mood.value,
        narration=draft.narration,
        duration_s=f"{duration_s:g}",
        word_count=count_words(draft.narration),
        mood_instruction=MOOD_INSTRUCTIONS[story_mood],
        vocabulary=character_vocabulary(moods),
        feedback=feedback,
    )
    return system_prompt, user_prompt


def run_writer(
    provider: LLMProvider,
    *,
    prompt: str,
    duration_s: float,
    seed: int,
    mood: StoryMood | None = None,
    draft: StoryDraft | None = None,
) -> tuple[StorySpec, ModelCallRecord]:
    """Adapt the storyteller ``draft`` into a ``StorySpec``; one corrective retry, then force the narration.

    Without a ``draft`` (offline scripts and tests) the storyteller stage runs first and its calls are
    merged into the returned record; the pipeline runs the storyteller as its own stage.
    """
    if not MIN_DURATION_S <= duration_s <= MAX_DURATION_S:
        raise ValueError(f"duration must be within {MIN_DURATION_S}-{MAX_DURATION_S} seconds, got {duration_s}")
    if len(prompt.strip()) < 3:
        raise ValueError("the premise prompt is too short")
    records: list[ModelCallRecord] = []
    if draft is None:
        development = develop_story(provider, prompt=prompt, duration_s=duration_s, seed=seed, mood=mood)
        draft = development.final
        records.extend(development.calls())
    feedback = ""
    best: tuple[int, StorySpec] | None = None
    last_problems: list[str] = []
    for attempt in range(2):
        system_prompt, user_prompt = build_writer_prompts(
            prompt=prompt, duration_s=duration_s, mood=mood, draft=draft, feedback=feedback
        )
        result = provider.generate_structured(
            stage="writer",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            output_model=WriterOutput,
            seed=seed + attempt,
            temperature=WRITER_TEMPERATURE,
            max_tokens=WRITER_MAX_TOKENS,
        )
        records.append(result.call)
        output = result.value
        narration_problems = adapter_narration_problems(draft.narration, output.narration)
        if narration_problems:
            # Fallback: the storyteller's narration is the story; force it into the structured output.
            output = output.model_copy(update={"narration": draft.narration})
        problems, hard = story_problems(output)
        problems = narration_problems + problems
        story: StorySpec | None = None
        if not hard:
            try:
                story = story_from_output(output, prompt=prompt, duration_s=duration_s, mood=mood, draft=draft)
            except ValidationError as error:
                hard = True
                problems.append(f"The story failed validation: {error.errors()[0].get('msg', error)}")
        if story is not None and (best is None or len(problems) < best[0]):
            best = (len(problems), story)
        if not problems and story is not None:
            return story, merge_call_records(records)
        last_problems = problems
        logger.info("writer attempt %d needs correction: %s", attempt + 1, "; ".join(problems))
        feedback = correction_block(problems)
    if best is not None:
        if any("similarity" in problem or '"In this"' in problem for problem in last_problems):
            logger.info("writer: the storyteller narration was forced into the adapted story")
        return best[1], merge_call_records(records)
    raise ProviderError("writer could not adapt the story: " + "; ".join(last_problems))
