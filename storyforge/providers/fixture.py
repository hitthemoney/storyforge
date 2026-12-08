"""Deterministic offline provider for tests and explicitly requested offline demos.

It returns complete, valid and plausible outputs for every agent model (storyteller,
story editor, writer/adapter, director, critic, repair) by reading the tagged context
blocks in the prompts. Its stories satisfy the STORYREVISOR.md checks (an "In this"
opening, the duration-scaled word band) and its story editor always passes them.
Output depends only on ``seed`` and the prompt text. ``production`` is False and
``storyforge.providers.get_provider`` refuses it outside tests unless explicitly allowed.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
from typing import Any

from pydantic import BaseModel

from storyforge.agents.drafts import (
    ActionDraft,
    CameraDraft,
    CriticOutput,
    CriticScores,
    RepairOutput,
    ShotBeat,
    ShotDraft,
    ShotPatch,
    SoundCueDraft,
    StoryboardDraft,
    StoryDevelopment,
    StoryEditorOutput,
    StorytellerOutput,
    WriterOutput,
)
from storyforge.agents.prompts import extract_tagged
from storyforge.models.enums import (
    AnimationClip,
    BodyBuild,
    CameraPreset,
    CharacterRole,
    Delivery,
    Expression,
    FaceStyle,
    Facing,
    HairStyle,
    LightingMood,
    LocationKind,
    OverlayAnimation,
    OverlayKind,
    SoundCue,
    StagePosition,
    StoryMood,
    TimeOfDay,
)
from storyforge.models.reports import ModelCallRecord
from storyforge.models.specs import (
    DEFAULT_DURATION_S,
    WORDS_PER_SECOND_TARGET,
    BodyProportions,
    CharacterSpec,
    ClothingPalette,
    DialogueLine,
    HairSpec,
    LocationSpec,
    MusicSpec,
    OverlaySpec,
    StoryBeats,
    count_words,
    shot_target_range,
    tokenize_words,
    word_target_range,
)
from storyforge.providers.base import LLMProvider, OutputModel, ProviderError, StructuredResult
from storyforge.tone import DEFAULT_MOOD, is_uplifting

PROTAGONIST_NAMES = ["Mira", "Theo", "Juno", "Ezra", "Nell", "Pip"]
FRIEND_NAMES = ["Lena", "Sami", "Otto", "Ivy", "Rafi", "Dot"]
ELDER_NAMES = ["Grandma Rosa", "Old Tomas", "Nana June", "Grandpa Ike"]
MAYOR_NAMES = ["Mayor Bram", "Mayor Vex", "Mayor Hale", "Mayor Quill"]

SHIRT_PALETTES = [
    ["#e8b13a", "#3a7bd5", "#c0392b", "#6c3fb5"],
    ["#f2c14e", "#2e86ab", "#d1495b", "#3b8b5a"],
    ["#ffb703", "#219ebc", "#e63946", "#7b2cbf"],
]
SKIN_TONES = ["#f1c27d", "#c68642", "#8d5524", "#e0ac69", "#ffdbac"]

# (beat, sentence, priority). 0: always kept. Positive: added in priority order until the target word count.
# Negative: kept by default, dropped first (in order -1, -2, ...) when the core is over the target.
# Narration refers to people by role; each name appears at most three times. "{echo}" repeats the hook.
STORY_TEMPLATE: list[tuple[str, str, int]] = [
    ("hook", "{premise}", 0),
    ("rule", "Tell one lie, and a glowing number rises over your head.", 0),
    ("setup", "{pname} never lied, so the child's number stayed at zero.", 0),
    ("setup", "Kids pointed and called it broken.", 1),
    ("setup", "Other children whispered that the zero was a kind of curse.", 2),
    ("setup", "Only the old bell keeper never laughed at the zero.", 0),
    ("setup", "She watched the child from the tower window every evening, and said nothing.", 3),
    ("setup", "Then the mayor promised the old bridge was safe.", 0),
    ("escalation", "A seven flickered above the mayor, then grew to forty.", 0),
    ("escalation", "People laughed, then whispered, then stepped back.", 1),
    ("escalation", "The bridge began to creak.", 0),
    ("escalation", "By noon, the creaking turned to groaning.", 3),
    ("escalation", "The river below ran dark and fast.", 4),
    ("escalation", '{fname} grabbed the child\'s sleeve. "We have to warn them."', 2),
    ("escalation", "Nobody listens to a child whose number never moves.", -2),
    ("escalation", "Shops closed early, and every door was locked twice.", 5),
    ("escalation", "Mothers held their children close and did not ask why.", 6),
    ("escalation", "So {pname} ran to the clock tower and rang the bell.", 0),
    ("escalation", "The tower stairs were steep and dark, and the child took them two at a time.", 4),
    ("escalation", "The bell keeper handed over the rope with shaking hands.", 4),
    ("escalation", "The bell rang once, then twice, and the crowd turned toward the sound.", 5),
    ("escalation", "Below, the crowd froze at the edge of the bridge.", -1),
    ("escalation", "{fname} counted the faces, one by one, until every face was off the bridge.", 7),
    ("escalation", "Behind them, the old boards sagged like a held breath.", 7),
    ("escalation", "The wind carried the sound of the bell far past the river.", 8),
    ("escalation", "For one long moment, nobody moved.", 8),
    ("twist", "Then a number appeared above the bell keeper, the first in fifty years.", 0),
    ("twist", "It read one, for the lie she told: that the child's number was broken.", 0),
    ("twist", "It was never broken. It was the only honest light in town.", 0),
    ("twist", "She had hidden that truth to keep the child safe from people who fear honesty.", 6),
    ("ending", "The bell kept ringing long after the keeper's hands went still.", 9),
    ("ending", "The bridge fell with nobody on it, and every face turned away from the child.", 0),
    ("ending", "{echo}", 0),
]

FILLER_LINES: tuple[str, ...] = (
    "Nobody spoke of that night again.",
    "The water kept its secrets.",
    "Somewhere, a door closed softly.",
    "The lamps along the road went out one by one.",
)

LOCATION_KEYWORDS: dict[str, list[str]] = {
    "tower": ["tower", "bell", "stairs", "rope"],
    "bridge": ["bridge", "river", "edge"],
    "plaza": ["plaza", "crowd", "town", "people", "shops"],
}


def _digest(*parts: str) -> int:
    return int(hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16], 16)


def _first_name(name: str) -> str:
    return name.split()[-1] if name.lower().startswith(("mayor", "grandma", "grandpa", "old", "nana")) else name


def _echo_line(premise: str) -> str:
    """A closing line that echoes the hook: the premise again, now read with the twist's meaning."""
    first, _, rest = premise.partition(" ")
    lead = first if first == "I" or (len(first) > 1 and first.isupper()) else first[:1].lower() + first[1:]
    return f"And still, {lead} {rest}".strip()


_PLACE_WHERE_RE = re.compile(r"^(?:a|an|the)\s+([a-z][a-z' -]{1,40}?)\s+(?:where|in which)\s+(.+)$", re.IGNORECASE)


def _in_this_hook(premise: str) -> str:
    """The premise as an opening sentence that starts with the exact words "In this" (STORYREVISOR.md II)."""
    clean = _clean_premise(premise)
    if clean.startswith("In this "):
        return clean
    if clean.lower().startswith("in this "):
        return "In this " + clean[len("in this ") :]
    match = _PLACE_WHERE_RE.match(clean)
    if match:
        return f"In this {match.group(1).lower()}, {match.group(2)}"
    first, _, rest = clean.partition(" ")
    lead = first if first == "I" or (len(first) > 1 and first.isupper()) else first[:1].lower() + first[1:]
    return f"In this town, {lead} {rest}".strip()


def _clean_premise(premise: str) -> str:
    text = " ".join(premise.split()).strip().strip("\"'")
    words = text.split()
    if len(words) > 28:
        text = " ".join(words[:28]).rstrip(",;:")
    if not text.endswith((".", "!", "?")):
        text += "."
    return text[0].upper() + text[1:]


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:31] or "character"


class FixtureProvider(LLMProvider):
    """Deterministic generator of valid agent outputs. Never used for production renders."""

    name = "fixture"
    production = False

    def __init__(self, model: str = "fixture/deterministic") -> None:
        super().__init__(model)

    def generate_structured(
        self,
        *,
        stage: str,
        system_prompt: str,
        user_prompt: str,
        output_model: type[OutputModel],
        seed: int,
        temperature: float = 0.7,
        max_tokens: int = 8000,
    ) -> StructuredResult[OutputModel]:
        started = time.monotonic()
        rng = random.Random(_digest(str(seed), user_prompt))
        if output_model in (WriterOutput, StorytellerOutput):
            # Cast choices depend on the seed and premise only, so prompt-wording changes keep the same cast
            # and the storyteller's names match the adapter's cast.
            rng = random.Random(_digest(str(seed), extract_tagged(user_prompt, "premise") or user_prompt))
        builders: dict[type[BaseModel], Any] = {
            StorytellerOutput: self._storyteller,
            StoryEditorOutput: self._story_editor,
            WriterOutput: self._writer,
            StoryboardDraft: self._director,
            CriticOutput: self._critic,
            RepairOutput: self._repair,
        }
        builder = builders.get(output_model)
        if builder is None:
            raise ProviderError(f"fixture provider cannot generate {output_model.__name__}")
        value = builder(user_prompt, rng)
        validated = output_model.model_validate(value.model_dump(mode="json"))
        prompt_text = system_prompt + "\n\n" + user_prompt
        prompt_tokens = max(1, len(prompt_text) // 4)
        completion_tokens = max(1, len(validated.model_dump_json()) // 4)
        record = ModelCallRecord(
            stage=stage,
            provider=self.name,
            model=self.model,
            attempts=1,
            success=True,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            estimated_cost_usd=0.0,
            latency_s=round(time.monotonic() - started, 4),
            prompt_sha256=hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
            response_id=f"fixture-{_digest(prompt_text) % 10**10:010d}",
        )
        return StructuredResult(value=validated, call=record)

    def ping(self) -> ModelCallRecord:
        return ModelCallRecord(stage="ping", provider=self.name, model=self.model, total_tokens=0)

    # -- writer ------------------------------------------------------------

    @staticmethod
    def _duration_from(prompt: str) -> float:
        match = re.search(r"Target runtime:\s*([0-9.]+)\s*seconds", prompt)
        return float(match.group(1)) if match else float(DEFAULT_DURATION_S)

    @staticmethod
    def _mood_from(prompt: str) -> StoryMood:
        tagged = extract_tagged(prompt, "mood")
        if tagged:
            try:
                return StoryMood(tagged.strip())
            except ValueError:
                pass
        match = re.search(r"Mood:\s*([a-z]+):", prompt)
        if match:
            try:
                return StoryMood(match.group(1))
            except ValueError:
                pass
        return DEFAULT_MOOD

    @staticmethod
    def _names(prompt: str, rng: random.Random) -> dict[str, str]:
        """Cast names (drawn in a fixed order, so storyteller and adapter agree) plus the hook and echo lines."""
        premise = extract_tagged(prompt, "premise") or "In this town, every lie appears as a number above your head."
        protagonist = rng.choice(PROTAGONIST_NAMES)
        friend = rng.choice(FRIEND_NAMES)
        elder = rng.choice(ELDER_NAMES)
        mayor = rng.choice(MAYOR_NAMES)
        hook = _in_this_hook(premise)
        return {
            "premise": hook,
            "echo": _echo_line(hook),
            "pname": protagonist,
            "fname": friend,
            "ename": elder,
            "mname": mayor,
        }

    def _storyteller(self, prompt: str, rng: random.Random) -> StorytellerOutput:
        names = self._names(prompt, rng)
        narration = self._narration(names, self._duration_from(prompt))
        development = StoryDevelopment(
            concepts=[
                "A child whose honesty counter never moves is mocked as broken.",
                "A mayor's lies climb above his head while the bridge he vouches for decays.",
                "A bell keeper hides the one lie that protects the child.",
                "A town that trusts its numbers more than its eyes.",
                "A warning nobody believes because the messenger's number never changes.",
            ],
            selected="The bell keeper's hidden lie: the rule, the child's agency and the cost all connect.",
            ending_design="The bridge falls empty because the child acts; the keeper's number exposes her old lie.",
            causal_chain=[
                "Premise: every lie shows as a number above the liar's head.",
                "Problem: the child's zero is mocked, so nobody trusts the child.",
                "Decision: the child rings the tower bell to stop the crowd.",
                "Consequence: everyone leaves the bridge before it falls.",
                "Complication: the town blames the child for the alarm.",
                "Discovery: a number appears above the bell keeper.",
                "Irreversible choice: the child tells the truth about the keeper.",
                "Outcome: the town turns away from the honest child.",
            ],
            critique=["The first draft started on scenery; the problem arrived too late."],
            revisions=["Opened on the rule and moved the child's decision earlier."],
        )
        return StorytellerOutput(
            development=development,
            title="The Number That Never Moved",
            mood=self._mood_from(prompt),
            narration=narration,
            word_count=count_words(narration),
        )

    @staticmethod
    def _story_editor(prompt: str, rng: random.Random) -> StoryEditorOutput:
        return StoryEditorOutput(
            verdict="pass",
            issues=[],
            summary="A clear rule, an active protagonist and an earned, dark ending.",
        )

    def _writer(self, prompt: str, rng: random.Random) -> WriterOutput:
        duration = self._duration_from(prompt)
        mood = self._mood_from(prompt)
        names = self._names(prompt, rng)
        protagonist, friend, elder, mayor = names["pname"], names["fname"], names["ename"], names["mname"]
        narration = extract_tagged(prompt, "narration") or self._narration(names, duration)
        hook = re.split(r"(?<=[.!?])\s+", narration.strip(), maxsplit=1)[0]
        palette = rng.choice(SHIRT_PALETTES)
        skins = rng.sample(SKIN_TONES, 4)
        characters = [
            self._character(
                protagonist,
                CharacterRole.PROTAGONIST,
                BodyBuild.CHILD,
                palette[0],
                skins[0],
                HairStyle.PONYTAIL,
                "#4a2c1a",
                FaceStyle.ROUND_EYES,
                Expression.WORRIED,
                "A quiet, honest child whose number has never moved.",
                [],
            ),
            self._character(
                friend,
                CharacterRole.SUPPORTING,
                BodyBuild.CHILD,
                palette[1],
                skins[1],
                HairStyle.CURLY,
                "#1d1d1d",
                FaceStyle.FRECKLED,
                Expression.HAPPY,
                "The protagonist's loyal best friend.",
                ["backpack"],
            ),
            self._character(
                elder,
                CharacterRole.SUPPORTING,
                BodyBuild.ELDER,
                palette[2],
                skins[2],
                HairStyle.BUN,
                "#d8d8d8",
                FaceStyle.SLEEPY_EYES,
                Expression.NEUTRAL,
                "The gentle bell keeper who has guarded a secret for years.",
                ["glasses", "scarf"],
            ),
            self._character(
                mayor,
                CharacterRole.ANTAGONIST,
                BodyBuild.BROAD,
                palette[3],
                skins[3],
                HairStyle.SHORT,
                "#3b2f2f",
                FaceStyle.BEARDED,
                Expression.SMIRK,
                "A smooth-talking mayor with a lot to hide.",
                ["hat", "badge"],
            ),
        ]
        locations = [
            LocationSpec(
                id="plaza",
                kind=LocationKind.TOWN_PLAZA,
                name="The town square",
                description="A cobbled voxel plaza with a fountain and market stalls.",
                time_of_day=TimeOfDay.DUSK,
                accent_color="#ffb347",
            ),
            LocationSpec(
                id="bridge",
                kind=LocationKind.TOWN_STREET,
                name="The street by the bridge",
                description="A narrow street that ends at an old wooden bridge over the river.",
                time_of_day=TimeOfDay.DUSK,
            ),
            LocationSpec(
                id="tower",
                kind=LocationKind.CUSTOM_ROOM,
                name="The bell tower",
                description="A dusty room at the top of the clock tower with a huge bronze bell.",
                time_of_day=TimeOfDay.NIGHT,
                wall_color="#6b4f3a",
                floor_color="#4a3728",
            ),
        ]
        beats = StoryBeats(
            hook=hook[:300],
            rule="Every lie makes a glowing number rise above the liar's head.",
            setup="The child has never lied, so the number stays at zero; only the bell keeper never laughs at it.",
            escalation=[
                "The mayor lies about the bridge and the number above the mayor climbs to forty.",
                "Nobody believes the child, so the child rings the tower bell to stop the crowd.",
            ],
            twist="A number finally appears above the bell keeper: her one lie was that the child's number was broken.",
            ending="The bridge falls with nobody on it, and the opening line returns with a new meaning.",
        )
        return WriterOutput(
            title=(extract_tagged(prompt, "title") or "The Number That Never Moved")[:80],
            logline="In a town where lies float overhead, an honest child's unmoving zero hides an old guardian's lie.",
            mood=mood,
            theme="A truth kept hidden to protect someone is still a lie.",
            beats=beats,
            protagonist_id=characters[0].id,
            characters=characters,
            locations=locations,
            narration=narration,
        )

    @staticmethod
    def _character(
        name: str,
        role: CharacterRole,
        build: BodyBuild,
        shirt: str,
        skin: str,
        hair_style: HairStyle,
        hair_color: str,
        face: FaceStyle,
        expression: Expression,
        description: str,
        accessories: list[str],
    ) -> CharacterSpec:
        return CharacterSpec.model_validate(
            {
                "id": _slug(name),
                "name": name,
                "role": role.value,
                "description": description,
                "proportions": BodyProportions(build=build).model_dump(mode="json"),
                "skin_color": skin,
                "clothing": ClothingPalette(shirt=shirt, pants="#2f3e4e", shoes="#3b2a1e").model_dump(mode="json"),
                "hair": HairSpec(style=hair_style, color=hair_color).model_dump(mode="json"),
                "face_style": face.value,
                "default_expression": expression.value,
                "accessories": accessories,
            }
        )

    @staticmethod
    def _narration(names: dict[str, str], duration: float) -> str:
        word_min, word_max = word_target_range(duration)
        target = min(word_max - 4, max(word_min + 4, round(duration * WORDS_PER_SECOND_TARGET)))
        sentences = [(beat, text.format(**names), priority) for beat, text, priority in STORY_TEMPLATE]
        included = [priority <= 0 for _, _, priority in sentences]

        def total_words() -> int:
            return sum(count_words(text) for (_, text, _), keep in zip(sentences, included, strict=True) if keep)

        for priority in sorted({priority for _, _, priority in sentences if priority < 0}, reverse=True):
            if total_words() <= target:
                break
            for index, (_, _, sentence_priority) in enumerate(sentences):
                if sentence_priority == priority:
                    included[index] = False
        optional = sorted(
            (index for index, (_, _, priority) in enumerate(sentences) if priority > 0),
            key=lambda index: (sentences[index][2], index),
        )
        for index in optional:
            total = total_words()
            if total >= target:
                break
            if total + count_words(sentences[index][1]) <= word_max - 2:
                included[index] = True
        chosen = [text for (_, text, _), keep in zip(sentences, included, strict=True) if keep]
        filler = iter(FILLER_LINES * 4)
        while sum(count_words(text) for text in chosen) < word_min:
            chosen.insert(-2, next(filler))
        return " ".join(chosen)

    # -- director ------------------------------------------------------------

    def _director(self, prompt: str, rng: random.Random) -> StoryboardDraft:
        from storyforge.agents.director import normalize_beats, split_narration

        story = json.loads(extract_tagged(prompt, "story_json") or "{}")
        narration: str = story.get("narration", "")
        duration = float(story.get("target_duration_s", DEFAULT_DURATION_S))
        low, high = shot_target_range(duration)
        words = len(narration.split())
        shot_count = min(high, max(low, round(duration / 3.5)))
        shot_count = min(shot_count, max(1, words // 4))
        slices = split_narration(narration, shot_count)
        characters: list[dict[str, Any]] = story.get("characters", [])
        protagonist_id: str = story.get("protagonist_id", characters[0]["id"] if characters else "hero")
        location_ids = [location["id"] for location in story.get("locations", [])] or ["plaza"]
        beats = self._shot_beats(slices)
        shots: list[ShotDraft] = []
        location = location_ids[0]
        for index, (text, beat) in enumerate(zip(slices, beats, strict=True)):
            location = self._pick_location(text, location, location_ids)
            shots.append(self._shot(index, len(slices), text, beat, location, characters, protagonist_id, rng))
        shots = normalize_beats(shots)
        mood_value = StoryMood(story.get("mood", DEFAULT_MOOD.value))
        if mood_value == StoryMood.OMINOUS:
            scale = "phrygian"
        else:
            scale = "major" if is_uplifting(mood_value) else "minor"
        music = MusicSpec(
            mood=mood_value,
            tempo_bpm=rng.choice([76, 84, 92]),
            key_root=rng.choice(["D", "A", "E"]),
            scale=scale,
            intensity_curve=[0.3, 0.4, 0.55, 0.7, 0.85, 1.0, 0.6, 0.4],
        )
        return StoryboardDraft(shots=shots, music=music, narrator_voice="warm_storyteller")

    @staticmethod
    def _shot_beats(slices: list[str]) -> list[ShotBeat]:
        count = len(slices)
        twist_from = max(2, count - 4)
        beats: list[ShotBeat] = []
        for index in range(count):
            if index == 0:
                beats.append(ShotBeat.HOOK)
            elif index == 1:
                beats.append(ShotBeat.RULE)
            elif index == count - 1:
                beats.append(ShotBeat.ENDING)
            elif index >= twist_from:
                beats.append(ShotBeat.TWIST)
            elif index < max(3, count // 4):
                beats.append(ShotBeat.SETUP)
            else:
                beats.append(ShotBeat.ESCALATION)
        return beats

    @staticmethod
    def _pick_location(text: str, current: str, location_ids: list[str]) -> str:
        lowered = text.lower()
        for location_id, keywords in LOCATION_KEYWORDS.items():
            if location_id in location_ids and any(keyword in lowered for keyword in keywords):
                return location_id
        return current if current in location_ids else location_ids[0]

    @staticmethod
    def _facing(index: int, slot: int, others: list[str]) -> Facing:
        """Third-person staging: actors face each other or the scene; every fourth shot looks at the camera."""
        if index % 4 == 0:
            return Facing.CAMERA
        if others:
            return Facing.TOWARD_SUBJECT
        return (Facing.LEFT, Facing.RIGHT, Facing.AWAY)[index % 3]

    def _shot(
        self,
        index: int,
        count: int,
        text: str,
        beat: ShotBeat,
        location: str,
        characters: list[dict[str, Any]],
        protagonist_id: str,
        rng: random.Random,
    ) -> ShotDraft:
        lowered = text.lower()
        mentioned = [
            character["id"]
            for character in characters
            if any(part.lower() in lowered for part in character["name"].split() if len(part) > 3)
            or any(keyword in lowered for keyword in self._role_keywords(character))
        ]
        actor_ids = list(dict.fromkeys([protagonist_id, *mentioned]))[:3]
        if beat == ShotBeat.HOOK:
            actor_ids = [character["id"] for character in characters][:3]
        positions = [StagePosition.CENTER, StagePosition.LEFT, StagePosition.RIGHT, StagePosition.BACKGROUND_CENTER]
        clip_by_beat = {
            ShotBeat.HOOK: [AnimationClip.IDLE, AnimationClip.LOOK_LEFT, AnimationClip.BREATHE],
            ShotBeat.RULE: [AnimationClip.POINT, AnimationClip.SURPRISE],
            ShotBeat.SETUP: [AnimationClip.SAD, AnimationClip.IDLE, AnimationClip.LOOK_RIGHT],
            ShotBeat.ESCALATION: [AnimationClip.WALK, AnimationClip.AFRAID, AnimationClip.RUN, AnimationClip.POINT],
            ShotBeat.TWIST: [AnimationClip.SURPRISE, AnimationClip.RECOIL, AnimationClip.CRY],
            ShotBeat.ENDING: [AnimationClip.HUG, AnimationClip.CELEBRATE, AnimationClip.WAVE],
        }
        expression_by_beat = {
            ShotBeat.HOOK: Expression.NEUTRAL,
            ShotBeat.RULE: Expression.SURPRISED,
            ShotBeat.SETUP: Expression.SAD,
            ShotBeat.ESCALATION: Expression.WORRIED,
            ShotBeat.TWIST: Expression.SURPRISED,
            ShotBeat.ENDING: Expression.HAPPY,
        }
        actions: list[ActionDraft] = []
        for slot, actor_id in enumerate(actor_ids):
            clip = rng.choice(clip_by_beat[beat])
            end_position = None
            if clip in (AnimationClip.WALK, AnimationClip.RUN):
                end_position = StagePosition.FAR_RIGHT if slot % 2 == 0 else StagePosition.FAR_LEFT
            others = [other for other in actor_ids if other != actor_id]
            actions.append(
                ActionDraft(
                    actor_id=actor_id,
                    clip=clip,
                    expression=expression_by_beat[beat],
                    position=positions[slot],
                    end_position=end_position,
                    facing=self._facing(index, slot, others),
                    look_at_actor_id=(actor_ids[0] if slot > 0 else others[0]) if others and index % 4 else None,
                    intensity=round(0.55 + 0.4 * rng.random(), 2),
                )
            )
        preset_by_beat = {
            ShotBeat.HOOK: [CameraPreset.ESTABLISHING_WIDE],
            ShotBeat.RULE: [CameraPreset.STATIC_MEDIUM, CameraPreset.SLOW_PUSH_IN],
            ShotBeat.SETUP: [CameraPreset.CLOSE_UP, CameraPreset.STATIC_MEDIUM],
            ShotBeat.ESCALATION: [
                CameraPreset.TRACKING,
                CameraPreset.OVER_THE_SHOULDER,
                CameraPreset.REACTION_CLOSE_UP,
                CameraPreset.ORBIT,
                CameraPreset.LOW_ANGLE_REVEAL,
            ],
            ShotBeat.TWIST: [CameraPreset.FAST_DRAMATIC_REVEAL, CameraPreset.LOW_ANGLE_REVEAL, CameraPreset.CLOSE_UP],
            ShotBeat.ENDING: [CameraPreset.PULL_BACK],
        }
        options = preset_by_beat[beat]
        preset = options[(index + rng.randrange(2)) % len(options)]
        if preset == CameraPreset.OVER_THE_SHOULDER and len(actor_ids) < 2:
            preset = CameraPreset.REACTION_CLOSE_UP
        subject = mentioned[-1] if mentioned and mentioned[-1] in actor_ids else actor_ids[0]
        secondary = next((actor for actor in actor_ids if actor != subject), None)
        overlays = self._overlays(text, beat, actor_ids, subject)
        cue_by_beat = {
            ShotBeat.HOOK: SoundCue.WHOOSH,
            ShotBeat.RULE: SoundCue.CHIME,
            ShotBeat.SETUP: SoundCue.TICK,
            ShotBeat.ESCALATION: rng.choice([SoundCue.HEARTBEAT, SoundCue.RUMBLE, SoundCue.FOOTSTEPS]),
            ShotBeat.TWIST: rng.choice([SoundCue.GASP_STING, SoundCue.IMPACT]),
            ShotBeat.ENDING: SoundCue.BELL,
        }
        lighting_by_beat = {
            ShotBeat.HOOK: LightingMood.GOLDEN_HOUR,
            ShotBeat.RULE: LightingMood.GOLDEN_HOUR,
            ShotBeat.SETUP: LightingMood.WARM_DAY,
            ShotBeat.ESCALATION: LightingMood.SUSPENSE,
            ShotBeat.TWIST: LightingMood.DRAMATIC,
            ShotBeat.ENDING: LightingMood.DREAMY,
        }
        words = tokenize_words(text)
        numeric = [word for word in words if word.lower() in NUMBER_WORDS]
        longest = sorted({word for word in words if len(word) >= 6}, key=lambda word: (-len(word), word))
        emphasized = list(dict.fromkeys(numeric + longest))[:2]
        dialogue: list[DialogueLine] = []
        if beat == ShotBeat.ENDING and len(actor_ids) > 1:
            dialogue.append(
                DialogueLine(actor_id=actor_ids[1], text="You were right all along.", delivery=Delivery.SAD)
            )
        description = (
            f"{beat.value.title()} beat at the {location.replace('_', ' ')}: "
            + ", ".join(f"{action.actor_id.replace('_', ' ')} {action.clip.value}s" for action in actions)
            + f". Visualizes: {text[:150]}"
        )[:300]
        return ShotDraft(
            beat=beat,
            description=description,
            location_id=location,
            narration=text,
            narration_delivery=Delivery.AFRAID if beat == ShotBeat.TWIST else Delivery.NEUTRAL,
            actions=actions,
            camera=CameraDraft(preset=preset, subject_actor_id=subject, secondary_actor_id=secondary),
            dialogue=dialogue,
            emphasized_words=emphasized,
            overlays=overlays,
            sound_cues=[SoundCueDraft(cue=cue_by_beat[beat], at_fraction=round(0.1 + 0.3 * rng.random(), 3))],
            lighting_mood=lighting_by_beat[beat] if index < count - 1 else LightingMood.DREAMY,
        )

    @staticmethod
    def _role_keywords(character: dict[str, Any]) -> list[str]:
        """Role phrases the narration uses instead of the character's name ("the child", "the mayor")."""
        description = str(character.get("description", "")).lower()
        for noun, phrases in ROLE_PHRASES.items():
            if noun in description:
                return phrases
        return []

    @staticmethod
    def _overlays(text: str, beat: ShotBeat, actor_ids: list[str], subject: str) -> list[OverlaySpec]:
        lowered = text.lower()
        overlays: list[OverlaySpec] = []
        for word, value in NUMBER_WORDS.items():
            if re.search(rf"\b{word}\b", lowered):
                overlays.append(
                    OverlaySpec(
                        kind=OverlayKind.FLOATING_NUMBER,
                        actor_id=subject,
                        text=str(value),
                        color="#ffd23f",
                        animation=OverlayAnimation.PULSE if value == 0 else OverlayAnimation.POP,
                    )
                )
                break
        if beat == ShotBeat.RULE and not overlays:
            overlays.append(OverlaySpec(kind=OverlayKind.RULE_GLOW, actor_id=subject, color="#7ee8fa"))
        if beat == ShotBeat.ENDING:
            overlays.append(OverlaySpec(kind=OverlayKind.SPARKLES, actor_id=actor_ids[0] if actor_ids else None))
        return overlays

    # -- critic --------------------------------------------------------------

    def _critic(self, prompt: str, rng: random.Random) -> CriticOutput:
        shot_ids = re.findall(r"\bshot_[0-9]{2}\b", extract_tagged(prompt, "shots") or "")
        issues = []
        if shot_ids:
            issues.append(
                {
                    "code": "pacing_note",
                    "severity": "info",
                    "message": "The middle escalation could hold one more beat on the protagonist's reaction.",
                    "shot_ids": [sorted(set(shot_ids))[len(set(shot_ids)) // 2]],
                    "field_path": "camera",
                    "suggestion": "Consider a reaction close-up.",
                }
            )
        return CriticOutput.model_validate(
            {
                "issues": issues,
                "scores": CriticScores(
                    coherence=round(8.0 + rng.random(), 1),
                    character_consistency=9.0,
                    visual_coverage=round(7.5 + rng.random(), 1),
                    ending_resolution=8.5,
                    hook_strength=round(8.0 + rng.random(), 1),
                    twist_strength=round(7.5 + rng.random(), 1),
                ).model_dump(),
                "passed": True,
                "summary": "Coherent story with a fair twist and an ending that aches.",
            }
        )

    # -- repair --------------------------------------------------------------

    def _repair(self, prompt: str, _rng: random.Random) -> RepairOutput:
        targets = json.loads(extract_tagged(prompt, "target_shots") or "{}")
        patches: list[ShotPatch] = []
        for shot_id, shot in sorted(targets.items()):
            camera = shot.get("camera", {})
            actor_ids = [action["actor_id"] for action in shot.get("actions", [])]
            current = camera.get("preset")
            preset = CameraPreset.REACTION_CLOSE_UP if current != "reaction_close_up" else CameraPreset.CLOSE_UP
            description = (shot.get("description", "") + " The reaction is shown in close detail.")[:300]
            patches.append(
                ShotPatch(
                    shot_id=shot_id,
                    description=description,
                    camera=CameraDraft(preset=preset, subject_actor_id=actor_ids[0] if actor_ids else None),
                )
            )
        return RepairOutput(shot_patches=patches, notes="Clarified the visuals of the flagged shots.")


ROLE_PHRASES: dict[str, list[str]] = {
    "honest child": ["the child"],
    "friend": ["the friend"],
    "bell keeper": ["bell keeper"],
    "mayor": ["the mayor"],
}
"""Description noun -> narration role phrases, so role-based narration still puts the right actors on screen."""

NUMBER_WORDS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "seven": 7,
    "twenty": 20,
    "forty": 40,
}
