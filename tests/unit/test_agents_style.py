"""Writing style: generic places, roles over names, optional echo and twist (STORYREVISOR.md), adapter prompts."""

from __future__ import annotations

from typing import Any

import pytest

from storyforge.agents.critic import CRITIC_MAX_TOKENS, build_critic_prompts
from storyforge.agents.director import (
    DIRECTOR_MAX_TOKENS,
    build_director_prompts,
    normalize_beats,
    run_director,
    twist_window_s,
)
from storyforge.agents.drafts import ActionDraft, CameraDraft, ShotBeat, ShotDraft, WriterOutput
from storyforge.agents.repair import REPAIR_MAX_TOKENS, build_repair_prompts
from storyforge.agents.storyteller import run_storyteller
from storyforge.agents.writer import (
    WRITER_MAX_TOKENS,
    build_writer_prompts,
    run_writer,
    story_problems,
    style_problems,
)
from storyforge.models import ProjectSpec, QualityIssue, RenderSettings, RepairRequest
from storyforge.models.enums import AnimationClip, CameraPreset, Expression, Severity
from storyforge.models.reports import ModelCallRecord
from storyforge.models.specs import DEFAULT_DURATION_S, MAX_DURATION_S, MIN_DURATION_S, StorySpec
from storyforge.pipeline.planner import build_scene
from storyforge.pipeline.validation import (
    MAX_NAME_MENTIONS,
    echo_shared_words,
    invented_place_names,
    last_line_echoes_first,
    name_mention_counts,
    validate_project,
)
from storyforge.providers.base import LLMProvider, StructuredResult
from storyforge.providers.fixture import FixtureProvider

PROMPT = "In this town, every lie appears as a number above your head"


@pytest.fixture(scope="module")
def story() -> StorySpec:
    return run_writer(FixtureProvider(), prompt=PROMPT, duration_s=DEFAULT_DURATION_S, seed=47)[0]


@pytest.fixture(scope="module")
def project(story: StorySpec) -> ProjectSpec:
    draft, _ = run_director(FixtureProvider(), story=story, duration_s=DEFAULT_DURATION_S, seed=47)
    scene = build_scene(story, draft, duration_s=DEFAULT_DURATION_S, seed=47)
    return ProjectSpec(
        job_id="job_style", prompt=PROMPT, seed=47, model="fixture", story=story, scene=scene, render=RenderSettings()
    )


def _writer_output(story: StorySpec, narration: str) -> WriterOutput:
    return WriterOutput(
        title=story.title,
        logline=story.logline,
        mood=story.mood,
        theme=story.theme,
        beats=story.beats,
        protagonist_id=story.protagonist_id,
        characters=list(story.characters),
        locations=list(story.locations),
        narration=narration,
    )


def _with_narration(project: ProjectSpec, index: int, narration: str) -> ProjectSpec:
    shots = list(project.scene.shots)
    shots[index] = shots[index].model_copy(update={"narration": narration})
    joined = " ".join(shot.narration for shot in shots if shot.narration.strip())
    return project.model_copy(
        update={
            "scene": project.scene.model_copy(update={"shots": shots}),
            "story": project.story.model_copy(update={"narration": joined}),
        }
    )


def _codes(project: ProjectSpec) -> dict[str, list[QualityIssue]]:
    found: dict[str, list[QualityIssue]] = {}
    for issue in validate_project(project).issues:
        found.setdefault(issue.code, []).append(issue)
    return found


# ---------------------------------------------------------------------------
# Deterministic heuristics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("In this town, every lie floats above your head.", []),
        ("She grew up near Millbrook River, where nobody lied.", ["Millbrook River"]),
        ("The girl walked down Elm Street at dusk.", ["Elm Street"]),
        ("Nobody in Millbrook ever slept.", ["Millbrook"]),
        ("In Ravenwood, the bells were silent.", ["Ravenwood"]),
        ("The River was cold. The School stood empty.", []),
        ("I knew it then. I always knew.", []),
        ("On Monday she went to the river.", []),
        ("Mira ran to Ivy. Later, Mayor Vex smiled at Mira.", []),
        ('"Run," she said. "Run to the bridge."', []),
        ("By dawn, the Night Market was gone.", ["Night Market"]),
    ],
)
def test_invented_place_names(story: StorySpec, text: str, expected: list[str]) -> None:
    characters = [*story.characters]
    names = {"Mira", "Ivy", "Mayor Vex"}
    assert names <= {character.name for character in characters}
    assert invented_place_names(text, characters) == expected


def test_name_mentions_only_count_capitalized_names(story: StorySpec) -> None:
    protagonist = story.character(story.protagonist_id)
    text = f"{protagonist.name} lied once. The child waited. {protagonist.name}'s number stayed. The mayor laughed."
    counts = name_mention_counts(text, story.characters)
    assert counts[protagonist.id] == 2
    mayor = next(character for character in story.characters if character.name.startswith("Mayor"))
    assert counts[mayor.id] == 0


def test_first_last_echo_heuristic() -> None:
    echoing = "Every lie leaves a number above your head. The town grew quiet. And still, every lie leaves a number."
    assert last_line_echoes_first(echoing)
    assert {"lie", "leave", "number"} <= echo_shared_words(echoing)
    assert not last_line_echoes_first("Every lie leaves a number above your head. The town grew quiet. She smiled.")
    assert last_line_echoes_first("One sentence only.")


# ---------------------------------------------------------------------------
# Validator and writer checks
# ---------------------------------------------------------------------------


def test_fixture_story_follows_the_style(story: StorySpec, project: ProjectSpec) -> None:
    assert not invented_place_names(story.narration, story.characters)
    assert max(name_mention_counts(story.narration, story.characters).values()) <= MAX_NAME_MENTIONS
    assert story.narration.startswith("In this ")
    codes = _codes(project)
    for code in ("invented_place_name", "name_overuse", "missing_echo", "twist_timing"):
        assert code not in codes, code
    assert validate_project(project).checks["narration_style"]


def test_validator_warns_about_invented_place_names(project: ProjectSpec) -> None:
    shot = project.scene.shots[3]
    broken = _with_narration(project, 3, shot.narration.rstrip(".") + " near Millbrook River.")
    issues = _codes(broken)["invented_place_name"]
    assert issues[0].severity == Severity.WARNING
    assert issues[0].shot_ids == [shot.id]
    assert "Millbrook River" in issues[0].message


def test_validator_warns_about_name_overuse_but_not_a_missing_echo(project: ProjectSpec) -> None:
    protagonist = project.story.character(project.story.protagonist_id)
    repeated = " ".join(f"{protagonist.name} waited." for _ in range(MAX_NAME_MENTIONS + 1))
    last = len(project.scene.shots) - 1
    broken = _with_narration(project, last, repeated)
    codes = _codes(broken)
    overuse = codes["name_overuse"][0]
    assert overuse.severity == Severity.WARNING and project.scene.shots[last].id in overuse.shot_ids
    # STORYREVISOR.md VIII: a mirrored ending is encouraged, not mandatory.
    assert not last_line_echoes_first(broken.story.narration)
    assert "missing_echo" not in codes


def test_adapter_does_not_police_the_storytellers_narration(story: StorySpec) -> None:
    clean = _writer_output(story, story.narration)
    assert style_problems(clean) == []
    # The adapter never rewrites the story: a closing line without an echo is not its problem.
    no_echo = story.narration.rsplit(". ", 1)[0] + ". The door stayed shut."
    problems, hard = story_problems(_writer_output(story, no_echo))
    assert not hard
    assert not any("echo" in problem for problem in problems)


def test_writer_flags_invented_location_names(story: StorySpec) -> None:
    location = story.locations[0].model_copy(update={"name": "The Millbrook Square"})
    output = _writer_output(story, story.narration).model_copy(update={"locations": [location, *story.locations[1:]]})
    assert any("Millbrook Square" in problem for problem in style_problems(output))


# ---------------------------------------------------------------------------
# Twist placement
# ---------------------------------------------------------------------------


def _beat_shot(beat: ShotBeat, words: int) -> ShotDraft:
    return ShotDraft(
        beat=beat,
        description="A quiet moment.",
        location_id="plaza",
        narration=" ".join(["word"] * words) + ".",
        actions=[ActionDraft(actor_id="mira", clip=AnimationClip.IDLE, expression=Expression.NEUTRAL)],
        camera=CameraDraft(preset=CameraPreset.STATIC_MEDIUM, subject_actor_id="mira"),
    )


def test_normalized_twist_lands_in_the_final_fifth() -> None:
    shots = [_beat_shot(ShotBeat.HOOK, 10)] + [_beat_shot(ShotBeat.ESCALATION, 10) for _ in range(28)]
    shots[15] = _beat_shot(ShotBeat.TWIST, 10)
    shots.append(_beat_shot(ShotBeat.ENDING, 10))
    fixed = normalize_beats(shots)
    beats = [shot.beat for shot in fixed]
    first_twist = beats.index(ShotBeat.TWIST)
    assert first_twist > 15
    assert len(fixed) - first_twist <= 0.2 * len(fixed) + 1
    assert beats[-1] == ShotBeat.ENDING


def test_twist_window_is_a_fifth_of_the_runtime() -> None:
    assert twist_window_s(120) == pytest.approx(24.0)
    assert twist_window_s(90) == pytest.approx(18.0)


def test_validator_twist_timing_uses_the_final_fifth(project: ProjectSpec) -> None:
    shots = list(project.scene.shots)
    early = len(shots) // 2
    shots[early] = shots[early].model_copy(update={"beat": ShotBeat.TWIST.value})
    early_project = project.model_copy(update={"scene": project.scene.model_copy(update={"shots": shots})})
    issues = _codes(early_project)["twist_timing"]
    assert "final 20%" in issues[0].message


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("duration", [MIN_DURATION_S, DEFAULT_DURATION_S, MAX_DURATION_S])
def test_adapter_prompt_carries_the_narration_and_drops_story_writing_rules(duration: float) -> None:
    draft, _ = run_storyteller(FixtureProvider(), prompt=PROMPT, duration_s=duration, seed=3)
    system_prompt, user_prompt = build_writer_prompts(prompt=PROMPT, duration_s=duration, mood=None, draft=draft)
    assert f"<narration>\n{draft.narration}\n</narration>" in user_prompt
    assert f"<title>\n{draft.title}\n</title>" in user_prompt
    for phrase in ("VERBATIM", "NOT to write", "Millbrook", "the child", '"none"', "Never invent a twist"):
        assert phrase in system_prompt, phrase
    # The old writer rules are gone: no mandatory twist, echo or sentence-length limit.
    for phrase in ("Nolan", "ECHOES THE FIRST", "12 words", "final 20%"):
        assert phrase not in system_prompt, phrase


def test_director_prompt_carries_tone_echo_and_compact_output(story: StorySpec) -> None:
    system_prompt, user_prompt = build_director_prompts(story, DEFAULT_DURATION_S)
    for phrase in ("eerie", "echo the opening shot", "optional, never required", "never invent", "compact"):
        assert phrase in system_prompt, phrase
    assert "final 20%" in system_prompt and '"climax"' in system_prompt
    assert "begin roughly 96 seconds" in user_prompt
    assert DIRECTOR_MAX_TOKENS >= 40000
    assert WRITER_MAX_TOKENS >= 12000 and CRITIC_MAX_TOKENS >= 16000 and REPAIR_MAX_TOKENS >= 12000


def test_critic_prompt_checks_twist_names_and_failure_modes(project: ProjectSpec) -> None:
    system_prompt, user_prompt = build_critic_prompts(project, validate_project(project))
    for phrase in (
        "weak_twist",
        "invented_place_name",
        "name_overuse",
        "tone_break",
        "weak_hook",
        "passive_protagonist",
        "random_events",
        "new_rule_at_climax",
        "unresolved_plot",
        "comforting_ending",
    ):
        assert phrase in system_prompt, phrase
    assert "ONLY when the story has a twist" in system_prompt
    assert "not a defect" in system_prompt
    assert '"twist_window"' in user_prompt and '"has_twist"' in user_prompt
    assert '"first_line"' in user_prompt and '"last_line"' in user_prompt
    assert '"start_s"' in user_prompt


class _ScriptedRepair(LLMProvider):
    name = "scripted"

    def __init__(self) -> None:
        super().__init__("scripted/model")

    def generate_structured(self, **kwargs: Any) -> StructuredResult:
        record = ModelCallRecord(stage="repair", provider=self.name, model=self.model)
        return StructuredResult(value=kwargs["output_model"].model_validate({}), call=record)

    def ping(self) -> ModelCallRecord:
        return ModelCallRecord(stage="ping", provider=self.name, model=self.model)


def test_repair_prompt_knows_style_fixes_and_story_prefixed_fields(project: ProjectSpec) -> None:
    twist_shots = [shot.id for shot in project.scene.shots if shot.beat == ShotBeat.TWIST.value]
    request = RepairRequest(
        iteration=1,
        source="critic",
        issues=[
            QualityIssue(
                code="weak_twist",
                severity=Severity.ERROR,
                message="The twist is predictable.",
                shot_ids=twist_shots,
                field_path="story.beats.twist",
            )
        ],
        target_shot_ids=twist_shots,
        story_fields=["story.beats.twist"],
    )
    system_prompt, user_prompt = build_repair_prompts(project, request, twist_shots)
    for phrase in ("weak_twist", "invented_place_name", "name_overuse", "unresolved_plot"):
        assert phrase in system_prompt, phrase
    assert "beats.twist" in system_prompt.split("story_patches may only touch these story fields:")[1].split("\n")[0]
    assert '"first_line"' in user_prompt
