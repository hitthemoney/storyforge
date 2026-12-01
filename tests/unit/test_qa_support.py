"""Shared builders for the QA tests: a tiny valid project and synthetic media made with FFmpeg lavfi.

This module contains no tests; it is imported by the other ``test_qa_*`` modules.
"""

from __future__ import annotations

import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

from storyforge.audio.base import ShotAudio
from storyforge.models.enums import (
    AnimationClip,
    BodyBuild,
    CameraPreset,
    CharacterRole,
    Expression,
    FaceStyle,
    HairStyle,
    LightingMood,
    LocationKind,
    Quality,
    StoryMood,
)
from storyforge.models.specs import (
    ActorActionSpec,
    AudioSpec,
    BodyProportions,
    CameraSpec,
    CaptionSegment,
    CaptionSpec,
    CharacterSpec,
    ClothingPalette,
    HairSpec,
    LocationSpec,
    MusicSpec,
    ProjectSpec,
    RenderSettings,
    SceneSpec,
    ShotSpec,
    StoryBeats,
    StorySpec,
)
from storyforge.renderers.base import ActorScreenBox, ShotRenderReport, ShotRenderResult

WIDTH = 180
HEIGHT = 320
FPS = 12
SHOT_COUNT = 14
SHOT_DURATION_S = 1.5
FINAL_SHOT_DURATION_S = 3.0
SPOKEN_DURATION_S = 0.8
LEAD_IN_S = 0.25
TOTAL_DURATION_S = SHOT_DURATION_S * (SHOT_COUNT - 1) + FINAL_SHOT_DURATION_S
SHIRT_COLOR = "#3a7bd5"
BOX = (0.3, 0.3, 0.7, 0.8)

FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"


def ffmpeg(*args: str) -> None:
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *args], check=True, capture_output=True)


def beat_for(sequence: int) -> str:
    if sequence == 1:
        return "hook"
    if sequence == 2:
        return "rule"
    if sequence == SHOT_COUNT:
        return "ending"
    if sequence == SHOT_COUNT - 1:
        return "twist"
    return "escalation"


def narration_for(sequence: int) -> str:
    return f"Mira counts number {sequence} today."


def build_characters() -> list[CharacterSpec]:
    mira = CharacterSpec(
        id="mira",
        name="Mira",
        role=CharacterRole.PROTAGONIST,
        description="A quiet child with a steady number.",
        proportions=BodyProportions(build=BodyBuild.CHILD),
        skin_color="#c68642",
        clothing=ClothingPalette(shirt=SHIRT_COLOR, pants="#2d2d44", shoes="#111111"),
        hair=HairSpec(style=HairStyle.BOB, color="#3b2314"),
        face_style=FaceStyle.ROUND_EYES,
    )
    theo = CharacterSpec(
        id="theo",
        name="Theo",
        role=CharacterRole.SUPPORTING,
        description="The baker who lies a lot.",
        proportions=BodyProportions(build=BodyBuild.ADULT),
        skin_color="#f1c27d",
        clothing=ClothingPalette(shirt="#d64545", pants="#333333", shoes="#222222"),
        hair=HairSpec(style=HairStyle.SHORT, color="#111111"),
        face_style=FaceStyle.BEARDED,
    )
    return [mira, theo]


def build_shot(
    sequence: int,
    *,
    clip: AnimationClip = AnimationClip.WAVE,
    preset: CameraPreset = CameraPreset.SLOW_PUSH_IN,
    lighting: LightingMood = LightingMood.WARM_DAY,
) -> ShotSpec:
    duration = FINAL_SHOT_DURATION_S if sequence == SHOT_COUNT else SHOT_DURATION_S
    narration = narration_for(sequence)
    return ShotSpec(
        id=f"shot_{sequence:02d}",
        sequence=sequence,
        beat=beat_for(sequence),
        description=f"Mira in the plaza, moment {sequence}.",
        duration_s=duration,
        location_id="plaza",
        actor_ids=["mira"],
        actions=[ActorActionSpec(actor_id="mira", clip=clip, expression=Expression.NEUTRAL)],
        camera=CameraSpec(preset=preset, subject_actor_id="mira"),
        narration=narration,
        captions=CaptionSpec(
            segments=[
                CaptionSegment(text=narration, start_s=LEAD_IN_S, end_s=LEAD_IN_S + SPOKEN_DURATION_S),
            ]
        ),
        lighting_mood=lighting,
    )


def build_project(shots: list[ShotSpec] | None = None) -> ProjectSpec:
    shot_list = shots or [build_shot(sequence) for sequence in range(1, SHOT_COUNT + 1)]
    story = StorySpec(
        title="The Steady Number",
        premise="Every lie appears as a number above your head.",
        logline="A child whose number never changes.",
        mood=StoryMood.MYSTERIOUS,
        theme="honesty",
        beats=StoryBeats(
            hook="Numbers float over every head.",
            rule="Each lie adds one.",
            setup="Mira's number stays at zero.",
            escalation=["The town grows suspicious.", "Theo's number explodes."],
            twist="Mira has never been asked a question.",
            ending="Theo asks her one, and she smiles.",
        ),
        protagonist_id="mira",
        characters=build_characters(),
        locations=[
            LocationSpec(id="plaza", kind=LocationKind.TOWN_PLAZA, name="Plaza", description="The town plaza."),
        ],
        narration=" ".join(shot.narration for shot in shot_list),
        target_duration_s=120,
    )
    render = RenderSettings(quality=Quality.PREVIEW, width=WIDTH, height=HEIGHT, fps=FPS, samples=1, renderer="stub")
    return ProjectSpec(
        job_id="qa_test_job",
        prompt="Every lie appears as a number above your head.",
        seed=42,
        model="fixture/deterministic",
        story=story,
        scene=SceneSpec(shots=shot_list, audio=AudioSpec(music=MusicSpec(mood=StoryMood.MYSTERIOUS))),
        render=render,
    )


def write_wav(path: Path, duration_s: float, sample_rate: int = 16000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame_count = int(duration_s * sample_rate)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(b"\x10\x00" * frame_count)


def ass_time(seconds: float) -> str:
    centiseconds = round(seconds * 100)
    hours, remainder = divmod(centiseconds, 360000)
    minutes, remainder = divmod(remainder, 6000)
    secs, cents = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cents:02d}"


def write_ass(path: Path, project: ProjectSpec, *, y_position: float = 215.0) -> None:
    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {WIDTH}",
        f"PlayResY: {HEIGHT}",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding",
        "Style: Caption,Arial,8,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,1,0,5,10,10,10,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    cursor = 0.0
    for shot in project.scene.shots:
        for segment in shot.captions.segments:
            start = ass_time(cursor + segment.start_s)
            end = ass_time(cursor + segment.end_s)
            lines.append(f"Dialogue: 0,{start},{end},Caption,,0,0,0,,{{\\pos(85,{y_position:.0f})}}{segment.text}")
        cursor += shot.duration_s
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_final_video(
    path: Path,
    *,
    duration_s: float = TOTAL_DURATION_S,
    width: int = WIDTH,
    height: int = HEIGHT,
    video_filters: list[str] | None = None,
    audio_filters: list[str] | None = None,
) -> None:
    """A moving testsrc2 picture with a continuous tone, fade-in and closing fade-out."""
    fade_out_start = duration_s - 0.9
    vf = [*(video_filters or []), "fade=t=in:st=0:d=0.25", f"fade=t=out:st={fade_out_start:.3f}:d=0.9"]
    af = [*(audio_filters or []), f"afade=t=out:st={fade_out_start:.3f}:d=0.9"]
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=s={width}x{height}:r={FPS}:d={duration_s}",
        "-f",
        "lavfi",
        "-i",
        f"sine=f=220:r=48000:d={duration_s}",
        "-vf",
        ",".join(vf),
        "-af",
        ",".join(af),
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(path),
    )


def write_keyframe(path: Path, *, shirt_color: str = SHIRT_COLOR, background: str = "0x707070") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = int(BOX[0] * WIDTH) + 6
    y = int(BOX[1] * HEIGHT) + 8
    box_color = "0x" + shirt_color.lstrip("#")
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        f"color=c={background}:s={WIDTH}x{HEIGHT}:d=1",
        "-vf",
        f"drawbox=x={x}:y={y}:w=60:h=150:color={box_color}:t=fill",
        "-frames:v",
        "1",
        str(path),
    )


@dataclass
class QAFixture:
    run_dir: Path
    project: ProjectSpec
    shot_results: dict[str, ShotRenderResult]
    shot_audio: dict[str, ShotAudio]


def build_run(run_dir: Path, project: ProjectSpec | None = None, *, write_final: bool = True) -> QAFixture:
    """Create a complete synthetic run directory that passes every QA check."""
    project = project or build_project()
    shots_dir = run_dir / "shots"
    shots_dir.mkdir(parents=True, exist_ok=True)
    short_clip = shots_dir / "clip_short.mp4"
    long_clip = shots_dir / "clip_long.mp4"
    for clip_path, duration in ((short_clip, SHOT_DURATION_S), (long_clip, FINAL_SHOT_DURATION_S)):
        ffmpeg(
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=s={WIDTH}x{HEIGHT}:r={FPS}:d={duration}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(clip_path),
        )
    keyframe = run_dir / "frames" / "shared" / "frame_0000.png"
    write_keyframe(keyframe)
    characters = project.characters_by_id()
    shot_results: dict[str, ShotRenderResult] = {}
    shot_audio: dict[str, ShotAudio] = {}
    for shot in project.scene.shots:
        clip = long_clip if shot.duration_s > SHOT_DURATION_S else short_clip
        report_path = shots_dir / f"{shot.id}.report.json"
        colors = {
            actor_id: {
                "skin": characters[actor_id].skin_color,
                "shirt": characters[actor_id].clothing.shirt,
                "pants": characters[actor_id].clothing.pants,
                "hair": characters[actor_id].hair.color,
            }
            for actor_id in shot.actor_ids
        }
        report = ShotRenderReport(
            shot_id=shot.id,
            renderer="stub",
            renderer_version="test",
            frame_count=round(shot.duration_s * FPS),
            fps=FPS,
            width=WIDTH,
            height=HEIGHT,
            render_time_s=0.1,
            actor_boxes=[
                ActorScreenBox(actor_id=actor_id, frame=0, x_min=BOX[0], y_min=BOX[1], x_max=BOX[2], y_max=BOX[3])
                for actor_id in shot.actor_ids
            ],
            character_colors=colors,
            keyframes=[str(keyframe)],
        )
        report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        shot_results[shot.id] = ShotRenderResult(
            shot_id=shot.id,
            video_path=str(clip),
            report_path=str(report_path),
            frame_count=round(shot.duration_s * FPS),
            duration_s=shot.duration_s,
            render_time_s=0.1,
            cache_key="test",
            keyframes=[str(keyframe)],
        )
        wav = run_dir / "audio" / "narration" / f"{shot.id}.wav"
        write_wav(wav, SPOKEN_DURATION_S)
        shot_audio[shot.id] = ShotAudio(
            shot_id=shot.id,
            path=str(wav),
            duration_s=SPOKEN_DURATION_S,
            provider="fixture",
        )
    write_ass(run_dir / "captions.ass", project)
    if write_final:
        write_final_video(run_dir / "final.mp4", duration_s=project.scene.total_duration())
        shutil.copyfile(run_dir / "final.mp4", run_dir / "preview.mp4")
    return QAFixture(run_dir=run_dir, project=project, shot_results=shot_results, shot_audio=shot_audio)
