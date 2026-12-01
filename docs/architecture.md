# StoryForge architecture

The CLI and the web API share one orchestrator, `storyforge/pipeline/runner.py`. The language model only ever
returns structured data validated by Pydantic. Deterministic Python code then turns that data into transforms,
cameras, Blender scenes, audio and video.

## Pipeline

```mermaid
flowchart TD
    P[prompt] --> ST[storyteller<br/>Hopscotch, STORYREVISOR.md]
    ST --> SC[story checks<br/>deterministic] --> SE[story editor<br/>Hopscotch]
    SE -->|revise or check error, max 2 rewrites| ST
    SE -->|pass, or best round| W[writer / adapter<br/>Hopscotch, narration kept verbatim]
    W -->|StorySpec| D[director agent<br/>Hopscotch]
    D -->|StoryboardDraft| PL[deterministic planner<br/>blocking + camera planner]
    PL -->|SceneSpec / ProjectSpec| V[validator<br/>deterministic]
    V --> C[continuity critic<br/>Hopscotch]
    C -->|blocking issues| R[repair agent<br/>Hopscotch, max 2 iterations]
    R --> V
    C -->|ok| PLAN[plan: spec.json, storyboard.json, script.txt]
    PLAN --> N[narration TTS per shot]
    N --> RT[retime shots to real audio + word-timed captions]
    RT --> RE[Blender render per shot<br/>cached, parallel]
    RE --> MU[music] --> SF[sfx] --> CA[captions.ass]
    CA --> CO[FFmpeg mix + concat + caption burn<br/>final.mp4, preview.mp4]
    CO --> QA[automated QA]
    QA -->|repairable failures| QR[QA repair: deterministic fix or repair agent<br/>max 2 cycles]
    QR --> N
    QA -->|pass or cycles exhausted| F[finalize: manifest.json, metrics.json]
```

Stage names, from `storyforge.events.PIPELINE_STAGES`, in order: `setup`, `storyteller`, `writer`, `director`,
`critic`, `repair`, `plan`, `narration`, `render`, `music`, `sfx`, `captions`, `compose`, `qa`, `qa_repair`, `finalize`.

The `setup` stage enforces production guards. Outside the test suite (`STORYFORGE_TESTING=1`), StoryForge refuses
the fixture LLM provider, the stub renderer and fixture TTS. A Hopscotch failure fails the run; there is no
silent fallback.

## Story generation (`storyforge/agents/storyteller.py`)

[STORYREVISOR.md](../STORYREVISOR.md) governs story generation. Where it conflicts with the story rules in
REVISE.md or REVISE2.md, it wins. The REVISE2 darkness rules stay in force (see the tone policy below).

The `storyteller` stage is the first model call. `STORYTELLER_SYSTEM_V1` carries the directive's sections I-XIII
almost word for word. Only section XII (the output contract) is adapted, to ask for JSON, and a short block of
studio production notes is added: generic places, few names, digits for a visible number, and the word band from
the user message. `STORYTELLER_USER_V1` passes the premise, the duration-scaled word band, the mood instruction
(`mood_contract`, as in `tone.py`) and, on a rewrite, a `<rewrite>` block with the previous draft and every
finding. The output model, `StorytellerOutput`, has these fields:

- `development`: internal notes. `concepts` (5 or more), `selected`, `ending_design`, `causal_chain`, `critique`
  and `revisions`.
- `title`, `mood`, `narration` (continuous prose with no shots, camera or delivery tags) and `word_count`.

The development notes are persisted in `state/storyteller.json` with every round. They are never narrated, captioned
or rendered.

**Narrative critique loop** (STORYREVISOR Phase 6/7). After each draft, `story_checks` runs deterministic checks:

| Severity | Code | Rule |
|---|---|---|
| error | `missing_in_this_opening` | The narration does not start with exactly `In this ` (case-sensitive) |
| error | `in_this_fragment` | The first sentence is a standalone `In this:` fragment, or shorter than 4 words |
| error | `word_count` | Outside `word_target_range(duration)`: `round(d*280/120)`-`round(d*360/120)` |
| error | `empty_retention_phrase` | "But what happened next was even worse", "Little did they know", "Everything was about to change", "Nothing could prepare them for what came next" (case- and punctuation-tolerant) |
| error | `predictable_final_line` | In the last two sentences: "never seen again", "the nightmare had only begun", "some say the screams can still be heard", "realized he/she/they was/were already dead", "the real monster was ..." |
| error | `comforting_ending` | `tone.uplifting_phrases` in the last two sentences, unless the user chose an uplifting mood |
| warning | `familiar_trope` | STORYREVISOR I.3 markers: future-self call, dead all along, moving reflection, 3:00 AM, a voice saying a name, an impossible old photograph, simulation/dream reveal, narrator was the monster, time loop |
| warning | `generic_hook_adjective` | creepy, terrifying, strange or mysterious in the first sentence |
| warning | `invented_place_name`, `name_overuse` | Invented proper place names; one character name used more than 3 times |

One `story_editor` call (`STORY_EDITOR_SYSTEM_V1`/`STORY_EDITOR_USER_V1`, output `StoryEditorOutput`) then reads
the narration and the deterministic findings. It returns `verdict` (`pass`/`revise`) and issues keyed to
`StoryCheck`: `hook_strength`, `familiar_trope`, `protagonist_agency`, `slow_start`, `repetition`, `causal_gaps`,
`rule_consistency`, `unfair_withholding`, `obvious_twist`, `impossible_twist`, `ending_earned`, `plot_holes`,
`padding`, `comforting_ending`, `clarity` and `memorability`. A `pass` that carries an error-severity issue counts
as `revise`.

A `revise` verdict or any deterministic error triggers a rewrite. There are at most `MAX_REWRITE_ROUNDS = 2`
rewrites, so at most 3 storyteller calls and 3 editor calls. The kept round is the one with no opening (hard)
error first, then the fewest deterministic errors, then an editor pass, then the fewest editor errors, then the
latest round. If no round has a valid "In this" opening, the run fails. Any other remaining error, such as a word
count just outside the band, becomes a run warning; QA checks runtime again, and a duration mismatch there is only
a warning.

The stage records `StoryStageSummary` in `manifest.json` (`story`): `storyteller_rounds`, `rewrite_rounds`,
`selected_round`, `editor_verdicts`, `final_word_count`, `accepted`, `remaining_errors`, `warnings` and
`has_twist`. `metrics.json` carries `storyteller_rounds`, `story_editor_verdicts`, `story_word_count` and
`story_has_twist`. Storyteller and editor calls are included in `model_calls`, token totals and the cost estimate.

## The Hopscotch agents after the storyteller (`storyforge/agents/`)

Each agent builds a versioned prompt (`prompts.py`, `PROMPT_VERSION = "v1"`; template hashes go into the
manifest) and asks `LLMProvider.generate_structured` for one of the compact LLM-facing models in `drafts.py`.
After the model answers, deterministic code checks the result. A problem that can be retried is fed back to the
model as a correction block.

| Agent | Output | What is validated or enforced |
|---|---|---|
| **Writer / adapter** (`writer.py`) | `WriterOutput` -> `StorySpec` | Gets the storyteller's title, mood and `<narration>`, and returns structured data without rewriting the story. The narration must keep a normalized-token similarity of at least `MIN_NARRATION_FIDELITY = 0.97` to the storyteller's and still start with "In this". Only minimal camera edits are allowed, such as writing the rule's number as digits. Otherwise the adapter gets one corrective retry, and then the storyteller narration is forced into the output. The title and mood come from the storyteller. `protagonist_id` exists and has role `protagonist`. Character and location ids are unique. Location names contain no invented proper nouns. Shirt colors are distinct (they are hue-rotated if too close), and no two appearances are identical. Beats: hook, rule, setup, 2-5 escalations, twist (`"none"` or empty when the story has none), ending |
| **Director** (`director.py`) | `StoryboardDraft` | Shot count within `shot_target_range(duration)` (roughly one shot per 3-3.5 s, so 34-40 for 120 s; shots are merged or split as needed; at most 12 spoken words per shot). The shots' narration joined together must equal the story narration exactly (drifted slices are re-aligned; similarity below 0.9 triggers a retry). Unknown character or location ids are fixed or retried. Beat order is hook, rule, setup/escalation, then `twist` (story with a twist) or `climax` (no twist) for the final 20% of the runtime, then ending. `climax` ranks with `twist`. Per-shot word cap: long sentences are cut at clause boundaries, and `limit_shot_words` splits, merges or spreads narration so that no shot exceeds `MAX_NARRATION_WORDS_PER_SHOT`. Overlays then go through a deterministic per-character ledger (`pipeline/overlay_ledger.py`): a number changes only through an on-screen `count_up`/`glitch`, a `count_up` starts at the value last shown, counts move only in the rule's direction, numbers the narration states win (including both ends of "her 11 became 12" / "from 3 to 9", a number that "flickers" or "appears" read as the value after a change, and possessives: "the old man's 11" goes to the character whose role-style id or description names him, while "a baker's 3" for someone outside the cast is ignored), and a protagonist number the story calls fixed stays fixed until the twist; when a twist shot shows that exact number above another character, it is removed from the protagonist in later shots. Rule shots demonstrate the mechanic with a free-floating count unless the narration names who lies. The ledger also runs over the shots a repair patched. A thinning pass keeps numbers only on shots where they matter (rule, narration about the number, change events, twist, ending), at most about 55% of shots. A value stated after one the earlier narration already stated ("A 13 flickered" ... "The 14 glowed") is the end of a change, not a correction of the earlier shot. After TTS, `align_change_timing` sets an overlay's hidden `change_at` so a `count_up`/`glitch` shows its end value by the time a caption naming that value appears (the renderer moves its last swap there). The validator reports leftovers as `overlay_value_inconsistent` and `overlay_overuse` |
| **Critic** (`critic.py`) | `CriticOutput` -> `QualityReport(source="critic")` | Reads the full storyboard plus the validator report. Checks plot coherence, character consistency (including who carries the rule overlay), visual coverage of every narrated line, ending resolution and hook strength. It also reports the STORYREVISOR failure modes `passive_protagonist`, `random_events`, `new_rule_at_climax` and `unresolved_plot`, and gratuitous names as `name_overuse`. `weak_twist` applies only when `beats.twist` describes a twist; twist-only codes on a story without a twist, and `missing_echo`, are downgraded to `info`. Scores are 0-10, and a score below 6 fails that check. Only `error`/`critical` issues block |
| **Repair** (`repair.py`) | `RepairOutput` (`ShotPatch`, `StoryFieldPatch`) | Receives a `RepairRequest` naming the target shots and allowed story fields. Patches are applied field by field. Only the targets are re-planned. Every other shot is verified unchanged with `stable_hash`, and an integrity error is raised otherwise. Narration patches are rejected (the original shot narration is kept, other fields still apply) when the joined narration would lose the "In this" opening or gain a storyteller check error it did not have (banned phrases, stock final lines, a comforting ending, the word band) |

The critic/repair loop runs at most `MAX_CRITIC_REPAIR_ITERATIONS = 2` times. Issues that remain afterwards are
reported as warnings.

**Tone policy** (`storyforge/tone.py`, REVISE2.md). Stories are dark by default: tragedy, dread, loss or moral
horror, with an ending that leaves a chill or an ache. No redemption arc, comforting resolution or lesson.

- Without `--mood`, the storyteller may pick only `AUTO_MOODS` (`eerie`, `tense`, `melancholy`, `mysterious`,
  `ominous`), and `eerie` is the default. If the storyteller still returns `heartwarming`, `whimsical` or
  `triumphant`, `resolve_story_mood` changes it to `eerie` and logs the change. The one exception is a premise that plainly asks
  for warmth ("heartwarming", "wholesome", "happy ending", ...).
- The uplifting moods are `EXPLICIT_ONLY_MOODS`. They are used when the user picks one (`--mood` or the web
  picker's "Explicit only" group). Even then the storyteller prompt requires tragedy, a paradox or an uncanny loop.
- The director's music mood cannot be uplifting under a dark story. `normalize_storyboard` replaces it with the
  story mood. The story JSON carries `mood_lighting` (lighting guidance from `MOOD_LIGHTING`).
- The critic reads `tone_contract` and reports these as errors, which trigger repair:
  - `comforting_ending`
  - `softened_twist`
  - `redemptive_arc`
  - `missing_tragedy`, only for an explicitly requested uplifting mood

  The repair prompt has a fix recipe for each one. `critic_issue_to_quality` raises these codes (`DARKNESS_CODES`
  in `tone.py`) to `error` when the model reports them as `info` or `warning`, so they always block.
- The validator adds an `uplifting_ending` **warning** (never blocking). It is a keyword heuristic on the last two
  narration sentences ("smiled", "hope", "finally free", "happily", "love wins", "everything was okay", ...;
  negated uses such as "no hope" are ignored), and it is skipped for uplifting moods.
- `ominous` has its own music profile: slow, sparse, low dark pads, phrygian/diminished movement (the `phrygian`
  scale is accepted). Its lighting leans `night`/`dramatic`/`suspense`.

### Hopscotch provider (`providers/hopscotch.py`)

The provider calls Hopscotch through the OpenAI Python SDK with `base_url` set to Hopscotch.

- **Response format.** It sends `response_format: json_schema` with an inlined schema generated from the Pydantic
  model, because Hopscotch rejects `json_object`.
- **Invalid output.** Output that fails validation is retried up to twice, with the exact validation errors fed
  back to the model.
- **Transport failures.** HTTP 408/409/425/429/5xx responses, timeouts and connection errors are retried with
  exponential backoff and jitter.
- **Usage tracking.** Token usage and cost estimates are recorded in a `ModelCallRecord`.

`FixtureProvider` produces deterministic offline output for tests.

`ClaudeCliProvider` (`providers/claude_cli.py`, name `claude_cli`, `production = False`) is a **test-only**
backend for when Hopscotch is unavailable. It runs the local Claude Code CLI as a subprocess, built from an argv
list and never through a shell: `claude -p --output-format json --json-schema <schema> --tools "" --safe-mode ...`.
The user prompt goes in on stdin. The structured object is read from the envelope's `structured_output` field and
validated with Pydantic, with the same bounded validation retries. Tokens and the CLI-reported cost go into the
`ModelCallRecord`. It is returned only for an explicit `STORYFORGE_LLM_PROVIDER=claude_cli` and is never a
fallback. The setup stage prints a TEST-ONLY warning, and the manifest and metrics record `production_run: false`.
Acceptance runs must use Hopscotch.

## Deterministic planner (`pipeline/planner.py`, `pipeline/camera_planner.py`)

`build_scene(story, draft, duration_s, seed)` is a pure function: the same inputs produce the same `stable_hash`.

- **Blocking.** The director picks coarse `StagePosition` slots (`left`, `center`, `background_right`, and so on)
  and `Facing` values. `models/blocking.py` maps them to world coordinates inside the acting area
  (|x| <= 3.2, -2.0 <= y <= 2.6). The planner adds jitter seeded by `(seed, shot_id, actor_id)`, nudges actors
  apart and computes walk targets for locomotion clips.
- **Cameras.** `plan_camera` gives each of the 12 presets a geometric construction for a 9:16 frame with vertical
  sensor fit:
  - Heads sit 30-45% from the top of the frame, or about 54% when an overlay must fit above them.
  - Floating overlays (numbers, text, icons, halos) keep their top at least 17% below the frame top on every
    frame of the move: the glyph height includes the outline shell, pop/pulse overshoot and the `rise` drift,
    and `ensure_overlay_clearance` samples the whole camera path (dolly, orbit arc, static micro-dolly), pulling
    both cameras back by the same factor until it fits. Close-ups frame head and shoulders with clear headroom.
  - Subjects stay inside the central 70% of the frame width.
  - Nothing important goes in the bottom 22%, which is left for captions and social UI.
  - Close framings lengthen the lens instead of moving close enough to distort.
  - The subject stays visible. After the preset's construction, `_search_clear_view` swings the whole move
    around the vertical axis through the subject (7.5 degree steps, up to 90 degrees). This keeps the subject's
    framing and headroom exactly, and scores each candidate on four things:
    - Face angle. Close-up, reaction, push-in, fast reveal, pull-back and low-angle shots aim for 25 degrees or
      less between the subject's facing and the camera, and never more than 70.
    - Foreground occlusion. A non-subject actor nearer than the subject may cover at most 25% of the frame
      width (36% for the over-the-shoulder foreground band) and never the subject's face. Actors whose clip
      holds arms or knees out in front (sit, stand, point, reach, hug) also get a forward box about 0.3 of
      their height along their facing, so a neighbour rising from a seat cannot swing an arm across the face.
    - Set side. Cameras stay on the dressed -Y side, within about 65-85 degrees.
    - Overlay headroom. Each candidate is re-checked against the 17% top margin.
  - `plan_shot_camera` turns a static face-preset subject that no camera can see face-on (`facing: away`) to a
    three-quarter view toward the camera, and the planner writes the turned transform back into the action.
  - Interior sets keep the camera inside the walls. `confine_to_interior` first swings the camera around its
    target (same distance and lens), then tries the swing raised by 12-24 degrees. Only after that does it slide
    toward the target with a wider lens. Every position it picks must have a clear line of sight: no actor
    between the camera and the subject.
- **Provisional captions** come from narration chunking. Durations are estimated from word counts and rounded to
  whole frames.

## Models and validation

Strict Pydantic models (`extra="forbid"`, validated assignment) live in `storyforge/models/`:

- `specs.py`: `ProjectSpec`, `StorySpec`, `StoryBeats`, `CharacterSpec`, `LocationSpec`, `SceneSpec`, `ShotSpec`,
  `ActorActionSpec`, `CameraSpec`, `CameraTransform`, `OverlaySpec`, `DialogueLine`, `CaptionSpec`,
  `CaptionSegment`, `SoundCueSpec`, `AudioSpec`, `MusicSpec`, `RenderSettings`
- `reports.py`: `QualityIssue`, `QualityReport`, `RepairRequest`, `RepairResult`, `ModelCallRecord`,
  `StageRecord`, `AssetRecord`, `RunManifest`, `RunMetrics`
- `enums.py`: closed vocabularies for 8 location kinds, 21 animation clips, 12 camera presets, expressions, hair
  styles, accessories, lighting moods, overlays and 15 sound cues

Hard limits:

| Limit | Value |
|---|---|
| Duration | 90-150 s (default 120 s) |
| Shots | 14-48, each 1.5-8.0 s |
| Cast | 5 or fewer |
| Actors per shot | 4 or fewer |
| Locations | 5 or fewer |
| Caption segment | 8 or fewer words, 48 or fewer characters |
| Transform and camera ranges | Bounded |
| Ids | Pattern-checked |

`pipeline/validation.py::validate_project` runs without a model and returns `QualityReport(source="validator")`
with stable issue codes. It covers:

- runtime (85-125% of target)
- shot count
- min/max shot duration
- timeline continuity and sound-cue timing
- cast size and character consistency (no redefinition, no identical looks, protagonist share of 30% or more)
- references
- supported values and assets
- transform ranges and camera transforms
- caption length and timing
- narration word count and coverage. `word_count` is an error but not repairable: the storyteller stage owns the
  band, so the storyboard repair agent never lengthens or shortens the reviewed narration. A narration that does not
  start with "In this" is reported as the warning `missing_in_this_opening` (only a hand-written `--from-spec`
  project can reach that state)
- story completeness: required beats (hook, rule, escalation, ending) in order, hook within 2 s, rule visualized,
  non-silent ending. A twist is optional. When one exists, `twist_timing` warns if it starts outside the final 20%
  of the runtime. A last line that does not echo the first is not flagged; a deliberate echo of the opening is
  exempt from `repeated_narration_line`

## TTS before render (sync by construction)

The `narration` stage synthesizes every shot's narration and dialogue before anything is rendered.
`retime_scene` then sets each shot's duration from the measured audio, so audio and video stay in sync by
construction:

- **Each shot** gets `spoken + 0.1 s lead-in + 0.2 s tail`, at least 1.5 s (REVISE2 tight pace).
- **The last shot** holds an extra 1.6 s and may run to 8 s; other shots aim to cut by 6 s, and one whose measured
  speech needs longer stretches (up to 8 s) instead of cutting the line.
- **Padding** is spread toward the target runtime (non-final shots never padded past 6 s). Padding only ever grows shots; nothing is compressed or
  truncated to hit the target, and the final hold is never shortened.
- **Rounding.** Durations are rounded to whole frames. Sound cues and caption times scale with their shot.

**Natural pace.** Narration is synthesized once and plays at its natural pace; it is never sped up to chase the
requested duration. Completing the script matters more than hitting the target exactly, so the final runtime may
drift from `--duration`. QA only warns about a target mismatch and fails only when the final video is shorter than
90 s or longer than 150 s.

Word timings (from ElevenLabs alignment or silence-gap alignment) drive the captions. All modules share these
timing constants through `storyforge/timing.py`.

## Blender renderer

`VoxelBlenderRenderer` (`renderers/voxel_blender.py`) renders each shot as follows:

1. Writes a self-contained `ShotRenderJob` JSON (shot, its characters, location, settings, seed, mood, final-shot
   flag).
2. Fills in any missing transforms or cameras deterministically.
3. Launches Blender with an argv list:
   `blender --background --factory-startup --python renderer/scripts/render_project.py -- --job <json>`.
   Venv `PYTHON*` variables are stripped from the environment.
4. Parses `SF_PROGRESS done total` and `SF_ERROR` lines from Blender's output.
5. Encodes the PNG frames to a video-only H.264 MP4 with the exact frame count.
6. Keeps three keyframes and writes the render report and cache stamp.

### Render modes (`RenderSettings`)

`width`/`height`/`fps` describe the output (`final.mp4`); `render_width`/`render_height`/`render_fps` describe
what Blender renders (`None` = native).

| Mode | Blender renders | Output | Samples | Flags |
|---|---|---|---|---|
| final, default (fast) | 720x1280, 24 fps | 1080x1920, 24 fps | 16 | |
| final, half frame rate | 720x1280, 12 fps | 1080x1920, 24 fps | 16 | `--half-fps` |
| final, old full quality | 1080x1920, 24 fps | 1080x1920, 24 fps | 32 | `--native-res --samples 32` |
| preview | 720x1280, 24 fps | 720x1280, 24 fps | 12, no blur | `--quality preview` |

- **Timing on the 24 fps timeline.** The Blender scene always runs at the output fps, so animation, camera moves,
  overlays and sound-cue timing are keyed in output frames and do not change between modes. With `--half-fps` (12 rendered fps)
  Blender renders every second frame (`scene.frame_step = 2`): `ceil(round(duration * 24) / 2)` frames, renamed
  consecutively.
- **Shot clips are stored at the render resolution and the output fps.** The adapter encodes them with
  `fps=24:round=down`, which shows rendered frame `k // 2` at output frame `k` (pure duplication, no
  interpolation). Every clip therefore has exactly `round(duration * 24)` frames, so concatenation, A/V sync and
  the per-shot QA frame-count check work the same in every mode. QA expects shot clips at the render resolution.
- **Upscale once, before captions.** `compose_final` scales the concatenated video to the output size with lanczos
  and then applies the `ass` filter, so captions are rasterized at 1080x1920.
- **Recorded.** `manifest.json` and `metrics.json` record `render_resolution`, `output_resolution`, `upscale`,
  `rendered_fps`, `output_fps`, `samples` and `motion_blur`; `metrics.json` also records `rendered_frames` and
  `seconds_per_rendered_frame` (fresh renders only).
- **Measured** (M1 Max, lie_numbers `shot_19`, slow push-in with a floating number, 5.25 s = 126 output frames,
  wall time including Blender start-up and encoding): 720p / 16 samples / `--half-fps` 29.8 s (63 rendered frames,
  0.47 s per rendered frame); `--native-res --samples 32` 178.0 s (126 frames, 1.41 s per frame). The default
  (720p, 16 samples, all 24 fps) renders twice the frames of the half-fps run at about the same cost per frame.

Shots render in a thread pool (`STORYFORGE_PARALLEL_SHOTS`, default 2), with 2 attempts per shot. The run fails
unless every shot renders.

`renderer/scripts/sf_blender/` holds the Blender-side modules. They use only the standard library, `bpy` and
`mathutils`, and import no assets.

| Module | Responsibility |
|---|---|
| `characters.py` | Blocky humanoids from beveled boxes with a hierarchical rig. Separate eyes, brows and mouth pieces, expressions, blinks, several hair styles, clothing layers, accessories |
| `animation.py` | 21 keyframed clips as continuous pose functions plus secondary motion (breathing, sway). A ground solver keeps feet planted |
| `environments.py` | Classroom, bedroom, town street, forest, town plaza, store, hospital and custom room. The acting area stays clear of props. Interiors extend into a "hall" so reverse angles never show a void |
| `props.py` | Doors, desks, chairs, beds, trees, signs, streetlights, shelves, counters and more, merged into a few meshes (`VoxelBatch`) |
| `overlays.py` | Diegetic 3D overlays: billboarded extruded emissive text with an outline shell (floating numbers), voxel pixel-art icons, rule-glow halos, sparkles and shatter. Animated with keyframed scale only, for determinism |
| `cameras.py` | Per-frame camera path per preset: eased dolly, orbit arc, tracking, whip reveal, subtle drift on static presets. Seeded handheld shake, selective depth of field on the focus actor's head, and a settle on the final shot |
| `lighting.py` | Soft key/fill/rim rig rotated around the subject, interior bounce or exterior sun, gradient sky world, optional low-density volumetrics for night and suspense, AgX looks per mood |
| `render_settings.py` | Eevee settings (see below) |
| `common.py` | Shared helpers and `RENDERER_VERSION` |

The Eevee settings are guarded with `hasattr` so they work on Blender 4.2+ (Eevee Next) and 5.x:

- **Samples:** final quality uses 16 TAA samples by default (`--samples N` to raise it); preview uses 12. See
  "Render modes" for resolution and frame rate.
- **Lighting:** ray tracing with denoising and fast GI for contact shadows and AO-like darkening, soft shadows,
  bloom, and volumetrics (48 samples at final quality).
- **Motion blur:** on at final quality (`--no-motion-blur` turns it off), off for preview. The shutter is half a
  24 fps frame, also when rendering on twos.
- **Output:** no stamp, no compositor, PNG frames.

`dev_character_sheet.py` and `dev_location_sheet.py` are developer review harnesses. Production does not use them.

## Shot caching

`Renderer.cache_key(job)` is a SHA-256 over:

- the shot's `ShotSpec`
- its characters and location
- the `RenderSettings` (quality, output and render resolution, output and rendered fps, samples, motion blur,
  volumetrics), with the resolved render mode added explicitly, so switching between fast, native and full-fps
  modes never reuses a shot rendered in another mode
- the seed, story mood and final-shot flag
- the renderer name and version

The result is stored in `shots/shot_XX.cache.json`. A shot is reused only when its MP4, stamp and report exist
and the key matches. QA repair invalidates the stamps of targeted shots so they render fresh.

## Audio

| Step | Module | How it works |
|---|---|---|
| TTS | `audio/tts.py` | Provider order is (1) ElevenLabs when `ELEVENLABS_API_KEY` is set, (2) an OpenAI-compatible `/audio/speech` endpoint when `STORYFORGE_TTS_URL` is set, (3) macOS `say`, (4) fixture audio in tests only. `STORYFORGE_TTS_PROVIDER` forces one. Only stock voices are used, never cloning. The narrator and speaking characters get distinct voices. Silence is trimmed and per-shot clips are cached |
| Music track | `audio/music_track.py` | Default bed: a user-supplied track from `assets/music` (or `--music` / `STORYFORGE_MUSIC_TRACK`), trimmed or looped to the exact story length with a 0.4 s fade-in and 3 s fade-out; recorded as `music_source`. Falls back to the procedural score below |
| Music | `audio/music.py` | Original NumPy synthesis of a mood-specific chord progression: pads, sub bass, felt-piano plucks following an intensity curve, pulse, a riser into the twist, an accent at the twist shot and a resolving tonic with fade. Deterministic per seed |
| SFX | `audio/sfx.py` | Each of the 15 cues is synthesized from filtered noise, sweeps and FM bells, seeded per `(seed, shot, cue)` |
| Mix | `audio/mix.py` | Narration bus (`adelay` + `amix`). EBU R128 analysis. Narration normalized to -16 LUFS. Music ducked with `sidechaincompress` keyed by narration (ratio 6, 20 ms attack, 400 ms release). SFX added. Master toward -14 LUFS with `alimiter`. Exact length. 48 kHz stereo WAV |

## Captions (`captions/ass.py`)

- **Style:** bold white Arial Black with a thick dark outline and soft shadow. Emphasized words are yellow or cyan.
- **Segments:** 3-8 words each, at most two lines, centered with the baseline at about 69% of frame height.
- **Animation:** each segment pops in, and words light up karaoke-style from the word timings.
- **Safe zone:** `CAPTION_SAFE_ZONE = {top: 0.12, bottom: 0.78, left: 0.08, right: 0.86}`. Text is centered at 47%
  of the width and wraps at 72% of it, which keeps it clear of the like/comment/share column on social apps.
- **Content:** captions contain only narration and dialogue. They never contain disclosure text.

## Composition (`video/compose.py`)

1. Concatenate shots (`concat_shots`).
2. Mix audio.
3. Run `compose_final`, which:
   - upscales to the output size with lanczos (720x1280 -> 1080x1920 in the fast mode)
   - burns `captions.ass` with the `ass` filter, after the upscale so captions are sharp
   - adds a 0.25 s fade-in and 0.9 s fade-out
   - muxes AAC audio
   - encodes libx264 (High profile, preset medium, CRF 18) in `yuv420p` with `+faststart`
4. `make_preview` writes a 720x1280 `preview.mp4`.

All FFmpeg calls go through `video/ffmpeg.py`, which uses argv lists with timeouts and returns sanitized stderr
tails.

## QA and the repair loop

`qa/checks.py::run_qa` inspects `final.mp4`, every shot render and report, keyframes, narration audio and the ASS
file. It returns `QualityReport(source="qa")` and writes `qa/contact_sheet.png`. The checks and their thresholds
are listed in [evaluation.md](evaluation.md).

When QA fails, `qa/repair_planner.py::plan_qa_repair` builds a `RepairRequest` limited to the shots behind the
repairable issues. Then:

- **Deterministic fixes come first** (`apply_deterministic_fixes`):
  - a lighting mood change for black, dark or overexposed frames
  - a more active clip plus a moving camera for frozen frames
  - a longer shot for narration overflow or a short final hold
  - a fresh render of an unchanged spec for render, material or character-color defects
- **Otherwise the repair agent is called.**
- **After the fix,** affected shot caches are invalidated, and the pipeline runs narration -> render -> music ->
  sfx -> captions -> compose -> QA again. Unchanged shots come from cache.

The loop runs at most `MAX_QA_REPAIR_CYCLES = 2` times. Remaining failures are reported as explicit limitations
in the CLI output and in `metrics.json` (`qa_failures`).

## Events and NDJSON

`events.py::EventEmitter` writes thread-safe NDJSON to `logs.ndjson`, and also to stdout with `--json-events`.
Each `Event` has these fields:

- `job_id`, `timestamp`, `stage`
- `status`: `started`, `progress`, `completed`, `skipped` or `failed`
- `progress`: overall 0-1, weighted by stage (render is 60%)
- `stage_progress`, `current_shot`, `shot_index`, `total_shots`
- `artifact`, `message`
- `error`: sanitized
- `data`

With `--json-events`, file descriptor 1 is redirected to stderr for the run. As a result, child processes cannot
corrupt the event stream.

## Resume and checkpoints

`pipeline/state.py` writes every intermediate atomically under `state/`:

- `options.json`, `setup.json`
- `storyteller.json` (every round: draft, development notes, checks, editor verdict), `writer.json`,
  `director.json`
- `planned_project.json`, `reviewed_project.json`, `project.json`
- `validator_N.json`, `critic_N.json`, `repair_N.json`, `qa_N.json`
- `shot_audio.json`, `render_results.json`, `model_calls.json`

`checkpoint.json` maps each stage to an input hash, its artifacts and extra data. On `--resume` or
`storyforge resume`, a stage is skipped only when its input hash still matches and all its artifacts exist. File
stages also compare SHA-256 values. Downstream stages hash upstream outputs, so a change cascades correctly.
`--force` deletes only the StoryForge-owned entries in the run directory.

## Web app (`apps/`)

- **`api/main.py`:** a FastAPI app factory. It serves the API and the built SPA (`apps/web/dist`). CORS is limited
  to the local Vite origins.
- **`api/db.py`:** SQLite in WAL mode with one locked connection. It stores job rows and every event.
- **`api/jobs.py`:** a FIFO queue with one background worker, so exactly one render runs at a time. With the
  default `single_active_job=True` setting the API also refuses (409) to create, resume or retry a job while
  another is queued or running, so the web page never has more than one video in flight. The worker
  runs `python -m storyforge generate|resume ... --json-events` as an argv list. Values use the `--flag=value`
  form so a prompt can never look like an option. The worker:
  - parses each NDJSON line and updates status, progress, stage and shot fields
  - keeps a sanitized stderr tail
  - marks jobs left running at startup as `interrupted`
  - handles statuses `queued`, `running`, `succeeded`, `failed`, `interrupted` and `cancelled`
- **`api/sse.py`:** `GET /api/jobs/{id}/events` replays stored events after `Last-Event-ID`, then polls for new
  `progress` events. It sends keepalive comments and closes with an `end` event.
- **`api/artifacts.py`:** serves an allowlist of artifact names and patterns (final/preview, JSON, logs,
  captions, keyframes, QA images and reports, shot videos and reports, mix/music/sfx WAVs), with HTTP Range
  support.
- **`web/`:** React 19, Vite, TypeScript and Tailwind, styled as chunky voxel blocks. One page with four
  components: `Generator` (premise, sliders, toggles), `Progress` (shown instead of the form whenever the server
  reports a queued or running job; block progress bar, stage blocks, Cancel), `Result` (latest video or a Resume
  for a cancelled/failed job) and `Sky` (background). The page state is derived from `GET /api/jobs`, polled every
  2 s, so a reload restores it; `useJobStream` adds live SSE progress for the active job.

## Security

- **Credentials:**
  - `HOPSCOTCH_API_KEY` is read first, then the first line of `private/secrets/API_KEY.txt` (or `API_KEY.txt`); both are git-ignored.
  - The key is wrapped in `Secret`, whose `repr`/`str` print `***`, and registered with `credentials.sanitize`.
  - `sanitize` also strips bearer tokens and key-like strings from every event, error, report and manifest.
  - The key never reaches the frontend. `doctor` reports only whether it is present.
- **No shell:** every subprocess (Blender, FFmpeg, ffprobe, `say`, the CLI started by the web worker) uses an argv
  list. `shell=True` is never used.
- **No model-generated code:** models return only JSON validated against closed enums and bounded fields. Nothing
  they return is executed. Blender builds scenes from deterministic code.
- **Path traversal:** artifact requests reject absolute paths, `..` segments, encoded traversal and escaping
  symlinks. Every resolved path must stay inside the job directory.
