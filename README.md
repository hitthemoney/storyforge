# StoryForge

StoryForge turns a one-sentence premise into a complete 90-150 second vertical (1080x1920) story video set in a
procedural, blocky voxel world. It writes and narrates the story, adds music, sound effects and animated captions,
and renders it, all from one command.

```bash
storyforge generate --prompt "In this town, every lie appears above your head" \
    --duration 120 --seed 42 --quality final --output runs/full-story
```

## Problem, users and purpose

Short-form vertical video takes a lot of separate skills: writing, storyboarding, 3D blocking, voice, sound,
captions and editing. StoryForge chains these steps into one observable, resumable pipeline that runs on your own
machine.

- **Short-form creators** who want to prototype story concepts quickly and iterate on premises.
- **Students learning storytelling** who want to see how hook, rule, escalation, climax (with an optional twist) and
  ending fit into two minutes.
- **Educators** who want a concrete, inspectable example of a multi-agent AI workflow with validation and QA.

StoryForge is **local-first**. Blender, FFmpeg, TTS (the free local Kokoro model, or macOS `say` as a fallback),
music and SFX synthesis, the job queue and the web UI all run locally. Only the language-model calls (storyteller,
story editor, writer/adapter, director, critic, repair) go to the Hopscotch API. ElevenLabs or another
OpenAI-compatible TTS endpoint are used only if you configure them.

> **Disclosure.** Rendered media has **no watermark, badge, title card or AI disclosure**. If you publish a video,
> you are responsible for adding any disclosure that your platform or audience requires. Internal provenance
> (models, prompts hashes, seeds, providers) is recorded in `manifest.json`. It never appears in the video.

## How a story is made

[STORYREVISOR.md](STORYREVISOR.md) governs story generation. It overrides the story rules in the older REVISE.md and
REVISE2.md where they conflict; the REVISE2 darkness rules still apply.

1. **Storyteller** (`storyforge/agents/storyteller.py`). The first model call. Its system prompt carries the
   STORYREVISOR directive (sections I-XIII), adapted only for JSON output. It returns a title, a mood, continuous
   narration that starts with "In this", a word count, and internal development notes: at least five concepts, the
   selected direction, the ending design, the causal chain, a critique of the first draft and the revisions. The notes
   are saved to `state/storyteller.json` and never narrated or shown.
2. **Narrative critique loop.** Deterministic story checks run on every draft. These are errors: an opening that is
   not exactly "In this ..." (or a standalone "In this:" fragment), a word count outside the band, empty retention
   phrases ("Little did they know"), stock final lines ("And they were never seen again"), and a comforting ending
   unless the user chose an uplifting mood. Familiar tropes, generic hook adjectives, invented place names and
   repeated character names are warnings. A story-editor call then returns `pass` or `revise` with issues keyed to
   the STORYREVISOR checks (hook strength, protagonist agency, causal gaps, rule consistency, ending earned, and so
   on). A `revise` verdict or any check error sends the draft back for a rewrite, at most twice. The best round is
   kept: fewest check errors, then an editor pass. A missing "In this" opening after the last rewrite fails the run.
   Any other error that is left becomes a run warning.
3. **Writer (adapter)**. Turns the final narration into the structured `StorySpec` (beats, rule, cast, locations)
   without rewriting it. Its narration must keep a normalized-token similarity of at least 0.97 to the storyteller's
   and still start with "In this". Otherwise it gets one corrective retry, and then the storyteller's narration is
   forced into the spec. `beats.twist` is `"none"` when the story has no twist.
4. **Director, validator, critic, repair**. Storyboard and review as before. The final 20% of shots are `twist`
   when the story has a twist and `climax` when it does not. `twist_timing` is a warning that is checked only when a
   twist exists. A mirrored last line is optional, so there is no `missing_echo` finding.

Word band: 280-360 words for 120 s (300-350 preferred), scaled linearly with `--duration` (210-270 for 90 s,
350-450 for 150 s). See [docs/voice-and-pacing.md](docs/voice-and-pacing.md).

## Requirements

- macOS (developed on Apple Silicon) or Linux with Python 3.12+ (the Makefile defaults to `python3.13`)
- Blender 4.2+ (tested with 5.1). It is found via `BLENDER_PATH`, `PATH` or `/Applications/Blender.app`
- FFmpeg and ffprobe with `libass`, `loudnorm`, `sidechaincompress`, `blackdetect`, `freezedetect`, `silencedetect`
- Node 22 and pnpm (only needed to build the web UI)
- A Hopscotch API key
- A TTS provider: local Kokoro (recommended, free: `make voice-setup`), macOS `say` (built in), ElevenLabs or an
  OpenAI-compatible `/audio/speech` endpoint. See [Voice](#voice)

## Quick start

```bash
make setup     # create .venv, pip install -e ".[dev]", pnpm install + build the web UI
```

Provide the Hopscotch key in one of these ways. StoryForge checks them in this order:

1. The `HOPSCOTCH_API_KEY` environment variable.
2. The first non-empty line of `private/secrets/API_KEY.txt` (preferred), then `API_KEY.txt`, in the current
   directory or the project root. The whole `private/` folder and `API_KEY.txt` are git-ignored.

```bash
make doctor       # environment checks + a minimal Hopscotch ping (the key is never printed)
make full-story   # the required command above -> runs/full-story
make acceptance   # the acceptance prompt -> runs/acceptance-story
make web          # build the UI and serve it at http://127.0.0.1:8000
```

The acceptance command (what `make acceptance` runs):

```bash
storyforge generate \
    --prompt "In this town, every lie appears as a number above your head, but one quiet child is born with a number that never changes" \
    --duration 120 --seed 42 --quality final --output runs/acceptance-story
```

Every shot is a Blender Eevee render. By default a final render is the **fast mode**: Blender renders
720x1280 at the full 24 fps with 16 samples, and FFmpeg upscales to 1080x1920 (lanczos) **before** burning in the
captions, so captions stay sharp. The output is still a valid 1080x1920 / 24 fps MP4. For the old full-quality
render, add `--native-res --samples 32`. `--half-fps` is an opt-in speed mode that renders 12 fps and shows each
frame twice (roughly halves render time, at the cost of choppier motion). Use `--quality preview` (720x1280
output, 12 samples, no motion blur) when you are iterating.

### Background music

The music bed is a track from `assets/music/`: `numbers-instrumental-loop.mp3` if present, otherwise the first audio
file in that folder. It is trimmed to the story length (looped if shorter), faded in and out, and ducked under the
narration. Choose another with `--music PATH` or `STORYFORGE_MUSIC_TRACK=PATH`; `--music procedural` uses the
built-in procedural score (also the fallback when the folder is empty) and `--music none` gives no music. The web UI
lists the tracks in `assets/music` under **Advanced render options**. Tracks in `assets/music` are git-ignored:
you are responsible for having the rights to any track you add. The source recorded in `manifest.json` and
`metrics.json` is `music_source`.

## CLI reference

`storyforge --version` prints the version. Exit codes are `0` for success, `1` for a failed run and `2` for a
usage or setup error.

### Pipeline commands: `generate`, `plan`, `render`

| Command | What it does |
|---|---|
| `generate` | Runs the whole pipeline from prompt to `final.mp4`. If you pass `--spec spec.json` without `--prompt`, it renders that spec instead. |
| `plan` | Writes the story, storyboard and validated spec (`spec.json`, `storyboard.json`, `script.txt`) without rendering. |
| `render` | Renders an existing `spec.json` through to `final.mp4`. Takes `--spec`, or `--output` pointing at a directory that already has one. |

| Option | Commands | Default | Notes |
|---|---|---|---|
| `--prompt TEXT` | generate, plan | | Premise, 3-600 characters |
| `--duration S` | generate, plan | `120` | 90-150 seconds. A soft target: narration plays at its natural pace and the script is always finished, so the final runtime may drift (QA only warns unless it leaves 90-150 s) |
| `--seed N` | generate, plan | `42` | 0-2147483647 |
| `--model ID` | generate, plan | `HOPSCOTCH_MODEL` or `anthropic/claude-sonnet-5` | Hopscotch model id |
| `--mood M` | generate, plan | storyteller picks a dark mood (`eerie` by default) | Stories are dark by default (tragedy, dread, loss; endings chill or ache). Without `--mood` the storyteller may choose only `eerie`, `tense`, `melancholy`, `mysterious` or `ominous`; an uplifting choice is coerced to `eerie`. `heartwarming`, `whimsical` and `triumphant` are used only when requested here (or in the web picker's "Explicit only" group) and still carry tragedy, a paradox or an uncanny loop. See `storyforge/tone.py` |
| `--spec PATH` | generate, render | | Existing `spec.json` |
| `--quality` | all three | `final` | `final` = 1080x1920 output; `preview` = 720x1280 output. Both output 24 fps |
| `--native-res` | all three | off | Render natively at the output size (1080x1920 for final) instead of rendering 720x1280 and upscaling |
| `--half-fps` | all three | off | Opt-in: render 12 fps and show each frame twice in the 24 fps output (about 2x faster). `--full-fps` is accepted and is the default |
| `--music TRACK` | generate, render | `assets/music` track | A track path, `procedural` or `none` |
| `--samples N` | all three | `16` final, `12` preview | Eevee render samples, 1-256 |
| `--no-motion-blur` | all three | blur on (final) | Turn motion blur off. Preview never uses motion blur |
| `--renderer` | all three | `voxel` | `stub` is for tests only and is refused unless `STORYFORGE_TESTING=1` |
| `--output DIR` | all three | `runs/story-<UTC timestamp>` | Run directory |
| `--resume` | all three | off | Reuse completed, still-valid stages from an earlier run in `--output` |
| `--force` | all three | off | Delete the earlier artifacts and caches in `--output`, then run again |
| `--json-events` | all three | off | stdout carries only NDJSON progress events; human-readable output goes to stderr |

### Other commands

| Command | Options | What it does |
|---|---|---|
| `resume` | `--output DIR` (required), `--json-events` | Resumes an interrupted or failed run using its saved `state/options.json` |
| `inspect` | `--output DIR` (required), `--json` | Summarizes the story, manifest, metrics, checkpointed stages and artifacts |
| `evaluate` | `--output DIR` (required), `--json` | Runs automated QA again on a finished run and writes `qa/evaluate.json` |
| `doctor` | `--ping`, `--json`, `--output-root DIR` | Checks Python, Blender, FFmpeg/ffprobe and filters, Node/pnpm, the Hopscotch key (presence only), TTS providers (local Kokoro, TTS server reachability, narrator pitch) and whether the output dir is writable. `--ping` makes one minimal Hopscotch call |
| `serve` | `--host` (`127.0.0.1`), `--port` (`8000`), `--reload` | Starts the FastAPI backend and serves the built React UI |

## Outputs

```
runs/<name>/
    final.mp4           1080x1920 (or 720x1280) H.264/AAC, yuv420p, captions burned in
    preview.mp4         720x1280 preview encode
    spec.json           final, timed ProjectSpec (story + scene + render settings)
    storyboard.json     SceneSpec (shots, cameras, actions, captions, audio)
    script.txt          human-readable script
    manifest.json       providers, model calls, prompt-template hashes, cache keys, assets, tool versions,
                        story (storyteller rounds, editor verdicts, final word count, has_twist, warnings)
    metrics.json        runtime, stage/shot times, tokens, cost estimate, repairs, QA failures, output info,
                        storyteller_rounds, story_editor_verdicts, story_word_count, story_has_twist
    logs.ndjson         every progress event
    captions.ass        styled ASS subtitles
    audio/              narration/shot_XX.wav, music.wav, sfx.wav, mix.wav
    shots/              shot_XX.mp4, shot_XX.cache.json, shot_XX.report.json, jobs/shot_XX.json
    frames/             shot_XX/ representative keyframes
    state/              checkpoint.json, options.json and every intermediate JSON (storyteller, writer, director,
                        validator_N, critic_N, repair_N, qa_N, project, shot_audio, model_calls, ...)
    qa/                 contact_sheet.png, evaluate.json, work files
```

## Configuration

StoryForge reads its settings from the process environment. On startup the CLI and the API server also load a
`.env` file from the current directory or the project root (copy `.env.example`). Values in `.env` never override
variables that are already set, and values whose names contain `KEY`, `TOKEN` or `SECRET` are registered with the log
sanitizer so they never appear in logs, errors or manifests.

| Variable | Default | Purpose |
|---|---|---|
| `HOPSCOTCH_API_KEY` | | Hopscotch key. If it is unset, `private/secrets/API_KEY.txt` is used |
| `HOPSCOTCH_MODEL` | `anthropic/claude-sonnet-5` | Model for every agent call |
| `HOPSCOTCH_BASE_URL` | `https://api.hopscotchlabs.ai/v1` | OpenAI-compatible base URL |
| `HOPSCOTCH_TIMEOUT_S` | `180` | Per-request timeout |
| `HOPSCOTCH_MAX_RETRIES` | `4` | Transport retries, with exponential backoff and jitter |
| `HOPSCOTCH_PRICE_INPUT_PER_MTOK` / `..._OUTPUT_PER_MTOK` | `3.0` / `15.0` | USD per million tokens, used for cost estimates |
| `ELEVENLABS_API_KEY`, `ELEVENLABS_VOICE_ID`, `ELEVENLABS_MODEL` | | ElevenLabs TTS with stock voices. Preferred when the key is set |
| `STORYFORGE_TTS_URL`, `STORYFORGE_TTS_API_KEY`, `STORYFORGE_TTS_MODEL`, `STORYFORGE_TTS_VOICE` | model `kokoro`, narrator matched to the protagonist | OpenAI-compatible TTS (`POST {url}/audio/speech`), e.g. a local Kokoro server |
| `STORYFORGE_KOKORO_DIR`, `STORYFORGE_KOKORO_VOICE` | `~/.cache/storyforge/kokoro`, by protagonist | In-process Kokoro model files and a fixed narrator voice (unset: `af_heart` +1 st for a female protagonist, `am_puck` otherwise) |
| `STORYFORGE_VOICE_PITCH` | per provider | Narrator pitch shift in semitones (tempo preserved): 0 Kokoro (shifting its voices up sounded raspy), +4 `say`, 0 ElevenLabs |
| `STORYFORGE_TTS_SPEED` | `1.1` | Speaking speed for every voice (pitch unchanged): Kokoro/OpenAI `speed`, ElevenLabs `speed`, scaled `say` rate |
| `STORYFORGE_TTS_PROVIDER` | auto | Forces `elevenlabs`, `openai_compatible`, `kokoro` or `say` |
| `STORYFORGE_SAY_VOICE` | | macOS `say` voice override |
| `STORYFORGE_MUSIC_TRACK` | first track in `assets/music` | Background music track path, `procedural` or `none` |
| `BLENDER_PATH` | auto-detected | Blender binary |
| `STORYFORGE_PARALLEL_SHOTS` | `2` | Number of Blender processes rendering shots at once |
| `STORYFORGE_WEB_ROOT` / `STORYFORGE_WEB_DIST` | `runs/web` / `apps/web/dist` | Web job directory and built UI |

Test-only variables (each is honored only together with `STORYFORGE_TESTING=1`): `STORYFORGE_LLM_PROVIDER=fixture`,
`STORYFORGE_RENDERER=stub` and `STORYFORGE_TEST_RESOLUTION=WxH[@fps]`.
`STORYFORGE_LLM_PROVIDER=claude_cli` is also test-only. It works without `STORYFORGE_TESTING=1`, but every such run is
labelled non-production (see [Testing without Hopscotch](#testing-without-hopscotch)).

## Voice

The narrator is a young, calm, slightly eerie voice: a stock voice pitched up a few semitones with FFmpeg
(`rubberband` when your FFmpeg has it, otherwise `asetrate`+`atempo`), so the speed and the word timings stay the
same. No paid service is required.

Provider order when `STORYFORGE_TTS_PROVIDER` is unset:

1. **ElevenLabs** when `ELEVENLABS_API_KEY` is set. The default narrator is a young stock voice ("Jessica"); set
   `ELEVENLABS_VOICE_ID` to another stock voice from your library. No pitch shift by default.
2. **OpenAI-compatible server** when `STORYFORGE_TTS_URL` is set and answers. With no model or voice set it assumes
   Kokoro (`kokoro`, narrator matched to the protagonist). If the server is not running, StoryForge falls through to the next
   provider.
3. **Local Kokoro in-process** (recommended default) when `kokoro-onnx` is installed and the model files exist.
   Narrator matched to the protagonist (`af_heart` +1 st for a girl, `am_puck` otherwise; one voice per story), speed 1.1; characters get other Kokoro stock voices (`am_*`/`bm_*` for men, `af_*`/`bf_*`
   for women, `af_sky`/`am_puck` for children).
4. **macOS `say`**: the youngest natural voice installed (Premium/Enhanced voices first, then Samantha), +4
   semitones. The novelty "Junior" voice is not used for narration: a pitched-up natural voice sounds more like a
   calm kid. Better voices are free in System Settings → Accessibility → Spoken Content.

Only the narrator gets the young-voice pitch shift; dialogue voices are distinct stock voices. Every voice speaks at
`STORYFORGE_TTS_SPEED` (default 1.1, REVISE2's tighter pace). The provider, narrator voice, pitch and speed are
recorded in `manifest.json` and `metrics.json` (`tts_provider`, `tts_narrator_voice`, `voice_pitch_semitones`,
`tts_speed`), and the per-shot audio cache keys include all of them.

**Pace and emotion (REVISE2).** Narration starts 0.1 s into each shot and keeps 0.2 s of air before the cut (final
hold 1.6 s), so the opening line plays within the first second (QA warns otherwise). Shots cut every ~3-3.5 s
(34-40 shots for 120 s); only the final beat may run past ~6 s, and a shot whose speech needs more stretches rather
than cutting the line. Dialogue lines carry a `delivery` (`yell`, `whisper`, `sad`, `afraid`, `angry`, `excited`,
`cold`, `neutral`) and each shot a `narration_delivery`; a delivery changes the synthesis speed, pitch (rubberband,
tempo kept), gain and dynamics, the narrator voices the shot's emotion at half strength, and yelled lines get
larger yellow captions. Measurements and the full parameter table: [docs/voice-and-pacing.md](docs/voice-and-pacing.md).

**Floating numbers (REVISE2).** After the director, a deterministic ledger (`storyforge/pipeline/overlay_ledger.py`)
keeps each character's number consistent with the narration: a value changes only through an on-screen count-up or
glitch that starts from the last shown value, and numbers the narration states win. A thinning pass then keeps
numbers only where they matter (rule shots, narration about the number, change events, the twist and the ending),
aiming at no more than about 55% of shots. The validator warns with `overlay_value_inconsistent` and
`overlay_overuse`. The critic's darkness codes (`comforting_ending`, `softened_twist`, `redemptive_arc`,
`missing_tragedy`) always block and trigger repair, whatever severity the model gave them.

**Kokoro setup (in-process, no server):**

```bash
make voice-setup            # pip install -e ".[kokoro]" + download kokoro-v1.0.onnx and voices-v1.0.bin (~350 MB)
.venv/bin/storyforge doctor # "kokoro tts  OK"
```

`scripts/setup_kokoro.py` downloads the files from the kokoro-onnx GitHub release `model-files-v1.0` into
`$STORYFORGE_KOKORO_DIR` (default `~/.cache/storyforge/kokoro`), checks their sizes and skips files that are already
present.

**Kokoro as a local server (optional):** `make voice-server` (or `.venv/bin/python scripts/kokoro_server.py`) starts
a small OpenAI-compatible server on port 8880. Then:

```bash
export STORYFORGE_TTS_URL=http://localhost:8880/v1
export STORYFORGE_TTS_MODEL=kokoro
# export STORYFORGE_TTS_VOICE=am_puck  # optional: fixes the narrator voice
```

The community [Kokoro-FastAPI](https://github.com/remsky/Kokoro-FastAPI) Docker image offers the same
`/v1/audio/speech` endpoint (typically also on port 8880) and works with the same variables; check its README for the
current image name, port and model name.

## Web demo

`make web` builds `apps/web` and runs `storyforge serve`. The UI lets you:

- type a premise and set the sliders: length (90-150 s, default 120), Eevee samples and seed; pick a mood, music
  track and the render toggles (final quality, motion blur, native 1080p, half frame rate)
- while a video is generating the page shows a block progress bar, the current stage and shot, elapsed time and a
  Cancel button instead of the form. Everything comes from the server, so reloading the page (or opening it in
  another tab) shows the same state
- play and download the latest video, switch between earlier ones, and resume a cancelled or failed job

The backend runs the **same CLI** as a subprocess with `--json-events`. It keeps jobs in SQLite (`runs/web/`) and
allows **one generation at a time**: `POST /api/jobs` (and resume/retry) return HTTP 409 while another job is
queued or running. For frontend development, run `make web-dev` (Vite on
port 5173, proxies `/api` to 8000) alongside `storyforge serve`.

API: `POST /api/jobs`, `GET /api/jobs`, `GET /api/jobs/{id}`, `GET /api/jobs/{id}/events` (SSE),
`GET /api/jobs/{id}/artifacts`, `GET /api/jobs/{id}/artifacts/{name}`, `POST /api/jobs/{id}/resume`,
`POST /api/jobs/{id}/retry`, `POST /api/jobs/{id}/cancel`, `GET /api/health`.

## Testing

```bash
make test        # pytest -q (default addopts: -m 'not full and not network')
make test-all    # pytest -q -m "" (includes the full acceptance-style render)
make lint        # ruff format --check, ruff check, eslint, prettier --check
make format      # ruff format + fix, prettier --write
```

Markers:

- `blender`: needs Blender. These tests run in `make test` and are skipped when Blender is not installed.
- `full`: a complete full-duration final-quality render. Slow, and excluded by default.
- `network`: needs Hopscotch network access. Excluded by default.

Unit and integration tests use the deterministic fixture LLM provider, fixture TTS and stub renderer, all enabled
only through `STORYFORGE_TESTING=1`. Hopscotch is mocked with `httpx.MockTransport`. See
[docs/evaluation.md](docs/evaluation.md).

### Testing without Hopscotch

When Hopscotch is unavailable (for example the account hit its spend limit), the pipeline can be exercised end to
end, including a real Blender render, with a **test-only** LLM provider that drives your local Claude Code CLI with
your own Claude Code login:

```bash
STORYFORGE_LLM_PROVIDER=claude_cli storyforge generate --prompt "..." --output runs/claude-cli-test
```

- It is used only when selected explicitly. It is never chosen automatically and never used as a fallback when
  Hopscotch fails. It does not need the Hopscotch key, and it does not need `STORYFORGE_TESTING=1`.
- Every such run prints `WARNING: claude_cli is a TEST-ONLY provider; this run is not a production/acceptance run`.
  It also records `llm_provider: "claude_cli"` and `production_run: false` in `manifest.json` and `metrics.json`.
- It is never used for acceptance runs. The acceptance run must use Hopscotch.
- Optional settings: `STORYFORGE_CLAUDE_CLI_MODEL` (default `sonnet`), `STORYFORGE_CLAUDE_CLI_PATH` (default
  `claude` on `PATH`) and `STORYFORGE_CLAUDE_CLI_TIMEOUT_S` (default 600). `storyforge doctor` reports the CLI as a
  WARN while it is selected.
- The CLI cannot set seed, temperature or max tokens, so runs are not reproducible the way Hopscotch runs are.

## Benchmark

`benchmarks/prompts.json` holds 10 premises. `benchmarks/run_benchmark.py` runs each one through the real CLI
(`plan`, or `generate --quality preview|final`). It records completion status, runtime, story duration, shot count,
validator/critic/QA verdicts, repairs, model calls, tokens and estimated cost in `results.json`.

```bash
make benchmark        # plan mode -> runs/benchmark, report -> docs/benchmark-report.md
make benchmark-full   # preview renders -> runs/benchmark-full, report -> docs/benchmark-report-full.md
```

Runner options: `--mode`, `--output`, `--prompts`, `--concurrency`, `--limit`, `--ids`, `--duration`, `--seed`,
`--timeout`, `--resume`.

## Project structure

```
storyforge/            Python package (CLI, pipeline, agents, providers, renderers, audio, captions, video, qa)
    cli.py config.py credentials.py events.py doctor.py timing.py
    models/            strict Pydantic specs, enums, reports, blocking conventions
    agents/            storyteller (+ story editor), writer (adapter), director, critic, repair, prompt templates,
                       LLM-facing draft models
    providers/         HopscotchProvider (production), FixtureProvider (tests)
    pipeline/          runner, deterministic planner + camera planner, validation, state, metrics, manifest
    renderers/         Renderer interface, VoxelBlenderRenderer, StubRenderer (tests)
    audio/             TTS providers, procedural music + SFX, FFmpeg mix
    captions/          ASS caption segmentation and styling
    video/             FFmpeg wrappers, probing, concat/compose/preview
    qa/                automated QA checks, media analysis, QA repair planner
renderer/scripts/      Blender entry point (render_project.py) and sf_blender/ modules, dev sheets
renderer/templates/    intentionally empty of binary assets (see its README)
apps/api/              FastAPI backend, SQLite queue, SSE, safe artifact access
apps/web/              React + Vite + TypeScript + Tailwind UI
benchmarks/            10-prompt benchmark runner
tests/unit, tests/integration, tests/fixtures
docs/                  architecture, engine decision, evaluation, poster, demo, ethics
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Hopscotch API key not found` | Set `HOPSCOTCH_API_KEY` or put the key on the first line of `private/secrets/API_KEY.txt` |
| `renderer 'voxel' is unavailable` | Install Blender 4.2+ or set `BLENDER_PATH` |
| doctor reports `missing filters` | Install an FFmpeg build that includes libass (for example `brew install ffmpeg`) |
| `no text-to-speech provider is available` | Run `make voice-setup` for local Kokoro. On macOS, `say` is built in. Elsewhere, set `ELEVENLABS_API_KEY` or `STORYFORGE_TTS_URL` |
| `production runs require ...` | The fixture provider, fixture TTS and stub renderer are refused outside the test suite. Unset `STORYFORGE_LLM_PROVIDER`, `STORYFORGE_RENDERER` and `STORYFORGE_TTS_PROVIDER=fixture` |
| A run failed partway | Run `storyforge resume --output <dir>`. Completed stages and rendered shots are reused |
| You want a clean rerun | Add `--force`, or run `make clean-runs` to delete the standard run directories |
| QA did not pass | The CLI prints the remaining issues. Run `storyforge evaluate --output <dir>` and look at `qa/contact_sheet.png` |
| A render is slow | The default final mode is already the fast one (720p upscale, 16 samples). Add `--half-fps` to roughly halve render time, or use `--quality preview` to iterate. Raise `STORYFORGE_PARALLEL_SHOTS` if you have spare GPU memory |
| Web UI shows "frontend missing" | Run `cd apps/web && pnpm build`, or use `make web` |
