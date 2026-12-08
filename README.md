# StoryForge

**One sentence in, a finished narrated video out.** StoryForge turns a premise into a 90-150 second vertical
(1080x1920) story video set in a procedural, blocky voxel world. AI agents write the story, plan about 40 shots,
check their own work and fix it. Plain code then places the cameras, records the voice, renders every shot in
Blender, mixes music and sound effects, burns in captions and runs QA on the final video.

Project page with example shots: **https://hitthemoney.com/storyforge/**

<p>
  <img src="docs/site/v2_hook.jpg" width="160" alt="Opening shot">
  <img src="docs/site/v2_rule.jpg" width="160" alt="The rule shown on screen">
  <img src="docs/site/v2_road.jpg" width="160" alt="A road shot">
  <img src="docs/site/v2_glow.jpg" width="160" alt="The ending">
</p>

```bash
storyforge generate --prompt "In this town, every lie appears above your head" \
    --duration 120 --seed 42 --quality final --output runs/full-story
```

## Prerequisites

`make setup` checks all of these before it installs anything. If something is missing or too old, it stops and
prints the install command for your OS. It never installs system software for you. Run the check on its own with
`make prereqs`.

| Tool | Version | Needed for |
|---|---|---|
| OS | macOS (Apple Silicon or Intel) or Linux. Windows only through WSL 2 (not regularly tested) | everything |
| Git | any recent version | cloning the repository |
| Make | GNU Make 3.81+ (the macOS one is fine) | `make setup` and every other target |
| Python | **Python 3.12+** (3.13 recommended), with the `venv` module | the StoryForge package (`requires-python` in `pyproject.toml`) |
| Node.js | **Node.js 20+** (22 LTS recommended) | building the web UI |
| pnpm | **pnpm 10+**. `apps/web/package.json` pins `pnpm@10.18.2`, and newer pnpm switches to it automatically | building the web UI |
| Blender | **Blender 4.2+** (tested with 5.1), found via `BLENDER_PATH`, `PATH` or `/Applications/Blender.app` | rendering videos |
| FFmpeg | FFmpeg and ffprobe with `libass` (filters `ass`, `loudnorm`, `sidechaincompress`, `blackdetect`, `freezedetect`, `silencedetect`) | rendering, mixing, QA and part of `make test` |
| Hopscotch API key | | the AI agents (not needed for `make test`) |
| A voice | local Kokoro (free, about 350 MB: `make voice-setup`), macOS `say` (built in), ElevenLabs or an OpenAI-compatible endpoint. See [Voice](#voice) | narration |

Blender and FFmpeg are not needed to finish `make setup`. They are needed before you generate a video, and
`make doctor` checks them again.

Corepack is no longer bundled with Node.js 25 and newer, so `corepack enable` may not work. Install pnpm as shown
below instead.

**macOS** (with [Homebrew](https://brew.sh)):

```bash
xcode-select --install                 # Git and Make (skip if already installed)
brew install python@3.13 node pnpm ffmpeg-full
brew install --cask blender
```

Use `ffmpeg-full`: Homebrew's plain `ffmpeg` formula has no libass, so captions fail. `ffmpeg-full` is keg-only
(not linked onto `PATH`), so after `make setup` has created `.env`, point StoryForge at it there:

```bash
echo "FFMPEG_PATH=$(brew --prefix)/opt/ffmpeg-full/bin/ffmpeg" >> .env
echo "FFPROBE_PATH=$(brew --prefix)/opt/ffmpeg-full/bin/ffprobe" >> .env
```

`make setup` and `make doctor` both say so if the FFmpeg they find lacks libass.

**Ubuntu 24.04 / Debian 13, including WSL 2:**

```bash
sudo apt update
sudo apt install -y git make curl python3 python3-venv ffmpeg
curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh | bash
# open a new terminal so nvm is on PATH, then:
nvm install 22
npm install -g pnpm@10
sudo snap install blender --classic    # or download 4.2+ from blender.org and set BLENDER_PATH
```

Ubuntu 22.04 and Debian 12 ship an older Python. Add 3.12 first with
`sudo add-apt-repository ppa:deadsnakes/ppa && sudo apt install -y python3.12 python3.12-venv`. Distro Blender
packages are often older than 4.2, so use the snap or the official download. On other distros, install the equivalent
packages. `make setup` prints commands for dnf (Fedora) and pacman (Arch) too.

**Windows:** install WSL 2 with Ubuntu from PowerShell (`wsl --install -d Ubuntu-24.04`), then follow the Ubuntu steps
inside WSL. Native Windows shells (PowerShell, Git Bash) are not supported. Rendering inside WSL needs working GPU
(OpenGL) support for Blender, and this setup is not regularly tested.

After you install anything, **open a new terminal** so the new commands are on your `PATH`.

## Quick start

From a machine with the prerequisites above:

```bash
git clone https://github.com/hitthemoney/storyforge.git && cd storyforge
make setup          # checks prerequisites, then .venv + Python deps + web UI build; creates .env
# macOS only: point .env at ffmpeg-full (see Prerequisites)
make voice-setup    # optional, recommended: free local Kokoro voice (~350 MB download)
# edit .env and set HOPSCOTCH_API_KEY=...
make doctor         # checks Blender, FFmpeg, the voice and the API key (one tiny API call)
make web            # open http://127.0.0.1:8000
```

`make setup` is safe to rerun. It reuses `.venv`, reinstalls the web packages only when `apps/web/package.json` or
the lockfile changed, and never overwrites an existing `.env`. It picks the newest `python3.x` that meets the minimum.
To use a specific interpreter, run `make setup PYTHON=/path/to/python3.12`.

Prefer the terminal? `.venv/bin/storyforge generate --prompt "In this town, ..."`. If something fails, see
[Troubleshooting](#troubleshooting).

## How a video gets made

| Step | Who | What happens |
|---|---|---|
| 1. Storyteller | AI | Drafts the story from the premise: a title, a mood and continuous narration that opens with "In this ...". Its development notes (concepts, chosen direction, ending design, causal chain, self-critique) are saved but never shown |
| 2. Editor | AI + code | Code checks every draft (opening, word band, cliches, stock endings, comforting endings). An editor agent reviews hook, agency, causal gaps, rule consistency and whether the ending is earned. Any problem sends the draft back: **up to 2 rewrites**, best round kept |
| 3. Writer | AI | Turns the narration into a structured `StorySpec` (beats, rule, cast, locations) without rewriting it. Fidelity must stay at or above 0.97 |
| 4. Director | AI | Picks about 40 shots from a fixed menu of shot types, actions and locations |
| 5. Validators | code | Check every shot: timing, coverage, camera framing, overlay numbers that match the narration |
| 6. Critic | AI | Reviews the whole plan for coherence, pacing, a passive protagonist, random events, a soft ending |
| 7. Repair | AI + code | Patches only the flagged shots; every other shot is hash-checked as unchanged. **Up to 2 rounds** |
| 8. Voice | code | A local Kokoro voice reads the script first, so shot lengths fit the speech |
| 9. Render | code | Blender Eevee renders every shot; shots are cached so a crash resumes |
| 10. Mix | code | Royalty-free music, synthesized sound effects, ducking and loudness normalization |
| 11. QA | code | Checks the final video (black or frozen frames, silence, runtime, resolution) and **re-renders only the bad shots** |

The language model never writes code that gets run. It only chooses from menus, and deterministic code computes
everything exact. The person gives the idea and decides whether to publish. Details:
[docs/architecture.md](docs/architecture.md).

**Story rules.** Stories are dark by default (dread, loss, an ending that chills or aches). The word band is
280-360 words for 120 s (300-350 preferred), scaled with `--duration` (210-270 for 90 s, 350-450 for 150 s). A twist
and a mirrored last line are optional; without a twist the last 20% of shots are the climax. See
[docs/voice-and-pacing.md](docs/voice-and-pacing.md).

## Use it responsibly

Rendered media has **no watermark, badge, title card or AI disclosure**. If you publish a video, you are responsible
for labeling it as AI-generated wherever your platform or audience expects it. Internal provenance (models, prompt
hashes, seeds, providers) is recorded in `manifest.json` and never appears in the video. All art is generated by
code. No Minecraft, Roblox or other game assets are used. Music tracks you add must be royalty-free or licensed to
you. StoryForge never posts anything and runs one video at a time. See [docs/ethics.md](docs/ethics.md).

StoryForge is **local-first**. Blender, FFmpeg, the voice, music and SFX synthesis, the job queue and the web UI all
run on your machine. Only the agent calls (storyteller, editor, writer, director, critic, repair) go to the Hopscotch
API. ElevenLabs or another OpenAI-compatible TTS endpoint are used only if you configure them.

## API key and make targets

StoryForge looks for the Hopscotch key in this order:

1. The `HOPSCOTCH_API_KEY` environment variable (a `.env` file in the project root is loaded into it).
2. The first non-empty line of `private/secrets/API_KEY.txt` (preferred), then `API_KEY.txt`, in the current
   directory or the project root. The whole `private/` folder, `API_KEY.txt` and `.env` are git-ignored.

```bash
make doctor       # environment checks + a minimal Hopscotch ping (the key is never printed)
make full-story   # the example command at the top -> runs/full-story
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
lists the tracks in `assets/music` under **Advanced**. Tracks in `assets/music` are git-ignored:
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
| `HOPSCOTCH_TIMEOUT_S` | `600` | Per-request timeout |
| `HOPSCOTCH_MAX_RETRIES` | `4` | Transport retries, with exponential backoff and jitter |
| `HOPSCOTCH_STREAM` | `1` | Stream responses. Hopscotch cuts off a non-streamed request after about 300 s and answers it with HTTP 401, which the director's long storyboard call hits. `0` sends plain requests |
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
| `FFMPEG_PATH`, `FFPROBE_PATH` | `ffmpeg` / `ffprobe` on `PATH` | FFmpeg binaries, e.g. Homebrew's keg-only `ffmpeg-full` |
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
`STORYFORGE_TTS_SPEED` (default 1.1). The provider, narrator voice, pitch and speed are
recorded in `manifest.json` and `metrics.json` (`tts_provider`, `tts_narrator_voice`, `voice_pitch_semitones`,
`tts_speed`), and the per-shot audio cache keys include all of them.

**Pace and emotion.** Narration starts 0.1 s into each shot and keeps 0.2 s of air before the cut (final
hold 1.6 s), so the opening line plays within the first second (QA warns otherwise). Shots cut every ~3-3.5 s
(34-40 shots for 120 s); only the final beat may run past ~6 s, and a shot whose speech needs more stretches rather
than cutting the line. Dialogue lines carry a `delivery` (`yell`, `whisper`, `sad`, `afraid`, `angry`, `excited`,
`cold`, `neutral`) and each shot a `narration_delivery`; a delivery changes the synthesis speed, pitch (rubberband,
tempo kept), gain and dynamics, the narrator voices the shot's emotion at half strength, and yelled lines get
larger yellow captions. Measurements and the full parameter table: [docs/voice-and-pacing.md](docs/voice-and-pacing.md).

**Floating numbers.** After the director, a deterministic ledger (`storyforge/pipeline/overlay_ledger.py`)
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

`make web` builds `apps/web` and runs `storyforge serve`. The page is deliberately small:

- type a premise, set the **Length** slider (90-150 s) and pick a mood. Dark moods are grouped first; the uplifting
  ones sit under "Explicit only"
- **Advanced** holds the rest as two-option switches that mark the default: quality (final / preview), resolution
  (fast 720p upscale / native 1080p), frame rate (full / half), motion blur (on / off), plus samples and seed
  sliders, the music track and a reset button
- while a video is generating, the form is replaced by a block progress bar, the current stage and shot, elapsed
  time and a Cancel button. State comes from the server, so reloading the page or opening another tab shows the same
  job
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
make prereqs     # check system prerequisites (also the first step of make setup)
make test        # pytest -q (default addopts: -m 'not full and not network')
make test-all    # pytest -q -m "" (includes the full acceptance-style render)
make lint        # ruff format --check, ruff check, eslint, prettier --check
make format      # ruff format + fix, prettier --write
```

Markers:

- `blender`: needs Blender. These tests run in `make test` and are skipped when Blender is not installed.
- `full`: a complete full-duration final-quality render. Slow, and excluded by default.
- `network`: needs Hopscotch network access. Excluded by default.

Tests need FFmpeg and ffprobe but no API key; Blender tests are skipped when Blender is missing. Unit and integration tests use the deterministic fixture LLM provider, fixture TTS and stub renderer, all enabled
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
docs/                  architecture, voice and pacing, engine decision, evaluation, benchmark report, demo, ethics,
                       and the project page (index.html, served by GitHub Pages)
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `python3.13: command not found` or `need Python 3.12+` | Install Python 3.12+ (see [Prerequisites](#prerequisites)) and open a new terminal. Older checkouts hard-coded `python3.13`. Run `git pull`, or run `make setup PYTHON=python3.12` |
| `pnpm: command not found` | Install pnpm (`brew install pnpm` or `npm install -g pnpm@10`). If you just installed it, open a new terminal. On macOS bash, `~/.bash_profile` must source `~/.bashrc`, where the pnpm installer adds itself. `make prereqs` tells you when pnpm is installed but not on `PATH` |
| `make: *** [setup] Error 127` | Error 127 means a command was not found. Run `make prereqs` to see which one, with the install command |
| `tsc: command not found`, `vite: not found` during `make web` | The web packages were never installed (usually an earlier `make setup` stopped early). Run `make web-install` or `make setup` |
| `ensurepip is not available` / `cannot create virtual environments` | Debian/Ubuntu split `venv` out: `sudo apt install -y python3-venv` (or `python3.12-venv`) |
| `.venv uses Python 3.9` (or `.venv ... does not run`) | The virtualenv was made with an old or removed Python: `rm -rf .venv && make setup` |
| `StoryForge is not installed in .venv yet` | Run `make setup` first |
| `ERR_PNPM_OUTDATED_LOCKFILE` | `apps/web/package.json` was changed without updating the lockfile. Run `cd apps/web && pnpm install`, then `make setup` |
| `make test` fails with `ffmpeg was not found` | The audio and video tests need FFmpeg and ffprobe. Install FFmpeg (see [Prerequisites](#prerequisites)). The tests do not read `.env`, so with a keg-only `ffmpeg-full` export `FFMPEG_PATH`/`FFPROBE_PATH` in your shell or put its `bin` on `PATH` |
| `Hopscotch rejected the API key (HTTP 401)` about 5 minutes into a stage (usually the director) | Hopscotch ends non-streamed requests after about 300 s with a 401, even with a valid key. Make sure `HOPSCOTCH_STREAM` is not set to `0` (streaming is the default), then press Resume. If it fails at once instead, check the key and the account's credit or spend limit. The error now includes Hopscotch's own response |
| `Hopscotch API key not found` | Set `HOPSCOTCH_API_KEY` or put the key on the first line of `private/secrets/API_KEY.txt` |
| `renderer 'voxel' is unavailable` | Install Blender 4.2+ or set `BLENDER_PATH` |
| doctor reports `missing filters: ass` | Your FFmpeg lacks libass. On macOS: `brew install ffmpeg-full`, then set `FFMPEG_PATH` and `FFPROBE_PATH` in `.env` (see [Prerequisites](#prerequisites)). On Debian/Ubuntu the `ffmpeg` package already has it |
| `no text-to-speech provider is available` | Run `make voice-setup` for local Kokoro. On macOS, `say` is built in. Elsewhere, set `ELEVENLABS_API_KEY` or `STORYFORGE_TTS_URL` |
| `production runs require ...` | The fixture provider, fixture TTS and stub renderer are refused outside the test suite. Unset `STORYFORGE_LLM_PROVIDER`, `STORYFORGE_RENDERER` and `STORYFORGE_TTS_PROVIDER=fixture` |
| A run failed partway | Run `storyforge resume --output <dir>`. Completed stages and rendered shots are reused |
| You want a clean rerun | Add `--force`, or run `make clean-runs` to delete the standard run directories |
| QA did not pass | The CLI prints the remaining issues. Run `storyforge evaluate --output <dir>` and look at `qa/contact_sheet.png` |
| A render is slow | The default final mode is already the fast one (720p upscale, 16 samples). Add `--half-fps` to roughly halve render time, or use `--quality preview` to iterate. Raise `STORYFORGE_PARALLEL_SHOTS` if you have spare GPU memory |
| Web UI shows "frontend missing" | Run `make web` (it installs the web packages if needed and builds the UI) |
