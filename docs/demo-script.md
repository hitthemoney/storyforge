# Demo script (about 4.5 minutes)

**Setup before presenting:**

- `make web` is running at http://127.0.0.1:8000.
- `runs/acceptance-story/` is finished.
- One job is queued in the web UI at preview quality, so live progress is visible.
- A terminal is open in the repository.
- Have the final video ready to play locally. A final-quality render does not fit into a live demo.

## 0:00-0:30 Hook and problem

- Play the first 5 seconds of `runs/acceptance-story/final.mp4`, then pause.
- Say: "That opening, the narration, the music, the captions and the characters all came from one sentence."
- Name the problem: a two-minute story needs writing, storyboarding, 3D, voice, sound and editing. StoryForge chains
  these steps for creators, storytelling students and educators, and it runs on your own machine.

## 0:30-1:15 One command

- Show the terminal:
  `storyforge generate --prompt "In this town, every lie appears as a number above your head, but one quiet child is born with a number that never changes" --duration 120 --seed 42 --quality final --output runs/acceptance-story`.
- Run `storyforge inspect --output runs/acceptance-story` to show the title, shot count, duration, resolution,
  TTS provider, QA status and runtime.
- Point out the outputs: `spec.json`, `storyboard.json`, `script.txt`, `manifest.json`, `metrics.json`,
  `logs.ndjson`, `shots/`, `frames/`.

## 1:15-2:30 How it works (show the pipeline diagram from docs/architecture.md)

- **Four Hopscotch agents:**
  - The writer produces the story (hook, rule, escalation, twist, ending).
  - The director splits it into 14-24 shots.
  - The critic checks continuity and visual coverage.
  - The repair agent edits only the flagged shots, at most twice.
- **The model never writes code.** It returns Pydantic-validated JSON from a closed vocabulary. Deterministic code
  turns that into blocking and camera framing for 9:16.
- **Sync by construction.** Narration is synthesized first, and each shot is retimed to the real speech.
- **Rendering.** Blender renders each shot procedurally and caches it by hash. Show
  `frames/shot_XX/` keyframes or `qa/contact_sheet.png`.
- **Audio and captions.** Music and SFX are synthesized in NumPy. FFmpeg ducks the music under the narration and
  burns the ASS captions.

## 2:30-3:15 QA and repair

- Open `state/qa_0.json` (or run `storyforge evaluate --output runs/acceptance-story`). Show the named checks:
  resolution, 9:16, duration, black, frozen and silent sections, caption safe zone, caption-narration match,
  character colors, ending and final hold.
- Explain that a shot-level failure becomes a `RepairRequest`, and only those shots re-render.
- Show `metrics.json`: model calls, tokens, estimated cost, repair counts, `manual_interventions: 0`.

## 3:15-4:00 Web demo

- In the browser, open the queued job. Show the live stage timeline, per-shot progress over SSE and the elapsed
  time.
- Open a finished job. Expand the story and storyboard, play the video and show the download links.
- Mention that the UI starts the same CLI as a subprocess, with one render at a time, and that it offers resume
  and retry.

## 4:00-4:30 Ethics and close

- **Assets and voices:** procedural assets only, stock TTS voices, no cloning, no Minecraft or Roblox assets.
- **Spam risk:** there is no auto-posting, and a human approves every video before it is published.
- **Disclosure:** the video has no watermark by design. The person who publishes it adds any disclosure.
- **Close:** "One sentence in, a complete story out, and every step is visible, testable and resumable."
  Questions.

**Fallbacks:**

- If the network is down, play the finished video and walk through the saved `logs.ndjson`.
- If the web UI fails, use the CLI's `inspect` and `evaluate` commands.
