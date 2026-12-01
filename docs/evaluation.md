# Evaluation

## Test strategy

`pytest` is configured in `pyproject.toml` with `addopts = "-m 'not full and not network'"`.

| Command | Runs |
|---|---|
| `make test` | Unit tests, integration tests and `blender` tests. The `blender` tests skip when Blender is missing |
| `make test-all` (`pytest -m ""`) | Everything, including `full` and `network` |
| `pytest -m full tests/integration/test_full_story.py` | The complete acceptance-style run only |

Markers:

- `blender`: needs a local Blender.
- `full`: a complete full-duration final-quality render. Slow.
- `network`: real Hopscotch calls.

Tests that need FFmpeg or macOS `say` use `skipif`. Offline tests set `STORYFORGE_TESTING=1`, which enables the
deterministic `FixtureProvider`, `FixtureTTS` and `StubRenderer`. Hopscotch is mocked with
`httpx.MockTransport`. Credential tests use only fake keys.

### Unit tests (`tests/unit/`)

| File | Covers |
|---|---|
| `test_models_validation.py` | Strict Pydantic validation of the story, scene and project models |
| `test_validation_project.py` | Deterministic validator: runtime, references, completeness, captions, narration |
| `test_planner_scene.py` | Same-seed reproducibility, blocking, captions, retiming |
| `test_camera_planner_presets.py` | Framing for every camera preset (pinhole projection, vertical sensor fit) |
| `test_agents_writer.py` | Duration-aware word counts, corrective retry, deterministic cast fixes |
| `test_agents_director.py` | Full narration coverage, shot counts, references, beats |
| `test_agents_word_limit.py` | Per-shot narration word cap fits the maximum shot length |
| `test_agents_critic.py` | Critic prompt content and conversion to `QualityReport` |
| `test_tone.py` | Dark-by-default tone policy: allowed writer moods, uplifting-mood coercion, every mood-keyed table, critic/repair darkness codes, `uplifting_ending` warning, web mood groups |
| `test_agents_repair.py` | Only target shots and allowed story fields change |
| `test_providers_hopscotch.py` | Mocked HTTP: json_schema format, validation retries, backoff, usage/cost, sanitized errors |
| `test_providers_fixture.py` | Fixture determinism and the production guard in `get_provider` |
| `test_credentials_loading.py` | Environment-then-file order. The key is never revealed |
| `test_cli_args.py` | Argument validation, production guards, JSON event output, `doctor`/`inspect` |
| `test_state_checkpoint.py` | Run layout, atomic writes, checkpoints, job ids, `--force` cleanup |
| `test_stub_renderer_basic.py` | Exact frame counts, reports, keyframes, cache stamps, testing-only guard |
| `test_audio_tts.py` | Provider selection, mocked ElevenLabs, fixture synthesis, caching, macOS `say` |
| `test_audio_music.py`, `test_audio_sfx.py` | Determinism, format, levels, every cue, placement |
| `test_audio_mix.py` | Exact length, loudness target, ducking, intelligibility |
| `test_captions_ass.py` | Caption chunking, timing, ASS layout |
| `test_video_ffmpeg.py` | Argv-only invocation, sanitized errors, filter path escaping, probing |
| `test_qa_checks.py` (+ `test_qa_support.py` builders) | `run_qa` end to end on synthetic FFmpeg media |
| `test_qa_frames.py` | QA media helpers (frame sampling, black/freeze/silence detection) |
| `test_qa_repair_planner.py` | QA repair planning and deterministic shot fixes |
| `test_api_jobs.py` | FastAPI job lifecycle: validation, one-at-a-time queue, resume, retry, health |
| `test_api_sse.py` | SSE ordered replay, `Last-Event-ID`, live streaming, keepalive, termination |
| `test_api_artifacts.py` | Artifact listing, download, HTTP Range, path traversal protection |
| `test_environments_blender.py` (`blender`) | Voxel environments, props, lighting moods |

The API tests drive the queue with `tests/fixtures/fake_storyforge_cli.py`, through `tests/fixtures/api_harness.py`.

### Integration tests (`tests/integration/`)

| File | Covers |
|---|---|
| `test_pipeline_stub_e2e.py` | The full pipeline with fixture LLM + stub renderer + fixture TTS + real FFmpeg |
| `test_ffmpeg_compose.py` | concat -> mix -> captions -> final -> preview on synthetic inputs |
| `test_blender_render.py` (`blender`) | Adapter behavior, plus a real low-resolution Blender render |
| `test_blender_characters.py` (`blender`) | Procedural characters, expressions, animation clips |
| `test_blender_render_fixes.py` (`blender`) | Regression checks for renderer integration fixes |
| `test_full_story.py` (`full`, `network`, `blender`) | The acceptance command with Hopscotch, Blender and real TTS at final quality |

## Automated QA checks (`storyforge/qa/checks.py`)

A run passes QA when no issue has `error` or `critical` severity.

| Check | Issue codes | Threshold / rule |
|---|---|---|
| `shots_rendered`, `shot_frame_counts` | `shot_missing_render`, `shot_video_missing`, `shot_video_unreadable`, `shot_frame_count_mismatch`, `shot_resolution_mismatch` (errors); `shot_report_missing`, `unplanned_shot_results` (warnings) | Every planned shot renders. Frame count within 1 frame of the plan. Resolution matches |
| `final_exists` / `final_readable` | `final_missing`, `final_unreadable` (critical); `preview_missing` (warning) | ffprobe reads `final.mp4` and reports a nonzero duration |
| `final_resolution` | `final_resolution_mismatch` | Equals `RenderSettings` (1080x1920 at final quality) |
| `final_aspect_ratio` | `final_aspect_ratio` | 9:16 within 0.01 |
| `final_duration_timeline` | `final_duration_timeline_mismatch` | Within 0.25 s of the planned timeline |
| `final_duration_target` | `final_duration_target_mismatch` (warning) | Within max(5 s, 12% of the requested duration). A miss is only a warning: narration plays at its natural pace |
| `final_duration_range` | `final_duration_out_of_range` | The final video lasts 90-150 s |
| `final_streams` | `final_missing_stream` | Has both a video and an audio stream |
| `final_pix_fmt` / `final_codec` | `final_pix_fmt`, `final_codec` | `yuv420p`, H.264 |
| `no_long_silence` | `long_silence` | `silencedetect` at -45 dB. No silence longer than 2.0 s, except in the last 1.5 s |
| `no_black_frames` | `black_frames` | `blackdetect` (d=0.4, pix_th=0.08). Ignores the first 0.3 s and last 1.2 s. Reports runs of 0.2 s or longer |
| `no_frozen_frames` | `frozen_frames` | `freezedetect` (n=0.0015, d=2.5). Ignores the last 1.2 s. A warning for intentionally static shots (static presets with idle clips), an error otherwise |
| `captions_safe_zone` | `captions_missing`, `captions_empty`, `captions_outside_safe_zone` | Every caption box stays inside top 0.12 / bottom 0.78 / left 0.08 / right 0.92 of the frame |
| `captions_match_narration` | `captions_narration_mismatch`, `captions_overflow_shot` (errors); `captions_minor_mismatch`, `burned_captions_mismatch` (warnings) | Caption words match the spoken words (a word-similarity ratio of 0.97 or more counts as minor). The ASS events match at 0.9 or more. No segment ends after its shot |
| `narration_covers_story`, `shot_audio_present` | `narration_incomplete`, `shot_audio_missing` (errors); `narration_minor_divergence` (warning) | The shots' narration reproduces the story narration (similarity and coverage of 0.9 or more is minor). Every spoken shot has audio |
| `shot_timing` | `narration_overflow` | Each shot lasts at least lead-in + spoken audio (0.02 s grace) |
| `opening_line_early` | `opening_line_late` (warning) | The first spoken word starts before 1.0 s (normally ~0.14 s: 0.1 s lead-in + the 40 ms trim pad). A warning because there is no deterministic repair; the validator also warns when `shot_01` has no narration |
| `characters_consistent` | `character_color_mismatch`, `character_colors_inconsistent` (errors); `character_colors_unreported` (warning) | Colors the renderer applied equal the `CharacterSpec` colors and stay identical across shots |
| `characters_visible` | `character_color_not_visible` (warning) | Keyframe pixels inside each actor's screen box show the character's colors (1.2% or more presence) |
| `no_missing_materials`, `no_magenta`, `brightness` | `missing_materials`, `magenta_pixels` (errors); `dark_frames`, `overexposed_frames` (warnings) | The render report lists no unmaterialed objects. Magenta pixels make up 2% or less. Mean luma is at least 0.08 and at most 0.9, and blown-out pixels make up 35% or less |
| `recognizable_ending` | `ending_beat_missing`, `story_ending_empty`, `ending_unfinished_sentence`, `final_shot_too_short` | The final shot is an ending beat, ends on a complete sentence, and lasts 2.5 s or more |
| `final_frame_intentional` | `final_hold_short` (error); `final_frame_not_faded` (warning) | The final hold is 1.0 s or more, and speech ends at least 0.8 s before the end. The last frame fades relative to 1.6 s before the end |
| `contact_sheet` | `contact_sheet_skipped` (warning) | Writes `qa/contact_sheet.png` |

Before rendering, `pipeline/validation.py` (validator) and the critic agent gate the plan. They are summarized in
[architecture.md](architecture.md).

Issues tied to specific shots, and covered by `qa/repair_planner.py` (`REPAIRABLE_CODES`), trigger up to 2
targeted repair cycles. Each cycle re-renders only the affected shots. Runtime issues
(`final_duration_target_mismatch`, `final_duration_out_of_range`) never trigger a repair: shots are not squeezed
or stretched to hit a number.

## Benchmark methodology (`benchmarks/`)

- **Prompt set:** `prompts.json` holds 10 fixed premises (`version` 1, duration 120 s, seed 42). The premises suggest
  different settings (town, school, forest, store, hospital, plaza, bedroom) and moods.
- **Runner:** `run_benchmark.py` runs each prompt as its own `python -m storyforge` subprocess (`plan` for
  `--mode plan`, `generate --quality preview|final` otherwise) into `<output>/<id>/`.
  - Options include `--concurrency`, `--ids`, `--limit`, `--timeout` and `--resume`.
  - Each subprocess has a per-mode timeout: 1 h for plan, 4 h for preview, 8 h for final.
  - Results are written incrementally to `results.json`.
- **Status:** a run counts as `completed` when the exit code is 0 and `spec.json` (plan mode) or `final.mp4`
  (render modes) exists. Otherwise it is `failed`, `timeout` or `error`.
- **Report:** `make benchmark` (plan mode) and `make benchmark-full` (preview renders) also generate a Markdown
  report with `benchmarks.report`, written to `docs/benchmark-report.md` or `docs/benchmark-report-full.md`.

Per-prompt fields:

- status, exit code, wall runtime, failed stage and error
- title, mood, characters, locations
- story duration, shots, narration words, dialogue lines
- validator, critic and QA verdicts (initial and final) with blocking codes
- review rounds, QA cycles
- repairs (critic, QA, total)
- usage: model calls, prompt/completion/total tokens, estimated cost
- failed model calls and attempts
- TTS provider, output duration and resolution

Aggregates: completion rate, mean/median runtime, mean story duration, total model calls, total tokens and total
cost.

## Run metrics (`metrics.json`, `RunMetrics`)

| Field group | Fields |
|---|---|
| Run | `job_id`, `status`, `seed`, `model` |
| Timing | `total_runtime_s`, `stage_times_s`, `shot_render_times_s`, `render_time_s` |
| Model usage | `model_calls`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `estimated_cost_usd` |
| Audio | `tts_provider` |
| Repairs | `repair_count`, `critic_repair_count`, `qa_repair_count` |
| QA | `qa_failures`, `qa_passed` |
| Output | `output_duration_s`, `output_resolution`, `shot_count`, `narration_words` |
| Manual work | `manual_interventions` (always 0 for an automated run) |

`manifest.json` (`RunManifest`) adds:

- stage records, every `ModelCallRecord`, and prompt-template hashes
- shot cache keys and asset records
- tool versions, repairs and the TTS provider and voice

## Acceptance run results

See [docs/acceptance-results.md](acceptance-results.md).
