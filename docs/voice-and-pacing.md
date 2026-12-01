# Voice and pacing (REVISE2)

REVISE2 asked for a tighter, faster film and a narrator with more enthusiasm and audible emotion. This page
records what changed and the measurements behind each number. Nobody listened to the audio while tuning it, so
every choice rests on numbers measured from the synthesized audio.

## Pace

| Setting | Before | Now | Where |
|---|---|---|---|
| Speech speed (all voices, pitch unchanged) | 1.0 | **1.1** (`STORYFORGE_TTS_SPEED`) | `audio/base.py` `TTSProvider.tts_speed()` |
| Narration lead-in | 0.25 s | **0.1 s** | `storyforge/timing.py` |
| Air after speech (tail) | 0.35 s | **0.2 s** | `storyforge/timing.py` |
| Final hold | 1.6 s | 1.6 s | `storyforge/timing.py` |
| Seconds per shot | 3.5-4.5 | **3.0-3.5** (34-40 shots for 120 s, 42-50 for 150 s) | `models/specs.py` |
| Longest shot | 8 s | **6 s** for non-final shots; final shot up to 8 s | `MAX_SHOT_DURATION_S`, `MAX_FINAL_SHOT_DURATION_S` |
| Narration words per shot | 16 | **12** | `MAX_NARRATION_WORDS_PER_SHOT` |
| Narration word band (storyteller) | 2.65-3.0 words/s (REVISE2) | **2.333-3.0** (target 2.708; STORYREVISOR.md: 280-360 words for 120 s, preferred 300-350) | `WORDS_PER_120S_*`, `WORDS_PER_SECOND_*` |
| `MAX_SHOTS` | 48 | 50 (the `shot_NN` id pattern allows 99) | `models/specs.py` |

How the speed is applied:

- In-process Kokoro and an OpenAI-compatible server (for example Kokoro-FastAPI or `scripts/kokoro_server.py`)
  get it as the `speed` parameter.
- ElevenLabs gets its `speed` setting, clipped to 0.7-1.2.
- macOS `say` gets its `-r` words-per-minute rate scaled by the same factor.

The speed is recorded as `tts_speed` in `manifest.json` and `metrics.json`. It is part of the narration
checkpoint signature and of every per-shot TTS cache key, so changing it re-synthesizes the audio.

**Never cutting speech.** A non-final shot whose measured speech needs more than 6 s is stretched up to the 8 s
hard limit rather than cut. The validator reports it as the `shot_long_for_pace` warning so it can be split. The
director's word limiter prevents this in the normal case:

1. It splits an overloaded shot.
2. If the shot count is already at its maximum, it merges a light pair of shots elsewhere to make room.
3. As a last resort, it re-cuts the narration across the smallest window of neighbouring shots that can hold
   it.

Retiming still never compresses a shot or cuts the ending.

**Opening line within 1 s.** The first word plays at about 0.1 s lead-in + 0.04 s silence-trim pad = 0.14 s. The
video fades in over 0.25 s and the audio over 0.05 s, so the line is audible at once. The QA check
`opening_line_early` warns (`opening_line_late`) when the first spoken word starts at or after 1.0 s, and the
validator warns when `shot_01` has no narration. It is a warning, not an error, because the late line is a pacing
flaw rather than a broken video, and moving narration needs a re-storyboard rather than a deterministic fix.

### Word band calibration (Kokoro, speed 1.1)

Measured with `kokoro-onnx`, the narrator voice at +2 semitones, after the pipeline's silence trim:

| Measurement | Words per second |
|---|---|
| 14 short sample sentences, `af_heart` at speed 1.0 | 3.48 (8 of the sentences) |
| 14 short sample sentences, `af_heart` at speed 1.1 | 3.72 |
| 14 short sample sentences, `af_sarah` at speed 1.1 | 3.72 |
| Real LLM narration (157 words, `runs/acceptance-story`), cut into 16 shots of about 10 words, `af_sarah` at speed 1.1 | **3.47** spoken; **3.04** per second of natural runtime (with the 0.1 s + 0.2 s gaps and the final hold) |

Kokoro's `speed` parameter shortens speech less than it suggests: 1.1 is about 5.5% faster, not 10%.

### Word band (STORYREVISOR.md IV)

STORYREVISOR.md governs story length. A 120 s story allows 280-360 spoken words and prefers 300-350. The band
scales linearly with the requested duration:

| Duration | Allowed (`word_target_range`) | Preferred (`preferred_word_range`) | Target (`word_target`) |
|---|---|---|---|
| 90 s | 210-270 | 225-262 | 244 |
| 120 s | 280-360 | 300-350 | 325 |
| 150 s | 350-450 | 375-438 | 406 |

The formulas are allowed = `round(d*280/120)`-`round(d*360/120)` and preferred = `round(d*300/120)`-`round(d*350/120)`.
In words per second of runtime, the minimum is about 2.333, the target about 2.708 and the maximum 3.0.

The storyteller's deterministic checks treat a narration outside the allowed band as an error and ask for a
rewrite. The validator's `word_count` check uses the same band. At the measured 3.47 spoken words/s, plus the
per-shot gaps and the final hold, the natural runtime is:

| Duration | Minimum words | Target | Maximum words |
|---|---|---|---|
| 90 s | 70 s | 80 s | 88 s |
| 120 s | 93 s | 106 s | 116 s |
| 150 s | 116 s | 132 s | 145 s |

Retiming pads each shot by up to 40% toward the requested duration and never compresses, so every story in the
band fits the 90-150 s limits. Even the 3.0 ceiling at 150 s (450 words, about 145 s) stays under the 150 s QA
limit. The final duration mismatch against the request is a QA warning only.

## Narrator voice: measured expressiveness

The method:

- Each candidate voice read 14 eerie sample sentences at speed 1.1, then went through the +2 st `rubberband` shift
  and the pipeline trim.
- An autocorrelation pitch tracker (40 ms frames, 10 ms hop, 80-600 Hz, voiced when the autocorrelation peak is
  0.5 or more, octave jumps over 5 st from the local median rejected) gave the F0 track.
- Expressiveness proxies are the F0 standard deviation and the 5-95% F0 range in semitones, plus the standard
  deviation of frame energy in dB.

| Voice | Mean F0 (Hz) | F0 std (st) | F0 range (st) | Energy std (dB) | Words/s |
|---|---|---|---|---|---|
| **af_sarah** | 226 | **3.77** | **12.13** | 4.37 | 3.72 |
| af_heart (previous default) | 233 | 3.03 | 10.26 | 5.01 | 3.72 |
| af_jessica | 249 | 3.46 | 10.75 | 4.31 | 4.07 |
| af_bella | 229 | 2.44 | 7.27 | 6.02 | 3.62 |
| af_sky | 190 | 3.55 | 11.47 | 5.10 | 3.69 |
| af_nova | 191 | 3.12 | 10.03 | 4.84 | 3.73 |
| af_kore (8-sentence set) | 180 | 4.09 | 13.84 | 5.05 | 3.72 |
| af_nicole (8-sentence set) | 201 | 5.04 | 13.62 | 5.91 | 2.43 |

Notes on the less suitable voices:

- `af_nicole` is a slow, whispery voice, and its high pitch variance comes from breathiness.
- `af_kore` and the `af_sky`/`af_nova` pair sit around 180-190 Hz after the shift, which sounds older than the
  eerie-kid target.
- Blends of voice styles did not help. For example, 0.6 `af_heart` + 0.4 `af_jessica` gave an F0 std of 3.09 st.

**Decision:** `af_sarah` has the most pitch movement of the young-pitched voices (mean F0 220 Hz or more after
the shift). Compared with `af_heart`, its F0 std is 24% higher and its F0 range 18% wider, at a similar pitch and
pace. Its energy variation is somewhat lower. It is now the default Kokoro narrator.

`af_heart` remains available with `STORYFORGE_KOKORO_VOICE=af_heart`, or `STORYFORGE_TTS_VOICE=af_heart` for a
Kokoro server. It is Kokoro's highest-graded voice and moves into the character voice pool.

Text sent to TTS keeps `!`, `?`, em dashes and ellipses, because Kokoro uses them for prosody. The writer prompt now
asks for them where a line should rise, break or trail off.

## Emotion-aware delivery

Two new fields carry the delivery:

- `DialogueLine.delivery` is one of `neutral | yell | whisper | sad | afraid | angry | excited | cold`, with
  default `neutral`.
- `ShotSpec.narration_delivery` (also on `ShotDraft` and `ShotPatch`) holds the shot's dominant emotion.

Both are optional, so older specs still load.

The director prompt asks for both fields, and the shot vocabulary lists the values. When a tag is neutral, the
acting decides: a sad or crying, afraid or angry expression on the speaking actor (or, for narration, the most
common one in the shot) selects `sad`, `afraid` or `angry`.

`storyforge/audio/delivery.py` maps each delivery to synthesis parameters. Character lines use full strength. The
narrator uses half strength: speed and pitch move halfway, the filters drop out, and there is no saturation.

| Delivery | Speed x | Pitch (st) | Gain (dB) | Dynamics (FFmpeg) |
|---|---|---|---|---|
| yell | 1.12 | +1.5 | +5 | `acompressor` (about -12 dBFS, 2.5:1), `asoftclip` tanh, `alimiter` 0.89; text forced to end in `!` |
| angry | 1.08 | +0.5 | +3 | compressor + limiter |
| excited | 1.10 | +1.0 | +2 | `treble` +2 dB at 4.5 kHz, limiter |
| sad | 0.88 | -1.0 | -3 | `lowpass` 5.2 kHz |
| whisper | 0.92 | 0 | -4 | `highpass` 320 Hz, `treble` +3 dB (lows removed, no added noise) |
| afraid | 1.05 | +1.0 | 0 | `tremolo` 6 Hz, depth 0.18 |
| cold | 0.95 | -0.5 | -1 | none |

How the parameters are applied:

- The speed multiplies `STORYFORGE_TTS_SPEED` at synthesis.
- The pitch offset is added to the voice's own shift and applied with `rubberband` (tempo preserved) in the same
  FFmpeg pass as the dynamics.
- The pass keeps the exact sample count, so shot durations, retiming and caption word timings all come from the
  processed audio.
- The final mix normalizes the whole narration bus, not each clip, so relative gains survive.

Character voices stay distinct stock voices. Yelled dialogue captions are drawn 12% larger in yellow.

### Real Kokoro sanity check

The same line, "Get away from the well, it is not your brother.", went through `synthesize_shot` with speed 1.1:

| Voice | Delivery | Duration | RMS | Mean F0 |
|---|---|---|---|---|
| narrator `af_sarah` +2 st | neutral | 2.13 s | -21.3 dBFS | 222 Hz |
| | yell | 2.07 s | -18.0 dBFS | 240 Hz |
| | sad | 2.28 s | -23.8 dBFS | 212 Hz |
| | whisper | 2.19 s | -26.6 dBFS | 226 Hz |
| | afraid | 2.09 s | -22.7 dBFS | 234 Hz |
| character `am_michael` | neutral | 2.41 s | -23.4 dBFS | (low voice, F0 track unreliable) |
| | yell | 2.20 s | -19.9 dBFS | |
| | sad | 2.66 s | -26.9 dBFS | |
| | whisper | 2.55 s | -29.8 dBFS | |

The results:

- Yelling is louder (+3.3 to +3.5 dB RMS after the limiter), higher (+18 Hz, about +1.4 st, for the narrator) and
  shorter.
- Sad is quieter, lower and 7-10% longer.
- Whisper is the quietest.

The measurement scripts are reproducible with `kokoro-onnx` installed. They use the same tracker as above and
are not part of the test suite.

## Update: no default pitch shift for Kokoro

On listening, the +2 semitone shift made the Kokoro narrator sound raspy and slightly unnatural (typical
phase-vocoder artifacts on speech). Kokoro's default narrator pitch shift is now 0. `STORYFORGE_VOICE_PITCH` still
applies a shift when wanted, and every shift (narrator, `say`, delivery offsets) now uses speech-friendly
`rubberband` settings (`transients=smooth:detector=soft:window=long`). The measurements above were taken at +2 st.

## Update: narrator matched to the protagonist

After listening tests, the narrator is chosen once per story from the protagonist's gender (inferred from the
protagonist's voice hint, description and name) and stays the same for every shot:

- female protagonist: `af_heart`, raised 1 semitone;
- any other protagonist (male or unknown): `am_puck`, no shift.

Pitch shifts now use the clean resample method (`asetrate` + `atempo`, tempo preserved): rubberband sounded raspy
with its default window and reverb-like with the long window. `STORYFORGE_KOKORO_VOICE` (or `STORYFORGE_TTS_VOICE`
for a Kokoro server) turns the automatic choice off; `STORYFORGE_VOICE_PITCH` overrides the pitch.
