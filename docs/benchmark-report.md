# StoryForge benchmark report

Mode: **plan** (`storyforge plan`), target duration 60 s, seed 42, concurrency 4. Started 2026-11-13T20:56:29+00:00, finished 2026-11-13T21:19:37+00:00.

## Summary

| Metric | Value |
|---|---|
| Completion rate | 10/10 (100%) - completed 10 |
| Mean wall runtime | 516.1 s |
| Median wall runtime | 473.3 s |
| Max wall runtime | 842.9 s |
| Mean story duration (completed) | 66.08 s |
| Story duration range | 61.79 - 69.42 s |
| Story duration within 10% of target | 4/10 (40%) |
| Mean shots / narration words | 18.6 / 161.6 |
| Validator passed (final) | 10/10 (100%) |
| Continuity critic passed (final) | 9/10 (90%) |
| Automated QA passed | not run in this mode |
| Runs needing repair | 4 (5 repair iterations) |
| Model calls / tokens | 40 / 957,562 |
| Estimated cost | $8.7757 total, $0.8776 mean |

## Per prompt

| ID | Status | Runtime (s) | Story (s) | Shots | Words | Validator | Critic | QA | Repairs | Model calls | Tokens | Cost |
|---|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| `lie_numbers` | completed | 842.9 | 67.62 | 19 | 166 | pass | pass | - | 1 | 5 | 104,441 | $0.9298 |
| `shadow_debt` | completed | 425.6 | 65.00 | 19 | 160 | pass | pass | - | 0 | 3 | 88,351 | $0.8281 |
| `kindness_glow` | completed | 521.7 | 61.79 | 18 | 153 | pass | pass | - | 1 | 5 | 107,893 | $0.9481 |
| `last_day_school` | completed | 598.5 | 66.92 | 18 | 158 | pass | fail (2) | - | 2 | 7 | 127,983 | $1.1082 |
| `forest_echo` | completed | 508.4 | 69.42 | 20 | 161 | pass | pass | - | 1 | 5 | 109,252 | $0.9495 |
| `store_time` | completed | 404.7 | 62.79 | 17 | 157 | pass | pass | - | 0 | 3 | 78,146 | $0.7599 |
| `hospital_colors` | completed | 480.0 | 67.50 | 19 | 169 | pass | pass | - | 0 | 3 | 92,243 | $0.8781 |
| `plaza_clock` | completed | 466.6 | 69.25 | 19 | 163 | pass | pass | - | 0 | 3 | 80,050 | $0.7826 |
| `bedroom_monster` | completed | 459.0 | 63.67 | 19 | 164 | pass | pass | - | 0 | 3 | 79,868 | $0.7844 |
| `new_kid_rule` | completed | 453.5 | 66.83 | 18 | 165 | pass | pass | - | 0 | 3 | 89,335 | $0.8069 |

## Stories

- `lie_numbers` - *In this town, every lie appears as a number above your head, but one quiet child is born with a number that never changes* -> **The Frozen Four** (4 characters, 3 locations, 3 dialogue lines, TTS macos_say)
- `shadow_debt` - *Every time you break a promise, your shadow grows one block taller* -> **The Tall Shadow of Milo Fenn** (4 characters, 3 locations, 3 dialogue lines, TTS macos_say)
- `kindness_glow` - *In a village where kind acts make you glow, the brightest person has never smiled* -> **The Girl Who Never Smiled** (3 characters, 2 locations, 1 dialogue lines, TTS macos_say)
- `last_day_school` - *On the last day of school, every student can see how many friends they will keep* -> **The Number Over Our Heads** (4 characters, 2 locations, 1 dialogue lines, TTS macos_say)
- `forest_echo` - *A forest that repeats back your secrets one day later* -> **The Forest That Listens Twice** (3 characters, 3 locations, 2 dialogue lines, TTS macos_say)
- `store_time` - *A corner store that sells extra minutes, but the price is a memory* -> **The Minute Shop** (3 characters, 2 locations, 2 dialogue lines, TTS macos_say)
- `hospital_colors` - *In this hospital, everyone's heart color shows how scared they are* -> **Hearts of Glass** (4 characters, 2 locations, 1 dialogue lines, TTS macos_say)
- `plaza_clock` - *The town plaza clock stops whenever someone tells the truth* -> **The Honest Clock** (4 characters, 2 locations, 4 dialogue lines, TTS macos_say)
- `bedroom_monster` - *A kid discovers the monster under the bed is afraid of the dark too* -> **The Light Under the Bed** (3 characters, 1 locations, 1 dialogue lines, TTS macos_say)
- `new_kid_rule` - *In this classroom, whoever speaks last each day loses their voice until tomorrow* -> **The Last Word** (4 characters, 1 locations, 1 dialogue lines, TTS macos_say)

## Failures, blocking issues and warnings

- `lie_numbers`: critic (first pass): `ending_number_not_shown`
- `kindness_glow`: critic (first pass): `premature_smile_undercuts_twist`
- `last_day_school`: critic (first pass): `climax_number_merge_not_shown`; critic (final): `jax_number_continuity_contradiction`, `missing_dialogue_for_quoted_narration`; warning: review issues remain after 2 repair iterations: jax_number_continuity_contradiction, missing_dialogue_for_quoted_narration
- `forest_echo`: critic (first pass): `continuity_run_repeated`, `narration_location_mismatch`

Unresolved blocking issue codes across runs (final reports):

- `critic:jax_number_continuity_contradiction`: 1
- `critic:missing_dialogue_for_quoted_narration`: 1

## Methodology

Each prompt in `benchmarks/prompts.json` was run by `benchmarks/run_benchmark.py` as a separate subprocess of the real CLI (`python -m storyforge plan --json-events`) with the same target duration and seed, writing to `<output>/<id>/`. Runtime is wall-clock time of the subprocess as measured by the harness, with 4 prompts running concurrently, so it includes provider latency and contention between parallel runs. Story duration is the sum of the planned shot durations in `spec.json` after narration timing; shots and narration words come from the same spec. Validator and critic columns show the final review round (after up to two automatic repair iterations); `fail (n)` means n distinct blocking (error/critical) issue codes remained. Repairs count critic/validator repair iterations plus QA repair cycles. Model calls, tokens and estimated cost come from `metrics.json` (per-call token usage reported by the LLM provider). Cost is the provider-reported cost when the response carries one, otherwise tokens priced at the configured rate (default $3 / $15 per million input / output tokens, `HOPSCOTCH_PRICE_*_PER_MTOK`), so it is an estimate, not an invoice; `n/a` means no usage was reported. A run is `completed` when the CLI exited 0 and produced `spec.json`.

Plan mode stops before rendering, so it measures the writer, director, deterministic planner, validator, continuity critic, repair loop and narration timing (TTS) only; automated video QA does not run and is shown as `-`.
