/** Wire types shared with the FastAPI backend (apps/api/schemas.py and storyforge/events.py). */

export type StageStatus = "started" | "progress" | "completed" | "skipped" | "failed";

export type JobStatus = "queued" | "running" | "succeeded" | "failed" | "interrupted" | "cancelled";

export type JobAction = "generate" | "resume" | "retry";

export type ShotStatus = "pending" | "rendering" | "rendered" | "cached" | "failed";

export type Quality = "preview" | "final";

/** Dark moods the storyteller may pick by itself (Auto chooses among these, eerie by default). */
export type DarkMood = "eerie" | "tense" | "melancholy" | "mysterious" | "ominous";

/** Uplifting moods: used only when the user explicitly picks one; the story still carries tragedy. */
export type ExplicitMood = "heartwarming" | "whimsical" | "triumphant";

export type Mood = DarkMood | ExplicitMood;

/** One NDJSON event emitted by the StoryForge CLI (storyforge.events.Event). */
export interface PipelineEvent {
    job_id: string;
    timestamp: string;
    stage: string;
    status: StageStatus;
    progress: number;
    stage_progress: number | null;
    current_shot: string | null;
    shot_index: number | null;
    total_shots: number | null;
    artifact: string | null;
    message: string;
    error: string | null;
    data: Record<string, unknown>;
}

/** Payload of an SSE "progress" message. */
export interface StreamEnvelope {
    seq: number;
    attempt: number;
    event: PipelineEvent;
}

export interface StreamStatusMessage {
    status: JobStatus | "missing";
    attempt?: number;
    progress?: number;
    error?: string | null;
}

export interface StageState {
    name: string;
    status: string;
    started_at: string | null;
    finished_at: string | null;
    duration_s: number | null;
    message: string;
}

export interface ShotState {
    id: string;
    index: number;
    status: ShotStatus;
    keyframes: string[];
    thumbnail: string | null;
}

export interface CharacterSummary {
    id: string;
    name: string;
    role: string;
    description: string;
    swatches: string[];
    palette: Partial<Record<"skin" | "shirt" | "pants" | "shoes" | "jacket" | "accent" | "hair", string>>;
    hair_style: string;
    accessories: string[];
}

export interface DialogueSummary {
    speaker: string;
    text: string;
}

export interface ShotSummary {
    id: string;
    sequence: number | null;
    beat: string;
    description: string;
    duration_s: number | null;
    location: string;
    camera_preset: string;
    lighting_mood: string;
    narration: string;
    dialogue: DialogueSummary[];
    actors: string[];
}

export interface StorySummary {
    title: string;
    logline: string;
    premise: string;
    mood: string;
    theme: string;
    beats: { name: string; text: string }[];
    characters: CharacterSummary[];
    locations: { id: string; name: string; kind: string }[];
    shots: ShotSummary[];
    narration_words: number;
}

export interface OutputMetrics {
    status?: string;
    total_runtime_s?: number;
    render_time_s?: number;
    output_duration_s?: number | null;
    output_resolution?: string | null;
    shot_count?: number;
    narration_words?: number;
    model_calls?: number;
    total_tokens?: number;
    estimated_cost_usd?: number | null;
    tts_provider?: string | null;
    repair_count?: number;
    qa_passed?: boolean;
    qa_failures?: string[];
    manual_interventions?: number;
}

export interface JobSummary {
    id: string;
    status: JobStatus;
    action: JobAction;
    attempt: number;
    created_at: string;
    updated_at: string;
    started_at: string | null;
    finished_at: string | null;
    prompt: string;
    duration: number;
    mood: string | null;
    seed: number;
    model: string | null;
    quality: Quality;
    native_res?: boolean;
    half_fps?: boolean;
    motion_blur?: boolean;
    samples?: number | null;
    music?: string;
    progress: number;
    stage: string | null;
    message: string;
    current_shot: string | null;
    shot_index: number | null;
    total_shots: number | null;
    error: string | null;
    queue_position: number | null;
    title: string | null;
    has_final: boolean;
}

export interface JobDetail extends JobSummary {
    exit_code: number | null;
    stages: StageState[];
    shots: ShotState[];
    story: StorySummary | null;
    metrics: OutputMetrics | null;
    stderr_tail: string;
    event_count: number;
}

export interface Artifact {
    name: string;
    kind: string;
    size_bytes: number;
    modified_at: string;
    media_type: string;
    url: string;
    download_url: string;
}

export interface Health {
    ok: boolean;
    service: string;
    versions: Record<string, string>;
    queue_length: number;
    active_job_id: string | null;
    hopscotch_key_present: boolean;
    tools: Record<string, boolean>;
    frontend_built: boolean;
    jobs_by_status: Record<string, number>;
}

export interface JobRequest {
    prompt: string;
    duration: number;
    mood: Mood | "auto";
    seed: number;
    model: string | null;
    quality: Quality;
    native_res: boolean;
    half_fps: boolean;
    motion_blur: boolean;
    samples: number | null;
    music: string;
}

export interface MusicTrack {
    name: string;
    default: boolean;
}

export interface MusicList {
    tracks: MusicTrack[];
    default: string;
}

export const TERMINAL_STATUSES: readonly JobStatus[] = ["succeeded", "failed", "interrupted", "cancelled"];

export function isTerminal(status: JobStatus): boolean {
    return TERMINAL_STATUSES.includes(status);
}
