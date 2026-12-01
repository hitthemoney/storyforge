import { useEffect, useState, type SyntheticEvent, type ReactNode } from "react";

import { ApiError } from "../api";
import { MOOD_GROUPS } from "../lib/moods";
import type { JobRequest, Mood, MusicList } from "../types";

const DRAFT_KEY = "storyforge.draft.v3";

interface Draft {
    prompt: string;
    duration: number;
    mood: "auto" | Mood;
    seed: number;
    samples: number;
    final: boolean;
    nativeRes: boolean;
    halfFps: boolean;
    motionBlur: boolean;
    music: string;
}

const DEFAULT_DRAFT: Draft = {
    prompt: "",
    duration: 120,
    mood: "auto",
    seed: 42,
    samples: 16,
    final: true,
    nativeRes: false,
    halfFps: false,
    motionBlur: true,
    music: "auto",
};

const ADVANCED_KEYS = ["samples", "seed", "final", "nativeRes", "halfFps", "motionBlur", "music"] as const;

function loadDraft(): Draft {
    try {
        const raw = window.localStorage.getItem(DRAFT_KEY);
        if (raw) {
            return { ...DEFAULT_DRAFT, ...(JSON.parse(raw) as Partial<Draft>) };
        }
    } catch {
        // Storage can be unavailable (private window); the defaults are fine.
    }
    return DEFAULT_DRAFT;
}

function saveDraft(draft: Draft): void {
    try {
        window.localStorage.setItem(DRAFT_KEY, JSON.stringify(draft));
    } catch {
        // Ignore: the draft is only a convenience.
    }
}

interface GeneratorProps {
    music: MusicList | null;
    onSubmit: (request: JobRequest) => Promise<void>;
    offline: boolean;
}

export function Generator({ music, onSubmit, offline }: GeneratorProps) {
    const [draft, setDraft] = useState<Draft>(loadDraft);
    const [error, setError] = useState<string | null>(null);
    const [sending, setSending] = useState(false);
    const [advanced, setAdvanced] = useState(false);

    useEffect(() => saveDraft(draft), [draft]);

    const changed = ADVANCED_KEYS.filter((key) => draft[key] !== DEFAULT_DRAFT[key]).length;

    const set = <K extends keyof Draft>(key: K, value: Draft[K]) => {
        setDraft((previous) => ({ ...previous, [key]: value }));
    };

    const promptOk = draft.prompt.trim().length >= 3;

    const submit = async (event: SyntheticEvent) => {
        event.preventDefault();
        if (!promptOk || sending) {
            return;
        }
        setSending(true);
        setError(null);
        try {
            await onSubmit({
                prompt: draft.prompt.trim(),
                duration: draft.duration,
                mood: draft.mood,
                seed: draft.seed,
                model: null,
                quality: draft.final ? "final" : "preview",
                native_res: draft.nativeRes,
                half_fps: draft.halfFps,
                motion_blur: draft.motionBlur,
                samples: draft.samples,
                music: draft.music,
            });
        } catch (reason) {
            setError(reason instanceof ApiError ? reason.message : String(reason));
        } finally {
            setSending(false);
        }
    };

    return (
        <form onSubmit={(event) => void submit(event)} className="vx-panel flex flex-col gap-5 p-5 sm:p-6">
            <label className="flex flex-col gap-2">
                <span className="vx-label">Premise</span>
                <textarea
                    value={draft.prompt}
                    onChange={(event) => set("prompt", event.target.value)}
                    rows={3}
                    maxLength={600}
                    placeholder="In this town, every lie appears as a number above your head…"
                    className="vx-input resize-none px-3 py-2 text-sm leading-relaxed"
                />
            </label>

            <Slider
                label="Length"
                value={draft.duration}
                min={90}
                max={150}
                step={5}
                display={`${String(draft.duration)} s`}
                onChange={(value) => set("duration", value)}
            />

            <div className="flex flex-col gap-3">
                <span className="vx-label">Mood</span>
                {MOOD_GROUPS.map((group) => (
                    <div key={group.title} className="flex flex-col gap-1.5">
                        <span className="text-[11px] text-slate-400">
                            {group.title}
                            {group.hint ? <span className="text-slate-500"> · {group.hint}</span> : null}
                        </span>
                        <div className="flex flex-wrap gap-2">
                            {group.options.map((option) => (
                                <button
                                    key={option.value}
                                    type="button"
                                    onClick={() => set("mood", option.value)}
                                    className={`vx-btn px-3 py-1 text-xs ${draft.mood === option.value ? "vx-btn-grass" : "vx-btn-stone"}`}
                                >
                                    {option.label}
                                </button>
                            ))}
                        </div>
                    </div>
                ))}
            </div>

            <div className="vx-inset">
                <button
                    type="button"
                    aria-expanded={advanced}
                    onClick={() => setAdvanced((open) => !open)}
                    className="flex w-full items-center justify-between px-3 py-2.5"
                >
                    <span className="vx-label">{advanced ? "▾" : "▸"} Advanced</span>
                    <span className="text-[11px] text-slate-400">
                        {changed ? `${String(changed)} changed` : "all defaults"}
                    </span>
                </button>
                {advanced ? (
                    <div className="flex flex-col gap-4 px-3 pb-4 pt-1">
                        <Choice
                            label="Quality"
                            value={draft.final}
                            options={[
                                { value: false, label: "Preview", hint: "quick draft" },
                                { value: true, label: "Final", hint: "full render" },
                            ]}
                            defaultValue={DEFAULT_DRAFT.final}
                            onChange={(value) => set("final", value)}
                        />
                        <Choice
                            label="Resolution"
                            value={draft.nativeRes}
                            options={[
                                { value: false, label: "720p → 1080p", hint: "faster, upscaled" },
                                { value: true, label: "Native 1080p", hint: "~3× slower" },
                            ]}
                            defaultValue={DEFAULT_DRAFT.nativeRes}
                            onChange={(value) => set("nativeRes", value)}
                        />
                        <Choice
                            label="Frame rate"
                            value={draft.halfFps}
                            options={[
                                { value: false, label: "24 fps", hint: "smooth" },
                                { value: true, label: "12 fps", hint: "doubled, ~2× faster" },
                            ]}
                            defaultValue={DEFAULT_DRAFT.halfFps}
                            onChange={(value) => set("halfFps", value)}
                        />
                        <Choice
                            label="Motion blur"
                            value={draft.motionBlur}
                            options={[
                                { value: true, label: "On", hint: "cinematic" },
                                { value: false, label: "Off", hint: "crisp, a bit faster" },
                            ]}
                            defaultValue={DEFAULT_DRAFT.motionBlur}
                            onChange={(value) => set("motionBlur", value)}
                        />
                        <Slider
                            label="Samples"
                            value={draft.samples}
                            min={8}
                            max={64}
                            step={8}
                            display={`${String(draft.samples)}${draft.samples === DEFAULT_DRAFT.samples ? " (default)" : ""}`}
                            onChange={(value) => set("samples", value)}
                        />
                        <Slider
                            label="Seed"
                            value={draft.seed}
                            min={0}
                            max={999}
                            step={1}
                            display={String(draft.seed)}
                            onChange={(value) => set("seed", value)}
                            extra={
                                <button
                                    type="button"
                                    title="Random seed"
                                    onClick={() => set("seed", Math.floor(Math.random() * 1000))}
                                    className="vx-btn vx-btn-stone px-2 py-0.5 text-xs"
                                >
                                    roll
                                </button>
                            }
                        />
                        <label className="flex items-center justify-between gap-3">
                            <span className="vx-label">Music</span>
                            <select
                                value={draft.music}
                                onChange={(event) => set("music", event.target.value)}
                                className="vx-input max-w-[65%] truncate px-2 py-1 text-xs"
                            >
                                <option value="auto">
                                    Default{music?.default ? ` (${music.default})` : ""}
                                </option>
                                {(music?.tracks ?? []).map((track) => (
                                    <option key={track.name} value={track.name}>
                                        {track.name}
                                    </option>
                                ))}
                                <option value="procedural">Procedural score</option>
                                <option value="none">No music</option>
                            </select>
                        </label>
                        {changed ? (
                            <button
                                type="button"
                                onClick={() =>
                                    setDraft((previous) => ({
                                        ...previous,
                                        ...Object.fromEntries(
                                            ADVANCED_KEYS.map((key) => [key, DEFAULT_DRAFT[key]]),
                                        ),
                                    }))
                                }
                                className="vx-btn vx-btn-stone self-start px-3 py-1 text-xs"
                            >
                                Reset to defaults
                            </button>
                        ) : null}
                    </div>
                ) : null}
            </div>

            {error ? <p className="vx-alert px-3 py-2 text-xs">{error}</p> : null}

            <button
                type="submit"
                disabled={!promptOk || sending || offline}
                className="vx-btn vx-btn-gold py-3 font-pixel text-lg tracking-wide disabled:cursor-not-allowed disabled:opacity-50"
            >
                {sending ? "Starting…" : offline ? "Server offline" : "Generate"}
            </button>
        </form>
    );
}

interface SliderProps {
    label: string;
    value: number;
    min: number;
    max: number;
    step: number;
    display: string;
    onChange: (value: number) => void;
    extra?: ReactNode;
}

function Slider({ label, value, min, max, step, display, onChange, extra }: SliderProps) {
    const fill = ((value - min) / (max - min)) * 100;
    return (
        <label className="flex flex-col gap-2">
            <span className="flex items-center justify-between gap-2">
                <span className="vx-label">{label}</span>
                <span className="flex items-center gap-2">
                    {extra}
                    <span className="font-pixel text-base text-amber-200">{display}</span>
                </span>
            </span>
            <input
                type="range"
                min={min}
                max={max}
                step={step}
                value={value}
                onChange={(event) => onChange(Number(event.target.value))}
                className="vx-range"
                style={{ "--fill": `${String(fill)}%` } as React.CSSProperties}
            />
        </label>
    );
}

interface ChoiceOption {
    value: boolean;
    label: string;
    hint: string;
}

/** Two-way block switch that shows both options, which one is picked, and which one is the default. */
function Choice({
    label,
    value,
    options,
    defaultValue,
    onChange,
}: {
    label: string;
    value: boolean;
    options: readonly ChoiceOption[];
    defaultValue: boolean;
    onChange: (value: boolean) => void;
}) {
    return (
        <div className="flex flex-col gap-1.5" role="radiogroup" aria-label={label}>
            <span className="vx-label">{label}</span>
            <div className="grid grid-cols-2 gap-2">
                {options.map((option) => {
                    const picked = option.value === value;
                    return (
                        <button
                            key={option.label}
                            type="button"
                            role="radio"
                            aria-checked={picked}
                            onClick={() => onChange(option.value)}
                            className={`vx-btn flex flex-col items-start px-2.5 py-1.5 text-left ${picked ? "vx-btn-grass" : "vx-btn-stone opacity-70"}`}
                        >
                            <span className="flex w-full items-center justify-between gap-1 text-xs font-semibold">
                                {option.label}
                                {option.value === defaultValue ? (
                                    <span className="bg-black/30 px-1 text-[9px] font-normal uppercase tracking-wider">
                                        default
                                    </span>
                                ) : null}
                            </span>
                            <span className="text-[10px] font-normal text-white/80">{option.hint}</span>
                        </button>
                    );
                })}
            </div>
        </div>
    );
}
