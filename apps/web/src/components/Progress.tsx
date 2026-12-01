import { useState } from "react";

import { ApiError } from "../api";
import { useJobStream } from "../hooks/useJobStream";
import { useNow } from "../hooks/useNow";
import { formatClock, parseTime } from "../lib/format";
import { TIMELINE_STAGES, stageLabel } from "../lib/stages";
import type { JobSummary } from "../types";

const BAR_BLOCKS = 24;

interface ProgressProps {
    job: JobSummary;
    onCancel: () => Promise<void>;
}

/** Live view of the one generating job: block progress bar, stage blocks, shot counter and Cancel. */
export function Progress({ job, onCancel }: ProgressProps) {
    const stream = useJobStream(job.id);
    const now = useNow(true, 1000);
    const [cancelling, setCancelling] = useState(false);
    const [error, setError] = useState<string | null>(null);

    const queued = job.status === "queued";
    const progress = Math.min(1, Math.max(stream.progress, job.progress));
    const stage = stream.currentStage ?? job.stage;
    const message = stream.message || job.message;
    const totalShots = stream.totalShots ?? job.total_shots;
    const shotIndex = job.shot_index;
    const started = parseTime(job.started_at);
    const elapsed = started ? (now - started) / 1000 : 0;
    const filled = Math.round(progress * BAR_BLOCKS);
    const currentIndex = TIMELINE_STAGES.findIndex((item) => item.name === stage);

    const cancel = async () => {
        if (!window.confirm("Cancel this video?")) {
            return;
        }
        setCancelling(true);
        setError(null);
        try {
            await onCancel();
        } catch (reason) {
            setError(reason instanceof ApiError ? reason.message : String(reason));
            setCancelling(false);
        }
    };

    return (
        <section className="vx-panel flex flex-col gap-5 p-5 sm:p-6">
            <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                    <p className="vx-label">{queued ? "Queued" : "Generating"}</p>
                    <p className="mt-1 line-clamp-2 text-sm text-slate-200">{job.title ?? job.prompt}</p>
                </div>
                <span className="font-pixel text-2xl text-amber-200">{Math.floor(progress * 100)}%</span>
            </div>

            <div className="flex gap-[3px]" role="progressbar" aria-valuenow={Math.floor(progress * 100)}>
                {Array.from({ length: BAR_BLOCKS }, (_, index) => (
                    <span
                        key={index}
                        className={`h-5 flex-1 ${
                            index < filled
                                ? "vx-block-grass"
                                : index === filled && !queued
                                  ? "vx-block-stone animate-blink"
                                  : "vx-block-stone opacity-50"
                        }`}
                    />
                ))}
            </div>

            <div className="grid grid-cols-7 gap-1.5">
                {TIMELINE_STAGES.map((item, index) => {
                    const state = stream.stages[item.name]?.status;
                    const done =
                        state === "completed" ||
                        state === "skipped" ||
                        (currentIndex >= 0 && index < currentIndex);
                    const active = item.name === stage && !done;
                    return (
                        <div key={item.name} className="flex flex-col items-center gap-1" title={item.detail}>
                            <span
                                className={`h-5 w-5 ${
                                    state === "failed"
                                        ? "vx-block-redstone"
                                        : done
                                          ? "vx-block-grass"
                                          : active
                                            ? "vx-block-gold animate-blink"
                                            : "vx-block-stone opacity-60"
                                }`}
                            />
                            <span className="text-center text-[9px] leading-tight text-slate-400">
                                {item.label}
                            </span>
                        </div>
                    );
                })}
            </div>

            <dl className="grid grid-cols-3 gap-2 text-center">
                <Stat label="Step" value={queued ? "—" : stageLabel(stage)} />
                <Stat
                    label="Shot"
                    value={
                        totalShots
                            ? `${String(shotIndex === null ? 0 : shotIndex + 1)}/${String(totalShots)}`
                            : "—"
                    }
                />
                <Stat label="Time" value={formatClock(elapsed)} />
            </dl>

            {message ? <p className="truncate font-mono text-[11px] text-slate-400">{message}</p> : null}
            {error ? <p className="vx-alert px-3 py-2 text-xs">{error}</p> : null}

            <button
                type="button"
                onClick={() => void cancel()}
                disabled={cancelling}
                className="vx-btn vx-btn-redstone py-2 font-pixel text-base disabled:opacity-50"
            >
                {cancelling ? "Cancelling…" : "Cancel"}
            </button>
        </section>
    );
}

function Stat({ label, value }: { label: string; value: string }) {
    return (
        <div className="vx-inset px-2 py-2">
            <dt className="text-[10px] uppercase tracking-widest text-slate-500">{label}</dt>
            <dd className="mt-0.5 truncate font-pixel text-sm text-slate-100">{value}</dd>
        </div>
    );
}
