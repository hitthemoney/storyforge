import { useState } from "react";

import { ApiError, artifactUrl } from "../api";
import type { JobSummary } from "../types";

interface ResultProps {
    job: JobSummary;
    onRetry: (job: JobSummary) => Promise<void>;
}

/** The selected finished job: the video when it succeeded, otherwise what went wrong and a Resume
 * (which reuses every cached stage). */
export function Result({ job, onRetry }: ResultProps) {
    const [error, setError] = useState<string | null>(null);
    const [busy, setBusy] = useState(false);
    const succeeded = job.status === "succeeded" && job.has_final;

    const retry = async () => {
        setBusy(true);
        setError(null);
        try {
            await onRetry(job);
        } catch (reason) {
            setError(reason instanceof ApiError ? reason.message : String(reason));
        } finally {
            setBusy(false);
        }
    };

    return (
        <section className="vx-panel flex flex-col gap-4 p-5 sm:p-6">
            <div>
                <p className="vx-label">{succeeded ? "Latest video" : job.status}</p>
                <p className="mt-1 line-clamp-2 text-sm text-slate-200">{job.title ?? job.prompt}</p>
            </div>
            {succeeded ? (
                <>
                    <video
                        key={job.id}
                        src={artifactUrl(job.id, "final.mp4")}
                        controls
                        playsInline
                        preload="metadata"
                        className="vx-inset mx-auto aspect-[9/16] max-h-[70vh] w-auto bg-black"
                    />
                    <a
                        href={artifactUrl(job.id, "final.mp4", true)}
                        className="vx-btn vx-btn-stone py-2 text-center font-pixel text-base"
                    >
                        Download MP4
                    </a>
                </>
            ) : (
                <>
                    {job.error ? (
                        <p className="vx-alert px-3 py-2 font-mono text-[11px]">{job.error}</p>
                    ) : null}
                    <button
                        type="button"
                        onClick={() => void retry()}
                        disabled={busy}
                        className="vx-btn vx-btn-stone py-2 font-pixel text-base disabled:opacity-50"
                    >
                        {busy ? "Starting…" : "Resume"}
                    </button>
                </>
            )}
            {error ? <p className="vx-alert px-3 py-2 text-xs">{error}</p> : null}
        </section>
    );
}
