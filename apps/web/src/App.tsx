import { useCallback } from "react";

import { api } from "./api";
import { Generator } from "./components/Generator";
import { Progress } from "./components/Progress";
import { Result } from "./components/Result";
import { Sky } from "./components/Sky";
import { useSelectedJob } from "./hooks/useHashRoute";
import { usePolling } from "./hooks/usePolling";
import type { JobRequest, JobSummary } from "./types";

/**
 * One page, driven entirely by server state: if a job is queued or running it is shown with a Cancel
 * button and the generator is hidden, so reloading the page always shows the same thing and only one
 * video can be generating at a time (the API enforces that too).
 */
export function App() {
    const jobs = usePolling("jobs", () => api.listJobs(12), 2000);
    const music = usePolling("music", api.listMusic, 0);
    const [selectedId, selectJob] = useSelectedJob();
    const refresh = jobs.refresh;

    const list = jobs.data?.jobs ?? [];
    const active = list.find((job) => job.status === "queued" || job.status === "running") ?? null;
    const finished = list.filter((job) => job.status !== "queued" && job.status !== "running");
    const shown = finished.find((job) => job.id === selectedId) ?? finished[0] ?? null;
    const offline = jobs.error?.kind === "network";

    const submit = useCallback(
        async (request: JobRequest) => {
            try {
                await api.createJob(request);
            } finally {
                refresh();
            }
        },
        [refresh],
    );

    const cancel = useCallback(
        async (job: JobSummary) => {
            await api.cancelJob(job.id);
            selectJob(job.id);
            refresh();
        },
        [refresh, selectJob],
    );

    const resume = useCallback(
        async (job: JobSummary) => {
            try {
                await api.resumeJob(job.id);
            } finally {
                refresh();
            }
        },
        [refresh],
    );

    return (
        <>
            <Sky />
            <div className="relative z-10 mx-auto flex min-h-screen w-full max-w-xl flex-col gap-5 px-4 pb-24 pt-8 sm:pt-12">
                <header className="flex items-center gap-3">
                    <Logo />
                    <h1 className="font-pixel text-3xl text-white drop-shadow-[3px_3px_0_rgba(0,0,0,0.6)]">
                        StoryForge
                    </h1>
                </header>

                {offline ? (
                    <p className="vx-alert px-3 py-2 text-xs">
                        Can&apos;t reach the server. Start it with <code>make web</code>; this page reconnects
                        by itself.
                    </p>
                ) : null}

                {!jobs.data && !offline ? (
                    <div className="vx-panel p-6 text-center font-pixel text-slate-300">Loading…</div>
                ) : active ? (
                    <Progress key={active.id} job={active} onCancel={() => cancel(active)} />
                ) : jobs.data ? (
                    <Generator music={music.data} onSubmit={submit} offline={offline} />
                ) : null}

                {shown ? <Result job={shown} onRetry={resume} /> : null}

                {finished.length > 1 ? (
                    <nav className="flex flex-wrap gap-2">
                        {finished.map((job) => (
                            <button
                                key={job.id}
                                type="button"
                                title={job.prompt}
                                onClick={() => selectJob(job.id)}
                                className={`vx-btn max-w-[11rem] truncate px-2 py-1 text-[11px] ${
                                    job.id === shown?.id ? "vx-btn-grass" : "vx-btn-stone"
                                }`}
                            >
                                {job.status === "succeeded" ? "" : `[${job.status}] `}
                                {job.title ?? job.prompt}
                            </button>
                        ))}
                    </nav>
                ) : null}
            </div>
        </>
    );
}

function Logo() {
    return (
        <svg viewBox="0 0 64 64" className="h-10 w-10" aria-hidden>
            <polygon points="32,6 56,19 32,32 8,19" fill="#6cc04a" />
            <polygon points="8,19 32,32 32,58 8,45" fill="#8b5a2b" />
            <polygon points="56,19 32,32 32,58 56,45" fill="#5e3b1c" />
            <polygon points="8,19 32,32 32,38 8,25" fill="#4f9a35" />
            <polygon points="56,19 32,32 32,38 56,25" fill="#3d7a28" />
        </svg>
    );
}
