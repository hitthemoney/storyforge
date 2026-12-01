import { useCallback, useEffect, useState } from "react";

const JOB_HASH = /^#\/jobs\/([A-Za-z0-9_-]{4,64})$/;

function readJobId(): string | null {
    const match = JOB_HASH.exec(window.location.hash);
    return match?.[1] ?? null;
}

/** The selected job id lives in the URL hash (#/jobs/<id>) so reloads and shared links restore it. */
export function useSelectedJob(): [string | null, (jobId: string | null) => void] {
    const [jobId, setJobId] = useState<string | null>(readJobId);

    useEffect(() => {
        const onHashChange = () => setJobId(readJobId());
        window.addEventListener("hashchange", onHashChange);
        return () => window.removeEventListener("hashchange", onHashChange);
    }, []);

    const select = useCallback((next: string | null) => {
        const hash = next ? `#/jobs/${next}` : "";
        if (window.location.hash !== hash) {
            window.history.pushState(null, "", hash || window.location.pathname);
        }
        setJobId(next);
    }, []);

    return [jobId, select];
}
