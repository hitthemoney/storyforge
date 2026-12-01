import type { Artifact, Health, JobDetail, JobRequest, JobSummary, MusicList } from "./types";

/** Error raised for any failed API call; `kind` distinguishes network outages from server responses. */
export class ApiError extends Error {
    readonly status: number;
    readonly kind: "network" | "validation" | "server";
    readonly fieldErrors: Record<string, string>;

    constructor(
        message: string,
        status: number,
        kind: ApiError["kind"],
        fieldErrors: Record<string, string> = {},
    ) {
        super(message);
        this.name = "ApiError";
        this.status = status;
        this.kind = kind;
        this.fieldErrors = fieldErrors;
    }
}

interface ValidationDetail {
    loc?: (string | number)[];
    msg?: string;
}

function describeError(status: number, body: unknown): ApiError {
    if (typeof body === "object" && body !== null && "detail" in body) {
        const detail = body.detail;
        if (typeof detail === "string") {
            return new ApiError(detail, status, status === 422 ? "validation" : "server");
        }
        if (Array.isArray(detail)) {
            const fieldErrors: Record<string, string> = {};
            for (const item of detail as ValidationDetail[]) {
                const location = (item.loc ?? []).filter((part) => part !== "body").join(".");
                fieldErrors[location || "request"] = (item.msg ?? "Invalid value").replace(
                    /^Value error, /,
                    "",
                );
            }
            const summary = Object.entries(fieldErrors)
                .map(([field, message]) => `${field}: ${message}`)
                .join("; ");
            return new ApiError(summary || "The request was rejected.", status, "validation", fieldErrors);
        }
    }
    return new ApiError(`The server responded with HTTP ${status}.`, status, "server");
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
    let response: Response;
    try {
        response = await fetch(path, {
            ...init,
            headers: {
                Accept: "application/json",
                ...(init?.body ? { "Content-Type": "application/json" } : {}),
            },
        });
    } catch {
        throw new ApiError(
            "Cannot reach the StoryForge API. Is the backend running on port 8000?",
            0,
            "network",
        );
    }
    const text = await response.text();
    let body: unknown = null;
    if (text) {
        try {
            body = JSON.parse(text) as unknown;
        } catch {
            body = null;
        }
    }
    if (!response.ok) {
        if (response.status === 502 || response.status === 503 || response.status === 504) {
            throw new ApiError("The StoryForge API is unavailable right now.", response.status, "network");
        }
        throw describeError(response.status, body);
    }
    return body as T;
}

export const api = {
    health: () => request<Health>("/api/health"),
    listMusic: () => request<MusicList>("/api/music"),
    listJobs: (limit = 30) => request<{ jobs: JobSummary[] }>(`/api/jobs?limit=${limit}`),
    getJob: (jobId: string) => request<JobDetail>(`/api/jobs/${encodeURIComponent(jobId)}`),
    createJob: (payload: JobRequest) =>
        request<JobDetail>("/api/jobs", { method: "POST", body: JSON.stringify(payload) }),
    resumeJob: (jobId: string) =>
        request<JobDetail>(`/api/jobs/${encodeURIComponent(jobId)}/resume`, { method: "POST" }),
    retryJob: (jobId: string) =>
        request<JobDetail>(`/api/jobs/${encodeURIComponent(jobId)}/retry`, { method: "POST" }),
    cancelJob: (jobId: string) =>
        request<JobDetail>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" }),
    listArtifacts: (jobId: string) =>
        request<{ job_id: string; artifacts: Artifact[] }>(
            `/api/jobs/${encodeURIComponent(jobId)}/artifacts`,
        ),
};

export function artifactUrl(jobId: string, name: string, download = false): string {
    const encodedName = name.split("/").map(encodeURIComponent).join("/");
    return `/api/jobs/${encodeURIComponent(jobId)}/artifacts/${encodedName}${download ? "?download=1" : ""}`;
}

export function eventsUrl(jobId: string): string {
    return `/api/jobs/${encodeURIComponent(jobId)}/events`;
}
