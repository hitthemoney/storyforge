import { useEffect, useReducer } from "react";

import { eventsUrl } from "../api";
import type { JobStatus, PipelineEvent, StreamEnvelope, StreamStatusMessage } from "../types";

export type StageViewStatus = "pending" | "running" | "completed" | "skipped" | "failed";

export interface StageView {
    name: string;
    status: StageViewStatus;
    startedAt: string | null;
    finishedAt: string | null;
    message: string;
    stageProgress: number | null;
}

export type ShotActivity = "rendering" | "done" | "failed";

export type ConnectionState = "idle" | "connecting" | "open" | "reconnecting" | "closed";

export interface StreamState {
    jobId: string | null;
    attempt: number;
    stages: Record<string, StageView>;
    progress: number;
    message: string;
    currentStage: string | null;
    currentShot: string | null;
    totalShots: number | null;
    shotActivity: Record<string, ShotActivity>;
    lastError: string | null;
    jobStatus: JobStatus | null;
    connection: ConnectionState;
    lastSeq: number;
    eventCount: number;
    recent: PipelineEvent[];
}

type StreamAction =
    | { type: "reset"; jobId: string | null }
    | { type: "connection"; value: ConnectionState }
    | { type: "status"; message: StreamStatusMessage }
    | { type: "event"; envelope: StreamEnvelope };

const RECENT_LIMIT = 40;

function initialState(jobId: string | null): StreamState {
    return {
        jobId,
        attempt: 0,
        stages: {},
        progress: 0,
        message: "",
        currentStage: null,
        currentShot: null,
        totalShots: null,
        shotActivity: {},
        lastError: null,
        jobStatus: null,
        connection: jobId ? "connecting" : "idle",
        lastSeq: 0,
        eventCount: 0,
        recent: [],
    };
}

const JOB_STATUSES: readonly JobStatus[] = [
    "queued",
    "running",
    "succeeded",
    "failed",
    "interrupted",
    "cancelled",
];

function asJobStatus(value: unknown): JobStatus | null {
    return typeof value === "string" && (JOB_STATUSES as readonly string[]).includes(value)
        ? (value as JobStatus)
        : null;
}

function foldStage(stages: Record<string, StageView>, event: PipelineEvent): Record<string, StageView> {
    const previous = stages[event.stage];
    const base: StageView = previous ?? {
        name: event.stage,
        status: "pending",
        startedAt: null,
        finishedAt: null,
        message: "",
        stageProgress: null,
    };
    const next: StageView = { ...base };
    if (event.status === "started" || event.status === "progress") {
        if (base.status !== "running") {
            next.startedAt = event.timestamp;
            next.finishedAt = null;
        }
        next.status = "running";
        next.stageProgress = event.stage_progress ?? base.stageProgress;
    } else {
        next.status = event.status;
        next.finishedAt = event.timestamp;
        next.startedAt = base.startedAt ?? event.timestamp;
        next.stageProgress = event.status === "failed" ? base.stageProgress : 1;
    }
    if (event.message) {
        next.message = event.message;
    }
    return { ...stages, [event.stage]: next };
}

function foldShots(state: StreamState, event: PipelineEvent): Record<string, ShotActivity> {
    if (!event.current_shot || (event.stage !== "render" && event.stage !== "qa_repair")) {
        return state.shotActivity;
    }
    const explicit = event.data.shot_status;
    let activity: ShotActivity = "rendering";
    if (event.status === "failed") {
        activity = "failed";
    } else if (
        event.status === "completed" ||
        explicit === "done" ||
        explicit === "rendered" ||
        explicit === "cached" ||
        explicit === "completed"
    ) {
        activity = "done";
    }
    return { ...state.shotActivity, [event.current_shot]: activity };
}

function reduce(state: StreamState, action: StreamAction): StreamState {
    switch (action.type) {
        case "reset":
            return initialState(action.jobId);
        case "connection":
            return { ...state, connection: action.value };
        case "status": {
            const status = asJobStatus(action.message.status);
            return {
                ...state,
                jobStatus: status ?? state.jobStatus,
                lastError: action.message.error ?? state.lastError,
                progress: status === "succeeded" ? 1 : state.progress,
            };
        }
        case "event": {
            const { envelope } = action;
            if (envelope.seq <= state.lastSeq) {
                return state;
            }
            const event = envelope.event;
            const freshAttempt = envelope.attempt > state.attempt && state.attempt !== 0;
            const base: StreamState = freshAttempt
                ? {
                      ...state,
                      stages: {},
                      shotActivity: {},
                      lastError: null,
                      currentShot: null,
                  }
                : state;
            const recent = [...base.recent, event].slice(-RECENT_LIMIT);
            const isJobEvent = event.stage === "job";
            let jobStatus = base.jobStatus;
            if (isJobEvent) {
                if (event.status === "started") {
                    jobStatus = "running";
                } else if (event.status === "completed") {
                    jobStatus = "succeeded";
                } else if (event.status === "failed") {
                    jobStatus = asJobStatus(event.data.job_status) ?? "failed";
                }
            }
            return {
                ...base,
                attempt: envelope.attempt,
                lastSeq: envelope.seq,
                eventCount: base.eventCount + 1,
                recent,
                stages: isJobEvent ? base.stages : foldStage(base.stages, event),
                progress: Math.max(
                    isJobEvent && event.status !== "completed" ? base.progress : 0,
                    event.progress,
                ),
                message: event.message || base.message,
                currentStage: isJobEvent ? base.currentStage : event.stage,
                currentShot: event.current_shot ?? (event.stage === "render" ? base.currentShot : null),
                totalShots: event.total_shots ?? base.totalShots,
                shotActivity: foldShots(base, event),
                lastError: event.error ?? base.lastError,
                jobStatus,
            };
        }
    }
}

/** Subscribe to a job's Server-Sent Events stream and fold the events into timeline state. */
export function useJobStream(jobId: string | null, generation = 0): StreamState {
    const [state, dispatch] = useReducer(reduce, jobId, initialState);

    useEffect(() => {
        dispatch({ type: "reset", jobId });
        if (!jobId) {
            return undefined;
        }
        const source = new EventSource(eventsUrl(jobId));
        let ended = false;
        const onOpen = () => dispatch({ type: "connection", value: "open" });
        const onProgress = (message: MessageEvent<string>) => {
            try {
                dispatch({ type: "event", envelope: JSON.parse(message.data) as StreamEnvelope });
            } catch {
                // A malformed frame is skipped; the next one carries the full state again.
            }
        };
        const onStatus = (message: MessageEvent<string>) => {
            try {
                dispatch({ type: "status", message: JSON.parse(message.data) as StreamStatusMessage });
            } catch {
                // Ignore malformed status frames.
            }
        };
        const onEnd = (message: MessageEvent<string>) => {
            ended = true;
            onStatus(message);
            source.close();
            dispatch({ type: "connection", value: "closed" });
        };
        const onError = () => {
            if (!ended) {
                dispatch({
                    type: "connection",
                    value: source.readyState === EventSource.CLOSED ? "closed" : "reconnecting",
                });
            }
        };
        source.addEventListener("open", onOpen);
        source.addEventListener("progress", onProgress);
        source.addEventListener("status", onStatus);
        source.addEventListener("end", onEnd);
        source.addEventListener("error", onError);
        return () => {
            ended = true;
            source.close();
        };
    }, [jobId, generation]);

    return state;
}
