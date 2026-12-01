import { useCallback, useEffect, useRef, useState } from "react";

import { ApiError } from "../api";

export interface PollingResult<T> {
    data: T | null;
    error: ApiError | null;
    loading: boolean;
    refresh: () => void;
}

/**
 * Fetch `load()` immediately and then every `intervalMs` (when intervalMs > 0).
 * Changing `key` discards the previous data and starts over.
 */
export function usePolling<T>(
    key: string | null,
    load: () => Promise<T>,
    intervalMs: number,
): PollingResult<T> {
    const [data, setData] = useState<T | null>(null);
    const [error, setError] = useState<ApiError | null>(null);
    const [loading, setLoading] = useState<boolean>(key !== null);
    const [tick, setTick] = useState(0);
    const loadRef = useRef(load);
    loadRef.current = load;

    const refresh = useCallback(() => setTick((value) => value + 1), []);

    useEffect(() => {
        setData(null);
        setError(null);
        setLoading(key !== null);
    }, [key]);

    useEffect(() => {
        if (key === null) {
            return undefined;
        }
        let cancelled = false;
        const run = () => {
            loadRef
                .current()
                .then((value) => {
                    if (!cancelled) {
                        setData(value);
                        setError(null);
                    }
                })
                .catch((reason: unknown) => {
                    if (!cancelled) {
                        setError(
                            reason instanceof ApiError ? reason : new ApiError(String(reason), 0, "network"),
                        );
                    }
                })
                .finally(() => {
                    if (!cancelled) {
                        setLoading(false);
                    }
                });
        };
        run();
        const timer = intervalMs > 0 ? window.setInterval(run, intervalMs) : undefined;
        return () => {
            cancelled = true;
            if (timer !== undefined) {
                window.clearInterval(timer);
            }
        };
    }, [key, intervalMs, tick]);

    return { data, error, loading, refresh };
}
