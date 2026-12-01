import { useEffect, useState } from "react";

/** Current time in milliseconds, refreshed every `intervalMs` while `active` is true. */
export function useNow(active: boolean, intervalMs = 1000): number {
    const [now, setNow] = useState(() => Date.now());
    useEffect(() => {
        if (!active) {
            return undefined;
        }
        setNow(Date.now());
        const timer = window.setInterval(() => setNow(Date.now()), intervalMs);
        return () => window.clearInterval(timer);
    }, [active, intervalMs]);
    return now;
}
