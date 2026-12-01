/** Blocky night sky with a square moon, pixel stars, drifting block clouds and a grass/dirt ground strip. */
export function Sky() {
    return (
        <div aria-hidden className="pointer-events-none fixed inset-0 z-0 overflow-hidden">
            <div className="absolute inset-0 bg-gradient-to-b from-[#0d1330] via-[#1b2350] to-[#3a2f5c]" />
            <div className="vx-stars absolute left-0 top-0 h-1 w-1" />
            <div className="vx-moon absolute right-[12%] top-[9%] h-16 w-16 sm:h-20 sm:w-20" />
            <div className="vx-cloud absolute left-[-10%] top-[18%] h-6 w-40 animate-cloud opacity-60" />
            <div className="vx-cloud absolute left-[-30%] top-[34%] h-5 w-28 animate-cloud-slow opacity-40" />
            <div className="vx-ground absolute inset-x-0 bottom-0 h-16" />
        </div>
    );
}
