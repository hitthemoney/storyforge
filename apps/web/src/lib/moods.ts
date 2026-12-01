import type { DarkMood, ExplicitMood } from "../types";

export interface MoodOption<T extends string> {
    value: T;
    label: string;
}

/** Auto plus the dark moods the storyteller may pick by itself (REVISE2: eerie by default). */
export const DARK_MOODS: readonly MoodOption<"auto" | DarkMood>[] = [
    { value: "auto", label: "auto" },
    { value: "eerie", label: "eerie" },
    { value: "tense", label: "tense" },
    { value: "melancholy", label: "melancholy" },
    { value: "mysterious", label: "mysterious" },
    { value: "ominous", label: "ominous" },
];

/** Uplifting moods: only when picked explicitly, and the story still ends in tragedy, paradox or a loop. */
export const EXPLICIT_MOODS: readonly MoodOption<ExplicitMood>[] = [
    { value: "heartwarming", label: "heartwarming" },
    { value: "whimsical", label: "whimsical" },
    { value: "triumphant", label: "triumphant" },
];

export const MOOD_GROUPS = [
    { title: "Dark", hint: "", options: DARK_MOODS },
    { title: "Explicit only", hint: "still ends in tragedy, a paradox or a loop", options: EXPLICIT_MOODS },
] as const;
