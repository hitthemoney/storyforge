/** Pipeline stages shown in the live timeline, in execution order (mirrors storyforge.events.PIPELINE_STAGES). */

export interface StageDefinition {
    name: string;
    label: string;
    detail: string;
    optional?: boolean;
}

export const TIMELINE_STAGES: readonly StageDefinition[] = [
    { name: "storyteller", label: "Story", detail: "Drafted, critiqued and rewritten" },
    { name: "writer", label: "Writer", detail: "Beats, cast and locations from the narration" },
    { name: "director", label: "Director", detail: "Storyboard of 14–24 shots" },
    { name: "critic", label: "Critic", detail: "Continuity and coherence review" },
    { name: "repair", label: "Repair", detail: "Targeted fixes to flagged fields" },
    { name: "plan", label: "Plan", detail: "Deterministic blocking and cameras" },
    { name: "narration", label: "Narration", detail: "Voice synthesis and retiming" },
    { name: "render", label: "Render", detail: "Every shot in Blender Eevee" },
    { name: "music", label: "Music", detail: "Original procedural score" },
    { name: "sfx", label: "Sound FX", detail: "Synthesized cues on the beat" },
    { name: "captions", label: "Captions", detail: "Animated, safe-zone subtitles" },
    { name: "compose", label: "Compose", detail: "Mix, concat and caption burn" },
    { name: "qa", label: "QA", detail: "Automated checks on the final cut" },
    { name: "qa_repair", label: "QA repair", detail: "Re-render only failing shots", optional: true },
    { name: "finalize", label: "Finalize", detail: "Manifest, metrics and preview" },
];

export const STAGE_LABELS: Record<string, string> = {
    setup: "Setup",
    job: "Job",
    ...Object.fromEntries(TIMELINE_STAGES.map((stage) => [stage.name, stage.label])),
};

export function stageLabel(name: string | null | undefined): string {
    if (!name) {
        return "Waiting";
    }
    return STAGE_LABELS[name] ?? name.replace(/_/g, " ");
}
