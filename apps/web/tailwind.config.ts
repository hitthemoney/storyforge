import type { Config } from "tailwindcss";

export default {
    content: ["./index.html", "./src/**/*.{ts,tsx}"],
    theme: {
        extend: {
            colors: {
                night: {
                    950: "#04060d",
                    900: "#070b17",
                    800: "#0c1224",
                    700: "#131b33",
                    600: "#1c2747",
                },
                ember: {
                    300: "#ffd58a",
                    400: "#ffbf4d",
                    500: "#f7a21b",
                    600: "#d9820a",
                },
                glow: {
                    300: "#8ef3ff",
                    400: "#4fe3f5",
                    500: "#1cc8e0",
                    600: "#0e9fb8",
                },
            },
            fontFamily: {
                pixel: ['"Pixelify Sans"', "ui-monospace", "monospace"],
                sans: ['"Inter"', "ui-sans-serif", "system-ui", "sans-serif"],
                mono: ['"JetBrains Mono"', "ui-monospace", "SFMono-Regular", "monospace"],
            },
            boxShadow: {
                glass: "0 1px 0 0 rgba(255,255,255,0.06) inset, 0 24px 60px -24px rgba(0,0,0,0.75)",
                ember: "0 0 0 1px rgba(255,191,77,0.45), 0 12px 40px -8px rgba(247,162,27,0.55)",
                glow: "0 0 0 1px rgba(79,227,245,0.5), 0 0 24px -4px rgba(79,227,245,0.55)",
            },
            keyframes: {
                blink: {
                    "0%, 100%": { opacity: "1" },
                    "50%": { opacity: "0.35" },
                },
                cloud: {
                    "0%": { transform: "translateX(0)" },
                    "100%": { transform: "translateX(140vw)" },
                },
                shimmer: {
                    "0%": { transform: "translateX(-100%)" },
                    "100%": { transform: "translateX(100%)" },
                },
                drift: {
                    "0%, 100%": { transform: "translate3d(0, 0, 0) rotate(0deg)" },
                    "50%": { transform: "translate3d(0, -18px, 0) rotate(8deg)" },
                },
                "pulse-ring": {
                    "0%": { boxShadow: "0 0 0 0 rgba(255,191,77,0.55)" },
                    "100%": { boxShadow: "0 0 0 10px rgba(255,191,77,0)" },
                },
                "fade-up": {
                    "0%": { opacity: "0", transform: "translateY(8px)" },
                    "100%": { opacity: "1", transform: "translateY(0)" },
                },
                "grid-scroll": {
                    "0%": { backgroundPosition: "0 0" },
                    "100%": { backgroundPosition: "0 64px" },
                },
            },
            animation: {
                blink: "blink 1s steps(2, jump-none) infinite",
                cloud: "cloud 90s linear infinite",
                "cloud-slow": "cloud 150s linear infinite",
                shimmer: "shimmer 1.8s ease-in-out infinite",
                drift: "drift 14s ease-in-out infinite",
                "pulse-ring": "pulse-ring 1.4s ease-out infinite",
                "fade-up": "fade-up 0.45s ease-out both",
                "grid-scroll": "grid-scroll 6s linear infinite",
            },
        },
    },
    plugins: [],
} satisfies Config;
