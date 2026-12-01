import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const apiTarget = process.env.STORYFORGE_API_URL ?? "http://127.0.0.1:8000";

export default defineConfig({
    plugins: [react()],
    server: {
        host: "127.0.0.1",
        port: 5173,
        proxy: {
            "/api": {
                target: apiTarget,
                changeOrigin: true,
            },
        },
    },
    preview: {
        host: "127.0.0.1",
        port: 4173,
        proxy: {
            "/api": {
                target: apiTarget,
                changeOrigin: true,
            },
        },
    },
    build: {
        outDir: "dist",
        sourcemap: true,
        target: "es2022",
    },
});
