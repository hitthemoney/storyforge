"""FastAPI backend for the StoryForge web demo.

Run with ``uvicorn apps.api.main:app`` (or ``storyforge serve``). Jobs run the real
StoryForge CLI in a background worker, one at a time; progress is streamed to the
browser through Server-Sent Events.
"""

from __future__ import annotations

import platform
import re
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

import fastapi
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

import storyforge
from apps.api.artifacts import (
    ArtifactAccessError,
    discovered_shot_ids,
    list_artifacts,
    media_type_for,
    output_metrics,
    read_json_object,
    resolve_artifact,
    shot_disk_state,
    shot_keyframes,
    story_summary,
)
from apps.api.db import JobDatabase, JobRow
from apps.api.jobs import JobManager, WebSettings, ordered_stages, parse_timestamp, register_hopscotch_secret
from apps.api.schemas import (
    ArtifactList,
    ArtifactOut,
    HealthOut,
    JobCreate,
    JobDetail,
    JobList,
    JobSummary,
    MusicList,
    MusicTrackOut,
    ShotState,
    StageState,
)
from apps.api.sse import job_event_stream, parse_last_event_id
from storyforge.config import find_blender, find_tool

JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")


def new_job_id() -> str:
    return f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


def _artifact_url(job_id: str, name: str, *, download: bool = False) -> str:
    suffix = "?download=1" if download else ""
    return f"/api/jobs/{job_id}/artifacts/{name}{suffix}"


def create_app(settings: WebSettings | None = None, *, start_worker: bool = True) -> FastAPI:
    from storyforge.config import load_dotenv_file

    load_dotenv_file()
    resolved_settings = settings or WebSettings.from_env()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        resolved_settings.data_root.mkdir(parents=True, exist_ok=True)
        database = JobDatabase(resolved_settings.database_path)
        manager = JobManager(database, resolved_settings)
        application.state.database = database
        application.state.manager = manager
        application.state.key_present = register_hopscotch_secret()
        if start_worker:
            manager.start()
        else:
            database.mark_running_as_interrupted()
        try:
            yield
        finally:
            manager.stop()
            database.close()

    application = FastAPI(title="StoryForge", version=storyforge.__version__, lifespan=lifespan)
    application.state.settings = resolved_settings
    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["Content-Range", "Accept-Ranges", "Content-Length"],
    )

    def database_of(request: Request) -> JobDatabase:
        return request.app.state.database

    def manager_of(request: Request) -> JobManager:
        return request.app.state.manager

    def require_job(request: Request, job_id: str) -> JobRow:
        if not JOB_ID_RE.match(job_id):
            raise HTTPException(status_code=404, detail="Job not found.")
        job = database_of(request).get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return job

    def summarize(request: Request, job: JobRow) -> JobSummary:
        job_dir = Path(job.output_dir)
        spec = read_json_object(job_dir / "spec.json")
        title: str | None = None
        if spec is not None and isinstance(spec.get("story"), dict):
            raw_title = spec["story"].get("title")
            title = raw_title[:120] if isinstance(raw_title, str) else None
        return JobSummary(
            id=job.id,
            status=job.status,  # type: ignore[arg-type]
            action=job.action,  # type: ignore[arg-type]
            attempt=job.attempt,
            created_at=job.created_at,
            updated_at=job.updated_at,
            started_at=job.started_at,
            finished_at=job.finished_at,
            prompt=job.prompt,
            duration=job.duration,
            mood=job.mood,
            seed=job.seed,
            model=job.model,
            quality=job.quality,
            native_res=bool(job.render_options.get("native_res", False)),
            half_fps=bool(job.render_options.get("half_fps", False)),
            motion_blur=bool(job.render_options.get("motion_blur", True)),
            samples=job.render_options.get("samples"),
            music=str(job.render_options.get("music") or "auto"),
            progress=job.progress,
            stage=job.stage,
            message=job.message,
            current_shot=job.current_shot,
            shot_index=job.shot_index,
            total_shots=job.total_shots,
            error=job.error,
            queue_position=manager_of(request).queue_position(job.id) if job.status == "queued" else None,
            title=title,
            has_final=(job_dir / "final.mp4").is_file(),
        )

    def shot_states(job: JobRow) -> list[ShotState]:
        job_dir = Path(job.output_dir)
        shot_ids = discovered_shot_ids(job_dir)
        if job.total_shots:
            planned = [f"shot_{index:02d}" for index in range(1, job.total_shots + 1)]
            shot_ids = sorted(set(planned) | set(shot_ids))
        started = parse_timestamp(job.started_at)
        attempt_epoch = started.timestamp() if started is not None else None
        states: list[ShotState] = []
        for index, shot_id in enumerate(shot_ids, start=1):
            disk = shot_disk_state(job_dir, shot_id, attempt_epoch)
            keyframes = shot_keyframes(job_dir, shot_id)
            if disk is not None:
                status = disk
            elif job.status == "running" and job.stage in ("render", "qa_repair") and job.current_shot == shot_id:
                status = "rendering"
            elif job.status == "failed" and job.stage == "render" and job.shot_index == index:
                status = "failed"
            else:
                status = "pending"
            thumbnail = keyframes[len(keyframes) // 2] if keyframes else None
            states.append(
                ShotState(id=shot_id, index=index, status=status, keyframes=keyframes, thumbnail=thumbnail)  # type: ignore[arg-type]
            )
        return states

    def detail(request: Request, job: JobRow) -> JobDetail:
        summary = summarize(request, job)
        job_dir = Path(job.output_dir)
        return JobDetail(
            **summary.model_dump(),
            exit_code=job.exit_code,
            stages=[
                StageState(**{key: entry.get(key) for key in StageState.model_fields if key in entry})
                for entry in ordered_stages(job.stages)
            ],
            shots=shot_states(job),
            story=story_summary(job_dir),
            metrics=output_metrics(job_dir),
            stderr_tail=job.stderr_tail if job.status in ("failed", "interrupted", "cancelled") else "",
            event_count=database_of(request).event_count(job.id),
        )

    # ------------------------------------------------------------------ routes

    @application.get("/api/health", response_model=HealthOut)
    def health(request: Request) -> HealthOut:
        manager = manager_of(request)
        dist_index = resolved_settings.web_dist / "index.html"
        return HealthOut(
            ok=True,
            versions={
                "storyforge": storyforge.__version__,
                "python": platform.python_version(),
                "fastapi": fastapi.__version__,
            },
            queue_length=manager.queue_length(),
            active_job_id=manager.active_job_id,
            hopscotch_key_present=bool(request.app.state.key_present),
            tools={
                "blender": find_blender() is not None,
                "ffmpeg": find_tool("ffmpeg") is not None,
                "ffprobe": find_tool("ffprobe") is not None,
            },
            frontend_built=dist_index.is_file(),
            jobs_by_status=database_of(request).count_by_status(),
        )

    @application.get("/api/music", response_model=MusicList)
    def list_music() -> MusicList:
        from storyforge.audio.music_track import list_tracks, resolve_music_choice

        try:
            resolved = resolve_music_choice()
        except Exception:
            resolved = "procedural"
        default_name = Path(resolved).name if resolved not in ("procedural", "none") else resolved
        tracks = [MusicTrackOut(name=path.name, default=path.name == default_name) for path in list_tracks()]
        return MusicList(tracks=tracks, default=default_name)

    @application.get("/api/jobs", response_model=JobList)
    def list_jobs(request: Request, limit: int = Query(30, ge=1, le=200)) -> JobList:
        return JobList(jobs=[summarize(request, job) for job in database_of(request).list_jobs(limit)])

    @application.post("/api/jobs", response_model=JobDetail, status_code=201)
    def create_job(request: Request, body: JobCreate) -> JobDetail:
        reject_if_busy(request)
        if body.music not in ("auto", "procedural", "none"):
            from apps.api.jobs import music_argument

            try:
                track = Path(music_argument(body.music))
            except ValueError as error:
                raise HTTPException(status_code=422, detail=str(error)) from error
            if not track.is_file():
                raise HTTPException(status_code=422, detail="Music track not found in assets/music.")
        job_id = new_job_id()
        output_dir = resolved_settings.job_dir(job_id)
        output_dir.mkdir(parents=True, exist_ok=True)
        job = database_of(request).create_job(
            job_id=job_id,
            prompt=body.prompt,
            duration=float(body.duration),
            mood=body.mood_value(),
            seed=body.seed,
            model=body.model,
            quality=body.quality,
            output_dir=output_dir,
            render_options=body.render_options(),
        )
        manager_of(request).enqueue(job.id)
        return detail(request, job)

    @application.get("/api/jobs/{job_id}", response_model=JobDetail)
    def get_job(request: Request, job_id: str) -> JobDetail:
        return detail(request, require_job(request, job_id))

    def reject_if_busy(request: Request) -> None:
        if not resolved_settings.single_active_job:
            return
        counts = database_of(request).count_by_status()
        if counts.get("queued", 0) or counts.get("running", 0):
            raise HTTPException(
                status_code=409, detail="A video is already generating. Cancel it or wait for it to finish."
            )

    def requeue(request: Request, job_id: str, action: str) -> JobDetail:
        job = require_job(request, job_id)
        if job.is_active:
            raise HTTPException(status_code=409, detail=f"Job is {job.status}; wait for it to finish first.")
        reject_if_busy(request)
        if action == "resume" and not Path(job.output_dir).is_dir():
            raise HTTPException(status_code=409, detail="Nothing to resume: the job directory does not exist.")
        requeued = database_of(request).requeue_job(job_id, action=action, new_attempt=True)
        if requeued is None:
            raise HTTPException(status_code=409, detail="Job is already active.")
        manager_of(request).enqueue(job_id)
        return detail(request, requeued)

    @application.post("/api/jobs/{job_id}/resume", response_model=JobDetail, status_code=202)
    def resume_job(request: Request, job_id: str) -> JobDetail:
        return requeue(request, job_id, "resume")

    @application.post("/api/jobs/{job_id}/retry", response_model=JobDetail, status_code=202)
    def retry_job(request: Request, job_id: str) -> JobDetail:
        return requeue(request, job_id, "retry")

    @application.post("/api/jobs/{job_id}/cancel", response_model=JobDetail)
    def cancel_job(request: Request, job_id: str) -> JobDetail:
        job = require_job(request, job_id)
        if not job.is_active or not manager_of(request).cancel(job_id):
            raise HTTPException(
                status_code=409, detail=f"Job is {job.status}; only queued or running jobs can be cancelled."
            )
        return detail(request, require_job(request, job_id))

    @application.get("/api/jobs/{job_id}/events")
    async def job_events(request: Request, job_id: str, last_event_id: str | None = Query(None)) -> StreamingResponse:
        require_job(request, job_id)
        after_seq = parse_last_event_id(request.headers.get("last-event-id"), last_event_id)
        stream = job_event_stream(
            database_of(request), job_id, after_seq=after_seq, is_disconnected=request.is_disconnected
        )
        return StreamingResponse(
            stream,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
        )

    @application.get("/api/jobs/{job_id}/artifacts", response_model=ArtifactList)
    def job_artifacts(request: Request, job_id: str) -> ArtifactList:
        job = require_job(request, job_id)
        entries = list_artifacts(Path(job.output_dir))
        return ArtifactList(
            job_id=job.id,
            artifacts=[
                ArtifactOut(
                    name=entry.name,
                    kind=entry.kind,
                    size_bytes=entry.size_bytes,
                    modified_at=entry.modified_at,
                    media_type=entry.media_type,
                    url=_artifact_url(job.id, entry.name),
                    download_url=_artifact_url(job.id, entry.name, download=True),
                )
                for entry in entries
            ],
        )

    @application.get("/api/jobs/{job_id}/artifacts/{name:path}")
    def job_artifact(request: Request, job_id: str, name: str, download: int = Query(0, ge=0, le=1)) -> FileResponse:
        job = require_job(request, job_id)
        try:
            path = resolve_artifact(Path(job.output_dir), name)
        except ArtifactAccessError as error:
            raise HTTPException(status_code=error.status_code, detail=str(error)) from None
        filename = f"{job.id}-{path.name}" if path.name in ("final.mp4", "preview.mp4") else path.name
        return FileResponse(
            path,
            media_type=media_type_for(path),
            filename=filename,
            content_disposition_type="attachment" if download else "inline",
            headers={"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"},
        )

    @application.api_route("/api/{rest:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    def api_not_found(rest: str) -> JSONResponse:
        return JSONResponse({"detail": "Not found."}, status_code=404)

    install_frontend(application, resolved_settings.web_dist)
    return application


def install_frontend(application: FastAPI, dist: Path) -> None:
    """Serve the built Vite app with SPA fallback when apps/web/dist exists."""
    index = dist / "index.html"
    if not index.is_file():

        @application.get("/", include_in_schema=False)
        def frontend_missing() -> JSONResponse:
            return JSONResponse(
                {
                    "detail": (
                        "Frontend not built. Run 'pnpm install && pnpm build' in apps/web, or use the Vite dev server."
                    )
                },
                status_code=503,
            )

        return
    assets = dist / "assets"
    if assets.is_dir():
        application.mount("/assets", StaticFiles(directory=assets), name="assets")
    dist_root = dist.resolve()

    @application.get("/{full_path:path}", include_in_schema=False)
    def frontend(full_path: str) -> FileResponse:
        if full_path and ".." not in full_path.split("/") and "\\" not in full_path:
            candidate = (dist_root / full_path).resolve()
            if candidate.is_relative_to(dist_root) and candidate.is_file():
                return FileResponse(candidate)
        return FileResponse(index, headers={"Cache-Control": "no-cache"})


app = create_app()
