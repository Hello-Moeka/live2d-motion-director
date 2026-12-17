"""工程 CRUD、音频上传与流式读取、异步分析、导演编排、剧本重算与预览曲线路由。"""

from __future__ import annotations

import mimetypes
from typing import Any

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse

from live2d_director.api.models import (
    AnalyzeProjectRequest,
    CreateProjectRequest,
    DirectProjectRequest,
    PreviewCurvesResponse,
    ScriptUpdateResponse,
    UpdateProjectRequest,
)
from live2d_director.api.runtime import DirectorRuntime
from live2d_director.schemas import (
    JobProgress,
    MotionTrack,
    PerformanceScript,
    ProjectMeta,
    ProjectState,
    StyleControls,
    WaveformPeaks,
)

router = APIRouter(prefix="/api", tags=["projects"])


def _runtime(request: Request) -> DirectorRuntime:
    return request.app.state.runtime


@router.get("/projects", response_model=list[ProjectMeta])
async def list_projects(request: Request) -> list[ProjectMeta]:
    return _runtime(request).store.list_projects()


@router.post("/projects", response_model=ProjectMeta, status_code=201)
async def create_project(body: CreateProjectRequest, request: Request) -> ProjectMeta:
    return _runtime(request).store.create_project(
        name=body.name,
        mode=body.mode,
        script_text=body.script_text,
        director_instruction=body.director_instruction,
        separate_vocals=body.separate_vocals,
        driver_mode=body.driver_mode,
    )


@router.get("/projects/{project_id}", response_model=ProjectState)
async def get_project(project_id: str, request: Request) -> ProjectState:
    rt = _runtime(request)
    active_job = rt.get_project_active_job(project_id)
    state = rt.store.get_project_state(project_id, active_job=active_job)
    if state is None:
        raise HTTPException(status_code=404, detail=f"工程不存在: {project_id}")
    return state


@router.patch("/projects/{project_id}", response_model=ProjectMeta)
async def update_project(
    project_id: str, body: UpdateProjectRequest, request: Request
) -> ProjectMeta:
    try:
        return _runtime(request).store.update_project_meta(
            project_id,
            name=body.name,
            mode=body.mode,
            script_text=body.script_text,
            director_instruction=body.director_instruction,
            separate_vocals=body.separate_vocals,
            driver_mode=body.driver_mode,
            audio_offset_ms=body.audio_offset_ms,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/projects/{project_id}")
async def delete_project(project_id: str, request: Request) -> dict[str, Any]:
    rt = _runtime(request)
    if rt.get_playback_state().project_id == project_id:
        await rt.stop_playback()
    deleted = rt.store.delete_project(project_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"工程不存在: {project_id}")
    return {"deleted": True, "project_id": project_id}


@router.post("/projects/{project_id}/audio", response_model=ProjectMeta)
async def upload_project_audio(
    project_id: str,
    request: Request,
    file: UploadFile = File(...),
) -> ProjectMeta:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="上传的音频文件为空")
    try:
        return _runtime(request).store.save_audio(
            project_id,
            filename=file.filename or "audio.wav",
            content=content,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/projects/{project_id}/audio")
async def stream_project_audio(project_id: str, request: Request) -> FileResponse:
    audio_path = _runtime(request).store.get_audio_path(project_id)
    if audio_path is None:
        raise HTTPException(status_code=404, detail="当前工程尚未上传音频文件")
    media_type, _ = mimetypes.guess_type(str(audio_path))
    return FileResponse(
        path=audio_path,
        media_type=media_type or "audio/wav",
        filename=audio_path.name,
    )


@router.post("/projects/{project_id}/analyze", response_model=JobProgress, status_code=202)
async def analyze_project(
    project_id: str,
    request: Request,
    body: AnalyzeProjectRequest | None = None,
) -> JobProgress:
    req = body or AnalyzeProjectRequest()
    try:
        return await _runtime(request).start_analyze_job(
            project_id,
            mode=req.mode,
            separate_vocals=req.separate_vocals,
            script_text=req.script_text,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/projects/{project_id}/jobs/{job_id}", response_model=JobProgress)
@router.get("/jobs/{job_id}", response_model=JobProgress)
async def get_job_progress(job_id: str, request: Request) -> JobProgress:
    job = _runtime(request).get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"任务不存在: {job_id}")
    return job


@router.post("/projects/{project_id}/direct", response_model=ScriptUpdateResponse)
async def direct_project(
    project_id: str,
    request: Request,
    body: DirectProjectRequest | None = None,
) -> ScriptUpdateResponse:
    req = body or DirectProjectRequest()
    try:
        return await _runtime(request).generate_script(
            project_id,
            mode=req.mode,
            preset=req.preset,
            user_instruction=req.user_instruction,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.put("/projects/{project_id}/script", response_model=ScriptUpdateResponse)
async def update_project_script(
    project_id: str,
    body: PerformanceScript,
    request: Request,
) -> ScriptUpdateResponse:
    try:
        return await _runtime(request).update_script_and_recompute(project_id, body)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.patch("/projects/{project_id}/style", response_model=ScriptUpdateResponse)
async def update_project_style(
    project_id: str,
    body: StyleControls,
    request: Request,
) -> ScriptUpdateResponse:
    try:
        return await _runtime(request).update_style_and_recompute(project_id, body)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/projects/{project_id}/waveform", response_model=WaveformPeaks)
async def get_project_waveform(
    project_id: str,
    request: Request,
    buckets: int | None = Query(default=None, ge=16, le=8000),
) -> WaveformPeaks:
    try:
        return _runtime(request).get_waveform(project_id, buckets=buckets)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/projects/{project_id}/curves", response_model=PreviewCurvesResponse)
async def get_project_curves(
    project_id: str,
    request: Request,
    channels: str | None = Query(
        default=None,
        description="逗号分隔的 MotionFrame 通道名，如 mouth_open,head_x,head_y,body_z",
    ),
    max_points: int = Query(default=600, ge=32, le=3600),
) -> PreviewCurvesResponse:
    channel_list = [ch.strip() for ch in channels.split(",") if ch.strip()] if channels else None
    try:
        return _runtime(request).get_preview_curves(
            project_id,
            channels=channel_list,
            max_points=max_points,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/projects/{project_id}/motion", response_model=MotionTrack)
async def get_project_motion(project_id: str, request: Request) -> MotionTrack:
    track = _runtime(request).store.load_motion_track(project_id)
    if track is None:
        raise HTTPException(status_code=404, detail="工程尚未生成 60fps 动作轨迹")
    return track
