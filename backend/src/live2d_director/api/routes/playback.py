"""同步播放、暂停、停止、Scrubbing 实时预览、区间循环与录制倒计时路由。"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from live2d_director.api.models import (
    PlaybackPlayRequest,
    PlaybackSeekRequest,
    PlaybackSettingsRequest,
    PlaybackStateResponse,
    PlaybackVolumeRequest,
)
from live2d_director.api.runtime import DirectorRuntime

router = APIRouter(prefix="/api/playback", tags=["playback"])


def _runtime(request: Request) -> DirectorRuntime:
    return request.app.state.runtime


@router.get("/status", response_model=PlaybackStateResponse)
async def get_playback_status(request: Request) -> PlaybackStateResponse:
    return _runtime(request).get_playback_state()


@router.post("/play", response_model=PlaybackStateResponse)
async def start_playback(body: PlaybackPlayRequest, request: Request) -> PlaybackStateResponse:
    try:
        return await _runtime(request).play(body)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/pause", response_model=PlaybackStateResponse)
async def pause_playback(request: Request) -> PlaybackStateResponse:
    return await _runtime(request).pause_playback()


@router.post("/resume", response_model=PlaybackStateResponse)
async def resume_playback(request: Request) -> PlaybackStateResponse:
    return await _runtime(request).resume_playback()


@router.post("/stop", response_model=PlaybackStateResponse)
async def stop_playback(request: Request) -> PlaybackStateResponse:
    return await _runtime(request).stop_playback()


@router.post("/seek", response_model=PlaybackStateResponse)
async def seek_playback(body: PlaybackSeekRequest, request: Request) -> PlaybackStateResponse:
    return await _runtime(request).seek(body)


@router.patch("/settings", response_model=PlaybackStateResponse)
async def update_playback_settings(
    body: PlaybackSettingsRequest, request: Request
) -> PlaybackStateResponse:
    return await _runtime(request).update_playback_settings(body)


@router.post("/volume", response_model=PlaybackStateResponse)
async def set_playback_volume(
    body: PlaybackVolumeRequest, request: Request
) -> PlaybackStateResponse:
    return await _runtime(request).set_playback_volume(body.volume)
