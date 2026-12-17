"""WebSocket 实时状态流路由（任务进度、VTS 状态、30fps 播放游标与快速 Scrubbing）。"""

from __future__ import annotations

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from live2d_director.api.models import PlaybackSeekRequest
from live2d_director.api.runtime import DirectorRuntime

router = APIRouter(tags=["websocket"])


@router.websocket("/ws/events")
async def ws_events(websocket: WebSocket) -> None:
    runtime: DirectorRuntime = websocket.app.state.runtime
    await runtime.hub.connect(websocket)
    try:
        # 建连后立即发送一次全量快照，避免前端首屏空窗
        await runtime.hub.send_to(
            websocket,
            "hello",
            {
                "vts_status": runtime.get_vts_status().model_dump(mode="json"),
                "playback_state": runtime.get_playback_state().model_dump(mode="json"),
            },
        )
        while True:
            message = await websocket.receive_json()
            if not isinstance(message, dict):
                continue
            msg_type = message.get("type")
            if msg_type == "ping":
                await runtime.hub.send_to(websocket, "pong", {"ok": True})
            elif msg_type == "seek":
                time_sec = float(message.get("time_sec", 0.0))
                project_id = message.get("project_id")
                await runtime.seek(
                    PlaybackSeekRequest(
                        project_id=project_id,
                        time_sec=max(0.0, time_sec),
                        preview_vts=bool(message.get("preview_vts", True)),
                    )
                )
    except WebSocketDisconnect:
        pass
    finally:
        await runtime.hub.disconnect(websocket)
