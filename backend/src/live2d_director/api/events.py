"""WebSocket 实时事件广播中心（任务进度、VTS 连接状态、30fps 播放游标）。"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from fastapi import WebSocket


class EventHub:
    """线程/协程安全的 WebSocket 客户端订阅与实时广播管理器。"""

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    @property
    def client_count(self) -> int:
        return len(self._connections)

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._connections.add(websocket)

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._connections.discard(websocket)

    async def send_to(self, websocket: WebSocket, event_type: str, data: dict[str, Any]) -> None:
        payload = {
            "type": event_type,
            "timestamp": time.time(),
            "data": data,
        }
        await websocket.send_json(payload)

    async def broadcast(self, event_type: str, data: dict[str, Any]) -> None:
        async with self._lock:
            targets = list(self._connections)
        if not targets:
            return
        payload = {
            "type": event_type,
            "timestamp": time.time(),
            "data": data,
        }
        dead: list[WebSocket] = []
        for ws in targets:
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        if dead:
            async with self._lock:
                for ws in dead:
                    self._connections.discard(ws)
