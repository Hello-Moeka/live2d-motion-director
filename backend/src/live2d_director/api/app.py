"""FastAPI 应用工厂与 CORS / Lifespan 装配。"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from live2d_director.api.routes import (
    playback_router,
    projects_router,
    system_router,
    vts_router,
    ws_router,
)
from live2d_director.api.runtime import DirectorRuntime
from live2d_director.config import AppSettings, get_settings


def create_app(
    settings: AppSettings | None = None,
    runtime: DirectorRuntime | None = None,
) -> FastAPI:
    """创建配置完备的 Live2D Motion Director FastAPI 应用实例。"""
    resolved_settings = settings or get_settings()
    resolved_runtime = runtime or DirectorRuntime(resolved_settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.runtime = resolved_runtime
        resolved_runtime.schedule_auto_connect_vts()
        yield
        await resolved_runtime.shutdown()

    app = FastAPI(
        title="Live2D Motion Director API",
        version="0.1.0",
        description="面向虚拟主播与创作者的离线仿生 Live2D 导演与 VTube Studio 双模式驱动服务",
        lifespan=lifespan,
    )
    app.state.runtime = resolved_runtime

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:4173",
            "http://localhost:4173",
            "http://127.0.0.1:3000",
            "http://localhost:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(system_router)
    app.include_router(vts_router)
    app.include_router(projects_router)
    app.include_router(playback_router)
    app.include_router(ws_router)
    return app
