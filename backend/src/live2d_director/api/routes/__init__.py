"""FastAPI 路由子模块集合。"""

from live2d_director.api.routes.playback import router as playback_router
from live2d_director.api.routes.projects import router as projects_router
from live2d_director.api.routes.system import router as system_router
from live2d_director.api.routes.vts import router as vts_router
from live2d_director.api.routes.ws import router as ws_router

__all__ = [
    "system_router",
    "vts_router",
    "projects_router",
    "playback_router",
    "ws_router",
]
