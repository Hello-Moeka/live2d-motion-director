"""系统健康检查、运行时配置与表演风格预设路由。"""

from __future__ import annotations

from fastapi import APIRouter, Request

from live2d_director.api.models import (
    ConfigUpdateRequest,
    HealthResponse,
    LLMTestRequest,
    LLMTestResponse,
    PublicConfigResponse,
    StylePresetInfo,
)
from live2d_director.api.runtime import DirectorRuntime, build_style_presets

router = APIRouter(prefix="/api", tags=["system"])


def _runtime(request: Request) -> DirectorRuntime:
    return request.app.state.runtime


@router.get("/health", response_model=HealthResponse)
async def get_health(request: Request) -> HealthResponse:
    return _runtime(request).get_health()


@router.get("/config", response_model=PublicConfigResponse)
async def get_config(request: Request) -> PublicConfigResponse:
    return _runtime(request).get_public_config()


@router.put("/config", response_model=PublicConfigResponse)
async def update_config(body: ConfigUpdateRequest, request: Request) -> PublicConfigResponse:
    return await _runtime(request).update_config(body)


@router.post("/config/test-llm", response_model=LLMTestResponse)
async def test_llm_connection(
    request: Request,
    body: LLMTestRequest | None = None,
) -> LLMTestResponse:
    return await _runtime(request).test_llm_connection(body)


@router.get("/presets", response_model=list[StylePresetInfo])
async def list_presets() -> list[StylePresetInfo]:
    return build_style_presets()
