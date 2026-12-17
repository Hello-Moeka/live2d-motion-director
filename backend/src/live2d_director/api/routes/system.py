"""系统健康检查、运行时配置与表演风格预设路由。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from live2d_director.api.models import (
    ConfigBundleImportResponse,
    ConfigUpdateRequest,
    CreateCustomPresetRequest,
    HealthResponse,
    LLMTestRequest,
    LLMTestResponse,
    PublicConfigResponse,
    StylePresetInfo,
)
from live2d_director.api.runtime import DirectorRuntime
from live2d_director.schemas import ConfigBundle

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


@router.get("/config/export-bundle", response_model=ConfigBundle)
async def export_config_bundle(request: Request) -> ConfigBundle:
    return _runtime(request).export_config_bundle()


@router.post("/config/import-bundle", response_model=ConfigBundleImportResponse)
async def import_config_bundle(
    body: ConfigBundle, request: Request
) -> ConfigBundleImportResponse:
    return await _runtime(request).import_config_bundle(body)


@router.get("/presets", response_model=list[StylePresetInfo])
async def list_presets(request: Request) -> list[StylePresetInfo]:
    return _runtime(request).list_all_presets()


@router.post("/presets/custom", response_model=StylePresetInfo, status_code=201)
async def create_custom_preset(
    body: CreateCustomPresetRequest, request: Request
) -> StylePresetInfo:
    return _runtime(request).create_custom_preset(body)


@router.delete("/presets/custom/{preset_id}")
async def delete_custom_preset(preset_id: str, request: Request) -> dict[str, Any]:
    deleted = _runtime(request).delete_custom_preset(preset_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"自定义预设不存在: {preset_id}")
    return {"deleted": True, "preset_id": preset_id}
