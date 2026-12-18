"""VTube Studio 连接、双模式驱动切换、参数注册与测试脉冲路由。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from live2d_director.api.models import (
    CalibrationPresetListResponse,
    CalibrationPreviewRequest,
    CalibrationPreviewResponse,
    CalibrationStateResponse,
    SaveCalibrationPresetRequest,
    VTSConnectRequest,
    VTSExpressionTriggerRequest,
    VTSHotkeyTriggerRequest,
    VTSModeRequest,
    VTSTestPulseRequest,
    VTSTestPulseResponse,
)
from live2d_director.api.runtime import DirectorRuntime
from live2d_director.schemas import (
    ModelCalibration,
    ModelCalibrationPreset,
    ParameterBindingCheckItem,
    VTSConnectionStatus,
    VTSModelCapabilities,
)

router = APIRouter(prefix="/api/vts", tags=["vts"])


def _runtime(request: Request) -> DirectorRuntime:
    return request.app.state.runtime


@router.get("/status", response_model=VTSConnectionStatus)
async def get_vts_status(request: Request) -> VTSConnectionStatus:
    return _runtime(request).get_vts_status()


@router.post("/connect", response_model=VTSConnectionStatus)
async def connect_vts(
    request: Request,
    body: VTSConnectRequest | None = None,
) -> VTSConnectionStatus:
    req = body or VTSConnectRequest()
    return await _runtime(request).connect_vts(ws_url=req.ws_url, driver_mode=req.driver_mode)


@router.post("/disconnect", response_model=VTSConnectionStatus)
async def disconnect_vts(request: Request) -> VTSConnectionStatus:
    return await _runtime(request).disconnect_vts()


@router.get("/capabilities", response_model=VTSModelCapabilities)
async def get_vts_capabilities(
    request: Request,
    refresh: bool = Query(default=False, description="是否向 VTS 主动重新探测模型能力"),
) -> VTSModelCapabilities:
    rt = _runtime(request)
    if refresh:
        return await rt.refresh_vts_capabilities()
    return rt.get_vts_capabilities()


@router.post("/mode", response_model=VTSConnectionStatus)
async def set_vts_mode(body: VTSModeRequest, request: Request) -> VTSConnectionStatus:
    return await _runtime(request).set_vts_mode(body.mode)


@router.post("/register-parameters")
async def register_enhanced_parameters(request: Request) -> dict[str, Any]:
    return await _runtime(request).register_enhanced_parameters()


@router.get("/binding-checklist", response_model=list[ParameterBindingCheckItem])
async def get_binding_checklist(request: Request) -> list[ParameterBindingCheckItem]:
    return _runtime(request).get_binding_checklist()


@router.post("/test-pulse", response_model=VTSTestPulseResponse)
async def send_test_pulse(body: VTSTestPulseRequest, request: Request) -> VTSTestPulseResponse:
    return await _runtime(request).send_test_pulse(
        pulse_type=body.pulse_type,
        duration_sec=body.duration_sec,
    )


@router.post("/expression")
async def trigger_expression(body: VTSExpressionTriggerRequest, request: Request) -> dict[str, Any]:
    sent = await _runtime(request).trigger_expression(
        expression_file=body.expression_file,
        active=body.active,
        fade_time=body.fade_time,
    )
    return {
        "expression_file": body.expression_file,
        "active": body.active,
        "fade_time": body.fade_time,
        "sent_to_vts": sent,
    }


@router.post("/hotkey")
async def trigger_hotkey(body: VTSHotkeyTriggerRequest, request: Request) -> dict[str, Any]:
    sent = await _runtime(request).trigger_hotkey(hotkey_id=body.hotkey_id)
    return {
        "hotkey_id": body.hotkey_id,
        "sent_to_vts": sent,
    }


@router.get("/calibration", response_model=CalibrationStateResponse)
async def get_vts_calibration(request: Request) -> CalibrationStateResponse:
    return _runtime(request).get_vts_calibration()


@router.put("/calibration", response_model=CalibrationStateResponse)
async def update_vts_calibration(
    body: ModelCalibration,
    request: Request,
    apply_neutral_preview: bool = Query(
        default=True,
        description="是否在保存后立即推送一帧中性/当前姿态预览（当紧随边界预览调用时可置 False 避免覆盖边界姿态）",
    ),
) -> CalibrationStateResponse:
    return await _runtime(request).update_vts_calibration(
        body,
        apply_neutral_preview=apply_neutral_preview,
    )


@router.post("/calibration/preview", response_model=CalibrationPreviewResponse)
async def preview_vts_calibration_param(
    body: CalibrationPreviewRequest, request: Request
) -> CalibrationPreviewResponse:
    return await _runtime(request).preview_vts_calibration_param(
        param_id=body.param_id,
        value=body.value,
        extra_values=body.extra_values,
    )


@router.post("/calibration/reset", response_model=CalibrationStateResponse)
async def reset_vts_calibration(request: Request) -> CalibrationStateResponse:
    return await _runtime(request).reset_vts_calibration()


@router.get("/calibration/presets", response_model=CalibrationPresetListResponse)
async def list_vts_calibration_presets(request: Request) -> CalibrationPresetListResponse:
    return _runtime(request).list_vts_calibration_presets()


@router.post("/calibration/presets", response_model=ModelCalibrationPreset, status_code=201)
async def save_vts_calibration_preset(
    body: SaveCalibrationPresetRequest, request: Request
) -> ModelCalibrationPreset:
    return _runtime(request).save_vts_calibration_preset(body)


@router.post("/calibration/presets/{preset_id}/apply", response_model=CalibrationStateResponse)
async def apply_vts_calibration_preset(
    preset_id: str, request: Request
) -> CalibrationStateResponse:
    try:
        return await _runtime(request).apply_vts_calibration_preset(preset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/calibration/presets/{preset_id}")
async def delete_vts_calibration_preset(preset_id: str, request: Request) -> dict[str, Any]:
    deleted = _runtime(request).delete_vts_calibration_preset(preset_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"模型适配预设不存在: {preset_id}")
    return {"deleted": True, "preset_id": preset_id}
