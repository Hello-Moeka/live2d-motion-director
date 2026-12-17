"""VTube Studio Public API v1.0 JSON 协议封装与错误定义。"""

from __future__ import annotations

import re
import time
import uuid
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any

VTS_API_NAME = "VTubeStudioPublicAPI"
VTS_API_VERSION = "1.0"
DEFAULT_VTS_URL = "ws://127.0.0.1:8001"
CUSTOM_PARAM_NAME_PATTERN = re.compile(r"^[A-Za-z0-9]{4,32}$")

# 常见 VTube Studio Public API errorID
VTS_ERROR_INTERNAL = 0
VTS_ERROR_API_ACCESS_DENIED = 50
VTS_ERROR_AUTH_TOKEN_INVALID = 51
VTS_ERROR_NOT_AUTHENTICATED = 52
VTS_ERROR_MODEL_NOT_LOADED = 200
VTS_ERROR_EXPRESSION_NOT_FOUND = 300
VTS_ERROR_HOTKEY_NOT_FOUND = 301
VTS_ERROR_PARAM_ALREADY_EXISTS = 350
VTS_ERROR_PARAM_NAME_INVALID = 351
VTS_ERROR_PARAM_LIMIT_REACHED = 352
VTS_ERROR_PARAM_VALUE_INVALID = 353


class MessageType(StrEnum):
    """VTube Studio Public API v1.0 支持的消息类型。"""

    API_STATE_REQUEST = "APIStateRequest"
    API_STATE_RESPONSE = "APIStateResponse"

    AUTH_TOKEN_REQUEST = "AuthenticationTokenRequest"
    AUTH_TOKEN_RESPONSE = "AuthenticationTokenResponse"

    AUTH_REQUEST = "AuthenticationRequest"
    AUTH_RESPONSE = "AuthenticationResponse"

    CURRENT_MODEL_REQUEST = "CurrentModelRequest"
    CURRENT_MODEL_RESPONSE = "CurrentModelResponse"

    INPUT_PARAMETER_LIST_REQUEST = "InputParameterListRequest"
    INPUT_PARAMETER_LIST_RESPONSE = "InputParameterListResponse"

    LIVE2D_PARAMETER_LIST_REQUEST = "Live2DParameterListRequest"
    LIVE2D_PARAMETER_LIST_RESPONSE = "Live2DParameterListResponse"

    PARAMETER_CREATION_REQUEST = "ParameterCreationRequest"
    PARAMETER_CREATION_RESPONSE = "ParameterCreationResponse"

    INJECT_PARAMETER_DATA_REQUEST = "InjectParameterDataRequest"
    INJECT_PARAMETER_DATA_RESPONSE = "InjectParameterDataResponse"

    EXPRESSION_STATE_REQUEST = "ExpressionStateRequest"
    EXPRESSION_STATE_RESPONSE = "ExpressionStateResponse"

    EXPRESSION_ACTIVATION_REQUEST = "ExpressionActivationRequest"
    EXPRESSION_ACTIVATION_RESPONSE = "ExpressionActivationResponse"

    HOTKEYS_IN_CURRENT_MODEL_REQUEST = "HotkeysInCurrentModelRequest"
    HOTKEYS_IN_CURRENT_MODEL_RESPONSE = "HotkeysInCurrentModelResponse"

    HOTKEY_TRIGGER_REQUEST = "HotkeyTriggerRequest"
    HOTKEY_TRIGGER_RESPONSE = "HotkeyTriggerResponse"

    MOVE_MODEL_REQUEST = "MoveModelRequest"
    MOVE_MODEL_RESPONSE = "MoveModelResponse"

    API_ERROR = "APIError"


class VTSError(Exception):
    """VTS 模块基础异常。"""


class VTSConnectionError(VTSError):
    """WebSocket 连接建立或收发失败。"""


class VTSTimeoutError(VTSError):
    """VTS 请求超时。"""


class VTSAuthenticationError(VTSError):
    """VTS 鉴权或 Token 申请失败。"""


class VTSAPIError(VTSError):
    """VTS 服务端返回的业务错误（APIError）。"""

    def __init__(
        self,
        error_id: int,
        message: str,
        *,
        request_id: str | None = None,
    ) -> None:
        self.error_id = error_id
        self.message = message
        self.request_id = request_id
        super().__init__(f"VTS APIError({error_id}): {message}")


def generate_request_id(prefix: str = "req") -> str:
    """生成符合 VTS 规范（<= 64 字符）的唯一 requestID。"""
    clean_prefix = re.sub(r"[^A-Za-z0-9_-]", "", prefix)[:16] or "req"
    return f"{clean_prefix}-{uuid.uuid4().hex}"


def validate_custom_parameter_name(name: str) -> str:
    """校验自定义参数名是否满足 VTS 规范（4-32 位纯 ASCII 字母数字）。"""
    if not CUSTOM_PARAM_NAME_PATTERN.match(name):
        raise ValueError(
            f"自定义参数名 {name!r} 不符合 VTS 规范：必须为 4-32 位纯字母数字（[A-Za-z0-9]）。"
        )
    return name


def make_request(
    message_type: str | MessageType,
    data: dict[str, Any] | None = None,
    *,
    request_id: str | None = None,
) -> dict[str, Any]:
    """构造标准 VTS Public API v1.0 请求信封。"""
    req_id = request_id or generate_request_id()
    if not (1 <= len(req_id) <= 64):
        raise ValueError("requestID 长度必须在 1 到 64 字符之间。")

    payload: dict[str, Any] = {
        "apiName": VTS_API_NAME,
        "apiVersion": VTS_API_VERSION,
        "requestID": req_id,
        "messageType": str(message_type),
    }
    if data is not None:
        payload["data"] = data
    return payload


def make_response(
    message_type: str | MessageType,
    request_id: str,
    data: dict[str, Any] | None = None,
    *,
    timestamp: int | None = None,
) -> dict[str, Any]:
    """构造标准 VTS Public API v1.0 响应信封。"""
    payload: dict[str, Any] = {
        "apiName": VTS_API_NAME,
        "apiVersion": VTS_API_VERSION,
        "timestamp": timestamp if timestamp is not None else int(time.time() * 1000),
        "messageType": str(message_type),
        "requestID": request_id,
    }
    if data is not None:
        payload["data"] = data
    return payload


def make_error_response(
    request_id: str,
    error_id: int,
    message: str,
    *,
    timestamp: int | None = None,
) -> dict[str, Any]:
    """构造 VTS APIError 响应信封。"""
    return make_response(
        MessageType.API_ERROR,
        request_id,
        data={"errorID": int(error_id), "message": message},
        timestamp=timestamp,
    )


def build_api_state_request(*, request_id: str | None = None) -> dict[str, Any]:
    """构造 APIStateRequest。"""
    return make_request(MessageType.API_STATE_REQUEST, request_id=request_id)


def build_authentication_token_request(
    plugin_name: str,
    plugin_developer: str,
    *,
    plugin_icon: str | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    """构造 AuthenticationTokenRequest。"""
    data: dict[str, Any] = {
        "pluginName": plugin_name,
        "pluginDeveloper": plugin_developer,
    }
    if plugin_icon:
        data["pluginIcon"] = plugin_icon
    return make_request(MessageType.AUTH_TOKEN_REQUEST, data=data, request_id=request_id)


def build_authentication_request(
    plugin_name: str,
    plugin_developer: str,
    authentication_token: str,
    *,
    request_id: str | None = None,
) -> dict[str, Any]:
    """构造 AuthenticationRequest。"""
    data = {
        "pluginName": plugin_name,
        "pluginDeveloper": plugin_developer,
        "authenticationToken": authentication_token,
    }
    return make_request(MessageType.AUTH_REQUEST, data=data, request_id=request_id)


def build_current_model_request(*, request_id: str | None = None) -> dict[str, Any]:
    """构造 CurrentModelRequest。"""
    return make_request(MessageType.CURRENT_MODEL_REQUEST, request_id=request_id)


def build_input_parameter_list_request(*, request_id: str | None = None) -> dict[str, Any]:
    """构造 InputParameterListRequest。"""
    return make_request(MessageType.INPUT_PARAMETER_LIST_REQUEST, request_id=request_id)


def build_live2d_parameter_list_request(*, request_id: str | None = None) -> dict[str, Any]:
    """构造 Live2DParameterListRequest。"""
    return make_request(MessageType.LIVE2D_PARAMETER_LIST_REQUEST, request_id=request_id)


def build_parameter_creation_request(
    parameter_name: str,
    explanation: str,
    min_value: float,
    max_value: float,
    default_value: float,
    *,
    request_id: str | None = None,
) -> dict[str, Any]:
    """构造 ParameterCreationRequest，并严格校验参数名与范围约束。"""
    validate_custom_parameter_name(parameter_name)
    min_v = float(min_value)
    max_v = float(max_value)
    default_v = float(default_value)
    if min_v >= max_v:
        raise ValueError(f"参数范围无效：min ({min_v}) 必须小于 max ({max_v})。")
    if not (min_v <= default_v <= max_v):
        raise ValueError(
            f"defaultValue ({default_v}) 必须位于 [{min_v}, {max_v}] 区间内。"
        )

    data = {
        "parameterName": parameter_name,
        "explanation": explanation[:256],
        "min": min_v,
        "max": max_v,
        "defaultValue": default_v,
    }
    return make_request(
        MessageType.PARAMETER_CREATION_REQUEST,
        data=data,
        request_id=request_id,
    )


def build_inject_parameter_data_request(
    parameter_values: Sequence[Mapping[str, Any]],
    *,
    face_found: bool = True,
    mode: str = "set",
    request_id: str | None = None,
) -> dict[str, Any]:
    """构造 InjectParameterDataRequest。

    参数项支持 ``{"id": str, "value": float}``，可选 ``"weight": float``（[0, 1]）。
    """
    if mode not in ("set", "add"):
        raise ValueError(f"InjectParameterDataRequest mode 仅支持 'set' 或 'add'，收到: {mode!r}")

    normalized_values: list[dict[str, Any]] = []
    for item in parameter_values:
        param_id = str(item["id"])
        entry: dict[str, Any] = {
            "id": param_id,
            "value": float(item["value"]),
        }
        if "weight" in item and item["weight"] is not None:
            weight = float(item["weight"])
            if not (0.0 <= weight <= 1.0):
                raise ValueError(f"参数 {param_id} 的 weight ({weight}) 必须位于 [0.0, 1.0]。")
            entry["weight"] = weight
        normalized_values.append(entry)

    data = {
        "faceFound": bool(face_found),
        "mode": mode,
        "parameterValues": normalized_values,
    }
    return make_request(
        MessageType.INJECT_PARAMETER_DATA_REQUEST,
        data=data,
        request_id=request_id,
    )


def build_expression_state_request(
    *,
    details: bool = True,
    expression_file: str | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    """构造 ExpressionStateRequest。"""
    data: dict[str, Any] = {"details": bool(details)}
    if expression_file:
        data["expressionFile"] = expression_file
    return make_request(
        MessageType.EXPRESSION_STATE_REQUEST,
        data=data,
        request_id=request_id,
    )


def build_expression_activation_request(
    expression_file: str,
    *,
    active: bool = True,
    fade_time: float = 0.25,
    request_id: str | None = None,
) -> dict[str, Any]:
    """构造 ExpressionActivationRequest。"""
    if not expression_file:
        raise ValueError("expression_file 不能为空。")
    fade = max(0.0, min(2.0, float(fade_time)))
    data = {
        "expressionFile": expression_file,
        "fadeTime": fade,
        "active": bool(active),
    }
    return make_request(
        MessageType.EXPRESSION_ACTIVATION_REQUEST,
        data=data,
        request_id=request_id,
    )


def build_hotkeys_in_current_model_request(
    *,
    model_id: str | None = None,
    live2d_item_file_name: str | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    """构造 HotkeysInCurrentModelRequest。"""
    data: dict[str, Any] = {}
    if model_id:
        data["modelID"] = model_id
    if live2d_item_file_name:
        data["live2DItemFileName"] = live2d_item_file_name
    return make_request(
        MessageType.HOTKEYS_IN_CURRENT_MODEL_REQUEST,
        data=data,
        request_id=request_id,
    )


def build_hotkey_trigger_request(
    hotkey_id: str,
    *,
    item_instance_id: str | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    """构造 HotkeyTriggerRequest。"""
    if not hotkey_id:
        raise ValueError("hotkey_id 不能为空。")
    data: dict[str, Any] = {"hotkeyID": hotkey_id}
    if item_instance_id:
        data["itemInstanceID"] = item_instance_id
    return make_request(
        MessageType.HOTKEY_TRIGGER_REQUEST,
        data=data,
        request_id=request_id,
    )


def build_move_model_request(
    *,
    time_in_seconds: float = 0.0,
    values_are_relative_to_model: bool = False,
    position_x: float | None = None,
    position_y: float | None = None,
    rotation: float | None = None,
    size: float | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    """构造 MoveModelRequest。"""
    data: dict[str, Any] = {
        "timeInSeconds": max(0.0, min(2.0, float(time_in_seconds))),
        "valuesAreRelativeToModel": bool(values_are_relative_to_model),
    }
    if position_x is not None:
        data["positionX"] = float(position_x)
    if position_y is not None:
        data["positionY"] = float(position_y)
    if rotation is not None:
        data["rotation"] = float(rotation)
    if size is not None:
        data["size"] = float(size)
    return make_request(MessageType.MOVE_MODEL_REQUEST, data=data, request_id=request_id)
