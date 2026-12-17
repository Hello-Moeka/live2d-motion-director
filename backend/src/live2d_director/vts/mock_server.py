"""本地异步 Mock VTube Studio WebSocket 服务器（支持随机空闲端口与自动化断言）。"""

from __future__ import annotations

import asyncio
import copy
import json
import secrets
import time
from dataclasses import dataclass, field
from typing import Any

import websockets

from .protocol import (
    CUSTOM_PARAM_NAME_PATTERN,
    VTS_ERROR_API_ACCESS_DENIED,
    VTS_ERROR_EXPRESSION_NOT_FOUND,
    VTS_ERROR_HOTKEY_NOT_FOUND,
    VTS_ERROR_MODEL_NOT_LOADED,
    VTS_ERROR_NOT_AUTHENTICATED,
    VTS_ERROR_PARAM_ALREADY_EXISTS,
    VTS_ERROR_PARAM_NAME_INVALID,
    VTS_ERROR_PARAM_VALUE_INVALID,
    MessageType,
    make_error_response,
    make_response,
)


def default_vts_input_parameters() -> list[dict[str, Any]]:
    """返回贴近真实 VTube Studio 默认面捕输入参数集合。"""
    specs: list[tuple[str, float, float, float]] = [
        ("FaceAngleX", -30.0, 30.0, 0.0),
        ("FaceAngleY", -30.0, 30.0, 0.0),
        ("FaceAngleZ", -30.0, 30.0, 0.0),
        ("FacePositionX", -10.0, 10.0, 0.0),
        ("FacePositionY", -10.0, 10.0, 0.0),
        ("FacePositionZ", -10.0, 10.0, 0.0),
        ("MouthOpen", 0.0, 1.0, 0.0),
        ("MouthSmile", 0.0, 1.0, 0.5),
        ("EyeOpenLeft", 0.0, 1.0, 1.0),
        ("EyeOpenRight", 0.0, 1.0, 1.0),
        ("EyeLeftX", -1.0, 1.0, 0.0),
        ("EyeLeftY", -1.0, 1.0, 0.0),
        ("EyeRightX", -1.0, 1.0, 0.0),
        ("EyeRightY", -1.0, 1.0, 0.0),
        ("Brows", 0.0, 1.0, 0.5),
        ("BrowLeftY", 0.0, 1.0, 0.5),
        ("BrowRightY", 0.0, 1.0, 0.5),
        ("CheekPuff", 0.0, 1.0, 0.0),
        ("FaceAngry", 0.0, 1.0, 0.0),
        ("VoiceVolume", 0.0, 1.0, 0.0),
        ("VoiceFrequency", 0.0, 1.0, 0.0),
        ("VoiceVolumePlusMouthOpen", 0.0, 1.0, 0.0),
        ("VoiceFrequencyPlusMouthSmile", 0.0, 1.0, 0.0),
    ]
    return [
        {
            "name": name,
            "addedBy": "VTube Studio",
            "value": default_val,
            "min": min_val,
            "max": max_val,
            "defaultValue": default_val,
        }
        for name, min_val, max_val, default_val in specs
    ]


def default_live2d_parameters() -> list[dict[str, Any]]:
    """返回贴近真实 Live2D 模型的底层 Cubism 参数列表。"""
    specs: list[tuple[str, float, float, float]] = [
        ("ParamAngleX", -30.0, 30.0, 0.0),
        ("ParamAngleY", -30.0, 30.0, 0.0),
        ("ParamAngleZ", -30.0, 30.0, 0.0),
        ("ParamBodyAngleX", -10.0, 10.0, 0.0),
        ("ParamBodyAngleY", -10.0, 10.0, 0.0),
        ("ParamBodyAngleZ", -10.0, 10.0, 0.0),
        ("ParamEyeLOpen", 0.0, 1.0, 1.0),
        ("ParamEyeROpen", 0.0, 1.0, 1.0),
        ("ParamEyeBallX", -1.0, 1.0, 0.0),
        ("ParamEyeBallY", -1.0, 1.0, 0.0),
        ("ParamBrowLY", -1.0, 1.0, 0.0),
        ("ParamBrowRY", -1.0, 1.0, 0.0),
        ("ParamBrowLForm", -1.0, 1.0, 0.0),
        ("ParamBrowRForm", -1.0, 1.0, 0.0),
        ("ParamMouthOpenY", 0.0, 1.0, 0.0),
        ("ParamMouthForm", -1.0, 1.0, 0.0),
        ("ParamCheek", 0.0, 1.0, 0.0),
        ("ParamBreath", 0.0, 1.0, 0.0),
    ]
    return [
        {
            "name": name,
            "value": default_val,
            "min": min_val,
            "max": max_val,
            "defaultValue": default_val,
        }
        for name, min_val, max_val, default_val in specs
    ]


def default_expressions() -> list[dict[str, Any]]:
    """返回默认模拟模型的 `.exp3.json` 表情列表。"""
    return [
        {
            "name": "Smile",
            "file": "smile.exp3.json",
            "active": False,
            "deactivateWhenKeyIsLetGo": False,
            "autoDeactivateAfterSeconds": False,
            "secondsRemaining": 0.0,
            "usedInHotkeys": [{"name": "Toggle Smile", "id": "hk_smile"}],
            "parameters": [{"name": "ParamMouthForm", "value": 1.0}],
        },
        {
            "name": "Blush",
            "file": "blush.exp3.json",
            "active": False,
            "deactivateWhenKeyIsLetGo": False,
            "autoDeactivateAfterSeconds": False,
            "secondsRemaining": 0.0,
            "usedInHotkeys": [{"name": "Toggle Blush", "id": "hk_blush"}],
            "parameters": [{"name": "ParamCheek", "value": 1.0}],
        },
        {
            "name": "StarEyes",
            "file": "star_eyes.exp3.json",
            "active": False,
            "deactivateWhenKeyIsLetGo": False,
            "autoDeactivateAfterSeconds": False,
            "secondsRemaining": 0.0,
            "usedInHotkeys": [],
            "parameters": [],
        },
        {
            "name": "Sad",
            "file": "sad.exp3.json",
            "active": False,
            "deactivateWhenKeyIsLetGo": False,
            "autoDeactivateAfterSeconds": False,
            "secondsRemaining": 0.0,
            "usedInHotkeys": [],
            "parameters": [{"name": "ParamBrowLForm", "value": -0.8}],
        },
    ]


def default_hotkeys() -> list[dict[str, Any]]:
    """返回默认模拟模型的可用热键列表。"""
    return [
        {
            "name": "Toggle Smile",
            "type": "ToggleExpression",
            "description": "Toggle Smile Expression",
            "file": "smile.exp3.json",
            "hotkeyID": "hk_smile",
            "keyCombination": [],
            "onScreenButtonID": -1,
        },
        {
            "name": "Toggle Blush",
            "type": "ToggleExpression",
            "description": "Toggle Blush Expression",
            "file": "blush.exp3.json",
            "hotkeyID": "hk_blush",
            "keyCombination": [],
            "onScreenButtonID": -1,
        },
        {
            "name": "Wave Hand",
            "type": "TriggerAnimation",
            "description": "Trigger Wave Animation",
            "file": "wave.motion3.json",
            "hotkeyID": "hk_wave",
            "keyCombination": [],
            "onScreenButtonID": -1,
        },
    ]


@dataclass(slots=True)
class InjectedFrameRecord:
    """记录 Mock VTS 收到的每一帧 InjectParameterDataRequest。"""

    timestamp: float
    face_found: bool
    mode: str
    values: dict[str, float]
    weights: dict[str, float] = field(default_factory=dict)
    raw_parameter_values: list[dict[str, Any]] = field(default_factory=list)


class MockVTSServer:
    """完整的本地异步 Mock VTube Studio WebSocket 服务器。"""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        vts_version: str = "1.29.0",
        require_auth: bool = True,
        deny_token_request: bool = False,
        model_loaded: bool = True,
        model_id: str = "mock-model-001",
        model_name: str = "HiYori Pro",
        vts_model_name: str = "hiyori_pro.vtube.json",
        default_parameters: list[dict[str, Any]] | None = None,
        custom_parameters: list[dict[str, Any]] | None = None,
        live2d_parameters: list[dict[str, Any]] | None = None,
        expressions: list[dict[str, Any]] | None = None,
        hotkeys: list[dict[str, Any]] | None = None,
    ) -> None:
        self.host = host
        self._requested_port = port
        self.port: int = port
        self.vts_version = vts_version
        self.require_auth = require_auth
        self.deny_token_request = deny_token_request

        self.model_loaded = model_loaded
        self.model_id = model_id
        self.model_name = model_name
        self.vts_model_name = vts_model_name
        self.model_position: dict[str, float] = {
            "positionX": 0.0,
            "positionY": 0.0,
            "rotation": 0.0,
            "size": 0.0,
        }

        self.default_parameters: dict[str, dict[str, Any]] = {
            p["name"]: copy.deepcopy(p)
            for p in (
                default_parameters
                if default_parameters is not None
                else default_vts_input_parameters()
            )
        }
        self.custom_parameters: dict[str, dict[str, Any]] = {
            p["name"]: copy.deepcopy(p) for p in (custom_parameters or [])
        }
        self.live2d_parameters: dict[str, dict[str, Any]] = {
            p["name"]: copy.deepcopy(p)
            for p in (
                live2d_parameters
                if live2d_parameters is not None
                else default_live2d_parameters()
            )
        }
        self.expressions: dict[str, dict[str, Any]] = {
            e["file"]: copy.deepcopy(e)
            for e in (expressions if expressions is not None else default_expressions())
        }
        self.hotkeys: list[dict[str, Any]] = copy.deepcopy(
            hotkeys if hotkeys is not None else default_hotkeys()
        )

        # token -> plugin_name
        self.valid_tokens: dict[str, str] = {}
        self.token_request_count: int = 0
        self.auth_attempt_count: int = 0

        # 供自动化测试断言的操作记录
        self.injected_frames: list[InjectedFrameRecord] = []
        self.expression_activations: list[dict[str, Any]] = []
        self.triggered_hotkeys: list[dict[str, Any]] = []
        self.move_model_requests: list[dict[str, Any]] = []
        self.parameter_creation_requests: list[dict[str, Any]] = []
        self.received_requests: list[dict[str, Any]] = []

        self._server: Any = None
        self._connections: set[Any] = set()

    @property
    def url(self) -> str:
        """返回当前监听的 WebSocket URL。"""
        return f"ws://{self.host}:{self.port}"

    async def start(self) -> MockVTSServer:
        """启动本地异步 WebSocket 服务器（port=0 时自动分配空闲端口）。"""
        if self._server is not None:
            return self
        self._server = await websockets.serve(
            self._handle_connection,
            self.host,
            self._requested_port,
        )
        sockets = getattr(self._server, "sockets", None) or []
        if sockets:
            self.port = int(sockets[0].getsockname()[1])
        return self

    async def stop(self) -> None:
        """关闭所有客户端连接并停止服务器。"""
        await self.disconnect_all_clients()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def __aenter__(self) -> MockVTSServer:
        return await self.start()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.stop()

    def revoke_token(self, token: str) -> None:
        """使指定 Token 失效（用于测试自动重新申请 Token）。"""
        self.valid_tokens.pop(token, None)

    def clear_tokens(self) -> None:
        """清空全部已签发 Token。"""
        self.valid_tokens.clear()

    def reset_records(self) -> None:
        """清空历史录制帧与调用记录。"""
        self.injected_frames.clear()
        self.expression_activations.clear()
        self.triggered_hotkeys.clear()
        self.move_model_requests.clear()
        self.parameter_creation_requests.clear()
        self.received_requests.clear()

    def get_parameter_value(self, name: str) -> float | None:
        """查询当前默认或自定义参数的最新值。"""
        if name in self.custom_parameters:
            return float(self.custom_parameters[name]["value"])
        if name in self.default_parameters:
            return float(self.default_parameters[name]["value"])
        return None

    async def disconnect_all_clients(self, code: int = 1012, reason: str = "Simulated restart") -> None:
        """主动断开所有当前已连接的客户端（用于测试断线自动重连）。"""
        clients = list(self._connections)
        if not clients:
            return
        await asyncio.gather(
            *(ws.close(code=code, reason=reason) for ws in clients),
            return_exceptions=True,
        )

    async def _handle_connection(self, ws: Any) -> None:
        self._connections.add(ws)
        session: dict[str, Any] = {
            "authenticated": not self.require_auth,
            "plugin_name": None,
            "plugin_developer": None,
        }
        try:
            async for raw in ws:
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8")
                try:
                    request = json.loads(raw)
                except json.JSONDecodeError:
                    resp = make_error_response("invalid", 0, "Invalid JSON payload.")
                    await ws.send(json.dumps(resp))
                    continue

                self.received_requests.append(request)
                response = self._dispatch(request, session)
                await ws.send(json.dumps(response))
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            self._connections.discard(ws)

    def _dispatch(self, request: dict[str, Any], session: dict[str, Any]) -> dict[str, Any]:
        req_id = str(request.get("requestID", ""))
        msg_type = str(request.get("messageType", ""))
        data = request.get("data") or {}

        if msg_type == MessageType.API_STATE_REQUEST:
            return make_response(
                MessageType.API_STATE_RESPONSE,
                req_id,
                data={
                    "active": True,
                    "vTubeStudioVersion": self.vts_version,
                    "currentSessionAuthenticated": bool(session["authenticated"]),
                },
            )

        if msg_type == MessageType.AUTH_TOKEN_REQUEST:
            self.token_request_count += 1
            if self.deny_token_request:
                return make_error_response(
                    req_id,
                    VTS_ERROR_API_ACCESS_DENIED,
                    "User has denied API access for your plugin.",
                )
            plugin_name = str(data.get("pluginName", "")).strip()
            if not plugin_name:
                return make_error_response(req_id, 50, "Missing pluginName.")
            token = secrets.token_hex(32)
            self.valid_tokens[token] = plugin_name
            return make_response(
                MessageType.AUTH_TOKEN_RESPONSE,
                req_id,
                data={"authenticationToken": token},
            )

        if msg_type == MessageType.AUTH_REQUEST:
            self.auth_attempt_count += 1
            plugin_name = str(data.get("pluginName", "")).strip()
            plugin_developer = str(data.get("pluginDeveloper", "")).strip()
            token = str(data.get("authenticationToken", ""))
            expected_plugin = self.valid_tokens.get(token)
            if expected_plugin is not None and expected_plugin == plugin_name:
                session["authenticated"] = True
                session["plugin_name"] = plugin_name
                session["plugin_developer"] = plugin_developer
                return make_response(
                    MessageType.AUTH_RESPONSE,
                    req_id,
                    data={"authenticated": True, "reason": "Token valid."},
                )
            session["authenticated"] = False
            return make_response(
                MessageType.AUTH_RESPONSE,
                req_id,
                data={
                    "authenticated": False,
                    "reason": "Authentication token invalid or revoked.",
                },
            )

        if self.require_auth and not session["authenticated"]:
            return make_error_response(
                req_id,
                VTS_ERROR_NOT_AUTHENTICATED,
                "Current session is not authenticated.",
            )

        if msg_type == MessageType.CURRENT_MODEL_REQUEST:
            return make_response(
                MessageType.CURRENT_MODEL_RESPONSE,
                req_id,
                data={
                    "modelLoaded": self.model_loaded,
                    "modelName": self.model_name if self.model_loaded else "",
                    "modelID": self.model_id if self.model_loaded else "",
                    "vtsModelName": self.vts_model_name if self.model_loaded else "",
                    "vtsModelIconName": "icon.png" if self.model_loaded else "",
                    "live2DModelName": f"{self.model_name}.model3.json" if self.model_loaded else "",
                    "modelLoadTime": 120 if self.model_loaded else 0,
                    "timeSinceModelLoaded": 5000 if self.model_loaded else 0,
                    "numberOfLive2DParameters": len(self.live2d_parameters) if self.model_loaded else 0,
                    "numberOfLive2DArtmeshes": 42 if self.model_loaded else 0,
                    "hasPhysicsFile": True,
                    "numberOfTextures": 2,
                    "textureResolution": 2048,
                    "modelPosition": dict(self.model_position),
                },
            )

        if msg_type == MessageType.INPUT_PARAMETER_LIST_REQUEST:
            return make_response(
                MessageType.INPUT_PARAMETER_LIST_RESPONSE,
                req_id,
                data={
                    "modelLoaded": self.model_loaded,
                    "modelName": self.model_name if self.model_loaded else "",
                    "modelID": self.model_id if self.model_loaded else "",
                    "customParameters": [
                        copy.deepcopy(p) for p in self.custom_parameters.values()
                    ],
                    "defaultParameters": [
                        copy.deepcopy(p) for p in self.default_parameters.values()
                    ],
                },
            )

        if msg_type == MessageType.LIVE2D_PARAMETER_LIST_REQUEST:
            if not self.model_loaded:
                return make_error_response(
                    req_id,
                    VTS_ERROR_MODEL_NOT_LOADED,
                    "No model is currently loaded.",
                )
            return make_response(
                MessageType.LIVE2D_PARAMETER_LIST_RESPONSE,
                req_id,
                data={
                    "modelLoaded": True,
                    "modelName": self.model_name,
                    "modelID": self.model_id,
                    "parameters": [
                        copy.deepcopy(p) for p in self.live2d_parameters.values()
                    ],
                },
            )

        if msg_type == MessageType.PARAMETER_CREATION_REQUEST:
            self.parameter_creation_requests.append(copy.deepcopy(data))
            name = str(data.get("parameterName", ""))
            if not CUSTOM_PARAM_NAME_PATTERN.match(name):
                return make_error_response(
                    req_id,
                    VTS_ERROR_PARAM_NAME_INVALID,
                    f"Invalid custom parameter name: {name!r}",
                )
            min_v = float(data.get("min", 0.0))
            max_v = float(data.get("max", 1.0))
            default_v = float(data.get("defaultValue", 0.0))
            if min_v >= max_v or not (min_v <= default_v <= max_v):
                return make_error_response(
                    req_id,
                    VTS_ERROR_PARAM_VALUE_INVALID,
                    f"Invalid parameter bounds: min={min_v}, max={max_v}, default={default_v}",
                )
            plugin_owner = str(session.get("plugin_name") or "Live2D Motion Director")
            existing = self.custom_parameters.get(name)
            if existing is not None and existing.get("addedBy") != plugin_owner:
                return make_error_response(
                    req_id,
                    VTS_ERROR_PARAM_ALREADY_EXISTS,
                    f"Custom parameter {name!r} already created by another plugin.",
                )
            self.custom_parameters[name] = {
                "name": name,
                "addedBy": plugin_owner,
                "value": default_v,
                "min": min_v,
                "max": max_v,
                "defaultValue": default_v,
            }
            return make_response(
                MessageType.PARAMETER_CREATION_RESPONSE,
                req_id,
                data={"parameterName": name},
            )

        if msg_type == MessageType.INJECT_PARAMETER_DATA_REQUEST:
            face_found = bool(data.get("faceFound", False))
            mode = str(data.get("mode", "set"))
            raw_values = list(data.get("parameterValues") or [])
            recorded_values: dict[str, float] = {}
            recorded_weights: dict[str, float] = {}

            for item in raw_values:
                pid = str(item["id"])
                val = float(item["value"])
                recorded_values[pid] = val
                if "weight" in item and item["weight"] is not None:
                    recorded_weights[pid] = float(item["weight"])

                target = self.custom_parameters.get(pid) or self.default_parameters.get(pid)
                if target is not None:
                    if mode == "add":
                        updated = float(target["value"]) + val
                    else:
                        updated = val
                    target["value"] = max(
                        float(target["min"]),
                        min(float(target["max"]), updated),
                    )

            self.injected_frames.append(
                InjectedFrameRecord(
                    timestamp=time.perf_counter(),
                    face_found=face_found,
                    mode=mode,
                    values=recorded_values,
                    weights=recorded_weights,
                    raw_parameter_values=copy.deepcopy(raw_values),
                )
            )
            return make_response(MessageType.INJECT_PARAMETER_DATA_RESPONSE, req_id, data={})

        if msg_type == MessageType.EXPRESSION_STATE_REQUEST:
            if not self.model_loaded:
                return make_error_response(
                    req_id,
                    VTS_ERROR_MODEL_NOT_LOADED,
                    "No model is currently loaded.",
                )
            filter_file = data.get("expressionFile")
            if filter_file:
                expr = self.expressions.get(str(filter_file))
                items = [copy.deepcopy(expr)] if expr is not None else []
            else:
                items = [copy.deepcopy(e) for e in self.expressions.values()]
            return make_response(
                MessageType.EXPRESSION_STATE_RESPONSE,
                req_id,
                data={
                    "modelLoaded": True,
                    "modelName": self.model_name,
                    "modelID": self.model_id,
                    "expressions": items,
                },
            )

        if msg_type == MessageType.EXPRESSION_ACTIVATION_REQUEST:
            expr_file = str(data.get("expressionFile", ""))
            active = bool(data.get("active", True))
            fade_time = float(data.get("fadeTime", 0.25))
            if expr_file not in self.expressions:
                return make_error_response(
                    req_id,
                    VTS_ERROR_EXPRESSION_NOT_FOUND,
                    f"Expression file not found: {expr_file!r}",
                )
            self.expressions[expr_file]["active"] = active
            self.expression_activations.append(
                {
                    "timestamp": time.perf_counter(),
                    "expressionFile": expr_file,
                    "active": active,
                    "fadeTime": fade_time,
                }
            )
            return make_response(
                MessageType.EXPRESSION_ACTIVATION_RESPONSE,
                req_id,
                data={},
            )

        if msg_type == MessageType.HOTKEYS_IN_CURRENT_MODEL_REQUEST:
            return make_response(
                MessageType.HOTKEYS_IN_CURRENT_MODEL_RESPONSE,
                req_id,
                data={
                    "modelLoaded": self.model_loaded,
                    "modelName": self.model_name if self.model_loaded else "",
                    "modelID": self.model_id if self.model_loaded else "",
                    "availableHotkeys": copy.deepcopy(self.hotkeys) if self.model_loaded else [],
                },
            )

        if msg_type == MessageType.HOTKEY_TRIGGER_REQUEST:
            hotkey_id = str(data.get("hotkeyID", ""))
            matched = next(
                (
                    hk
                    for hk in self.hotkeys
                    if hk["hotkeyID"] == hotkey_id or hk["name"] == hotkey_id
                ),
                None,
            )
            if matched is None:
                return make_error_response(
                    req_id,
                    VTS_ERROR_HOTKEY_NOT_FOUND,
                    f"Hotkey not found: {hotkey_id!r}",
                )
            self.triggered_hotkeys.append(
                {
                    "timestamp": time.perf_counter(),
                    "hotkeyID": matched["hotkeyID"],
                    "itemInstanceID": data.get("itemInstanceID"),
                }
            )
            return make_response(
                MessageType.HOTKEY_TRIGGER_RESPONSE,
                req_id,
                data={"hotkeyID": matched["hotkeyID"]},
            )

        if msg_type == MessageType.MOVE_MODEL_REQUEST:
            relative = bool(data.get("valuesAreRelativeToModel", False))
            for key in ("positionX", "positionY", "rotation", "size"):
                if key in data and data[key] is not None:
                    val = float(data[key])
                    if relative:
                        self.model_position[key] += val
                    else:
                        self.model_position[key] = val
            self.move_model_requests.append(copy.deepcopy(data))
            return make_response(MessageType.MOVE_MODEL_RESPONSE, req_id, data={})

        return make_error_response(req_id, 0, f"Unsupported messageType: {msg_type}")
