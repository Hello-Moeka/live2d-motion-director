"""异步 VTube Studio Public API v1.0 WebSocket 客户端。

支持：
- 鉴权握手与本地 Token 文件原子持久化，Token 失效自动重新申请
- 基于 `requestID` 的 `asyncio.Future` 并发请求关联
- 断线自动指数退避重连与自动重新鉴权
- 动态模型能力探测（模型信息、Input/Live2D 参数精确范围、表情列表、热键列表）
- 参数注入、表情淡入淡出激活、热键触发与模型位姿移动
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import websockets
from websockets.exceptions import ConnectionClosed

from live2d_director.config import AppSettings
from live2d_director.schemas.vts import (
    CustomParameterSpec,
    VTSConnectionStatus,
    VTSDriverMode,
    VTSExpressionInfo,
    VTSHotkeyInfo,
    VTSModelCapabilities,
    VTSModelInfo,
    VTSParameterInfo,
    VTSParameterValue,
)

from .protocol import (
    DEFAULT_VTS_URL,
    VTS_API_VERSION,
    VTS_ERROR_AUTH_TOKEN_INVALID,
    MessageType,
    VTSAPIError,
    VTSAuthenticationError,
    VTSConnectionError,
    VTSTimeoutError,
    build_api_state_request,
    build_authentication_request,
    build_authentication_token_request,
    build_current_model_request,
    build_expression_activation_request,
    build_expression_state_request,
    build_hotkey_trigger_request,
    build_hotkeys_in_current_model_request,
    build_inject_parameter_data_request,
    build_input_parameter_list_request,
    build_live2d_parameter_list_request,
    build_move_model_request,
    build_parameter_creation_request,
)

logger = logging.getLogger(__name__)


def _parse_parameter_info(raw: Mapping[str, Any]) -> VTSParameterInfo:
    return VTSParameterInfo(
        name=str(raw["name"]),
        added_by=str(raw.get("addedBy", "") or ""),
        value=float(raw.get("value", 0.0)),
        min=float(raw.get("min", -1.0)),
        max=float(raw.get("max", 1.0)),
        default_value=float(raw.get("defaultValue", 0.0)),
    )


def _parse_expression_info(raw: Mapping[str, Any]) -> VTSExpressionInfo:
    hotkeys_raw = raw.get("usedInHotkeys") or []
    used_in_hotkeys: list[dict[str, str]] = [
        {"name": str(item.get("name", "")), "id": str(item.get("id", ""))}
        for item in hotkeys_raw
        if isinstance(item, Mapping)
    ]
    return VTSExpressionInfo(
        name=str(raw.get("name", "")),
        file=str(raw["file"]),
        active=bool(raw.get("active", False)),
        deactivate_when_key_is_let_go=bool(raw.get("deactivateWhenKeyIsLetGo", False)),
        auto_deactivate_after_seconds=bool(raw.get("autoDeactivateAfterSeconds", False)),
        seconds_remaining=max(0.0, float(raw.get("secondsRemaining", 0.0))),
        used_in_hotkeys=used_in_hotkeys,
    )


def _parse_hotkey_info(raw: Mapping[str, Any]) -> VTSHotkeyInfo:
    return VTSHotkeyInfo(
        name=str(raw.get("name", "")),
        type=str(raw.get("type", "")),
        description=str(raw.get("description", "")),
        file=str(raw.get("file", "")),
        hotkey_id=str(raw["hotkeyID"]),
        key_combination=[int(k) for k in (raw.get("keyCombination") or [])],
        on_screen_button_id=int(raw.get("onScreenButtonID", -1)),
    )


def _parse_model_info(raw: Mapping[str, Any]) -> VTSModelInfo:
    return VTSModelInfo(
        model_loaded=bool(raw.get("modelLoaded", False)),
        model_name=str(raw.get("modelName", "") or ""),
        model_id=str(raw.get("modelID", "") or ""),
        vts_model_name=str(raw.get("vtsModelName", "") or ""),
        vts_model_icon_name=str(raw.get("vtsModelIconName", "") or ""),
        live2d_model_name=str(raw.get("live2DModelName", "") or ""),
        number_of_live2d_parameters=max(0, int(raw.get("numberOfLive2DParameters", 0) or 0)),
        number_of_live2d_artmeshes=max(0, int(raw.get("numberOfLive2DArtmeshes", 0) or 0)),
        has_physics_file=bool(raw.get("hasPhysicsFile", False)),
    )


class VTSClient:
    """VTube Studio Public API v1.0 异步 WebSocket 客户端。"""

    def __init__(
        self,
        *,
        ws_url: str = DEFAULT_VTS_URL,
        plugin_name: str = "Live2D Motion Director",
        plugin_developer: str = "Moeka",
        plugin_icon: str | None = None,
        token_path: str | Path | None = None,
        driver_mode: VTSDriverMode = VTSDriverMode.STANDARD,
        request_timeout: float = 5.0,
        reconnect_base_delay: float = 0.5,
        reconnect_max_delay: float = 10.0,
        auto_reconnect: bool = True,
        on_status_change: Callable[[VTSConnectionStatus], Any] | None = None,
    ) -> None:
        self.ws_url = ws_url
        self.plugin_name = plugin_name
        self.plugin_developer = plugin_developer
        self.plugin_icon = plugin_icon
        self.token_path = Path(token_path) if token_path is not None else None
        self.driver_mode = driver_mode
        self.request_timeout = request_timeout
        self.reconnect_base_delay = reconnect_base_delay
        self.reconnect_max_delay = reconnect_max_delay
        self.auto_reconnect = auto_reconnect
        self._on_status_change = on_status_change

        self._ws: Any = None
        self._recv_task: asyncio.Task[None] | None = None
        self._reconnect_task: asyncio.Task[None] | None = None
        self._pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._connect_lock = asyncio.Lock()
        self._ready_event = asyncio.Event()

        self._closing = False
        self._connected = False
        self._authenticated = False
        self._token: str | None = None
        self._vts_version: str = ""
        self._api_version: str = VTS_API_VERSION
        self._model_info: VTSModelInfo | None = None
        self._capabilities: VTSModelCapabilities | None = None
        self._last_error: str | None = None
        self.reconnect_count: int = 0

    @classmethod
    def from_settings(cls, settings: AppSettings) -> VTSClient:
        """基于全局 `AppSettings` 构造客户端实例。"""
        return cls(
            ws_url=settings.vts_ws_url,
            plugin_name=settings.vts_plugin_name,
            plugin_developer=settings.vts_plugin_developer,
            token_path=settings.resolved_token_path,
            driver_mode=settings.vts_default_mode,
            reconnect_base_delay=settings.vts_reconnect_base_delay,
            reconnect_max_delay=settings.vts_reconnect_max_delay,
        )

    @property
    def is_connected(self) -> bool:
        return self._connected and self._ws is not None

    @property
    def is_authenticated(self) -> bool:
        return self._connected and self._authenticated

    @property
    def token(self) -> str | None:
        return self._token

    @property
    def capabilities(self) -> VTSModelCapabilities | None:
        return self._capabilities

    @property
    def status(self) -> VTSConnectionStatus:
        return VTSConnectionStatus(
            connected=self._connected,
            authenticated=self._authenticated,
            ws_url=self.ws_url,
            driver_mode=self.driver_mode,
            vts_version=self._vts_version,
            api_version=self._api_version,
            model_info=self._model_info,
            last_error=self._last_error,
        )

    async def __aenter__(self) -> VTSClient:
        await self.connect()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.disconnect()

    def _emit_status(self) -> None:
        if self._on_status_change is None:
            return
        try:
            result = self._on_status_change(self.status)
            if asyncio.iscoroutine(result):
                asyncio.create_task(result)
        except Exception:
            logger.exception("on_status_change 回调执行异常")

    # ------------------------------------------------------------------
    # 本地 Token 持久化（原子写入）
    # ------------------------------------------------------------------

    def load_persisted_token(self) -> str | None:
        """从本地 Token 文件读取持久化 Token（损坏或缺失时安全返回 None）。"""
        if self.token_path is None or not self.token_path.exists():
            return None
        try:
            raw = self.token_path.read_text(encoding="utf-8").strip()
            if not raw:
                return None
            if raw.startswith("{"):
                payload = json.loads(raw)
                saved_plugin = payload.get("plugin_name")
                if saved_plugin and saved_plugin != self.plugin_name:
                    return None
                token = payload.get("token")
                return str(token) if token else None
            return raw
        except (OSError, json.JSONDecodeError, ValueError):
            logger.warning("读取本地 VTS Token 文件失败，将重新申请：%s", self.token_path)
            return None

    def save_persisted_token(self, token: str) -> None:
        """通过临时文件 + fsync + os.replace 原子写入持久化 Token。"""
        self._token = token
        if self.token_path is None:
            return
        self.token_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {
                "plugin_name": self.plugin_name,
                "plugin_developer": self.plugin_developer,
                "ws_url": self.ws_url,
                "token": token,
            },
            ensure_ascii=False,
            indent=2,
        )
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self.token_path.name}.",
            suffix=".tmp",
            dir=str(self.token_path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
                tmp_file.write(payload)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_name, self.token_path)
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise

    # ------------------------------------------------------------------
    # 连接、鉴权与自动指数退避重连
    # ------------------------------------------------------------------

    async def connect(self, *, authenticate: bool = True) -> VTSConnectionStatus:
        """建立 WebSocket 连接并执行鉴权握手。"""
        async with self._connect_lock:
            self._closing = False
            if self._connected and self._ws is not None:
                if authenticate and not self._authenticated:
                    await self.authenticate()
                return self.status

            await self._open_socket()
            if authenticate:
                await self.authenticate()
            self._ready_event.set()
            self._emit_status()
            return self.status

    async def _open_socket(self) -> None:
        try:
            ws = await websockets.connect(
                self.ws_url,
                open_timeout=self.request_timeout,
                close_timeout=2.0,
                max_size=16 * 1024 * 1024,
            )
        except Exception as exc:
            self._last_error = str(exc)
            self._connected = False
            self._authenticated = False
            self._emit_status()
            raise VTSConnectionError(f"无法连接至 VTube Studio ({self.ws_url}): {exc}") from exc

        self._ws = ws
        self._connected = True
        self._authenticated = False
        self._last_error = None
        self._recv_task = asyncio.create_task(self._recv_loop(ws), name="vts-recv-loop")

        # 探测 API 状态与 VTS 版本
        try:
            state = await self.get_api_state()
            self._vts_version = str(state.get("vTubeStudioVersion", ""))
            self._authenticated = bool(state.get("currentSessionAuthenticated", False))
        except Exception as exc:
            await self._teardown_socket()
            self._last_error = str(exc)
            raise

    async def authenticate(self) -> str:
        """执行 VTS 鉴权握手：优先复用本地 Token，失效时自动重新申请并持久化。"""
        token = self._token or self.load_persisted_token()

        if token:
            ok = await self._try_authenticate_with_token(token)
            if ok:
                self._token = token
                self._authenticated = True
                self._last_error = None
                self._emit_status()
                return token
            logger.info("已保存的 VTS Token 已失效，正在自动重新申请新 Token。")

        # 重新申请 Token
        new_token = await self._request_new_token()
        ok = await self._try_authenticate_with_token(new_token)
        if not ok:
            self._authenticated = False
            self._last_error = "使用新签发 Token 鉴权仍被 VTS 拒绝。"
            self._emit_status()
            raise VTSAuthenticationError(self._last_error)

        self.save_persisted_token(new_token)
        self._authenticated = True
        self._last_error = None
        self._emit_status()
        return new_token

    async def _request_new_token(self) -> str:
        req = build_authentication_token_request(
            self.plugin_name,
            self.plugin_developer,
            plugin_icon=self.plugin_icon,
        )
        try:
            resp = await self.send_request(req)
        except VTSAPIError as exc:
            self._last_error = exc.message
            self._emit_status()
            raise VTSAuthenticationError(f"申请 VTS Token 失败 ({exc.error_id}): {exc.message}") from exc

        token = str((resp.get("data") or {}).get("authenticationToken", ""))
        if not token:
            raise VTSAuthenticationError("VTS 返回空的 authenticationToken。")
        return token

    async def _try_authenticate_with_token(self, token: str) -> bool:
        req = build_authentication_request(
            self.plugin_name,
            self.plugin_developer,
            token,
        )
        try:
            resp = await self.send_request(req)
        except VTSAPIError as exc:
            if exc.error_id == VTS_ERROR_AUTH_TOKEN_INVALID:
                return False
            raise VTSAuthenticationError(f"VTS 鉴权请求错误 ({exc.error_id}): {exc.message}") from exc

        data = resp.get("data") or {}
        return bool(data.get("authenticated", False))

    async def disconnect(self) -> None:
        """主动断开连接并停止所有后台接收与重连任务。"""
        self._closing = True
        self._ready_event.clear()

        if self._reconnect_task is not None and not self._reconnect_task.done():
            self._reconnect_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reconnect_task
        self._reconnect_task = None

        await self._teardown_socket()
        self._emit_status()

    async def close(self) -> None:
        """`disconnect()` 的别名。"""
        await self.disconnect()

    async def _teardown_socket(self) -> None:
        ws = self._ws
        self._ws = None
        self._connected = False
        self._authenticated = False

        if ws is not None:
            with contextlib.suppress(Exception):
                await ws.close()

        recv_task = self._recv_task
        self._recv_task = None
        if recv_task is not None and recv_task is not asyncio.current_task():
            if not recv_task.done():
                recv_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await recv_task

        self._fail_pending(VTSConnectionError("VTS WebSocket 连接已关闭。"))

    def _fail_pending(self, exc: Exception) -> None:
        pending = list(self._pending.values())
        self._pending.clear()
        for fut in pending:
            if not fut.done():
                fut.set_exception(exc)

    async def _recv_loop(self, ws: Any) -> None:
        try:
            async for raw in ws:
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8")
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    logger.warning("收到非 JSON VTS 消息，已忽略。")
                    continue

                req_id = msg.get("requestID")
                if not req_id or req_id not in self._pending:
                    continue
                fut = self._pending.pop(req_id)
                if fut.done():
                    continue
                if msg.get("messageType") == MessageType.API_ERROR:
                    err_data = msg.get("data") or {}
                    fut.set_exception(
                        VTSAPIError(
                            int(err_data.get("errorID", 0)),
                            str(err_data.get("message", "Unknown VTS APIError")),
                            request_id=str(req_id),
                        )
                    )
                else:
                    fut.set_result(msg)
        except asyncio.CancelledError:
            raise
        except ConnectionClosed as exc:
            rcvd = getattr(exc, "rcvd", None)
            if rcvd is not None:
                detail = f"连接关闭 (code={rcvd.code}): {rcvd.reason}"
            else:
                detail = f"连接关闭: {exc}"
            self._handle_unexpected_disconnect(detail)
        except Exception as exc:
            self._handle_unexpected_disconnect(f"接收循环异常: {exc}")
        else:
            if not self._closing:
                self._handle_unexpected_disconnect("服务端主动关闭了 WebSocket 连接。")

    def _handle_unexpected_disconnect(self, reason: str) -> None:
        if self._closing:
            return
        logger.warning("VTS 连接意外断开：%s", reason)
        self._ws = None
        self._connected = False
        self._authenticated = False
        self._last_error = reason
        self._ready_event.clear()
        self._fail_pending(VTSConnectionError(reason))
        self._emit_status()

        if self.auto_reconnect and (
            self._reconnect_task is None or self._reconnect_task.done()
        ):
            self._reconnect_task = asyncio.create_task(
                self._reconnect_loop(),
                name="vts-reconnect-loop",
            )

    async def _reconnect_loop(self) -> None:
        attempt = 0
        while not self._closing:
            delay = min(self.reconnect_max_delay, self.reconnect_base_delay * (2**attempt))
            attempt += 1
            logger.info("将在 %.2fs 后尝试第 %d 次重连 VTS (%s)...", delay, attempt, self.ws_url)
            await asyncio.sleep(delay)
            if self._closing:
                return
            try:
                async with self._connect_lock:
                    if self._closing:
                        return
                    await self._open_socket()
                    await self.authenticate()
                    self.reconnect_count += 1
                    self._ready_event.set()
                    self._emit_status()
                logger.info("VTS 重连并鉴权成功（累计重连 %d 次）。", self.reconnect_count)
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._last_error = f"重连失败: {exc}"
                self._emit_status()
                logger.debug("VTS 第 %d 次重连失败：%s", attempt, exc)

    async def wait_connected(self, timeout: float | None = None) -> bool:
        """等待客户端进入已连接且鉴权就绪状态。"""
        if self._ready_event.is_set():
            return True
        try:
            await asyncio.wait_for(self._ready_event.wait(), timeout=timeout)
            return True
        except TimeoutError:
            return False

    # ------------------------------------------------------------------
    # 核心并发 RPC 发送
    # ------------------------------------------------------------------

    async def send_request(
        self,
        payload: dict[str, Any],
        *,
        timeout: float | None = None,
        wait_response: bool = True,
    ) -> dict[str, Any]:
        """发送 VTS JSON 请求并按 `requestID` 并发等待对应响应。"""
        ws = self._ws
        if ws is None or not self._connected:
            raise VTSConnectionError("尚未连接至 VTube Studio。")

        req_id = str(payload["requestID"])
        encoded = json.dumps(payload, separators=(",", ":"))

        if not wait_response:
            try:
                await ws.send(encoded)
            except Exception as exc:
                raise VTSConnectionError(f"发送 VTS 消息失败: {exc}") from exc
            return {}

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[req_id] = fut

        try:
            await ws.send(encoded)
            return await asyncio.wait_for(
                fut,
                timeout=timeout if timeout is not None else self.request_timeout,
            )
        except TimeoutError as exc:
            self._pending.pop(req_id, None)
            raise VTSTimeoutError(
                f"VTS 请求 {payload.get('messageType')} (requestID={req_id}) 超时。"
            ) from exc
        except Exception:
            self._pending.pop(req_id, None)
            raise

    # ------------------------------------------------------------------
    # 高层 VTS Public API 封装
    # ------------------------------------------------------------------

    async def get_api_state(self) -> dict[str, Any]:
        """查询 VTS API 当前运行状态与会话鉴权状态。"""
        resp = await self.send_request(build_api_state_request())
        self._api_version = str(resp.get("apiVersion", VTS_API_VERSION))
        return dict(resp.get("data") or {})

    async def get_current_model(self) -> VTSModelInfo:
        """获取当前加载模型的元信息。"""
        resp = await self.send_request(build_current_model_request())
        info = _parse_model_info(resp.get("data") or {})
        self._model_info = info
        return info

    async def get_input_parameters(
        self,
    ) -> tuple[list[VTSParameterInfo], list[VTSParameterInfo]]:
        """获取当前全部 Input 参数，返回 `(default_parameters, custom_parameters)`。"""
        resp = await self.send_request(build_input_parameter_list_request())
        data = resp.get("data") or {}
        defaults = [_parse_parameter_info(p) for p in (data.get("defaultParameters") or [])]
        customs = [_parse_parameter_info(p) for p in (data.get("customParameters") or [])]
        return defaults, customs

    async def get_live2d_parameters(self) -> list[VTSParameterInfo]:
        """获取当前模型底层全部 Live2D 参数及精确范围。"""
        resp = await self.send_request(build_live2d_parameter_list_request())
        data = resp.get("data") or {}
        return [_parse_parameter_info(p) for p in (data.get("parameters") or [])]

    async def get_expression_states(
        self,
        *,
        details: bool = True,
        expression_file: str | None = None,
    ) -> list[VTSExpressionInfo]:
        """获取当前模型全部 `.exp3.json` 表情及其激活状态。"""
        resp = await self.send_request(
            build_expression_state_request(details=details, expression_file=expression_file)
        )
        data = resp.get("data") or {}
        return [_parse_expression_info(e) for e in (data.get("expressions") or [])]

    async def get_hotkeys(
        self,
        *,
        model_id: str | None = None,
        live2d_item_file_name: str | None = None,
    ) -> list[VTSHotkeyInfo]:
        """获取当前模型全部可用热键列表。"""
        resp = await self.send_request(
            build_hotkeys_in_current_model_request(
                model_id=model_id,
                live2d_item_file_name=live2d_item_file_name,
            )
        )
        data = resp.get("data") or {}
        return [_parse_hotkey_info(hk) for hk in (data.get("availableHotkeys") or [])]

    async def discover_model_capabilities(self) -> VTSModelCapabilities:
        """一次动态探测当前模型完整能力快照（模型信息、输入/Live2D 参数范围、表情、热键）。"""
        model_info = await self.get_current_model()

        if not model_info.model_loaded:
            default_params, custom_params = await self.get_input_parameters()
            capabilities = VTSModelCapabilities(
                model_info=model_info,
                default_parameters=default_params,
                custom_parameters=custom_params,
                live2d_parameters=[],
                expressions=[],
                hotkeys=[],
            )
            self._capabilities = capabilities
            self._emit_status()
            return capabilities

        (default_params, custom_params), live2d_params, expressions, hotkeys = await asyncio.gather(
            self.get_input_parameters(),
            self.get_live2d_parameters(),
            self.get_expression_states(details=True),
            self.get_hotkeys(),
        )
        capabilities = VTSModelCapabilities(
            model_info=model_info,
            default_parameters=default_params,
            custom_parameters=custom_params,
            live2d_parameters=live2d_params,
            expressions=expressions,
            hotkeys=hotkeys,
        )
        self._capabilities = capabilities
        self._emit_status()
        return capabilities

    async def create_custom_parameter(self, spec: CustomParameterSpec) -> str:
        """通过 `ParameterCreationRequest` 注册单个自定义输入参数。"""
        req = build_parameter_creation_request(
            parameter_name=spec.name,
            explanation=spec.explanation,
            min_value=spec.min,
            max_value=spec.max,
            default_value=spec.default_value,
        )
        resp = await self.send_request(req)
        return str((resp.get("data") or {}).get("parameterName", spec.name))

    async def inject_parameters(
        self,
        parameter_values: Sequence[VTSParameterValue | Mapping[str, Any]],
        *,
        face_found: bool = True,
        mode: str = "set",
        wait_response: bool = True,
    ) -> dict[str, Any]:
        """向 VTS 注入一帧追踪输入参数值。"""
        serialized: list[dict[str, Any]] = []
        for item in parameter_values:
            if isinstance(item, VTSParameterValue):
                serialized.append(
                    {"id": item.id, "value": float(item.value), "weight": float(item.weight)}
                )
            else:
                entry: dict[str, Any] = {"id": str(item["id"]), "value": float(item["value"])}
                if "weight" in item and item["weight"] is not None:
                    entry["weight"] = float(item["weight"])
                serialized.append(entry)

        req = build_inject_parameter_data_request(
            serialized,
            face_found=face_found,
            mode=mode,
        )
        return await self.send_request(req, wait_response=wait_response)

    async def activate_expression(
        self,
        expression_file: str,
        *,
        active: bool = True,
        fade_time: float = 0.25,
    ) -> dict[str, Any]:
        """激活或关闭指定 `.exp3.json` 表情（支持 `fadeTime` 平滑过渡）。"""
        req = build_expression_activation_request(
            expression_file,
            active=active,
            fade_time=fade_time,
        )
        return await self.send_request(req)

    async def trigger_hotkey(
        self,
        hotkey_id: str,
        *,
        item_instance_id: str | None = None,
    ) -> str:
        """触发指定模型热键并返回被执行的热键 ID。"""
        req = build_hotkey_trigger_request(hotkey_id, item_instance_id=item_instance_id)
        resp = await self.send_request(req)
        return str((resp.get("data") or {}).get("hotkeyID", hotkey_id))

    async def move_model(
        self,
        *,
        time_in_seconds: float = 0.0,
        values_are_relative_to_model: bool = False,
        position_x: float | None = None,
        position_y: float | None = None,
        rotation: float | None = None,
        size: float | None = None,
    ) -> dict[str, Any]:
        """调整当前模型在场景中的位置、旋转与缩放。"""
        req = build_move_model_request(
            time_in_seconds=time_in_seconds,
            values_are_relative_to_model=values_are_relative_to_model,
            position_x=position_x,
            position_y=position_y,
            rotation=rotation,
            size=size,
        )
        return await self.send_request(req)
