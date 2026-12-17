"""VTS-01 / VTS-02 / VTS-05 测试：协议封装、鉴权持久化、并发请求、动态探测、表情/热键与断线重连。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from live2d_director.vts import (
    VTS_API_NAME,
    VTS_API_VERSION,
    MessageType,
    MockVTSServer,
    VTSAPIError,
    VTSAuthenticationError,
    VTSClient,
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
    validate_custom_parameter_name,
)


def test_protocol_all_13_request_builders_and_name_validation() -> None:
    """校验 13 种 VTS Public API v1.0 请求信封与自定义参数名约束。"""
    builders = [
        (build_api_state_request(), MessageType.API_STATE_REQUEST),
        (
            build_authentication_token_request("MyPlugin", "Dev", plugin_icon="abc"),
            MessageType.AUTH_TOKEN_REQUEST,
        ),
        (
            build_authentication_request("MyPlugin", "Dev", "tok123"),
            MessageType.AUTH_REQUEST,
        ),
        (build_current_model_request(), MessageType.CURRENT_MODEL_REQUEST),
        (build_input_parameter_list_request(), MessageType.INPUT_PARAMETER_LIST_REQUEST),
        (build_live2d_parameter_list_request(), MessageType.LIVE2D_PARAMETER_LIST_REQUEST),
        (
            build_parameter_creation_request("SimBodyAngleX", "Body yaw", -10.0, 10.0, 0.0),
            MessageType.PARAMETER_CREATION_REQUEST,
        ),
        (
            build_inject_parameter_data_request(
                [{"id": "FaceAngleX", "value": 12.5, "weight": 0.9}],
                face_found=True,
                mode="set",
            ),
            MessageType.INJECT_PARAMETER_DATA_REQUEST,
        ),
        (
            build_expression_state_request(details=True, expression_file="smile.exp3.json"),
            MessageType.EXPRESSION_STATE_REQUEST,
        ),
        (
            build_expression_activation_request("smile.exp3.json", active=True, fade_time=0.4),
            MessageType.EXPRESSION_ACTIVATION_REQUEST,
        ),
        (
            build_hotkeys_in_current_model_request(model_id="m1"),
            MessageType.HOTKEYS_IN_CURRENT_MODEL_REQUEST,
        ),
        (
            build_hotkey_trigger_request("hk_smile"),
            MessageType.HOTKEY_TRIGGER_REQUEST,
        ),
        (
            build_move_model_request(time_in_seconds=0.5, position_x=0.1, rotation=5.0, size=-10.0),
            MessageType.MOVE_MODEL_REQUEST,
        ),
    ]

    assert len(builders) == 13
    for payload, expected_type in builders:
        assert payload["apiName"] == VTS_API_NAME
        assert payload["apiVersion"] == VTS_API_VERSION
        assert payload["messageType"] == str(expected_type)
        assert 1 <= len(payload["requestID"]) <= 64

    assert validate_custom_parameter_name("SimBodyAngleX") == "SimBodyAngleX"
    for invalid in ("abc", "Sim_Body", "Sim Body", "Sim-Body", "A" * 33, "中文参数"):
        with pytest.raises(ValueError):
            validate_custom_parameter_name(invalid)


async def test_auth_handshake_token_persistence_and_reuse(tmp_path: Path) -> None:
    """首次连接申请并原子持久化 Token，二次连接直接复用不重复弹出授权。"""
    token_file = tmp_path / "tokens" / "vts_token.json"

    async with MockVTSServer() as server:
        # 首次连接：申请 Token 并落盘
        async with VTSClient(ws_url=server.url, token_path=token_file) as client1:
            assert client1.is_connected
            assert client1.is_authenticated
            assert client1.token is not None
            first_token = client1.token
            assert server.token_request_count == 1
            assert token_file.exists()

            saved = json.loads(token_file.read_text(encoding="utf-8"))
            assert saved["token"] == first_token
            assert saved["plugin_name"] == client1.plugin_name

        # 二次连接：直接复用本地持久化 Token，不再调用 AuthenticationTokenRequest
        async with VTSClient(ws_url=server.url, token_path=token_file) as client2:
            assert client2.is_authenticated
            assert client2.token == first_token
            assert server.token_request_count == 1


async def test_auth_auto_reacquire_when_token_revoked(tmp_path: Path) -> None:
    """本地 Token 失效时自动重新申请新 Token 并原子覆盖持久化文件。"""
    token_file = tmp_path / "vts_token.json"

    async with MockVTSServer() as server:
        async with VTSClient(ws_url=server.url, token_path=token_file) as client1:
            old_token = client1.token
            assert old_token is not None
            assert server.token_request_count == 1

        # 服务端吊销旧 Token
        server.revoke_token(old_token)

        async with VTSClient(ws_url=server.url, token_path=token_file) as client2:
            assert client2.is_authenticated
            assert client2.token is not None
            assert client2.token != old_token
            assert server.token_request_count == 2

            saved = json.loads(token_file.read_text(encoding="utf-8"))
            assert saved["token"] == client2.token


async def test_auth_denied_raises_authentication_error(tmp_path: Path) -> None:
    """用户在 VTS 弹窗拒绝授权时抛出 VTSAuthenticationError。"""
    async with MockVTSServer(deny_token_request=True) as server:
        client = VTSClient(
            ws_url=server.url,
            token_path=tmp_path / "denied_token.json",
            auto_reconnect=False,
        )
        with pytest.raises(VTSAuthenticationError):
            await client.connect()
        await client.disconnect()


async def test_concurrent_request_id_multiplexing_and_capability_discovery() -> None:
    """验证 requestID 并发关联与动态模型能力探测。"""
    async with MockVTSServer(model_id="mdl-99", model_name="Airi Live2D") as server:
        async with VTSClient(ws_url=server.url) as client:
            # 同时发起多个并发 RPC，验证 requestID 精准回配
            results = await asyncio.gather(
                client.get_api_state(),
                client.get_current_model(),
                client.get_input_parameters(),
                client.get_live2d_parameters(),
                client.get_expression_states(),
                client.get_hotkeys(),
            )
            assert results[0]["active"] is True
            assert results[1].model_id == "mdl-99"
            assert len(results[2][0]) >= 20
            assert len(results[3]) >= 10
            assert len(results[4]) == 4
            assert len(results[5]) == 3

            # 一次性完整模型能力探测
            caps = await client.discover_model_capabilities()
            assert caps.model_info.model_loaded is True
            assert caps.model_info.model_name == "Airi Live2D"
            assert any(p.name == "FaceAngleX" and p.min == -30.0 and p.max == 30.0 for p in caps.default_parameters)
            assert any(p.name == "ParamAngleX" for p in caps.live2d_parameters)
            assert {e.file for e in caps.expressions} >= {"smile.exp3.json", "blush.exp3.json"}
            assert {h.hotkey_id for h in caps.hotkeys} >= {"hk_smile", "hk_wave"}


async def test_capability_discovery_when_no_model_loaded() -> None:
    """未加载模型时动态探测安全降级，不抛出异常。"""
    async with MockVTSServer(model_loaded=False) as server:
        async with VTSClient(ws_url=server.url) as client:
            caps = await client.discover_model_capabilities()
            assert caps.model_info.model_loaded is False
            assert caps.live2d_parameters == []
            assert caps.expressions == []
            assert caps.hotkeys == []
            assert len(caps.default_parameters) > 0


async def test_expression_activation_hotkey_trigger_and_move_model() -> None:
    """验证表情淡入淡出激活、热键触发、错误响应与模型移动接口。"""
    async with MockVTSServer() as server:
        async with VTSClient(ws_url=server.url) as client:
            await client.activate_expression("smile.exp3.json", active=True, fade_time=0.35)
            states = await client.get_expression_states(expression_file="smile.exp3.json")
            assert len(states) == 1
            assert states[0].active is True
            assert server.expression_activations[-1]["fadeTime"] == pytest.approx(0.35)

            await client.activate_expression("smile.exp3.json", active=False, fade_time=0.2)
            states_after = await client.get_expression_states(expression_file="smile.exp3.json")
            assert states_after[0].active is False

            with pytest.raises(VTSAPIError) as exc_info:
                await client.activate_expression("nonexistent.exp3.json", active=True)
            assert exc_info.value.error_id == 300

            triggered_id = await client.trigger_hotkey("hk_wave")
            assert triggered_id == "hk_wave"
            assert server.triggered_hotkeys[-1]["hotkeyID"] == "hk_wave"

            await client.move_model(time_in_seconds=0.3, position_x=0.25, rotation=-10.0)
            assert server.model_position["positionX"] == pytest.approx(0.25)
            assert server.model_position["rotation"] == pytest.approx(-10.0)


async def test_auto_reconnect_with_exponential_backoff(tmp_path: Path) -> None:
    """服务端意外断开连接后，客户端按指数退避自动重连并恢复鉴权。"""
    status_history: list[tuple[bool, bool]] = []

    async with MockVTSServer() as server:
        async with VTSClient(
            ws_url=server.url,
            token_path=tmp_path / "reconnect_token.json",
            reconnect_base_delay=0.05,
            reconnect_max_delay=0.2,
            auto_reconnect=True,
            on_status_change=lambda st: status_history.append((st.connected, st.authenticated)),
        ) as client:
            assert client.is_authenticated

            # 模拟 VTS 意外断开
            await server.disconnect_all_clients()
            await asyncio.sleep(0.03)

            # 等待后台指数退避重连自动恢复
            reconnected = await client.wait_connected(timeout=2.0)
            assert reconnected is True
            assert client.is_authenticated
            assert client.reconnect_count >= 1
            assert (False, False) in status_history

            # 重连后 RPC 恢复可用
            model = await client.get_current_model()
            assert model.model_loaded is True
