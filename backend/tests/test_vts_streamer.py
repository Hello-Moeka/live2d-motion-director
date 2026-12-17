"""VTS-04 / VTS-05 测试：60fps 单调时钟推流、帧率抖动、事件触发、保活心跳与 0.45s 平滑归位。"""

from __future__ import annotations

import asyncio
import math
import time

import pytest

from live2d_director.schemas.motion import MotionFrame, MotionTrack
from live2d_director.schemas.script import ExpressionEvent, HotkeyEvent
from live2d_director.schemas.vts import VTSDriverMode
from live2d_director.vts import (
    DualModeParameterMapper,
    MockVTSServer,
    VTSClient,
    VTSParameterStreamer,
    ease_out_cubic,
)


def _build_test_track(duration: float = 0.5, fps: int = 60) -> MotionTrack:
    num_frames = int(round(duration * fps))
    frames: list[MotionFrame] = []
    for i in range(num_frames):
        t = i / fps
        frames.append(
            MotionFrame(
                time=t,
                head_x=0.6 * math.sin(2.0 * math.pi * t * 2.0),
                head_y=0.4 * math.cos(2.0 * math.pi * t * 2.0),
                body_z=0.5 * math.sin(2.0 * math.pi * t),
                mouth_open=0.5 + 0.4 * math.sin(2.0 * math.pi * t * 4.0),
                eye_open_left=1.0,
                eye_open_right=1.0,
            )
        )
    return MotionTrack(
        fps=fps,
        duration=duration,
        frames=frames,
        expression_events=[
            ExpressionEvent(time=0.1, expression="smile.exp3.json", active=True, fade_time=0.3),
            ExpressionEvent(time=0.35, expression="smile.exp3.json", active=False, fade_time=0.2),
        ],
        hotkey_events=[
            HotkeyEvent(time=0.2, hotkey_id="hk_wave", label="Wave"),
        ],
    )


async def test_single_frame_injection() -> None:
    """验证单帧即时注入正确送达 MockVTSServer。"""
    async with MockVTSServer() as server:
        async with VTSClient(ws_url=server.url) as client:
            mapper = DualModeParameterMapper(mode=VTSDriverMode.STANDARD)
            streamer = VTSParameterStreamer(client, mapper)

            frame = MotionFrame(head_x=0.5, mouth_open=0.75, eye_open_left=0.2)
            await streamer.inject_frame(frame)

            assert len(server.injected_frames) == 1
            assert server.get_parameter_value("FaceAngleX") == pytest.approx(15.0)
            assert server.get_parameter_value("MouthOpen") == pytest.approx(0.75)
            assert server.get_parameter_value("EyeOpenLeft") == pytest.approx(0.2)


async def test_60fps_track_streaming_jitter_and_events() -> None:
    """验证 60fps 连续轨迹推流的帧率精度、低抖动指标以及表情/热键同步触发。"""
    track = _build_test_track(duration=0.5, fps=60)

    async with MockVTSServer() as server:
        async with VTSClient(ws_url=server.url) as client:
            caps = await client.discover_model_capabilities()
            mapper = DualModeParameterMapper(mode=VTSDriverMode.STANDARD, capabilities=caps)
            streamer = VTSParameterStreamer(client, mapper, fps=60.0)

            metrics = await streamer.stream_track(track)

            assert metrics.frames_sent == len(track.frames) == 30
            assert len(server.injected_frames) == 30
            # 单调时钟 60fps 精度检查
            assert 50.0 <= metrics.actual_fps <= 70.0
            assert 13.0 <= metrics.mean_interval_ms <= 20.0
            assert metrics.max_jitter_ms < 15.0

            # 表情与热键时间轴事件均按时触发
            assert metrics.expressions_triggered == 2
            assert metrics.hotkeys_triggered == 1
            assert len(server.expression_activations) == 2
            assert server.expression_activations[0]["expressionFile"] == "smile.exp3.json"
            assert server.expression_activations[0]["active"] is True
            assert server.expression_activations[1]["active"] is False
            assert len(server.triggered_hotkeys) == 1
            assert server.triggered_hotkeys[0]["hotkeyID"] == "hk_wave"


async def test_smooth_ease_out_return_to_neutral_045s() -> None:
    """验证默认 0.45s cubic ease-out 平滑归位曲线特性与精确中性终点。"""
    assert ease_out_cubic(0.0) == pytest.approx(0.0)
    assert ease_out_cubic(0.5) == pytest.approx(0.875)
    assert ease_out_cubic(1.0) == pytest.approx(1.0)

    async with MockVTSServer() as server:
        async with VTSClient(ws_url=server.url) as client:
            mapper = DualModeParameterMapper(mode=VTSDriverMode.ENHANCED)
            await mapper.ensure_enhanced_parameters(client)
            streamer = VTSParameterStreamer(client, mapper, fps=60.0, reset_duration_sec=0.45)

            pose = MotionFrame(
                head_x=0.9,
                head_y=-0.8,
                body_z=0.7,
                mouth_open=0.95,
                mouth_smile=0.9,
                eye_open_left=0.2,
                eye_open_right=0.2,
            )
            await streamer.inject_frame(pose)
            server.reset_records()

            t0 = time.perf_counter()
            metrics = await streamer.smooth_return_to_neutral()
            elapsed = time.perf_counter() - t0

            # 0.45s @ 60fps ≈ 27 帧
            assert 25 <= metrics.frames_sent <= 29
            assert 0.38 <= elapsed <= 0.65

            face_x_series = [rec.values["FaceAngleX"] for rec in server.injected_frames]
            body_z_series = [rec.values["SimBodyAngleZ"] for rec in server.injected_frames]
            mouth_series = [rec.values["MouthOpen"] for rec in server.injected_frames]

            # 严格单调收敛至中性
            assert all(face_x_series[i] >= face_x_series[i + 1] - 1e-6 for i in range(len(face_x_series) - 1))
            assert all(body_z_series[i] >= body_z_series[i + 1] - 1e-6 for i in range(len(body_z_series) - 1))
            assert all(mouth_series[i] >= mouth_series[i + 1] - 1e-6 for i in range(len(mouth_series) - 1))

            # ease-out 特征：前半程已经完成超过 70% 的归位位移
            mid = len(face_x_series) // 2
            assert face_x_series[mid] < 0.3 * (0.9 * 30.0)

            # 终帧精确落在中性值
            last_vals = server.injected_frames[-1].values
            assert last_vals["FaceAngleX"] == pytest.approx(0.0)
            assert last_vals["FaceAngleY"] == pytest.approx(0.0)
            assert last_vals["SimBodyAngleZ"] == pytest.approx(0.0)
            assert last_vals["MouthOpen"] == pytest.approx(0.0)
            assert last_vals["MouthSmile"] == pytest.approx(0.5)
            assert last_vals["EyeOpenLeft"] == pytest.approx(1.0)
            assert last_vals["EyeOpenRight"] == pytest.approx(1.0)


async def test_keepalive_heartbeat_prevents_vts_1s_timeout() -> None:
    """验证待机保活心跳持续稳定发送，最大间隔远低于 VTS 1 秒超时阈值。"""
    async with MockVTSServer() as server:
        async with VTSClient(ws_url=server.url) as client:
            mapper = DualModeParameterMapper(mode=VTSDriverMode.STANDARD)
            streamer = VTSParameterStreamer(
                client,
                mapper,
                fps=60.0,
                keepalive_interval_sec=0.06,
            )

            hold_pose = MotionFrame(head_z=0.3)
            await streamer.start_keepalive(hold_frame=hold_pose)
            await asyncio.sleep(0.32)
            await streamer.stop_keepalive()

            assert streamer.keepalive_count >= 4
            assert len(server.injected_frames) >= 4
            gaps = [
                server.injected_frames[i].timestamp - server.injected_frames[i - 1].timestamp
                for i in range(1, len(server.injected_frames))
            ]
            assert max(gaps) < 0.25  # 远低于 1.0s VTS 超时阈值
            assert server.injected_frames[-1].values["FaceAngleZ"] == pytest.approx(9.0)


async def test_stop_interrupts_looping_track_and_smoothly_resets() -> None:
    """验证中途 stop(smooth_reset=True) 可立即中断循环推流并平滑归位到中性姿态。"""
    track = _build_test_track(duration=0.4, fps=60)

    async with MockVTSServer() as server:
        async with VTSClient(ws_url=server.url) as client:
            mapper = DualModeParameterMapper(mode=VTSDriverMode.STANDARD)
            streamer = VTSParameterStreamer(client, mapper, fps=60.0, reset_duration_sec=0.2)

            stream_task = asyncio.create_task(streamer.stream_track(track, loop=True))
            await asyncio.sleep(0.15)
            assert streamer.is_streaming is True

            reset_metrics = await streamer.stop(smooth_reset=True)
            await stream_task

            assert reset_metrics is not None
            assert reset_metrics.frames_sent >= 10
            assert streamer.is_streaming is False
            # 停止并归位后服务端参数回到精确中性值
            assert server.get_parameter_value("FaceAngleX") == pytest.approx(0.0)
            assert server.get_parameter_value("FaceAngleY") == pytest.approx(0.0)
            assert server.get_parameter_value("MouthOpen") == pytest.approx(0.0)
            assert server.get_parameter_value("EyeOpenLeft") == pytest.approx(1.0)
