"""Phase 5 高精度音画同步播放与录制调度引擎（SyncPlaybackEngine）单元测试。"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from live2d_director.schemas import (
    ExpressionEvent,
    HotkeyEvent,
    MotionFrame,
    MotionTrack,
)
from live2d_director.sync import (
    ClockMode,
    PlaybackState,
    PlaybackStatus,
    SoundDeviceAudioPlayer,
    SyncPlaybackEngine,
    compute_active_expressions_at_time,
    sample_track_frame,
)

# ---------------------------------------------------------------------------
# 辅助构造函数：生成线性可精确断言的 60fps 测试轨迹
# ---------------------------------------------------------------------------


def _make_linear_track(
    duration: float = 0.6,
    *,
    fps: int = 60,
    expression_events: list[ExpressionEvent] | None = None,
    hotkey_events: list[HotkeyEvent] | None = None,
) -> MotionTrack:
    """构造 mouth_open 随时间线性递增（t / duration）的测试轨迹，便于精确校验偏移与采样。"""
    num_frames = int(round(duration * fps)) + 1
    frames = [
        MotionFrame(
            time=round(i / fps, 6),
            mouth_open=min(1.0, max(0.0, (i / fps) / max(duration, 1e-6))),
            head_x=min(1.0, max(-1.0, -0.5 + (i / fps) / max(duration, 1e-6))),
            breath=0.5,
        )
        for i in range(num_frames)
    ]
    return MotionTrack(
        fps=fps,
        duration=duration,
        frames=frames,
        expression_events=expression_events or [],
        hotkey_events=hotkey_events or [],
    )


class _MockStreamerAndClient:
    """模拟 VTSParameterStreamer + VTSClient 接口以验证松耦合集成。"""

    def __init__(self) -> None:
        self.frames: list[MotionFrame] = []
        self.expressions: list[tuple[str, bool, float]] = []
        self.hotkeys: list[str] = []
        self.client = self

    async def inject_frame(self, frame: MotionFrame, *, face_found: bool = True) -> None:
        _ = face_found
        self.frames.append(frame)

    async def activate_expression(
        self,
        expression_file: str,
        *,
        active: bool = True,
        fade_time: float = 0.25,
    ) -> None:
        self.expressions.append((expression_file, active, fade_time))

    async def trigger_hotkey(self, hotkey_id: str, *, item_instance_id: str | None = None) -> None:
        _ = item_instance_id
        self.hotkeys.append(hotkey_id)


# ---------------------------------------------------------------------------
# 1. 亚帧插值采样精度测试
# ---------------------------------------------------------------------------


def test_sample_track_frame_subframe_interpolation() -> None:
    track = _make_linear_track(duration=1.0, fps=60)
    # 采样 0.255s（位于第 15 帧 0.25s 与第 16 帧 0.2667s 之间）
    frame = sample_track_frame(track, 0.255)
    assert frame is not None
    assert frame.mouth_open == pytest.approx(0.255, abs=1e-4)
    assert frame.head_x == pytest.approx(-0.5 + 0.255, abs=1e-4)


# ---------------------------------------------------------------------------
# 2. 单调时钟 60fps 同步误差与表情/热键准时触发测试
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_monotonic_clock_sync_accuracy_and_event_timing() -> None:
    duration = 0.45
    track = _make_linear_track(
        duration=duration,
        fps=60,
        expression_events=[
            ExpressionEvent(time=0.15, expression="smile.exp3.json", active=True, fade_time=0.2),
            ExpressionEvent(time=0.35, expression="smile.exp3.json", active=False, fade_time=0.2),
        ],
        hotkey_events=[
            HotkeyEvent(time=0.25, hotkey_id="hk_sparkle", label="闪光"),
        ],
    )

    frame_logs: list[tuple[float, MotionFrame]] = []
    expr_logs: list[tuple[float, ExpressionEvent]] = []
    hk_logs: list[tuple[float, HotkeyEvent]] = []
    play_t0: list[float] = []

    def _on_frame(frame: MotionFrame) -> None:
        now = time.perf_counter()
        if not play_t0:
            play_t0.append(now)
        frame_logs.append((now - play_t0[0], frame))

    def _on_expr(ev: ExpressionEvent) -> None:
        now = time.perf_counter()
        ref = play_t0[0] if play_t0 else now
        expr_logs.append((now - ref, ev))

    def _on_hk(hk: HotkeyEvent) -> None:
        now = time.perf_counter()
        ref = play_t0[0] if play_t0 else now
        hk_logs.append((now - ref, hk))

    engine = SyncPlaybackEngine(
        frame_callback=_on_frame,
        expression_callback=_on_expr,
        hotkey_callback=_on_hk,
        ease_in_duration_sec=0.0,
        ease_out_duration_sec=0.0,
    )
    engine.load(track)

    wall_start = time.perf_counter()
    status = await engine.play(smooth_reset_on_finish=False, wait=True)
    wall_elapsed = time.perf_counter() - wall_start

    assert status.state == PlaybackState.IDLE
    # 播放总耗时与理论时长误差在 ±50ms 内
    assert abs(wall_elapsed - duration) < 0.06
    # 60fps * 0.45s ≈ 27 帧
    assert 22 <= len(frame_logs) <= 32
    assert status.mean_jitter_ms < 12.0

    # 验证表情与热键准时触发（误差 < 40ms）
    assert len(expr_logs) == 2
    assert expr_logs[0][1].expression == "smile.exp3.json"
    assert expr_logs[0][1].active is True
    assert abs(expr_logs[0][0] - 0.15) < 0.045
    assert expr_logs[1][1].active is False
    assert abs(expr_logs[1][0] - 0.35) < 0.045

    assert len(hk_logs) == 1
    assert hk_logs[0][1].hotkey_id == "hk_sparkle"
    assert abs(hk_logs[0][0] - 0.25) < 0.045


# ---------------------------------------------------------------------------
# 3. 正负毫秒级 av_offset_ms 偏移精度测试
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_positive_and_negative_av_offset_ms_precision() -> None:
    duration = 0.50
    event_time = 0.25
    track = _make_linear_track(
        duration=duration,
        fps=60,
        expression_events=[
            ExpressionEvent(time=event_time, expression="star.exp3.json", active=True),
        ],
    )

    async def _run_with_offset(offset_ms: float) -> tuple[float, float]:
        t_start: list[float] = []
        trigger_wall: list[float] = []
        mid_mouth: list[float] = []

        def _on_frame(frame: MotionFrame) -> None:
            now = time.perf_counter()
            if not t_start:
                t_start.append(now)
            elapsed = now - t_start[0]
            if 0.24 <= elapsed <= 0.27 and not mid_mouth:
                mid_mouth.append(frame.mouth_open)

        def _on_expr(ev: ExpressionEvent) -> None:
            if ev.active:
                now = time.perf_counter()
                ref = t_start[0] if t_start else now
                trigger_wall.append(now - ref)

        engine = SyncPlaybackEngine(
            frame_callback=_on_frame,
            expression_callback=_on_expr,
            av_offset_ms=offset_ms,
            ease_in_duration_sec=0.0,
            ease_out_duration_sec=0.0,
        )
        engine.load(track)
        await engine.play(smooth_reset_on_finish=False, wait=True)
        assert trigger_wall, f"offset={offset_ms} 时未触发表情事件"
        assert mid_mouth, f"offset={offset_ms} 时未采样到中段帧"
        return trigger_wall[0], mid_mouth[0]

    # 正偏移 +100ms：画面提前，0.25s 事件应在 ~0.15s 触发，且在 audio=0.25s 时 mouth_open ≈ (0.35 / 0.50) = 0.70
    pos_trigger_t, pos_mouth = await _run_with_offset(+100.0)
    assert abs(pos_trigger_t - 0.15) < 0.045
    assert pos_mouth == pytest.approx(0.70, abs=0.08)

    # 负偏移 -100ms：画面延后，0.25s 事件应在 ~0.35s 触发，且在 audio=0.25s 时 mouth_open ≈ (0.15 / 0.50) = 0.30
    neg_trigger_t, neg_mouth = await _run_with_offset(-100.0)
    assert abs(neg_trigger_t - 0.35) < 0.045
    assert neg_mouth == pytest.approx(0.30, abs=0.08)

    # 正负偏移触发时间差应接近 200ms
    assert abs((neg_trigger_t - pos_trigger_t) - 0.20) < 0.06


# ---------------------------------------------------------------------------
# 4. 录制模式倒计时、平滑 Ease-In 进入首帧与 Ease-Out 归位中性姿态测试
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_recording_countdown_ease_in_and_ease_out_return() -> None:
    # 首帧即具有明显非零姿态（mouth_open=0.9, head_x=0.8），方便验证平滑 ease-in 与 ease-out
    fps = 60
    duration = 0.30
    frames = [
        MotionFrame(time=round(i / fps, 6), mouth_open=0.9, head_x=0.8, breath=0.7)
        for i in range(int(round(duration * fps)) + 1)
    ]
    track = MotionTrack(
        fps=fps,
        duration=duration,
        frames=frames,
        expression_events=[
            ExpressionEvent(time=0.05, expression="smile.exp3.json", active=True),
        ],
    )

    countdown_ticks: list[int] = []
    states_seen: list[PlaybackState] = []
    mock_vts = _MockStreamerAndClient()

    def _on_countdown(_rem: float, whole_sec: int) -> None:
        countdown_ticks.append(whole_sec)

    def _on_status(st: PlaybackStatus) -> None:
        if not states_seen or states_seen[-1] != st.state:
            states_seen.append(st.state)

    engine = SyncPlaybackEngine(
        streamer=mock_vts,
        countdown_callback=_on_countdown,
        status_callback=_on_status,
        ease_in_duration_sec=0.15,
        ease_out_duration_sec=0.15,
    )
    engine.load(track)

    await engine.play(
        recording_mode=True,
        countdown_seconds=0.25,
        smooth_reset_on_finish=True,
        wait=True,
    )

    # 状态机完整经历 COUNTDOWN -> PLAYING -> STOPPING -> IDLE
    assert PlaybackState.COUNTDOWN in states_seen
    assert PlaybackState.PLAYING in states_seen
    assert PlaybackState.STOPPING in states_seen
    assert states_seen[-1] == PlaybackState.IDLE

    # 倒计时回调触发且含 0 归零
    assert len(countdown_ticks) >= 1
    assert countdown_ticks[-1] == 0

    # 倒计时 + 播放 + ease-out 期间持续推流至 VTS
    assert len(mock_vts.frames) >= 25
    # 首帧并非直接跳变至 0.9（倒计时平滑呼吸过渡）
    assert mock_vts.frames[0].mouth_open < 0.3
    # 播放中段到达目标值 0.9
    assert max(f.mouth_open for f in mock_vts.frames) > 0.85
    # 最终帧通过 ease-out 精准归位至中性姿态
    last_frame = mock_vts.frames[-1]
    assert last_frame.mouth_open == pytest.approx(0.0, abs=1e-6)
    assert last_frame.head_x == pytest.approx(0.0, abs=1e-6)
    # 结束归位时自动关闭仍处于激活状态的表情
    assert ("smile.exp3.json", True, 0.25) in mock_vts.expressions
    assert any(name == "smile.exp3.json" and active is False for name, active, _ in mock_vts.expressions)


# ---------------------------------------------------------------------------
# 5. 区间循环 [loop_start, loop_end] 与事件循环重触发测试
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_loop_segment_repeats_frames_and_retriggers_events() -> None:
    track = _make_linear_track(
        duration=1.0,
        fps=60,
        expression_events=[
            ExpressionEvent(time=0.25, expression="wink.exp3.json", active=True),
        ],
        hotkey_events=[
            HotkeyEvent(time=0.28, hotkey_id="hk_loop"),
        ],
    )

    hk_hits: list[float] = []
    sampled_times: list[float] = []

    engine = SyncPlaybackEngine(
        frame_callback=lambda f: sampled_times.append(f.time),
        hotkey_callback=lambda _hk: hk_hits.append(time.perf_counter()),
        ease_in_duration_sec=0.0,
        ease_out_duration_sec=0.0,
    )
    engine.load(track)
    engine.set_loop(0.20, 0.36, enabled=True)

    await engine.play(start_time=0.20, smooth_reset_on_finish=False, wait=False)
    # 区间宽 0.16s，等待 ~0.46s 应至少完成 2 轮循环
    await asyncio.sleep(0.46)
    await engine.stop(smooth_reset=False)

    assert len(hk_hits) >= 2
    assert all(0.18 <= t <= 0.39 for t in sampled_times)


# ---------------------------------------------------------------------------
# 6. Seek 实时单帧预览（Scrubbing）、表情状态对齐与暂停/恢复/停止测试
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_seek_scrubbing_and_pause_resume_lifecycle() -> None:
    track = _make_linear_track(
        duration=1.0,
        fps=60,
        expression_events=[
            ExpressionEvent(time=0.20, expression="smile.exp3.json", active=True),
            ExpressionEvent(time=0.60, expression="smile.exp3.json", active=False),
        ],
    )
    mock_vts = _MockStreamerAndClient()
    status_q = None

    engine = SyncPlaybackEngine(
        streamer=mock_vts,
        av_offset_ms=50.0,
        ease_in_duration_sec=0.0,
        ease_out_duration_sec=0.05,
    )
    status_q = engine.subscribe_status()
    engine.load(track)

    # 1. Idle 状态下 seek(0.30) + av_offset=+50ms -> 采样 0.35s 帧，且 smile 处于激活区间
    frame_30 = await engine.seek(0.30, preview=True)
    assert frame_30 is not None
    assert frame_30.mouth_open == pytest.approx(0.35, abs=1e-3)
    assert "smile.exp3.json" in engine.active_expressions
    assert not status_q.empty()

    # 2. Seek 至 0.70s（表情已关闭）-> 自动下发 active=False 同步 VTS 状态
    frame_70 = await engine.seek(0.70, preview=True)
    assert frame_70 is not None
    assert frame_70.mouth_open == pytest.approx(0.75, abs=1e-3)
    assert "smile.exp3.json" not in engine.active_expressions

    # 3. 播放 -> 暂停 -> 恢复 -> 停止平滑归位
    await engine.play(start_time=0.10, wait=False)
    await asyncio.sleep(0.12)
    paused = await engine.pause()
    assert paused.state == PlaybackState.PAUSED
    paused_pos = paused.current_time
    assert 0.14 <= paused_pos <= 0.40

    await asyncio.sleep(0.08)
    assert engine.status.current_time == pytest.approx(paused_pos, abs=1e-3)

    await engine.resume()
    await asyncio.sleep(0.10)
    assert engine.status.current_time > paused_pos + 0.04

    stopped = await engine.stop(smooth_reset=True)
    assert stopped.state == PlaybackState.IDLE
    assert engine.last_sent_frame.mouth_open == pytest.approx(0.0, abs=1e-6)
    engine.unsubscribe_status(status_q)


# ---------------------------------------------------------------------------
# 7. Browser Clock 同步与 SoundDevice 无声卡安全退化测试
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_browser_clock_sync_and_sounddevice_headless_fallback(tmp_path: Path) -> None:
    # 生成一个临时短 WAV 验证 SoundDeviceAudioPlayer 在任何机器上加载/播放/停止均安全不崩溃
    wav_path = tmp_path / "tone.wav"
    sr = 44100
    t = np.linspace(0.0, 0.25, int(sr * 0.25), endpoint=False, dtype=np.float32)
    sf.write(str(wav_path), 0.1 * np.sin(2.0 * np.pi * 440.0 * t), sr)

    sd_player = SoundDeviceAudioPlayer()
    sd_player.load(wav_path, 0.25)
    sd_player.play(0.0)
    await asyncio.sleep(0.04)
    pos = sd_player.get_position()
    assert pos > 0.02
    sd_player.stop()

    # 测试 browser_clock 模式下 sync_browser_clock 锁相纠偏
    track = _make_linear_track(duration=1.0, fps=60)
    engine = SyncPlaybackEngine(
        clock_mode=ClockMode.BROWSER_CLOCK,
        ease_in_duration_sec=0.0,
        ease_out_duration_sec=0.0,
    )
    engine.load(track)
    await engine.play(start_time=0.0, wait=False)
    await asyncio.sleep(0.05)

    # 模拟前端 <audio> 报告已跳转至 0.60s（> 80ms 偏差直接重锚）
    engine.sync_browser_clock(0.60)
    await asyncio.sleep(0.04)
    assert engine.status.current_time >= 0.58
    await engine.stop(smooth_reset=False)


@pytest.mark.asyncio
async def test_sync_engine_integrates_real_vts_streamer_and_mock_server() -> None:
    """端到端验证 SyncPlaybackEngine 驱动真实 VTSParameterStreamer + VTSClient + MockVTSServer。"""
    from live2d_director.vts import (
        DualModeParameterMapper,
        MockVTSServer,
        VTSClient,
        VTSParameterStreamer,
    )

    track = _make_linear_track(
        duration=0.25,
        fps=60,
        expression_events=[
            ExpressionEvent(time=0.05, expression="smile.exp3.json", active=True, fade_time=0.15),
        ],
        hotkey_events=[
            HotkeyEvent(time=0.12, hotkey_id="hk_wave", label="挥手"),
        ],
    )

    async with MockVTSServer() as server:
        async with VTSClient(ws_url=server.url, auto_reconnect=False) as client:
            caps = await client.discover_model_capabilities()
            mapper = DualModeParameterMapper(capabilities=caps)
            streamer = VTSParameterStreamer(client, mapper, fps=60.0)

            engine = SyncPlaybackEngine(
                streamer=streamer,
                ease_in_duration_sec=0.05,
                ease_out_duration_sec=0.05,
            )
            engine.load(track)
            status = await engine.play(smooth_reset_on_finish=True, wait=True)

            assert status.state == PlaybackState.IDLE
            assert status.frames_sent >= 12
            assert len(server.injected_frames) >= 12
            assert any(
                call.get("expressionFile") == "smile.exp3.json" and call.get("active") is True
                for call in server.expression_activations
            )
            assert any(call.get("hotkeyID") == "hk_wave" for call in server.triggered_hotkeys)


# ---------------------------------------------------------------------------
# 8. 实时音量控制与静音缩放测试 (#65)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_realtime_volume_control_and_audio_gain_scaling(tmp_path: Path) -> None:
    wav_path = tmp_path / "const_tone.wav"
    sr = 44100
    samples = np.full((4096, 1), 0.5, dtype=np.float32)
    sf.write(str(wav_path), samples, sr, subtype="FLOAT")

    player = SoundDeviceAudioPlayer()
    player.load(wav_path, len(samples) / sr)
    assert player.volume == pytest.approx(1.0)

    # 边界钳位 [0.0, 1.0]
    assert player.set_volume(1.8) == pytest.approx(1.0)
    assert player.set_volume(-0.4) == pytest.approx(0.0)

    # 1.0 音量输出原始幅度 0.5
    player.set_volume(1.0)
    buf = np.zeros((128, 1), dtype=np.float32)
    player._fill_audio_buffer(buf, 128)
    assert float(np.mean(buf)) == pytest.approx(0.5, abs=1e-4)

    # 播放期间实时改音量为 0.4 -> 立即缩放至 0.2（无需重启）
    assert player.set_volume(0.4) == pytest.approx(0.4)
    player._fill_audio_buffer(buf, 128)
    assert float(np.mean(buf)) == pytest.approx(0.2, abs=1e-4)

    # 静音 0.0 -> 全零输出
    assert player.set_volume(0.0) == pytest.approx(0.0)
    player._fill_audio_buffer(buf, 128)
    assert float(np.max(np.abs(buf))) == pytest.approx(0.0, abs=1e-6)

    # SyncPlaybackEngine 透传 volume / set_volume / PlaybackStatus.volume 及跨时钟模式保留
    track = _make_linear_track(duration=0.4, fps=60)
    engine = SyncPlaybackEngine(volume=0.8, ease_in_duration_sec=0.0, ease_out_duration_sec=0.0)
    engine.load(track, audio_path=wav_path)
    assert engine.volume == pytest.approx(0.8)
    assert engine.status.volume == pytest.approx(0.8)

    assert engine.set_volume(0.35) == pytest.approx(0.35)
    assert engine.status.volume == pytest.approx(0.35)
    assert engine._audio_backend.volume == pytest.approx(0.35)

    # 切换时钟模式后音量保持不丢失
    engine.set_clock_mode(ClockMode.BROWSER_CLOCK)
    assert engine.volume == pytest.approx(0.35)
    assert engine._audio_backend.volume == pytest.approx(0.35)
    assert engine.set_volume(2.5) == pytest.approx(1.0)
    assert engine.set_volume(-1.0) == pytest.approx(0.0)
    assert engine.status.volume == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 9. 表情/热键回调异常防崩溃加固测试 (#99)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_callback_exceptions_do_not_crash_60fps_playback_loop() -> None:
    """验证 expression_callback / hotkey_callback 抛错（如 VTS 651）绝不中断 60fps 播放循环。"""
    track = _make_linear_track(
        duration=0.30,
        fps=60,
        expression_events=[
            ExpressionEvent(time=0.05, expression="missing_651.exp3.json", active=True),
            ExpressionEvent(time=0.20, expression="missing_651.exp3.json", active=False),
        ],
        hotkey_events=[
            HotkeyEvent(time=0.10, hotkey_id="hk_missing_652"),
        ],
    )

    frames_received: list[MotionFrame] = []
    expr_attempts = 0
    hk_attempts = 0

    async def _failing_expr(_ev: ExpressionEvent) -> None:
        nonlocal expr_attempts
        expr_attempts += 1
        raise RuntimeError("VTSAPIError(651): Expression file not found")

    async def _failing_hk(_hk: HotkeyEvent) -> None:
        nonlocal hk_attempts
        hk_attempts += 1
        raise RuntimeError("VTSAPIError(652): Hotkey not found")

    engine = SyncPlaybackEngine(
        frame_callback=lambda f: frames_received.append(f),
        expression_callback=_failing_expr,
        hotkey_callback=_failing_hk,
        ease_in_duration_sec=0.0,
        ease_out_duration_sec=0.0,
    )
    engine.load(track)
    status = await engine.play(smooth_reset_on_finish=False, wait=True)

    assert status.state == PlaybackState.IDLE
    assert expr_attempts == 2
    assert hk_attempts == 1
    assert len(frames_received) >= 15


# ---------------------------------------------------------------------------
# 10. 时间轴移动/起播/循环 VTS 表情状态回溯同步器测试 (#167)
# ---------------------------------------------------------------------------


def test_compute_active_expressions_at_time_replays_history() -> None:
    track = _make_linear_track(
        duration=2.0,
        fps=60,
        expression_events=[
            ExpressionEvent(id="e1", time=0.2, expression="smile.exp3.json", active=True),
            ExpressionEvent(id="e2", time=0.6, expression="blush.exp3.json", active=True),
            ExpressionEvent(id="e3", time=0.9, expression="smile.exp3.json", active=False),
            ExpressionEvent(id="e4", time=1.2, expression="blush.exp3.json", active=False),
            # 同时间戳先关后开（连续无缝衔接）
            ExpressionEvent(id="e5", time=1.2, expression="blush.exp3.json", active=True),
            ExpressionEvent(id="e6", time=1.6, expression="blush.exp3.json", active=False),
        ],
    )

    assert compute_active_expressions_at_time(track, 0.0) == {}
    assert set(compute_active_expressions_at_time(track, 0.3).keys()) == {"smile.exp3.json"}
    assert set(compute_active_expressions_at_time(track, 0.7).keys()) == {"smile.exp3.json", "blush.exp3.json"}
    assert set(compute_active_expressions_at_time(track, 1.0).keys()) == {"blush.exp3.json"}
    assert set(compute_active_expressions_at_time(track, 1.2).keys()) == {"blush.exp3.json"}
    assert compute_active_expressions_at_time(track, 1.8) == {}


@pytest.mark.asyncio
async def test_seek_reconciles_expressions_diff_without_redundant_resends() -> None:
    track = _make_linear_track(
        duration=2.0,
        fps=60,
        expression_events=[
            ExpressionEvent(id="e_a_on", time=0.2, expression="smile.exp3.json", active=True, fade_time=0.3),
            ExpressionEvent(id="e_a_off", time=0.8, expression="smile.exp3.json", active=False, fade_time=0.3),
            ExpressionEvent(id="e_b_on", time=1.0, expression="shy.exp3.json", active=True, fade_time=0.3),
            ExpressionEvent(id="e_b_off", time=1.5, expression="shy.exp3.json", active=False, fade_time=0.3),
        ],
        hotkey_events=[
            HotkeyEvent(id="hk_early", time=0.3, hotkey_id="hk_wave"),
        ],
    )
    mock_vts = _MockStreamerAndClient()
    engine = SyncPlaybackEngine(streamer=mock_vts, ease_in_duration_sec=0.0, ease_out_duration_sec=0.0)
    engine.load(track)

    # 1. 前移到表情 A 激活区间内 -> 自动切入 A（scrub_fade_time=0.12），不触碰任何未由引擎开启的换装表情
    await engine.seek(0.5, preview=True)
    assert engine.active_expressions == frozenset({"smile.exp3.json"})
    assert mock_vts.expressions == [("smile.exp3.json", True, 0.12)]
    assert "e_a_on" in engine.consumed_expression_ids
    assert "hk_early" in engine.consumed_hotkey_ids
    assert mock_vts.hotkeys == []

    # 2. 在表情 A 激活区间内继续拖动 -> 差集为空，零冗余重发
    await engine.seek(0.65, preview=True)
    assert len(mock_vts.expressions) == 1

    # 3. 跨表情跳转到表情 B 激活区间 -> 自动关闭 A 并激活 B
    await engine.seek(1.2, preview=True)
    assert engine.active_expressions == frozenset({"shy.exp3.json"})
    assert mock_vts.expressions[1:] == [
        ("smile.exp3.json", False, 0.12),
        ("shy.exp3.json", True, 0.12),
    ]

    # 4. 拖到关闭区间 -> 自动关闭残留 B
    await engine.seek(1.7, preview=True)
    assert engine.active_expressions == frozenset()
    assert mock_vts.expressions[-1] == ("shy.exp3.json", False, 0.12)

    # 5. 先切回 A 激活态，再拖到全部表情之前（0.05s）-> 自动关掉残留 A
    await engine.seek(0.4, preview=True)
    assert engine.active_expressions == frozenset({"smile.exp3.json"})
    await engine.seek(0.05, preview=True)
    assert engine.active_expressions == frozenset()
    assert mock_vts.expressions[-1] == ("smile.exp3.json", False, 0.12)


@pytest.mark.asyncio
async def test_play_from_middle_reconciles_expression_and_skips_historical_events() -> None:
    track = _make_linear_track(
        duration=0.65,
        fps=60,
        expression_events=[
            ExpressionEvent(id="e_hist_on", time=0.05, expression="angry.exp3.json", active=True),
            ExpressionEvent(id="e_hist_off", time=0.15, expression="angry.exp3.json", active=False),
            ExpressionEvent(id="e_curr_on", time=0.20, expression="smile.exp3.json", active=True),
            ExpressionEvent(id="e_future_on", time=0.52, expression="star.exp3.json", active=True),
        ],
        hotkey_events=[
            HotkeyEvent(id="hk_past", time=0.10, hotkey_id="hk_old_action"),
            HotkeyEvent(id="hk_future", time=0.48, hotkey_id="hk_new_action"),
        ],
    )
    mock_vts = _MockStreamerAndClient()
    engine = SyncPlaybackEngine(streamer=mock_vts, ease_in_duration_sec=0.0, ease_out_duration_sec=0.0)
    engine.load(track)

    await engine.play(start_time=0.35, smooth_reset_on_finish=False, wait=True)

    # 历史表情 angry 与历史热键 hk_old_action 绝不被重放
    expr_names_activated = [name for name, active, _ in mock_vts.expressions if active]
    assert "angry.exp3.json" not in expr_names_activated
    assert mock_vts.hotkeys == ["hk_new_action"]

    # 起播时刻应激活的 smile 仅激活一次，未来表情 star 按时触发
    assert expr_names_activated.count("smile.exp3.json") == 1
    assert expr_names_activated.count("star.exp3.json") == 1


@pytest.mark.asyncio
async def test_loop_wrap_reconciles_expressions_accurately() -> None:
    track = _make_linear_track(
        duration=1.0,
        fps=60,
        expression_events=[
            # loop_start=0.20 前开启且持续跨整个循环区间，回绕时应保持激活不冗余重发
            ExpressionEvent(id="e_bg_on", time=0.05, expression="smile.exp3.json", active=True),
            # 循环区间内 0.28s 开启但未在循环内关闭，回绕到 0.20s 时应自动关闭，并在下轮 0.28s 重新触发
            ExpressionEvent(id="e_in_on", time=0.28, expression="wink.exp3.json", active=True),
        ],
    )
    mock_vts = _MockStreamerAndClient()
    engine = SyncPlaybackEngine(streamer=mock_vts, ease_in_duration_sec=0.0, ease_out_duration_sec=0.0)
    engine.load(track)
    engine.set_loop(0.20, 0.36, enabled=True)

    await engine.play(start_time=0.20, smooth_reset_on_finish=False, wait=False)
    await asyncio.sleep(0.46)
    await engine.stop(smooth_reset=False)

    smile_on_count = sum(1 for n, a, _ in mock_vts.expressions if n == "smile.exp3.json" and a is True)
    wink_on_count = sum(1 for n, a, _ in mock_vts.expressions if n == "wink.exp3.json" and a is True)
    wink_off_count = sum(1 for n, a, _ in mock_vts.expressions if n == "wink.exp3.json" and a is False)

    # smile 在整个循环期间持续有效 -> 仅开启 1 次，零冗余重发
    assert smile_on_count == 1
    # wink 跨多轮循环均触发且在回绕时自动关闭复位
    assert wink_on_count >= 2
    assert wink_off_count >= 2




