"""高精度单调时钟音画同步播放与录制调度引擎。

核心能力（REC-01 / REC-02）：
- 单调时钟核心（``time.perf_counter()``）：统一驱动音频时钟与 60fps ``MotionTrack`` 帧读取，
  零累积漂移，并在 Windows 下自动申请 1ms 系统时钟精度降低帧抖动。
- 松耦合推流对接：支持直接绑定 ``VTSParameterStreamer`` / ``VTSClient``，也支持注入任意
  同步或异步回调（``frame_callback``、``expression_callback``、``hotkey_callback``、
  ``status_callback``、``countdown_callback``），同时提供多订阅者状态队列供 WebSocket 推流。
- 毫秒级正负音画延迟补偿 ``av_offset_ms``（正值画面提前、负值画面延后，支持运行期实时热调）。
- 录制模式 3 秒预备拍倒计时（期间维持 60fps 自然待机呼吸推流防止 VTS 1 秒超时）、
  起始 0.45s 平滑 ease-in 进入首帧姿态、结束/停止 0.50s 平滑 ease-out 归位中性姿态。
- 任意时刻 ``seek(time_sec)``（含 VTS 单帧姿态实时 scrubbing 预览与表情状态同步）、
  指定区间 ``[loop_start, loop_end]`` 循环试看、暂停/恢复/停止与浏览器时钟同步模式。
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import logging
import math
import sys
import time
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field

from live2d_director.schemas.motion import MotionFrame, MotionTrack
from live2d_director.schemas.script import ExpressionEvent, HotkeyEvent
from live2d_director.sync.audio_output import (
    AudioClockBackend,
    ClockMode,
    MonotonicAudioClock,
    SoundDeviceAudioPlayer,
    is_sounddevice_available,
)

logger = logging.getLogger(__name__)

# MotionFrame 中所有连续插值通道（与 vts.streamer 保持一致）
_FRAME_CHANNELS: tuple[str, ...] = (
    "head_x",
    "head_y",
    "head_z",
    "body_x",
    "body_y",
    "body_z",
    "pos_x",
    "pos_y",
    "pos_z",
    "breath",
    "mouth_open",
    "mouth_smile",
    "voice_volume",
    "voice_frequency",
    "jaw_open",
    "mouth_funnel",
    "mouth_pucker",
    "mouth_shrug",
    "mouth_stretch",
    "mouth_press",
    "cheek_puff",
    "eye_open_left",
    "eye_open_right",
    "eye_left_x",
    "eye_left_y",
    "eye_right_x",
    "eye_right_y",
    "brows",
    "brow_left_y",
    "brow_right_y",
    "brow_form",
    "face_angry",
)


class VTSStreamerProtocol(Protocol):
    """与 ``live2d_director.vts.streamer.VTSParameterStreamer`` 松耦合对接协议。"""

    async def inject_frame(self, frame: MotionFrame, *, face_found: bool = True) -> Any: ...


class VTSClientProtocol(Protocol):
    """与 ``live2d_director.vts.client.VTSClient`` 松耦合对接协议。"""

    async def activate_expression(
        self,
        expression_file: str,
        *,
        active: bool = True,
        fade_time: float = 0.25,
    ) -> Any: ...

    async def trigger_hotkey(
        self,
        hotkey_id: str,
        *,
        item_instance_id: str | None = None,
    ) -> Any: ...


class PlaybackState(StrEnum):
    """同步播放引擎状态机。"""

    IDLE = "idle"
    COUNTDOWN = "countdown"
    PLAYING = "playing"
    PAUSED = "paused"
    STOPPING = "stopping"


class PlaybackStatus(BaseModel):
    """实时播放状态快照（供 REST 查询与 WebSocket 30fps 游标广播）。"""

    state: PlaybackState = Field(default=PlaybackState.IDLE)
    current_time: float = Field(default=0.0, ge=0.0, description="当前音频时间轴位置（秒）")
    motion_time: float = Field(default=0.0, description="叠加 av_offset_ms 后的有效动作采样时刻（秒）")
    duration: float = Field(default=0.0, ge=0.0)
    fps: int = Field(default=60, gt=0)
    volume: float = Field(default=1.0, ge=0.0, le=1.0, description="当前播放输出音量 [0.0, 1.0]")
    av_offset_ms: float = Field(default=0.0, ge=-2000.0, le=2000.0)
    loop_enabled: bool = Field(default=False)
    loop_start: float | None = Field(default=None, ge=0.0)
    loop_end: float | None = Field(default=None, ge=0.0)
    recording_mode: bool = Field(default=False)
    countdown_remaining: float = Field(default=0.0, ge=0.0)
    clock_mode: ClockMode = Field(default=ClockMode.MONOTONIC)
    frame_index: int = Field(default=0, ge=0)
    frames_sent: int = Field(default=0, ge=0)
    expressions_triggered: int = Field(default=0, ge=0)
    hotkeys_triggered: int = Field(default=0, ge=0)
    max_jitter_ms: float = Field(default=0.0, ge=0.0)
    mean_jitter_ms: float = Field(default=0.0, ge=0.0)


def ease_out_cubic(t: float) -> float:
    """平滑减速曲线（cubic ease-out），输入输出均位于 [0, 1]。"""
    u = 0.0 if t <= 0.0 else (1.0 if t >= 1.0 else float(t))
    inv = 1.0 - u
    return 1.0 - inv * inv * inv


def smoothstep(t: float) -> float:
    """S 型平滑插值曲线（3t^2 - 2t^3），首尾零速度衔接。"""
    u = 0.0 if t <= 0.0 else (1.0 if t >= 1.0 else float(t))
    return u * u * (3.0 - 2.0 * u)


def blend_motion_frames(
    start: MotionFrame,
    end: MotionFrame,
    alpha: float,
    *,
    time_sec: float = 0.0,
) -> MotionFrame:
    """按权重 ``alpha in [0, 1]`` 对两帧 ``MotionFrame`` 执行全通道精确线性插值。"""
    w = 0.0 if alpha <= 0.0 else (1.0 if alpha >= 1.0 else float(alpha))
    inv = 1.0 - w
    values: dict[str, float] = {"time": max(0.0, float(time_sec))}
    for field_name in _FRAME_CHANNELS:
        v0 = float(getattr(start, field_name))
        v1 = float(getattr(end, field_name))
        values[field_name] = v0 * inv + v1 * w
    return MotionFrame(**values)


def sample_track_frame(track: MotionTrack, time_sec: float) -> MotionFrame | None:
    """按精确浮点数时间戳对 60fps ``MotionTrack`` 执行亚帧线性插值采样。"""
    frames = track.frames
    if not frames:
        return None
    if len(frames) == 1 or time_sec <= 0.0:
        return frames[0].model_copy(update={"time": max(0.0, float(time_sec))})

    exact_idx = time_sec * float(track.fps)
    if exact_idx >= len(frames) - 1:
        return frames[-1].model_copy(update={"time": max(0.0, float(time_sec))})

    i0 = int(math.floor(exact_idx))
    i1 = min(len(frames) - 1, i0 + 1)
    frac = exact_idx - i0
    if frac <= 1e-6 or i0 == i1:
        return frames[i0].model_copy(update={"time": max(0.0, float(time_sec))})
    return blend_motion_frames(frames[i0], frames[i1], frac, time_sec=time_sec)


def compute_active_expressions_at_time(
    track: MotionTrack,
    time_sec: float,
) -> dict[str, ExpressionEvent]:
    """按时间升序重放所有 ``ev.time <= time_sec`` 的表情事件，返回目标时刻应激活的 VTS 表情快照。"""
    active_map: dict[str, ExpressionEvent] = {}
    ordered = sorted(
        track.expression_events,
        key=lambda ev: (ev.time, 1 if ev.active else 0),
    )
    for ev in ordered:
        if ev.time > time_sec + 1e-6:
            break
        if ev.active:
            active_map[ev.expression] = ev
        else:
            active_map.pop(ev.expression, None)
    return active_map


class _WindowsHighResTimer:
    """在 Windows 下临时请求 1ms 多媒体时钟精度，显著降低 60fps asyncio 睡眠抖动。"""

    def __init__(self) -> None:
        self._enabled = False

    def __enter__(self) -> _WindowsHighResTimer:
        if sys.platform == "win32":
            try:
                ctypes.windll.winmm.timeBeginPeriod(1)  # type: ignore[attr-defined]
                self._enabled = True
            except Exception:
                self._enabled = False
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._enabled and sys.platform == "win32":
            with contextlib.suppress(Exception):
                ctypes.windll.winmm.timeEndPeriod(1)  # type: ignore[attr-defined]
            self._enabled = False


async def _invoke_callback(cb: Callable[..., Any] | None, *args: Any) -> None:
    if cb is None:
        return
    result = cb(*args)
    if asyncio.iscoroutine(result):
        await result


class SyncPlaybackEngine:
    """高精度单调时钟 60fps 音画同步播放与录制调度引擎。"""

    def __init__(
        self,
        *,
        streamer: VTSStreamerProtocol | None = None,
        vts_client: VTSClientProtocol | None = None,
        frame_callback: Callable[[MotionFrame], Any] | None = None,
        expression_callback: Callable[[ExpressionEvent], Any] | None = None,
        hotkey_callback: Callable[[HotkeyEvent], Any] | None = None,
        status_callback: Callable[[PlaybackStatus], Any] | None = None,
        countdown_callback: Callable[[float, int], Any] | None = None,
        audio_backend: AudioClockBackend | None = None,
        clock_mode: ClockMode = ClockMode.MONOTONIC,
        volume: float = 1.0,
        av_offset_ms: float = 0.0,
        countdown_seconds: float = 3.0,
        ease_in_duration_sec: float = 0.45,
        ease_out_duration_sec: float = 0.50,
        status_broadcast_hz: float = 30.0,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self._streamer = streamer
        self._vts_client = vts_client or getattr(streamer, "client", None)
        self._frame_callback = frame_callback
        self._expression_callback = expression_callback
        self._hotkey_callback = hotkey_callback
        self._status_callback = status_callback
        self._countdown_callback = countdown_callback

        self._clock = clock_fn or time.perf_counter
        self._clock_mode = clock_mode
        self._volume = self._clamp_volume(volume)
        self._audio_backend: AudioClockBackend = audio_backend or self._create_audio_backend(clock_mode)
        self._audio_backend.set_volume(self._volume)

        self._av_offset_ms = self._clamp_offset(av_offset_ms)
        self._default_countdown_sec = max(0.0, min(10.0, float(countdown_seconds)))
        self.ease_in_duration_sec = max(0.0, float(ease_in_duration_sec))
        self.ease_out_duration_sec = max(0.0, float(ease_out_duration_sec))
        self._status_interval_sec = 1.0 / max(1.0, float(status_broadcast_hz))

        self._track: MotionTrack | None = None
        self._audio_path: Path | None = None
        self._expressions_sorted: list[ExpressionEvent] = []
        self._hotkeys_sorted: list[HotkeyEvent] = []

        self._state: PlaybackState = PlaybackState.IDLE
        self._current_time: float = 0.0
        self._motion_time: float = 0.0
        self._recording_mode: bool = False
        self._countdown_remaining: float = 0.0

        self._loop_enabled: bool = False
        self._loop_start: float | None = None
        self._loop_end: float | None = None

        self._last_sent_frame: MotionFrame = MotionFrame.neutral()
        self._active_expressions: set[str] = set()
        self._consumed_expr_ids: set[str] = set()
        self._consumed_hotkey_ids: set[str] = set()
        self._expr_cursor: int = 0
        self._hk_cursor: int = 0

        self._play_task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._control_lock = asyncio.Lock()

        # 统计指标
        self._frame_index: int = 0
        self._frames_sent: int = 0
        self._expressions_triggered: int = 0
        self._hotkeys_triggered: int = 0
        self._jitter_samples_ms: list[float] = []

        # WebSocket / 多端状态订阅队列
        self._status_subscribers: set[asyncio.Queue[PlaybackStatus]] = set()

    def _create_audio_backend(self, mode: ClockMode) -> AudioClockBackend:
        if mode == ClockMode.LOCAL_AUDIO and is_sounddevice_available():
            return SoundDeviceAudioPlayer(clock_fn=self._clock)
        if mode == ClockMode.LOCAL_AUDIO:
            return SoundDeviceAudioPlayer(clock_fn=self._clock)
        return MonotonicAudioClock(mode=mode, clock_fn=self._clock)

    @staticmethod
    def _clamp_offset(offset_ms: float) -> float:
        return max(-2000.0, min(2000.0, float(offset_ms)))

    @staticmethod
    def _clamp_volume(volume: float) -> float:
        return max(0.0, min(1.0, float(volume)))

    # ------------------------------------------------------------------
    # 属性与状态快照
    # ------------------------------------------------------------------

    @property
    def state(self) -> PlaybackState:
        return self._state

    @property
    def track(self) -> MotionTrack | None:
        return self._track

    @property
    def av_offset_ms(self) -> float:
        return self._av_offset_ms

    @property
    def volume(self) -> float:
        return self._volume

    @property
    def last_sent_frame(self) -> MotionFrame:
        return self._last_sent_frame

    @property
    def active_expressions(self) -> frozenset[str]:
        return frozenset(self._active_expressions)

    @property
    def consumed_expression_ids(self) -> frozenset[str]:
        return frozenset(self._consumed_expr_ids)

    @property
    def consumed_hotkey_ids(self) -> frozenset[str]:
        return frozenset(self._consumed_hotkey_ids)

    @property
    def status(self) -> PlaybackStatus:
        duration = self._track.duration if self._track is not None else 0.0
        fps = self._track.fps if self._track is not None else 60
        max_jit = max(self._jitter_samples_ms) if self._jitter_samples_ms else 0.0
        mean_jit = (
            sum(self._jitter_samples_ms) / len(self._jitter_samples_ms)
            if self._jitter_samples_ms
            else 0.0
        )
        return PlaybackStatus(
            state=self._state,
            current_time=round(max(0.0, self._current_time), 4),
            motion_time=round(self._motion_time, 4),
            duration=round(duration, 4),
            fps=fps,
            volume=round(self._volume, 4),
            av_offset_ms=round(self._av_offset_ms, 2),
            loop_enabled=self._loop_enabled,
            loop_start=self._loop_start,
            loop_end=self._loop_end,
            recording_mode=self._recording_mode,
            countdown_remaining=round(max(0.0, self._countdown_remaining), 3),
            clock_mode=self._audio_backend.clock_mode,
            frame_index=self._frame_index,
            frames_sent=self._frames_sent,
            expressions_triggered=self._expressions_triggered,
            hotkeys_triggered=self._hotkeys_triggered,
            max_jitter_ms=round(max_jit, 3),
            mean_jitter_ms=round(mean_jit, 3),
        )

    def subscribe_status(self, maxsize: int = 32) -> asyncio.Queue[PlaybackStatus]:
        """订阅实时播放状态事件队列（供 FastAPI WebSocket 广播使用）。"""
        queue: asyncio.Queue[PlaybackStatus] = asyncio.Queue(maxsize=maxsize)
        self._status_subscribers.add(queue)
        return queue

    def unsubscribe_status(self, queue: asyncio.Queue[PlaybackStatus]) -> None:
        self._status_subscribers.discard(queue)

    async def _broadcast_status(self) -> None:
        snap = self.status
        for queue in list(self._status_subscribers):
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(snap)
        await _invoke_callback(self._status_callback, snap)

    # ------------------------------------------------------------------
    # 资源加载与参数配置
    # ------------------------------------------------------------------

    def load(
        self,
        track: MotionTrack,
        *,
        audio_path: str | Path | None = None,
    ) -> None:
        """加载待播放的 60fps ``MotionTrack`` 与可选本地音频文件路径。"""
        self._track = track
        self._audio_path = Path(audio_path) if audio_path is not None else None
        self._expressions_sorted = sorted(
            track.expression_events,
            key=lambda e: (e.time, 1 if e.active else 0),
        )
        self._hotkeys_sorted = sorted(track.hotkey_events, key=lambda e: e.time)
        self._audio_backend.load(self._audio_path, track.duration)
        self._current_time = 0.0
        self._motion_time = self._av_offset_ms / 1000.0
        self._frame_index = 0
        self._consumed_expr_ids.clear()
        self._consumed_hotkey_ids.clear()
        self._reset_event_cursors(self._motion_time)
        if self._loop_end is not None and self._loop_end > track.duration:
            self._loop_end = track.duration

    def set_vts_targets(
        self,
        *,
        streamer: VTSStreamerProtocol | None = None,
        vts_client: VTSClientProtocol | None = None,
    ) -> None:
        """动态绑定或替换 VTS 推流器与客户端实例。"""
        self._streamer = streamer
        self._vts_client = vts_client or getattr(streamer, "client", None)

    def set_av_offset(self, offset_ms: float) -> float:
        """设置毫秒级音画延迟补偿（正值表示画面提前，负值表示画面延后，支持运行期实时生效）。"""
        self._av_offset_ms = self._clamp_offset(offset_ms)
        self._motion_time = self._current_time + self._av_offset_ms / 1000.0
        return self._av_offset_ms

    def set_volume(self, volume: float) -> float:
        """设置实时播放音量倍率 [0.0, 1.0]（播放中实时生效，无需重启）。"""
        self._volume = self._clamp_volume(volume)
        self._audio_backend.set_volume(self._volume)
        return self._volume

    def set_clock_mode(self, mode: ClockMode) -> None:
        """切换同步时钟源（``monotonic`` / ``browser_clock`` / ``local_audio``）。"""
        self._clock_mode = mode
        pos = self._current_time
        was_playing = self._audio_backend.is_playing
        self._audio_backend.stop()
        self._audio_backend = self._create_audio_backend(mode)
        self._audio_backend.set_volume(self._volume)
        if self._track is not None:
            self._audio_backend.load(self._audio_path, self._track.duration)
            if was_playing:
                self._audio_backend.play(pos)
            else:
                self._audio_backend.seek(pos)

    def set_loop(
        self,
        loop_start: float | None,
        loop_end: float | None,
        *,
        enabled: bool = True,
    ) -> None:
        """配置指定区间 ``[loop_start, loop_end]`` 循环试看。"""
        if not enabled or loop_start is None or loop_end is None:
            self._loop_enabled = False
            self._loop_start = loop_start
            self._loop_end = loop_end
            return
        start = max(0.0, float(loop_start))
        end = float(loop_end)
        if self._track is not None and self._track.duration > 0.0:
            end = min(end, self._track.duration)
        if end <= start:
            raise ValueError(f"循环结束时间 ({end}) 必须大于开始时间 ({start})")
        self._loop_start = start
        self._loop_end = end
        self._loop_enabled = True

    def sync_browser_clock(self, browser_time_sec: float) -> None:
        """在 ``browser_clock`` 模式下接收前端 ``<audio>`` 当前播放位置以抑制长期漂移。"""
        self._audio_backend.sync_external_time(max(0.0, float(browser_time_sec)))

    # ------------------------------------------------------------------
    # 播放、暂停、恢复、停止与 Seek 实时预览
    # ------------------------------------------------------------------

    async def play(
        self,
        *,
        start_time: float | None = None,
        recording_mode: bool = False,
        countdown_seconds: float | None = None,
        loop_enabled: bool | None = None,
        loop_start: float | None = None,
        loop_end: float | None = None,
        av_offset_ms: float | None = None,
        smooth_reset_on_finish: bool = True,
        wait: bool = False,
    ) -> PlaybackStatus:
        """启动同步播放或录制模式（可选 3s 预备拍倒计时与等待播放结束）。"""
        if self._track is None:
            raise RuntimeError("尚未加载 MotionTrack，请先调用 load(track)。")

        async with self._control_lock:
            await self._cancel_active_task()

            if av_offset_ms is not None:
                self.set_av_offset(av_offset_ms)
            if loop_enabled is not None:
                if loop_enabled:
                    ls = loop_start if loop_start is not None else (self._loop_start or 0.0)
                    le = loop_end if loop_end is not None else (self._loop_end or self._track.duration)
                    self.set_loop(ls, le, enabled=True)
                else:
                    self._loop_enabled = False
            elif loop_start is not None and loop_end is not None:
                self.set_loop(loop_start, loop_end, enabled=True)

            target_start = self._current_time if start_time is None else float(start_time)
            if self._loop_enabled and self._loop_start is not None and start_time is None:
                if target_start < self._loop_start or (self._loop_end is not None and target_start >= self._loop_end):
                    target_start = self._loop_start
            target_start = max(0.0, min(self._track.duration, target_start))

            self._recording_mode = bool(recording_mode)
            cd_sec = (
                self._default_countdown_sec
                if countdown_seconds is None
                else max(0.0, float(countdown_seconds))
            )
            effective_countdown = cd_sec if recording_mode else 0.0

            self._stop_event.clear()
            self._frames_sent = 0
            self._expressions_triggered = 0
            self._hotkeys_triggered = 0
            self._jitter_samples_ms.clear()

            self._play_task = asyncio.create_task(
                self._run_playback_session(
                    start_time=target_start,
                    countdown_sec=effective_countdown,
                    smooth_reset_on_finish=smooth_reset_on_finish,
                ),
                name="sync-playback-engine",
            )

        if wait:
            await self.wait_finished()
        return self.status

    async def wait_finished(self, timeout: float | None = None) -> PlaybackStatus:
        """等待当前播放会话结束并返回最终状态快照。"""
        task = self._play_task
        if task is not None:
            if timeout is not None:
                await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
            else:
                await task
        return self.status

    async def pause(self) -> PlaybackStatus:
        """暂停播放并保留当前精确时间轴位置（不归零姿态，便于继续播放或 scrubbing）。"""
        async with self._control_lock:
            if self._state not in (PlaybackState.PLAYING, PlaybackState.COUNTDOWN):
                return self.status
            if self._state == PlaybackState.PLAYING:
                self._current_time = min(
                    self._track.duration if self._track else self._current_time,
                    self._audio_backend.get_position(),
                )
            self._audio_backend.pause()
            await self._cancel_active_task()
            self._state = PlaybackState.PAUSED
            self._countdown_remaining = 0.0
            await self._broadcast_status()
            return self.status

    async def resume(self, *, smooth_reset_on_finish: bool = True) -> PlaybackStatus:
        """从暂停位置无缝恢复播放。"""
        if self._state != PlaybackState.PAUSED:
            return self.status
        return await self.play(
            start_time=self._current_time,
            recording_mode=False,
            countdown_seconds=0.0,
            smooth_reset_on_finish=smooth_reset_on_finish,
            wait=False,
        )

    async def stop(self, *, smooth_reset: bool = True) -> PlaybackStatus:
        """停止播放与音频，可选执行 0.50s 平滑 ease-out 归位至中性姿态并复位已激活表情。"""
        async with self._control_lock:
            await self._cancel_active_task()
            self._audio_backend.stop()
            self._countdown_remaining = 0.0
            self._recording_mode = False

            if smooth_reset and (self._frames_sent > 0 or self._active_expressions):
                self._state = PlaybackState.STOPPING
                await self._broadcast_status()
                await self._deactivate_all_expressions()
                await self._run_ease_out_to_neutral()
            else:
                await self._deactivate_all_expressions()

            self._current_time = 0.0
            self._motion_time = self._av_offset_ms / 1000.0
            self._frame_index = 0
            self._consumed_expr_ids.clear()
            self._consumed_hotkey_ids.clear()
            self._state = PlaybackState.IDLE
            await self._broadcast_status()
            return self.status

    async def seek(
        self,
        time_sec: float,
        *,
        preview: bool = True,
    ) -> MotionFrame | None:
        """定位至任意时刻 ``time_sec``，支持实时单帧姿态预览（scrubbing）与表情回溯同步。"""
        if self._track is None:
            return None

        clamped = max(0.0, min(self._track.duration, float(time_sec)))
        self._current_time = clamped
        motion_t = clamped + self._av_offset_ms / 1000.0
        self._motion_time = motion_t
        self._frame_index = max(
            0,
            min(
                max(0, len(self._track.frames) - 1),
                int(round(max(0.0, motion_t) * self._track.fps)),
            ),
        )
        self._audio_backend.seek(clamped)

        frame = sample_track_frame(self._track, max(0.0, motion_t))
        if preview and frame is not None:
            await self._reconcile_expressions_at_time(self._track, motion_t)
            await self._emit_frame(frame)
        else:
            self._mark_events_consumed_up_to(self._track, motion_t)

        await self._broadcast_status()
        return frame

    # ------------------------------------------------------------------
    # 内部高精度调度循环
    # ------------------------------------------------------------------

    async def _cancel_active_task(self) -> None:
        self._stop_event.set()
        task = self._play_task
        self._play_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _run_playback_session(
        self,
        *,
        start_time: float,
        countdown_sec: float,
        smooth_reset_on_finish: bool,
    ) -> None:
        track = self._track
        if track is None or not track.frames:
            self._state = PlaybackState.IDLE
            await self._broadcast_status()
            return

        fps = float(track.fps or 60)
        dt = 1.0 / fps
        duration = float(track.duration)
        finished_naturally = False

        try:
            with _WindowsHighResTimer():
                # 阶段 1：录制模式 3s 预备拍倒计时（持续 60fps 自然呼吸待机过渡）
                if countdown_sec > 0.0:
                    ok = await self._run_countdown_phase(
                        countdown_sec=countdown_sec,
                        start_time=start_time,
                        fps=fps,
                    )
                    if not ok:
                        return

                # 阶段 2：单调时钟主播放循环
                self._state = PlaybackState.PLAYING
                self._countdown_remaining = 0.0
                self._current_time = start_time
                initial_motion_time = start_time + self._av_offset_ms / 1000.0
                self._motion_time = initial_motion_time

                # 启动音频时钟并按差集回溯同步起播时刻的表情状态，同时预标 <= initial_motion_time 的历史事件为已消费
                await self._reconcile_expressions_at_time(track, initial_motion_time)
                self._audio_backend.play(start_time)
                await self._broadcast_status()

                entry_pose = self._last_sent_frame
                play_wall_start = self._clock()
                tick_anchor = play_wall_start
                tick_idx = 0
                prev_tick_mono: float | None = None
                last_status_mono = play_wall_start

                while not self._stop_event.is_set():
                    deadline = tick_anchor + tick_idx * dt
                    if tick_idx > 0:
                        ok = await self._sleep_until(deadline)
                        if not ok:
                            return

                    now_mono = self._clock()
                    if prev_tick_mono is not None:
                        actual_dt_ms = (now_mono - prev_tick_mono) * 1000.0
                        self._jitter_samples_ms.append(abs(actual_dt_ms - dt * 1000.0))
                    prev_tick_mono = now_mono
                    tick_idx += 1

                    audio_time = self._audio_backend.get_position()

                    # 处理区间循环回绕：按差集精准复位至 loop_start 应有的表情状态并重置消费集合
                    if (
                        self._loop_enabled
                        and self._loop_start is not None
                        and self._loop_end is not None
                        and audio_time >= self._loop_end - 1e-6
                    ):
                        audio_time = self._loop_start
                        self._audio_backend.seek(audio_time)
                        loop_motion_t = audio_time + self._av_offset_ms / 1000.0
                        await self._reconcile_expressions_at_time(track, loop_motion_t)

                    # 检查是否自然到达尾帧
                    trailing_tail = max(0.0, -self._av_offset_ms / 1000.0)
                    effective_end = duration + trailing_tail
                    if not self._loop_enabled and audio_time > effective_end + dt * 0.25:
                        finished_naturally = True
                        break

                    clamped_audio_t = min(duration, max(0.0, audio_time))
                    motion_time = audio_time + self._av_offset_ms / 1000.0
                    self._current_time = clamped_audio_t
                    self._motion_time = motion_time

                    # 精确触发到达 motion_time 的表情与热键事件
                    await self._dispatch_due_events(motion_time)

                    # 亚帧精确采样 + 起始 0.45s 平滑 ease-in
                    sampled = sample_track_frame(track, max(0.0, min(duration, motion_time)))
                    if sampled is not None:
                        play_elapsed = max(0.0, now_mono - play_wall_start)
                        if self.ease_in_duration_sec > 0.0 and play_elapsed < self.ease_in_duration_sec:
                            alpha = smoothstep(play_elapsed / self.ease_in_duration_sec)
                            frame_to_send = blend_motion_frames(
                                entry_pose,
                                sampled,
                                alpha,
                                time_sec=max(0.0, motion_time),
                            )
                        else:
                            frame_to_send = sampled

                        self._frame_index = max(
                            0,
                            min(
                                len(track.frames) - 1,
                                int(round(max(0.0, min(duration, motion_time)) * fps)),
                            ),
                        )
                        await self._emit_frame(frame_to_send)

                    if now_mono - last_status_mono >= self._status_interval_sec:
                        last_status_mono = now_mono
                        await self._broadcast_status()

                    if not self._loop_enabled and audio_time >= effective_end - 1e-6:
                        finished_naturally = True
                        break

                # 阶段 3：自然结束时停音频 + 0.50s 平滑 ease-out 归位
                if finished_naturally and not self._stop_event.is_set():
                    self._audio_backend.stop()
                    self._current_time = duration
                    if smooth_reset_on_finish:
                        self._state = PlaybackState.STOPPING
                        await self._broadcast_status()
                        await self._deactivate_all_expressions()
                        await self._run_ease_out_to_neutral()
                    else:
                        await self._deactivate_all_expressions()
                    self._state = PlaybackState.IDLE
                    self._recording_mode = False
                    await self._broadcast_status()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("SyncPlaybackEngine 播放循环发生异常")
            self._audio_backend.stop()
            self._state = PlaybackState.IDLE
            await self._broadcast_status()

    async def _run_countdown_phase(
        self,
        *,
        countdown_sec: float,
        start_time: float,
        fps: float,
    ) -> bool:
        """执行录制前倒计时（默认 3s），持续 60fps 推送自然呼吸待机帧并平滑过渡至首帧准备姿态。"""
        track = self._track
        assert track is not None

        self._state = PlaybackState.COUNTDOWN
        self._countdown_remaining = countdown_sec
        base_pose = self._last_sent_frame
        start_motion_t = max(0.0, start_time + self._av_offset_ms / 1000.0)
        first_target = sample_track_frame(track, start_motion_t) or MotionFrame.neutral()

        dt = 1.0 / fps
        cd_start = self._clock()
        last_whole_sec = math.ceil(countdown_sec) + 1
        last_status_mono = 0.0
        tick_idx = 0

        while not self._stop_event.is_set():
            now = self._clock()
            elapsed = now - cd_start
            remaining = max(0.0, countdown_sec - elapsed)
            self._countdown_remaining = remaining

            whole_sec = math.ceil(remaining)
            if whole_sec < last_whole_sec:
                last_whole_sec = whole_sec
                await _invoke_callback(self._countdown_callback, round(remaining, 3), whole_sec)

            # 自然待机呼吸帧 + 柔和向起播姿态靠拢（避免 t=0 突变）
            progress = min(1.0, elapsed / max(countdown_sec, 1e-6))
            pre_blend = 0.35 * smoothstep(progress)
            idle = blend_motion_frames(base_pose, first_target, pre_blend, time_sec=0.0)
            breath_wave = 0.5 + 0.22 * math.sin(2.0 * math.pi * 0.26 * elapsed)
            idle = idle.model_copy(
                update={
                    "breath": max(0.0, min(1.0, breath_wave)),
                    "pos_y": max(-1.0, min(1.0, idle.pos_y + 0.03 * math.sin(2.0 * math.pi * 0.26 * elapsed))),
                }
            )
            await self._emit_frame(idle)

            if now - last_status_mono >= self._status_interval_sec:
                last_status_mono = now
                await self._broadcast_status()

            if remaining <= 0.0:
                if last_whole_sec > 0:
                    await _invoke_callback(self._countdown_callback, 0.0, 0)
                return True

            tick_idx += 1
            deadline = min(cd_start + countdown_sec, cd_start + tick_idx * dt)
            ok = await self._sleep_until(deadline)
            if not ok:
                return False

        return False

    async def _run_ease_out_to_neutral(self) -> None:
        """在 ``ease_out_duration_sec``（默认 0.50s）内以 60fps 平滑归位至中性姿态。"""
        dur = self.ease_out_duration_sec
        neutral = MotionFrame.neutral()
        if dur <= 0.0:
            await self._emit_frame(neutral)
            return

        fps = float(self._track.fps if self._track else 60)
        dt = 1.0 / fps
        steps = max(2, int(round(dur * fps)))
        start_pose = self._last_sent_frame
        t0 = self._clock()

        for step in range(1, steps + 1):
            deadline = t0 + step * dt
            # 归位过程短促，不受旧 _stop_event 阻断但仍响应任务取消
            await self._sleep_until(deadline, ignore_stop=True)
            alpha = ease_out_cubic(step / steps)
            frame = (
                neutral
                if step == steps
                else blend_motion_frames(start_pose, neutral, alpha, time_sec=step * dt)
            )
            await self._emit_frame(frame)

    async def _sleep_until(self, target_mono: float, *, ignore_stop: bool = False) -> bool:
        while True:
            if not ignore_stop and self._stop_event.is_set():
                return False
            remaining = target_mono - self._clock()
            if remaining <= 0.0:
                return True
            if remaining > 0.004:
                sleep_for = min(remaining - 0.0025, 0.05)
                if not ignore_stop:
                    try:
                        await asyncio.wait_for(self._stop_event.wait(), timeout=sleep_for)
                        return False
                    except TimeoutError:
                        pass
                else:
                    await asyncio.sleep(sleep_for)
            else:
                await asyncio.sleep(0)

    # ------------------------------------------------------------------
    # 帧推流与表情/热键事件触发
    # ------------------------------------------------------------------

    async def _emit_frame(self, frame: MotionFrame) -> None:
        self._last_sent_frame = frame
        self._frames_sent += 1
        if self._streamer is not None:
            try:
                await self._streamer.inject_frame(frame)
            except Exception as exc:
                logger.warning("推流单帧至 VTSParameterStreamer 失败: %s", exc)
        await _invoke_callback(self._frame_callback, frame)

    def _reset_event_cursors(self, motion_time: float, *, inclusive_start: bool = False) -> None:
        threshold = motion_time - 1e-6 if inclusive_start else motion_time + 1e-6
        self._expr_cursor = 0
        while (
            self._expr_cursor < len(self._expressions_sorted)
            and self._expressions_sorted[self._expr_cursor].time < threshold
        ):
            self._expr_cursor += 1

        self._hk_cursor = 0
        while (
            self._hk_cursor < len(self._hotkeys_sorted)
            and self._hotkeys_sorted[self._hk_cursor].time < threshold
        ):
            self._hk_cursor += 1

    def _mark_events_consumed_up_to(self, track: MotionTrack, sampled_t: float) -> None:
        """将所有 ``time <= sampled_t`` 的表情与热键事件 ID 标为已消费，并推进游标。"""
        cutoff = sampled_t + 1e-6
        self._consumed_expr_ids = {ev.id for ev in track.expression_events if ev.time <= cutoff}
        self._consumed_hotkey_ids = {hk.id for hk in track.hotkey_events if hk.time <= cutoff}
        self._reset_event_cursors(sampled_t, inclusive_start=False)

    async def _dispatch_due_events(self, motion_time: float) -> None:
        while (
            self._expr_cursor < len(self._expressions_sorted)
            and self._expressions_sorted[self._expr_cursor].time <= motion_time + 1e-6
        ):
            ev = self._expressions_sorted[self._expr_cursor]
            self._expr_cursor += 1
            if ev.id in self._consumed_expr_ids:
                continue
            self._consumed_expr_ids.add(ev.id)
            await self._emit_expression(ev)

        while (
            self._hk_cursor < len(self._hotkeys_sorted)
            and self._hotkeys_sorted[self._hk_cursor].time <= motion_time + 1e-6
        ):
            hk = self._hotkeys_sorted[self._hk_cursor]
            self._hk_cursor += 1
            if hk.id in self._consumed_hotkey_ids:
                continue
            self._consumed_hotkey_ids.add(hk.id)
            await self._emit_hotkey(hk)

    async def _emit_expression(self, event: ExpressionEvent) -> None:
        if event.active:
            self._active_expressions.add(event.expression)
        else:
            self._active_expressions.discard(event.expression)
        self._expressions_triggered += 1

        if self._vts_client is not None:
            try:
                await self._vts_client.activate_expression(
                    event.expression,
                    active=event.active,
                    fade_time=event.fade_time,
                )
            except Exception as exc:
                logger.warning("推送 VTS 表情事件 %s 失败: %s", event.expression, exc)

        try:
            await _invoke_callback(self._expression_callback, event)
        except Exception as exc:
            logger.warning("expression_callback 执行失败（表情=%s，已忽略继续播放）: %s", event.expression, exc)

    async def _emit_hotkey(self, event: HotkeyEvent) -> None:
        self._hotkeys_triggered += 1
        if self._vts_client is not None:
            try:
                await self._vts_client.trigger_hotkey(event.hotkey_id)
            except Exception as exc:
                logger.warning("推送 VTS 热键事件 %s 失败: %s", event.hotkey_id, exc)
        try:
            await _invoke_callback(self._hotkey_callback, event)
        except Exception as exc:
            logger.warning("hotkey_callback 执行失败（热键=%s，已忽略继续播放）: %s", event.hotkey_id, exc)

    async def _reconcile_expressions_at_time(
        self,
        track: MotionTrack,
        sampled_t: float,
        *,
        scrub_fade_time: float = 0.12,
    ) -> dict[str, ExpressionEvent]:
        """按差集将 VTS 表情状态精确同步至 ``sampled_t``，并预标历史事件为已消费防重播。

        - ``to_deactivate``：仅关闭本引擎已开启但目标时刻不再激活的表情（绝不触碰用户手动打开的换装/配饰）；
        - ``to_activate``：仅开启目标时刻应激活但当前未激活的表情（已开启的零冗余重发）。
        """
        fade = max(0.0, min(2.0, float(scrub_fade_time)))
        desired = compute_active_expressions_at_time(track, sampled_t)
        desired_keys = set(desired.keys())

        to_deactivate = sorted(self._active_expressions - desired_keys)
        for expr_name in to_deactivate:
            await self._emit_expression(
                ExpressionEvent(
                    time=max(0.0, sampled_t),
                    expression=expr_name,
                    active=False,
                    fade_time=fade,
                )
            )

        to_activate = sorted(desired_keys - self._active_expressions)
        for expr_name in to_activate:
            await self._emit_expression(
                ExpressionEvent(
                    time=max(0.0, sampled_t),
                    expression=expr_name,
                    active=True,
                    fade_time=fade,
                )
            )

        self._mark_events_consumed_up_to(track, sampled_t)
        return desired

    async def _deactivate_all_expressions(self) -> None:
        if not self._active_expressions:
            return
        for expr_name in sorted(self._active_expressions):
            await self._emit_expression(
                ExpressionEvent(
                    time=max(0.0, self._current_time),
                    expression=expr_name,
                    active=False,
                    fade_time=0.20,
                )
            )
