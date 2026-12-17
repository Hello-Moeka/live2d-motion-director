"""高精度 60fps 单调时钟 VTS 参数推流调度器。

特性：
- 基于 `time.perf_counter()` 绝对截止时间调度，零累积漂移，并在 Windows 上自动启用 1ms 多媒体时钟精度
- 支持单帧即时注入、完整 `MotionTrack` 推流（含 `.exp3.json` 表情与热键时间轴联动）
- 支持待机保活心跳（默认间隔 0.15s，杜绝 VTS 1 秒无注入超时丢失控制权）
- 停止或结束时支持 0.45s cubic ease-out 平滑归位至中性姿态
- 实时统计实际发送帧率、平均/最大帧间隔与最大帧间隔抖动指标
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import logging
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from live2d_director.schemas.motion import MotionFrame, MotionTrack
from live2d_director.schemas.vts import VTSParameterValue

from .client import VTSClient
from .mapper import DualModeParameterMapper
from .protocol import VTSError

logger = logging.getLogger(__name__)

# MotionFrame 中所有参与平滑插值的连续数值通道（不含 time）
_INTERPOLATABLE_CHANNELS: tuple[str, ...] = (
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


def ease_out_cubic(t: float) -> float:
    """平滑减速曲线（cubic ease-out），输入输出均位于 [0, 1]。"""
    clamped = 0.0 if t <= 0.0 else (1.0 if t >= 1.0 else t)
    inv = 1.0 - clamped
    return 1.0 - inv * inv * inv


def interpolate_motion_frame(
    start: MotionFrame,
    end: MotionFrame,
    alpha: float,
    *,
    time_sec: float = 0.0,
) -> MotionFrame:
    """按权重 `alpha in [0, 1]` 在两帧 `MotionFrame` 之间逐通道线性插值。"""
    w = 0.0 if alpha <= 0.0 else (1.0 if alpha >= 1.0 else alpha)
    inv = 1.0 - w
    data: dict[str, float] = {"time": max(0.0, float(time_sec))}
    for field_name in _INTERPOLATABLE_CHANNELS:
        v0 = float(getattr(start, field_name))
        v1 = float(getattr(end, field_name))
        data[field_name] = v0 * inv + v1 * w
    return MotionFrame(**data)


class _HighResTimerScope:
    """在 Windows 下临时请求 1ms 系统时钟精度，降低 60fps 睡眠抖动。"""

    def __init__(self) -> None:
        self._active = False

    def __enter__(self) -> _HighResTimerScope:
        if sys.platform == "win32":
            try:
                ctypes.windll.winmm.timeBeginPeriod(1)  # type: ignore[attr-defined]
                self._active = True
            except Exception:
                self._active = False
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._active and sys.platform == "win32":
            with contextlib.suppress(Exception):
                ctypes.windll.winmm.timeEndPeriod(1)  # type: ignore[attr-defined]
            self._active = False


@dataclass(slots=True)
class StreamMetrics:
    """推流会话的实际帧率与时序抖动统计指标。"""

    frames_sent: int
    target_fps: float
    actual_fps: float
    elapsed_sec: float
    mean_interval_ms: float
    max_interval_ms: float
    max_jitter_ms: float
    dropped_frames: int = 0
    expressions_triggered: int = 0
    hotkeys_triggered: int = 0


def compute_stream_metrics(
    timestamps: list[float],
    *,
    target_fps: float,
    dropped_frames: int = 0,
    expressions_triggered: int = 0,
    hotkeys_triggered: int = 0,
) -> StreamMetrics:
    """根据每帧发送时刻的单调时钟样本计算帧率与抖动指标。"""
    count = len(timestamps)
    if count <= 1:
        return StreamMetrics(
            frames_sent=count,
            target_fps=target_fps,
            actual_fps=target_fps if count == 1 else 0.0,
            elapsed_sec=0.0,
            mean_interval_ms=0.0,
            max_interval_ms=0.0,
            max_jitter_ms=0.0,
            dropped_frames=dropped_frames,
            expressions_triggered=expressions_triggered,
            hotkeys_triggered=hotkeys_triggered,
        )

    intervals_ms = [
        (timestamps[i] - timestamps[i - 1]) * 1000.0 for i in range(1, count)
    ]
    elapsed = max(timestamps[-1] - timestamps[0], 1e-9)
    target_period_ms = 1000.0 / target_fps
    mean_interval_ms = sum(intervals_ms) / len(intervals_ms)
    max_interval_ms = max(intervals_ms)
    max_jitter_ms = max(abs(dt - target_period_ms) for dt in intervals_ms)
    actual_fps = (count - 1) / elapsed

    return StreamMetrics(
        frames_sent=count,
        target_fps=target_fps,
        actual_fps=actual_fps,
        elapsed_sec=elapsed,
        mean_interval_ms=mean_interval_ms,
        max_interval_ms=max_interval_ms,
        max_jitter_ms=max_jitter_ms,
        dropped_frames=dropped_frames,
        expressions_triggered=expressions_triggered,
        hotkeys_triggered=hotkeys_triggered,
    )


async def _sleep_until(
    target_monotonic: float,
    stop_event: asyncio.Event | None = None,
) -> bool:
    """高精度单调时钟等待至 `target_monotonic`。

    若等待期间 `stop_event` 被触发则提前返回 ``False``，正常到达目标时刻返回 ``True``。
    """
    while True:
        if stop_event is not None and stop_event.is_set():
            return False
        remaining = target_monotonic - time.perf_counter()
        if remaining <= 0.0:
            return True
        if remaining > 0.004:
            sleep_for = min(remaining - 0.0025, 0.05)
            if stop_event is not None:
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=sleep_for)
                    return False
                except TimeoutError:
                    pass
            else:
                await asyncio.sleep(sleep_for)
        else:
            # 临近目标截止时刻时采用协作让出，避免 OS 粗粒度睡眠导致超调
            await asyncio.sleep(0)


class VTSParameterStreamer:
    """高精度 60fps 单调时钟 VTS 参数推流与保活调度器。"""

    def __init__(
        self,
        client: VTSClient,
        mapper: DualModeParameterMapper,
        *,
        fps: float = 60.0,
        reset_duration_sec: float = 0.45,
        keepalive_interval_sec: float = 0.15,
        wait_inject_response: bool = True,
    ) -> None:
        if fps <= 0.0:
            raise ValueError("fps 必须大于 0。")
        if keepalive_interval_sec <= 0.0 or keepalive_interval_sec >= 0.9:
            raise ValueError("keepalive_interval_sec 必须位于 (0, 0.9) 秒内以防 VTS 1 秒超时。")

        self.client = client
        self.mapper = mapper
        self.fps = float(fps)
        self.reset_duration_sec = float(reset_duration_sec)
        self.keepalive_interval_sec = float(keepalive_interval_sec)
        self.wait_inject_response = wait_inject_response

        self._last_frame: MotionFrame = MotionFrame.neutral()
        self._last_values: list[VTSParameterValue] = []
        self._last_metrics: StreamMetrics | None = None

        self._streaming = False
        self._stop_event = asyncio.Event()
        self._stream_lock = asyncio.Lock()

        self._keepalive_task: asyncio.Task[None] | None = None
        self._keepalive_stop = asyncio.Event()
        self._keepalive_frame: MotionFrame | None = None
        self.keepalive_count: int = 0

    @property
    def is_streaming(self) -> bool:
        return self._streaming

    @property
    def is_keepalive_running(self) -> bool:
        return self._keepalive_task is not None and not self._keepalive_task.done()

    @property
    def last_frame(self) -> MotionFrame:
        return self._last_frame

    @property
    def last_metrics(self) -> StreamMetrics | None:
        return self._last_metrics

    async def inject_frame(
        self,
        frame: MotionFrame,
        *,
        face_found: bool = True,
    ) -> list[VTSParameterValue]:
        """将单帧 `MotionFrame` 映射并立即注入至 VTS。"""
        values = self.mapper.map_frame(frame)
        await self.client.inject_parameters(
            values,
            face_found=face_found,
            mode="set",
            wait_response=self.wait_inject_response,
        )
        self._last_frame = frame
        self._last_values = values
        return values

    async def stream_track(
        self,
        track: MotionTrack,
        *,
        start_time_sec: float = 0.0,
        end_time_sec: float | None = None,
        loop: bool = False,
        reset_on_finish: bool = False,
        on_progress: Callable[[float, int], Any] | None = None,
    ) -> StreamMetrics:
        """按单调时钟以目标帧率连续推流 `MotionTrack`，并同步触发表情与热键事件。"""
        if not track.frames:
            metrics = compute_stream_metrics([], target_fps=self.fps)
            self._last_metrics = metrics
            return metrics

        target_fps = float(track.fps or self.fps)
        period = 1.0 / target_fps

        total_frames = len(track.frames)
        start_idx = max(0, min(int(round(start_time_sec * target_fps)), total_frames - 1))
        if end_time_sec is None:
            end_idx = total_frames
        else:
            end_idx = max(start_idx + 1, min(int(round(end_time_sec * target_fps)), total_frames))

        expressions_sorted = sorted(track.expression_events, key=lambda e: e.time)
        hotkeys_sorted = sorted(track.hotkey_events, key=lambda e: e.time)

        timestamps: list[float] = []
        dropped_frames = 0
        expressions_triggered = 0
        hotkeys_triggered = 0

        async with self._stream_lock:
            self._streaming = True
            self._stop_event.clear()

            try:
                with _HighResTimerScope():
                    while not self._stop_event.is_set():
                        segment_start_monotonic = time.perf_counter()
                        seg_start_track_time = track.frames[start_idx].time

                        expr_cursor = 0
                        while (
                            expr_cursor < len(expressions_sorted)
                            and expressions_sorted[expr_cursor].time < seg_start_track_time
                        ):
                            expr_cursor += 1

                        hk_cursor = 0
                        while (
                            hk_cursor < len(hotkeys_sorted)
                            and hotkeys_sorted[hk_cursor].time < seg_start_track_time
                        ):
                            hk_cursor += 1

                        for step, frame_idx in enumerate(range(start_idx, end_idx)):
                            deadline = segment_start_monotonic + step * period
                            if step > 0:
                                now = time.perf_counter()
                                if now - deadline > period:
                                    dropped_frames += 1
                                else:
                                    keep_going = await _sleep_until(deadline, self._stop_event)
                                    if not keep_going:
                                        break
                            elif self._stop_event.is_set():
                                break

                            frame = track.frames[frame_idx]
                            frame_time = frame.time

                            # 触发到达当前时间戳的离散 VTS 表情事件
                            while (
                                expr_cursor < len(expressions_sorted)
                                and expressions_sorted[expr_cursor].time <= frame_time + 1e-6
                            ):
                                ev = expressions_sorted[expr_cursor]
                                expr_cursor += 1
                                try:
                                    await self.client.activate_expression(
                                        ev.expression,
                                        active=ev.active,
                                        fade_time=ev.fade_time,
                                    )
                                    expressions_triggered += 1
                                except VTSError as exc:
                                    logger.warning("触发表情 %s 失败: %s", ev.expression, exc)

                            # 触发到达当前时间戳的热键事件
                            while (
                                hk_cursor < len(hotkeys_sorted)
                                and hotkeys_sorted[hk_cursor].time <= frame_time + 1e-6
                            ):
                                hk = hotkeys_sorted[hk_cursor]
                                hk_cursor += 1
                                try:
                                    await self.client.trigger_hotkey(hk.hotkey_id)
                                    hotkeys_triggered += 1
                                except VTSError as exc:
                                    logger.warning("触发热键 %s 失败: %s", hk.hotkey_id, exc)

                            timestamps.append(time.perf_counter())
                            await self.inject_frame(frame)

                            if on_progress is not None:
                                res = on_progress(frame_time, frame_idx)
                                if asyncio.iscoroutine(res):
                                    await res

                        if not loop or self._stop_event.is_set():
                            break
            finally:
                self._streaming = False

        metrics = compute_stream_metrics(
            timestamps,
            target_fps=target_fps,
            dropped_frames=dropped_frames,
            expressions_triggered=expressions_triggered,
            hotkeys_triggered=hotkeys_triggered,
        )
        self._last_metrics = metrics

        if reset_on_finish:
            await self.smooth_return_to_neutral()

        return metrics

    async def smooth_return_to_neutral(
        self,
        *,
        duration_sec: float | None = None,
        from_frame: MotionFrame | None = None,
    ) -> StreamMetrics:
        """在指定时长（默认 0.45s）内使用 cubic ease-out 平滑归位至中性姿态。"""
        dur = self.reset_duration_sec if duration_sec is None else max(0.0, float(duration_sec))
        start_frame = from_frame if from_frame is not None else self._last_frame
        neutral = MotionFrame.neutral()

        if dur <= 0.0:
            ts = time.perf_counter()
            await self.inject_frame(neutral)
            metrics = compute_stream_metrics([ts], target_fps=self.fps)
            self._last_metrics = metrics
            return metrics

        period = 1.0 / self.fps
        total_steps = max(2, int(round(dur * self.fps)))
        timestamps: list[float] = []

        async with self._stream_lock:
            self._streaming = True
            try:
                with _HighResTimerScope():
                    t0 = time.perf_counter()
                    for step in range(1, total_steps + 1):
                        deadline = t0 + step * period
                        await _sleep_until(deadline)
                        progress = step / total_steps
                        eased = ease_out_cubic(progress)
                        frame = (
                            neutral
                            if step == total_steps
                            else interpolate_motion_frame(
                                start_frame,
                                neutral,
                                eased,
                                time_sec=step * period,
                            )
                        )
                        timestamps.append(time.perf_counter())
                        await self.inject_frame(frame)
            finally:
                self._streaming = False

        metrics = compute_stream_metrics(timestamps, target_fps=self.fps)
        self._last_metrics = metrics
        return metrics

    async def start_keepalive(self, hold_frame: MotionFrame | None = None) -> None:
        """启动待机保活心跳任务，定期维持参数注入防止 VTS 1 秒无数据超时归位。"""
        self._keepalive_frame = hold_frame
        if self.is_keepalive_running:
            return
        self._keepalive_stop.clear()
        self._keepalive_task = asyncio.create_task(
            self._keepalive_loop(),
            name="vts-keepalive-loop",
        )

    async def stop_keepalive(self) -> None:
        """停止待机保活心跳任务。"""
        self._keepalive_stop.set()
        task = self._keepalive_task
        self._keepalive_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _keepalive_loop(self) -> None:
        try:
            while not self._keepalive_stop.is_set():
                if not self._streaming and self.client.is_authenticated:
                    frame = self._keepalive_frame or self._last_frame
                    try:
                        await self.inject_frame(frame)
                        self.keepalive_count += 1
                    except VTSError as exc:
                        logger.debug("保活心跳注入跳过（连接未就绪）: %s", exc)
                try:
                    await asyncio.wait_for(
                        self._keepalive_stop.wait(),
                        timeout=self.keepalive_interval_sec,
                    )
                    return
                except TimeoutError:
                    continue
        except asyncio.CancelledError:
            raise

    async def stop(
        self,
        *,
        smooth_reset: bool = True,
        stop_keepalive: bool = True,
        reset_duration_sec: float | None = None,
    ) -> StreamMetrics | None:
        """请求停止当前推流，可选停止保活心跳并执行平滑归位。"""
        self._stop_event.set()
        if stop_keepalive:
            await self.stop_keepalive()

        # 等待正在进行的推流释放锁
        async with self._stream_lock:
            pass

        if smooth_reset and self.client.is_authenticated:
            return await self.smooth_return_to_neutral(duration_sec=reset_duration_sec)
        return None
