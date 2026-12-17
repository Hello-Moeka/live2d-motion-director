"""本地音频输出与时钟后端抽象（支持纯单调时钟、浏览器时钟同步与可选 sounddevice 本地回放）。"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)


class ClockMode(StrEnum):
    """音画同步时钟源模式。"""

    MONOTONIC = "monotonic"
    BROWSER_CLOCK = "browser_clock"
    LOCAL_AUDIO = "local_audio"


class AudioClockBackend(Protocol):
    """统一音频播放与时钟读取后端协议。"""

    @property
    def is_playing(self) -> bool: ...

    @property
    def clock_mode(self) -> ClockMode: ...

    @property
    def volume(self) -> float: ...

    def set_volume(self, volume: float) -> float: ...

    def load(self, audio_path: str | Path | None, duration: float) -> None: ...

    def play(self, start_time: float = 0.0) -> None: ...

    def pause(self) -> None: ...

    def stop(self) -> None: ...

    def seek(self, time_sec: float) -> None: ...

    def get_position(self) -> float: ...

    def sync_external_time(self, external_time_sec: float) -> None: ...


def is_sounddevice_available() -> bool:
    """探测当前环境是否已安装可选依赖 ``sounddevice`` 且可用。"""
    try:
        import sounddevice  # noqa: F401

        return True
    except Exception:
        return False


class MonotonicAudioClock:
    """基于单调时钟 ``perf_counter`` 的零硬件依赖时钟后端（支持浏览器 ``<audio>`` 相位同步）。"""

    def __init__(
        self,
        *,
        mode: ClockMode = ClockMode.MONOTONIC,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self._mode = mode
        self._clock_fn = clock_fn or time.perf_counter
        self._duration: float = 0.0
        self._playing: bool = False
        self._anchor_mono: float = 0.0
        self._anchor_pos: float = 0.0
        self._paused_pos: float = 0.0
        self._volume: float = 1.0

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def clock_mode(self) -> ClockMode:
        return self._mode

    @property
    def volume(self) -> float:
        return self._volume

    def set_volume(self, volume: float) -> float:
        """设置播放输出音量倍率 [0.0, 1.0]，播放期间实时生效。"""
        self._volume = max(0.0, min(1.0, float(volume)))
        return self._volume

    def load(self, audio_path: str | Path | None, duration: float) -> None:
        _ = audio_path
        self._duration = max(0.0, float(duration))
        self._playing = False
        self._paused_pos = 0.0
        self._anchor_pos = 0.0
        self._anchor_mono = self._clock_fn()

    def play(self, start_time: float = 0.0) -> None:
        pos = max(0.0, float(start_time))
        if self._duration > 0.0:
            pos = min(pos, self._duration)
        self._anchor_pos = pos
        self._paused_pos = pos
        self._anchor_mono = self._clock_fn()
        self._playing = True

    def pause(self) -> None:
        if self._playing:
            self._paused_pos = self.get_position()
            self._playing = False

    def stop(self) -> None:
        self._playing = False
        self._paused_pos = 0.0
        self._anchor_pos = 0.0
        self._anchor_mono = self._clock_fn()

    def seek(self, time_sec: float) -> None:
        pos = max(0.0, float(time_sec))
        if self._duration > 0.0:
            pos = min(pos, self._duration)
        self._paused_pos = pos
        self._anchor_pos = pos
        self._anchor_mono = self._clock_fn()

    def get_position(self) -> float:
        if not self._playing:
            return self._paused_pos
        elapsed = self._clock_fn() - self._anchor_mono
        pos = self._anchor_pos + max(0.0, elapsed)
        return pos

    def sync_external_time(self, external_time_sec: float) -> None:
        """与前端 ``<audio>`` 元素上报的播放位置做平滑锁相纠偏。"""
        if not self._playing:
            self.seek(external_time_sec)
            return
        now = self._clock_fn()
        current = self._anchor_pos + max(0.0, now - self._anchor_mono)
        drift = float(external_time_sec) - current
        abs_drift = abs(drift)
        if abs_drift < 0.012:
            return
        if abs_drift > 0.080:
            # 偏差超过 80ms 时直接重锚，避免长时间追赶
            target = max(0.0, float(external_time_sec))
        else:
            # 12~80ms 轻微漂移采用 50% 阻尼修正，保持 60fps 画面丝滑无跳变
            target = max(0.0, current + 0.5 * drift)
        self._anchor_pos = target
        self._anchor_mono = now


class SoundDeviceAudioPlayer(MonotonicAudioClock):
    """基于可选 ``sounddevice`` 的本地 WAV 音频播放与单调时钟同步器。

    当 ``sounddevice`` 未安装、无可用音频设备或未传入有效音频文件时，
    自动优雅退化为纯 ``MonotonicAudioClock`` 行为，确保在无声卡/CI 环境 100% 可用。
    """

    def __init__(
        self,
        *,
        clock_fn: Callable[[], float] | None = None,
        device: int | str | None = None,
    ) -> None:
        super().__init__(mode=ClockMode.LOCAL_AUDIO, clock_fn=clock_fn)
        self._device = device
        self._samples: np.ndarray | None = None
        self._sample_rate: int = 44100
        self._stream: Any | None = None
        self._cursor_sample: int = 0

    def load(self, audio_path: str | Path | None, duration: float) -> None:
        self.stop()
        super().load(audio_path, duration)
        self._samples = None
        self._cursor_sample = 0

        if audio_path is None:
            return
        path = Path(audio_path)
        if not path.exists():
            logger.warning("音频文件不存在，将使用纯单调时钟模式：%s", path)
            return
        try:
            data, sr = sf.read(str(path), dtype="float32", always_2d=True)
            self._samples = np.ascontiguousarray(data, dtype=np.float32)
            self._sample_rate = int(sr)
            if self._duration <= 0.0 and sr > 0:
                self._duration = len(data) / float(sr)
        except Exception as exc:
            logger.warning("读取本地音频失败（%s），将退化为纯单调时钟模式: %s", path, exc)
            self._samples = None

    def _fill_audio_buffer(self, outdata: np.ndarray, frames: int) -> None:
        """按当前实时 ``self._volume`` 增益将音频样本写入输出缓冲区（零重启即时生效）。"""
        if self._samples is None:
            outdata[:frames].fill(0.0)
            return
        total_samples = len(self._samples)
        end_idx = min(self._cursor_sample + frames, total_samples)
        chunk_len = max(0, end_idx - self._cursor_sample)
        gain = self._volume
        if chunk_len > 0:
            if gain <= 0.0:
                outdata[:chunk_len].fill(0.0)
            else:
                np.multiply(
                    self._samples[self._cursor_sample : end_idx],
                    np.float32(gain),
                    out=outdata[:chunk_len],
                )
        if chunk_len < frames:
            outdata[chunk_len:frames].fill(0.0)
        self._cursor_sample = end_idx

    def play(self, start_time: float = 0.0) -> None:
        self._close_stream()
        super().play(start_time)

        if self._samples is None or not is_sounddevice_available():
            return

        try:
            import sounddevice as sd

            total_samples, channels = self._samples.shape
            self._cursor_sample = max(0, min(total_samples, int(round(start_time * self._sample_rate))))

            def _audio_callback(
                outdata: np.ndarray,
                frames: int,
                time_info: Any,
                status: Any,
            ) -> None:
                _ = time_info
                if status:
                    logger.debug("sounddevice 输出状态告警: %s", status)
                self._fill_audio_buffer(outdata, frames)

            self._stream = sd.OutputStream(
                samplerate=self._sample_rate,
                channels=channels,
                dtype="float32",
                device=self._device,
                callback=_audio_callback,
            )
            self._stream.start()
        except Exception as exc:
            logger.warning("启动 sounddevice 本地音频流失败，已退化为纯单调时钟模式: %s", exc)
            self._close_stream()

    def pause(self) -> None:
        super().pause()
        self._close_stream()

    def stop(self) -> None:
        super().stop()
        self._close_stream()
        self._cursor_sample = 0

    def seek(self, time_sec: float) -> None:
        was_playing = self._playing
        super().seek(time_sec)
        if self._samples is not None:
            self._cursor_sample = max(
                0,
                min(len(self._samples), int(round(self._anchor_pos * self._sample_rate))),
            )
        if was_playing and self._stream is None and self._samples is not None:
            self.play(self._anchor_pos)

    def _close_stream(self) -> None:
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
