"""高精度音画同步播放与录制调度模块。"""

from live2d_director.sync.audio_output import (
    AudioClockBackend,
    ClockMode,
    MonotonicAudioClock,
    SoundDeviceAudioPlayer,
    is_sounddevice_available,
)
from live2d_director.sync.player import (
    PlaybackState,
    PlaybackStatus,
    SyncPlaybackEngine,
    VTSClientProtocol,
    VTSStreamerProtocol,
    blend_motion_frames,
    compute_active_expressions_at_time,
    ease_out_cubic,
    sample_track_frame,
    smoothstep,
)

__all__ = [
    "AudioClockBackend",
    "ClockMode",
    "MonotonicAudioClock",
    "PlaybackState",
    "PlaybackStatus",
    "SoundDeviceAudioPlayer",
    "SyncPlaybackEngine",
    "VTSClientProtocol",
    "VTSStreamerProtocol",
    "blend_motion_frames",
    "compute_active_expressions_at_time",
    "ease_out_cubic",
    "is_sounddevice_available",
    "sample_track_frame",
    "smoothstep",
]
