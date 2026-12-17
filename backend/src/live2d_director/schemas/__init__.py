"""Live2D Motion Director 全局 Pydantic v2 数据契约统一导出。"""

from live2d_director.schemas.audio import (
    AcousticFrames,
    AlignedWord,
    AudioAnalysisResult,
    AudioMode,
    BeatGrid,
    InlineTag,
    MusicSection,
    MusicSectionType,
    PhonemeSegment,
    PhonemeType,
    WaveformPeaks,
)
from live2d_director.schemas.motion import MotionFrame, MotionTrack
from live2d_director.schemas.project import JobProgress, JobStatus, ProjectMeta, ProjectState
from live2d_director.schemas.script import (
    EmotionLabel,
    EmotionSpan,
    ExpressionEvent,
    GazeEvent,
    GazeTarget,
    GestureEvent,
    GestureIntent,
    HotkeyEvent,
    PerformanceScript,
    StyleControls,
)
from live2d_director.schemas.vts import (
    ENHANCED_CUSTOM_PARAMETER_MAP,
    ENHANCED_CUSTOM_PARAMETERS,
    VTS_CUSTOM_PARAM_NAME_PATTERN,
    CustomParameterSpec,
    ParameterBindingCheckItem,
    VTSConnectionStatus,
    VTSDriverMode,
    VTSExpressionInfo,
    VTSHotkeyInfo,
    VTSModelCapabilities,
    VTSModelInfo,
    VTSParameterInfo,
    VTSParameterValue,
)

__all__ = [
    # vts
    "VTS_CUSTOM_PARAM_NAME_PATTERN",
    "VTSDriverMode",
    "VTSParameterInfo",
    "VTSExpressionInfo",
    "VTSHotkeyInfo",
    "VTSModelInfo",
    "VTSModelCapabilities",
    "VTSConnectionStatus",
    "VTSParameterValue",
    "CustomParameterSpec",
    "ParameterBindingCheckItem",
    "ENHANCED_CUSTOM_PARAMETERS",
    "ENHANCED_CUSTOM_PARAMETER_MAP",
    # audio
    "AudioMode",
    "PhonemeType",
    "MusicSectionType",
    "WaveformPeaks",
    "InlineTag",
    "AlignedWord",
    "PhonemeSegment",
    "MusicSection",
    "AcousticFrames",
    "BeatGrid",
    "AudioAnalysisResult",
    # script
    "EmotionLabel",
    "GestureIntent",
    "GazeTarget",
    "EmotionSpan",
    "GestureEvent",
    "GazeEvent",
    "ExpressionEvent",
    "HotkeyEvent",
    "StyleControls",
    "PerformanceScript",
    # motion
    "MotionFrame",
    "MotionTrack",
    # project
    "JobStatus",
    "JobProgress",
    "ProjectMeta",
    "ProjectState",
]
