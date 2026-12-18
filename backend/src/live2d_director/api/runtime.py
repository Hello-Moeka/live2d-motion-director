"""后端统一运行时与引擎适配层。

负责协调本地持久化存储、VTS 双模式驱动客户端、音频分析异步任务、
混合导演编排、仿生动作合成以及 60fps 单调时钟同步播放与 WebSocket 状态广播。
支持自动发现并接入真实引擎模块（vts/audio/motion/director/sync），
同时在测试或引擎缺省时提供契约一致的轻量回退实现。
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import importlib.util
import inspect
import logging
import math
import random
import re
import secrets
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import numpy as np
import soundfile as sf

from live2d_director.api.events import EventHub
from live2d_director.api.models import (
    CalibrationParameterMeta,
    CalibrationPresetListResponse,
    CalibrationPreviewResponse,
    CalibrationStateResponse,
    ConfigBundleImportResponse,
    ConfigUpdateRequest,
    CreateCustomPresetRequest,
    HardwareProfileResponse,
    HealthResponse,
    LLMTestRequest,
    LLMTestResponse,
    PlaybackPlayRequest,
    PlaybackSeekRequest,
    PlaybackSettingsRequest,
    PlaybackStateResponse,
    PreviewCurvesResponse,
    PublicConfigResponse,
    SaveCalibrationPresetRequest,
    ScriptUpdateResponse,
    StylePresetInfo,
    VTSTestPulseResponse,
)
from live2d_director.api.store import ProjectStore, summarize_motion_track
from live2d_director.config import AppSettings
from live2d_director.schemas import (
    ENHANCED_CUSTOM_PARAMETERS,
    AcousticFrames,
    AlignedWord,
    AudioAnalysisResult,
    AudioMode,
    BeatGrid,
    ConfigBundle,
    CustomGlobalPreset,
    EmotionLabel,
    EmotionSpan,
    ExpressionEvent,
    GazeEvent,
    GazeTarget,
    GestureEvent,
    GestureIntent,
    InlineTag,
    JobProgress,
    JobStatus,
    ModelCalibration,
    ModelCalibrationPreset,
    MotionFrame,
    MotionTrack,
    MusicSection,
    MusicSectionType,
    ParameterBindingCheckItem,
    PerformanceScript,
    PhonemeSegment,
    PhonemeType,
    ProjectState,
    StyleControls,
    VTSConnectionStatus,
    VTSDriverMode,
    VTSExpressionInfo,
    VTSModelCapabilities,
    VTSModelInfo,
    VTSParameterValue,
    WaveformPeaks,
)

DEFAULT_CURVE_CHANNELS: tuple[str, ...] = (
    "mouth_open",
    "head_x",
    "head_y",
    "head_z",
    "body_x",
    "body_z",
    "eye_open_left",
    "eye_open_right",
    "mouth_smile",
    "breath",
)

_INLINE_TAG_RE = re.compile(r"\[([^\[\]]+)\]")

_TAG_TO_EMOTION: dict[str, EmotionLabel] = {
    "微笑": EmotionLabel.HAPPY,
    "开心": EmotionLabel.HAPPY,
    "happy": EmotionLabel.HAPPY,
    "smile": EmotionLabel.HAPPY,
    "深情": EmotionLabel.TENDER,
    "温柔": EmotionLabel.TENDER,
    "tender": EmotionLabel.TENDER,
    "激动": EmotionLabel.EXCITED,
    "兴奋": EmotionLabel.EXCITED,
    "元气": EmotionLabel.EXCITED,
    "excited": EmotionLabel.EXCITED,
    "委屈": EmotionLabel.SAD,
    "难过": EmotionLabel.SAD,
    "伤心": EmotionLabel.SAD,
    "sad": EmotionLabel.SAD,
    "惊讶": EmotionLabel.SURPRISED,
    "震惊": EmotionLabel.SURPRISED,
    "surprised": EmotionLabel.SURPRISED,
    "生气": EmotionLabel.ANGRY,
    "怒": EmotionLabel.ANGRY,
    "angry": EmotionLabel.ANGRY,
    "害羞": EmotionLabel.SHY,
    "脸红": EmotionLabel.SHY,
    "shy": EmotionLabel.SHY,
    "调皮": EmotionLabel.PLAYFUL,
    "wink": EmotionLabel.PLAYFUL,
    "playful": EmotionLabel.PLAYFUL,
    "专注": EmotionLabel.FOCUSED,
    "认真": EmotionLabel.FOCUSED,
    "focused": EmotionLabel.FOCUSED,
}

_TAG_TO_GESTURE: dict[str, GestureIntent] = {
    "点头": GestureIntent.NOD_EMPHASIS,
    "强调": GestureIntent.NOD_EMPHASIS,
    "歪头": GestureIntent.HEAD_TILT_CURIOUS,
    "疑惑": GestureIntent.HEAD_TILT_CURIOUS,
    "前倾": GestureIntent.LEAN_IN,
    "律动": GestureIntent.SWAY_GROOVE,
    "高音": GestureIntent.HIGH_NOTE_LIFT,
    "闭眼": GestureIntent.EYES_CLOSED_SINGING,
    "深情": GestureIntent.EYES_CLOSED_SINGING,
    "换气": GestureIntent.BREATH_LIFT,
    "思考": GestureIntent.LOOK_AWAY_THINK,
}


def _mask_secret(secret: str | None) -> str:
    """脱敏显示密钥，绝不回显明文。"""
    if not secret:
        return ""
    text = secret.strip()
    if len(text) <= 6:
        return "****"
    return f"{text[:3]}****{text[-4:]}"


def _build_style_controls(**kwargs: Any) -> StyleControls:
    """兼容构造 StyleControls（自动适配是否含 randomness 字段）。"""
    valid_fields = set(StyleControls.model_fields.keys())
    filtered = {k: v for k, v in kwargs.items() if k in valid_fields}
    return StyleControls(**filtered)


_PRESET_UI_META: dict[str, tuple[str, str]] = {
    "user_tuned_singing": ("实测精调 · 从容推荐", "#22d3ee"),
    "natural_cover_singing": ("克制真人 · 留白坐唱", "#2dd4bf"),
    "idol_fresh_singing": ("轻盈俏皮 · 灵动点拍", "#38bdf8"),
    "energetic_singing": ("舞台活力 · 多语汇切换", "#f472b6"),
    "ballad_singing": ("深情舒缓 · 呼吸沉浸", "#818cf8"),
    "cool_stage_singing": ("慵懒酷感 · 侧颜张力", "#a78bfa"),
    "natural_speech": ("真实交流 · 去人机感", "#34d399"),
    "passionate_speech": ("强重音 · 饱满肢体张力", "#fb923c"),
}

logger = logging.getLogger(__name__)

_CALIBRATION_PARAM_CATALOG: tuple[CalibrationParameterMeta, ...] = (
    # 口型
    CalibrationParameterMeta(
        param_id="MouthOpen",
        label="嘴部张合",
        group="mouth",
        group_label="口型",
        base_min=0.0,
        base_max=1.0,
        default_min=0.0,
        default_max=1.0,
        default_value=0.0,
        step=0.05,
    ),
    CalibrationParameterMeta(
        param_id="MouthSmile",
        label="嘴角微笑度",
        group="mouth",
        group_label="口型",
        base_min=0.0,
        base_max=1.0,
        default_min=0.0,
        default_max=1.0,
        default_value=0.5,
        step=0.05,
    ),
    # 眼睛与眉毛
    CalibrationParameterMeta(
        param_id="EyeOpenLeft",
        label="左眼睁开度",
        group="eyes",
        group_label="眼睛与眉毛",
        base_min=0.0,
        base_max=1.9,
        default_min=0.0,
        default_max=1.0,
        default_value=1.0,
        step=0.05,
    ),
    CalibrationParameterMeta(
        param_id="EyeOpenRight",
        label="右眼睁开度",
        group="eyes",
        group_label="眼睛与眉毛",
        base_min=0.0,
        base_max=1.9,
        default_min=0.0,
        default_max=1.0,
        default_value=1.0,
        step=0.05,
    ),
    CalibrationParameterMeta(
        param_id="Brows",
        label="双眉综合高度",
        group="eyes",
        group_label="眼睛与眉毛",
        base_min=0.0,
        base_max=1.0,
        default_min=0.0,
        default_max=1.0,
        default_value=0.5,
        step=0.05,
    ),
    CalibrationParameterMeta(
        param_id="BrowLeftY",
        label="左眉高度",
        group="eyes",
        group_label="眼睛与眉毛",
        base_min=0.0,
        base_max=1.0,
        default_min=0.0,
        default_max=1.0,
        default_value=0.5,
        step=0.05,
    ),
    CalibrationParameterMeta(
        param_id="BrowRightY",
        label="右眉高度",
        group="eyes",
        group_label="眼睛与眉毛",
        base_min=0.0,
        base_max=1.0,
        default_min=0.0,
        default_max=1.0,
        default_value=0.5,
        step=0.05,
    ),
    # 头部与身体九轴
    CalibrationParameterMeta(
        param_id="FaceAngleX",
        label="头部左右转 (Yaw)",
        group="body",
        group_label="头部与身体",
        base_min=-30.0,
        base_max=30.0,
        default_min=-30.0,
        default_max=30.0,
        default_value=0.0,
        step=1.0,
    ),
    CalibrationParameterMeta(
        param_id="FaceAngleY",
        label="头部上下俯仰 (Pitch)",
        group="body",
        group_label="头部与身体",
        base_min=-30.0,
        base_max=30.0,
        default_min=-30.0,
        default_max=30.0,
        default_value=0.0,
        step=1.0,
    ),
    CalibrationParameterMeta(
        param_id="FaceAngleZ",
        label="头部左右歪头 (Roll)",
        group="body",
        group_label="头部与身体",
        base_min=-30.0,
        base_max=30.0,
        default_min=-30.0,
        default_max=30.0,
        default_value=0.0,
        step=1.0,
    ),
    CalibrationParameterMeta(
        param_id="FacePositionX",
        label="水平位移 X",
        group="body",
        group_label="头部与身体",
        base_min=-10.0,
        base_max=10.0,
        default_min=-10.0,
        default_max=10.0,
        default_value=0.0,
        step=0.5,
    ),
    CalibrationParameterMeta(
        param_id="FacePositionY",
        label="垂直位移 Y",
        group="body",
        group_label="头部与身体",
        base_min=-10.0,
        base_max=10.0,
        default_min=-10.0,
        default_max=10.0,
        default_value=0.0,
        step=0.5,
    ),
    CalibrationParameterMeta(
        param_id="FacePositionZ",
        label="景深拉近 Z",
        group="body",
        group_label="头部与身体",
        base_min=-10.0,
        base_max=10.0,
        default_min=-10.0,
        default_max=10.0,
        default_value=0.0,
        step=0.5,
    ),
    CalibrationParameterMeta(
        param_id="SimBodyAngleX",
        label="独立身体左右转",
        group="body",
        group_label="头部与身体",
        base_min=-10.0,
        base_max=10.0,
        default_min=-10.0,
        default_max=10.0,
        default_value=0.0,
        step=0.5,
        enhanced_only=True,
    ),
    CalibrationParameterMeta(
        param_id="SimBodyAngleY",
        label="独立身体俯仰",
        group="body",
        group_label="头部与身体",
        base_min=-10.0,
        base_max=10.0,
        default_min=-10.0,
        default_max=10.0,
        default_value=0.0,
        step=0.5,
        enhanced_only=True,
    ),
    CalibrationParameterMeta(
        param_id="SimBodyAngleZ",
        label="独立身体侧倾",
        group="body",
        group_label="头部与身体",
        base_min=-10.0,
        base_max=10.0,
        default_min=-10.0,
        default_max=10.0,
        default_value=0.0,
        step=0.5,
        enhanced_only=True,
    ),
)


def build_style_presets() -> list[StylePresetInfo]:
    """动态返回 `motion.presets.list_presets()` 的全部表演风格预设（兼容回退）。

    每个预设默认给出中性 1.0x 滑块倍率（amplitude=1.0, energy=0.7, groove=0.7,
    blink_rate=1.0, gaze_activity=0.7, lipsync_gain=1.0, smoothing=0.5），
    以忠实还原该预设精心调校的物理手感，避免与 MotionPreset 基础幅值二次叠加放大。
    """
    list_presets_fn = _try_import_attr("live2d_director.motion.presets", "list_presets")
    if callable(list_presets_fn):
        try:
            motion_presets = list_presets_fn()
            if motion_presets:
                result: list[StylePresetInfo] = []
                for mp in motion_presets:
                    preset_id = str(getattr(mp, "name", ""))
                    display_name = str(getattr(mp, "display_name", preset_id))
                    description = str(getattr(mp, "description", ""))
                    rec_raw = str(getattr(mp, "recommended_mode", "speech"))
                    rec_mode = AudioMode.SINGING if rec_raw == "singing" else AudioMode.SPEECH
                    subtitle, accent = _PRESET_UI_META.get(
                        preset_id,
                        ("唱歌多模态律动" if rec_mode == AudioMode.SINGING else "演说自然交流", "#38bdf8"),
                    )
                    randomness = float(getattr(mp, "randomness", 0.5))
                    raw_defaults = getattr(mp, "default_controls", None)
                    ctrl_kwargs: dict[str, Any] = {
                        "preset": preset_id,
                        "amplitude": 1.0,
                        "energy": 0.7,
                        "groove": 0.7,
                        "blink_rate": 1.0,
                        "gaze_activity": 0.7,
                        "lipsync_gain": 1.0,
                        "smoothing": 0.5,
                        "randomness": max(0.0, min(1.0, randomness)),
                        "seed": 42,
                    }
                    if isinstance(raw_defaults, dict):
                        for k, v in raw_defaults.items():
                            if k in ctrl_kwargs and v is not None:
                                ctrl_kwargs[k] = float(v)
                    result.append(
                        StylePresetInfo(
                            id=preset_id,
                            name=display_name,
                            subtitle=subtitle,
                            description=description,
                            recommended_mode=rec_mode,
                            accent_color=accent,
                            style=_build_style_controls(**ctrl_kwargs),
                            is_custom=False,
                            base_preset=preset_id,
                        )
                    )
                return result
        except Exception:
            pass

    return [
        StylePresetInfo(
            id="energetic_singing",
            name="元气偶像 · 舞台活力版",
            subtitle="舞台活力 · 多语汇切换",
            description="明快节拍律动与多乐句动作语汇切换，适合偶像曲与流行快歌。",
            recommended_mode=AudioMode.SINGING,
            accent_color="#f472b6",
            style=_build_style_controls(preset="energetic_singing", randomness=0.55, seed=42),
        ),
        StylePresetInfo(
            id="ballad_singing",
            name="抒情慢歌 · 柔缓沉浸版",
            subtitle="深情舒缓 · 呼吸沉浸",
            description="柔和阻尼与长音深情闭眼，呼吸起伏细腻克制。",
            recommended_mode=AudioMode.SINGING,
            accent_color="#818cf8",
            style=_build_style_controls(preset="ballad_singing", randomness=0.45, seed=42),
        ),
        StylePresetInfo(
            id="natural_speech",
            name="自然杂谈演说",
            subtitle="真实交流 · 去人机感",
            description="强化面向镜头的 VOR 眼神交流、语段重音轻点头与微歪头思考。",
            recommended_mode=AudioMode.SPEECH,
            accent_color="#34d399",
            style=_build_style_controls(preset="natural_speech", randomness=0.55, seed=42),
        ),
        StylePresetInfo(
            id="passionate_speech",
            name="激情演讲",
            subtitle="强重音 · 饱满肢体张力",
            description="加大头部强调点头、前倾气势与眉毛情绪张力。",
            recommended_mode=AudioMode.SPEECH,
            accent_color="#fb923c",
            style=_build_style_controls(preset="passionate_speech", randomness=0.6, seed=42),
        ),
    ]


def _try_import_attr(module_path: str, attr_name: str) -> Any | None:
    """安全探测可选/并行开发中的后端引擎符号。"""
    try:
        mod = importlib.import_module(module_path)
    except Exception:
        return None
    return getattr(mod, attr_name, None)


class DirectorRuntime:
    """API 层全局运行时容器，统一管理存储、引擎调用、VTS 状态与同步播放。"""

    def __init__(self, settings: AppSettings, *, use_asr: bool = True) -> None:
        self.settings = settings.model_copy(deep=True)
        self.settings.ensure_directories()
        self.store = ProjectStore(self.settings)
        self.hub = EventHub()
        self._use_asr = use_asr

        # 加载本地持久化配置覆盖
        self._persisted_recording_mode: bool = False
        self._apply_persisted_config()

        # VTS 状态与连接实例
        self._vts_client: Any | None = None
        self._vts_mapper: Any | None = None
        self._vts_streamer: Any | None = None
        self._vts_status = VTSConnectionStatus(
            connected=False,
            authenticated=False,
            ws_url=self.settings.vts_ws_url,
            driver_mode=self.settings.vts_default_mode,
        )
        self._vts_capabilities = VTSModelCapabilities(
            model_info=VTSModelInfo(
                model_loaded=False,
                model_name="未连接 VTube Studio",
            )
        )
        self._registered_custom_params: set[str] = set()
        self._active_calibration: ModelCalibration = self.store.get_calibration("default")
        self._vts_lock = asyncio.Lock()
        self._auto_connect_task: asyncio.Task[Any] | None = None

        # 每工程串行写锁（彻底杜绝剧本/风格并发保存互相覆盖）
        self._project_locks: dict[str, asyncio.Lock] = {}

        # 异步任务注册表
        self._jobs: dict[str, JobProgress] = {}
        self._project_latest_job: dict[str, str] = {}
        self._job_tasks: dict[str, asyncio.Task[Any]] = {}

        # 硬件与可选 ML 能力探测缓存（避免高频轮询重复加载大库）
        self._capabilities_cache: dict[str, bool] | None = None
        self._hardware_profile_raw: Any | None = None
        self._hardware_profile: HardwareProfileResponse = self._init_hardware_profile()

        # 播放引擎状态
        self._playback_seq: int = 0
        self._playback_epoch: int = 0
        self._playback = PlaybackStateResponse(
            state="stopped",
            state_seq=0,
            av_offset_ms=self.settings.audio_offset_ms,
            volume=1.0,
            countdown_seconds=self.settings.countdown_seconds,
            recording_mode=self._persisted_recording_mode,
        )
        self._sync_engine: Any | None = None
        SyncPlaybackEngine = _try_import_attr("live2d_director.sync.player", "SyncPlaybackEngine")
        if SyncPlaybackEngine is not None:
            try:
                self._sync_engine = SyncPlaybackEngine(
                    av_offset_ms=self.settings.audio_offset_ms,
                    countdown_seconds=self.settings.countdown_seconds,
                )
            except Exception:
                self._sync_engine = None
        self._playback_task: asyncio.Task[Any] | None = None
        self._playback_lock = asyncio.Lock()
        self._playback_track: MotionTrack | None = None
        self._triggered_expr_ids: set[str] = set()
        self._triggered_hotkey_ids: set[str] = set()
        self._active_expressions: set[str] = set()
        self._last_sent_frame: MotionFrame = MotionFrame.neutral()

    # ------------------------------------------------------------------
    # 生命周期与配置管理
    # ------------------------------------------------------------------

    def _apply_persisted_config(self) -> None:
        persisted = self.store.load_runtime_config()
        allowed_keys = {
            "vts_ws_url",
            "vts_default_mode",
            "audio_offset_ms",
            "countdown_seconds",
            "llm_enabled",
            "llm_api_key",
            "llm_base_url",
            "llm_model",
            "llm_timeout_sec",
            "llm_temperature",
        }
        updates: dict[str, Any] = {}
        for key, value in persisted.items():
            if key in allowed_keys:
                if key == "vts_default_mode" and isinstance(value, str):
                    try:
                        updates[key] = VTSDriverMode(value)
                    except ValueError:
                        continue
                else:
                    updates[key] = value
        if updates:
            self.settings = self.settings.model_copy(update=updates)
        if "recording_mode" in persisted:
            self._persisted_recording_mode = bool(persisted["recording_mode"])

    def _persist_runtime_config(self) -> None:
        recording_mode = (
            bool(self._playback.recording_mode)
            if hasattr(self, "_playback")
            else bool(self._persisted_recording_mode)
        )
        self.store.save_runtime_config(
            {
                "vts_ws_url": self.settings.vts_ws_url,
                "vts_default_mode": self.settings.vts_default_mode.value,
                "audio_offset_ms": self.settings.audio_offset_ms,
                "countdown_seconds": self.settings.countdown_seconds,
                "recording_mode": recording_mode,
                "llm_enabled": self.settings.llm_enabled,
                "llm_api_key": self.settings.llm_api_key,
                "llm_base_url": self.settings.llm_base_url,
                "llm_model": self.settings.llm_model,
                "llm_timeout_sec": self.settings.llm_timeout_sec,
                "llm_temperature": self.settings.llm_temperature,
            }
        )

    def detect_engines(self) -> dict[str, bool]:
        """探测各底层专业引擎是否已就绪。"""
        return {
            "vts_client": _try_import_attr("live2d_director.vts.client", "VTSClient") is not None,
            "vts_mapper": _try_import_attr("live2d_director.vts.mapper", "DualModeParameterMapper") is not None,
            "vts_streamer": _try_import_attr("live2d_director.vts.streamer", "VTSParameterStreamer") is not None,
            "audio_pipeline": _try_import_attr("live2d_director.audio.pipeline", "AudioPipeline") is not None,
            "motion_synthesizer": _try_import_attr("live2d_director.motion.engine", "MotionSynthesizer") is not None,
            "director_service": _try_import_attr("live2d_director.director.service", "DirectorService") is not None,
            "sync_player": _try_import_attr("live2d_director.sync.player", "SyncPlaybackEngine") is not None,
        }

    def detect_capabilities(self) -> dict[str, bool]:
        """探测本机可选 ML/CUDA/音频播放扩展能力（带结果缓存，安全零异常）。"""
        if self._capabilities_cache is not None:
            return dict(self._capabilities_cache)

        asr_available = importlib.util.find_spec("faster_whisper") is not None
        demucs_available = importlib.util.find_spec("demucs") is not None
        sounddevice_available = importlib.util.find_spec("sounddevice") is not None

        cuda_available = False
        if importlib.util.find_spec("torch") is not None:
            try:
                torch_mod = importlib.import_module("torch")
                cuda_mod = getattr(torch_mod, "cuda", None)
                if cuda_mod is not None and callable(getattr(cuda_mod, "is_available", None)):
                    cuda_available = bool(cuda_mod.is_available())
            except Exception:
                cuda_available = False

        if not cuda_available and importlib.util.find_spec("ctranslate2") is not None:
            try:
                ct2_mod = importlib.import_module("ctranslate2")
                get_cnt = getattr(ct2_mod, "get_cuda_device_count", None)
                if callable(get_cnt):
                    cuda_available = int(get_cnt()) > 0
            except Exception:
                cuda_available = False

        self._capabilities_cache = {
            "asr_available": asr_available,
            "cuda_available": cuda_available,
            "demucs_available": demucs_available,
            "sounddevice_available": sounddevice_available,
        }
        return dict(self._capabilities_cache)

    def _init_hardware_profile(self) -> HardwareProfileResponse:
        """启动时探测本机硬件档位与多级兜底链路并记录启动日志。"""
        override_tier = str(getattr(self.settings, "performance_profile", "auto") or "auto")
        detect_fn = _try_import_attr("live2d_director.audio.hardware", "detect_hardware_profile")
        if callable(detect_fn):
            try:
                sig = inspect.signature(detect_fn)
                kwargs: dict[str, Any] = {}
                if "override_tier" in sig.parameters:
                    kwargs["override_tier"] = override_tier
                raw = detect_fn(**kwargs)
                self._hardware_profile_raw = raw
                data = (
                    raw.to_dict()
                    if hasattr(raw, "to_dict") and callable(raw.to_dict)
                    else (
                        raw.model_dump(mode="json")
                        if hasattr(raw, "model_dump")
                        else dict(raw)
                    )
                )
                profile = HardwareProfileResponse.model_validate(data)
                self._log_hardware_profile(profile)
                return profile
            except Exception as exc:
                logger.warning("硬件档位探测异常，回退基础能力检测: %s", exc)

        # 轻量回退（硬件探测模块尚未加载时）
        caps = self.detect_capabilities()
        import os

        cpu_cores = os.cpu_count() or 4
        if caps.get("cuda_available"):
            tier, label = "gpu_high", "高性能 GPU"
            w_model, w_dev, w_ct = "medium", "cuda", "float16"
            sep_backend, sep_dev = ("demucs", "cuda") if caps.get("demucs_available") else ("spectral_center", "cpu")
            summary = "ASR: CUDA -> CPU -> 纯声学 | 分离: Demucs CUDA -> CPU -> 频谱分离"
        elif cpu_cores >= 8 and caps.get("asr_available"):
            tier, label = "cpu_strong", "纯 CPU 强算力"
            w_model, w_dev, w_ct = "small", "cpu", "int8"
            sep_backend, sep_dev = ("demucs", "cpu") if caps.get("demucs_available") else ("spectral_center", "cpu")
            summary = "ASR: CPU small(int8) -> 纯声学 | 分离: Demucs CPU -> 频谱分离"
        else:
            tier, label = "cpu_lite", "纯 CPU 轻量兜底"
            w_model, w_dev, w_ct = "tiny", "cpu", "int8"
            sep_backend, sep_dev = "spectral_center", "cpu"
            summary = "ASR: CPU tiny(int8) -> 纯声学 | 分离: 轻量频谱分离"

        profile = HardwareProfileResponse(
            tier=tier,
            tier_label=label,
            has_cuda=bool(caps.get("cuda_available")),
            cpu_cores=cpu_cores,
            asr_available=bool(caps.get("asr_available")),
            demucs_available=bool(caps.get("demucs_available")),
            sounddevice_available=bool(caps.get("sounddevice_available")),
            recommended_whisper_model=w_model,
            recommended_whisper_device=w_dev,
            recommended_whisper_compute_type=w_ct,
            recommended_separator_backend=sep_backend,
            separator_device=sep_dev,
            fallback_chain_summary=summary,
        )
        self._log_hardware_profile(profile)
        return profile

    @staticmethod
    def _log_hardware_profile(profile: HardwareProfileResponse) -> None:
        gpu_desc = (
            f"{profile.gpu_name} ({profile.gpu_vram_gb:.1f} GB)"
            if profile.has_cuda and profile.gpu_name
            else ("CUDA GPU" if profile.has_cuda else "无 CUDA (纯 CPU)")
        )
        logger.info(
            "硬件能力探测完成 | 档位=%s(%s) | 设备=%s | CPU=%d核 RAM=%.1fGB | "
            "推荐ASR=%s(%s/%s) | 推荐分离=%s(%s) | 兜底链=%s",
            profile.tier,
            profile.tier_label,
            gpu_desc,
            profile.cpu_cores,
            profile.ram_gb,
            profile.recommended_whisper_model,
            profile.recommended_whisper_device,
            profile.recommended_whisper_compute_type,
            profile.recommended_separator_backend,
            profile.separator_device,
            profile.fallback_chain_summary,
        )

    def get_hardware_profile(self) -> HardwareProfileResponse:
        return self._hardware_profile.model_copy(deep=True)

    def get_health(self) -> HealthResponse:
        return HealthResponse(
            status="ok",
            version="0.1.0",
            vts_connected=self._vts_status.connected,
            vts_authenticated=self._vts_status.authenticated,
            driver_mode=self._vts_status.driver_mode,
            engines=self.detect_engines(),
            capabilities=self.detect_capabilities(),
            hardware=self.get_hardware_profile(),
        )

    def get_public_config(self) -> PublicConfigResponse:
        return PublicConfigResponse(
            vts_ws_url=self.settings.vts_ws_url,
            vts_default_mode=self.settings.vts_default_mode,
            fps=self.settings.fps,
            audio_offset_ms=self.settings.audio_offset_ms,
            countdown_seconds=self.settings.countdown_seconds,
            llm_enabled=self.settings.llm_enabled,
            llm_base_url=self.settings.llm_base_url,
            llm_model=self.settings.llm_model,
            llm_timeout_sec=self.settings.llm_timeout_sec,
            llm_temperature=self.settings.llm_temperature,
            llm_api_key_configured=bool(self.settings.llm_api_key),
            llm_api_key_masked=_mask_secret(self.settings.llm_api_key),
            whisper_model_size=self.settings.whisper_model_size,
            whisper_device=self.settings.whisper_device,
        )

    async def update_config(self, req: ConfigUpdateRequest) -> PublicConfigResponse:
        updates: dict[str, Any] = {}
        if req.vts_ws_url is not None:
            updates["vts_ws_url"] = req.vts_ws_url.strip()
        if req.vts_default_mode is not None:
            updates["vts_default_mode"] = req.vts_default_mode
        if req.audio_offset_ms is not None:
            updates["audio_offset_ms"] = req.audio_offset_ms
            self._playback.av_offset_ms = req.audio_offset_ms
        if req.countdown_seconds is not None:
            updates["countdown_seconds"] = req.countdown_seconds
            self._playback.countdown_seconds = req.countdown_seconds
        if req.llm_enabled is not None:
            updates["llm_enabled"] = req.llm_enabled
        if req.clear_llm_api_key:
            updates["llm_api_key"] = None
        elif req.llm_api_key is not None and req.llm_api_key.strip() != "":
            updates["llm_api_key"] = req.llm_api_key.strip()
        if req.llm_base_url is not None:
            updates["llm_base_url"] = req.llm_base_url.strip()
        if req.llm_model is not None:
            updates["llm_model"] = req.llm_model.strip()
        if req.llm_timeout_sec is not None:
            updates["llm_timeout_sec"] = req.llm_timeout_sec
        if req.llm_temperature is not None:
            updates["llm_temperature"] = req.llm_temperature

        if updates:
            self.settings = self.settings.model_copy(update=updates)
            self._persist_runtime_config()
            if "vts_ws_url" in updates and not self._vts_status.connected:
                self._vts_status = self._vts_status.model_copy(update={"ws_url": self.settings.vts_ws_url})
                await self.hub.broadcast("vts_status", self._vts_status.model_dump(mode="json"))

        return self.get_public_config()

    def _custom_preset_to_info(self, item: CustomGlobalPreset) -> StylePresetInfo:
        rec_mode = AudioMode.SINGING if item.recommended_mode == "singing" else AudioMode.SPEECH
        return StylePresetInfo(
            id=item.id,
            name=item.name,
            subtitle="自定义全局预设",
            description=item.description or f"基于 {item.base_preset} 保存的自定义全局参数",
            recommended_mode=rec_mode,
            accent_color="#f59e0b",
            style=item.style.model_copy(update={"preset": item.base_preset}),
            is_custom=True,
            base_preset=item.base_preset,
            director_instruction=item.director_instruction,
        )

    def list_all_presets(self) -> list[StylePresetInfo]:
        """返回内置全部预设 + 用户自定义全局预设。"""
        builtins = build_style_presets()
        customs = [self._custom_preset_to_info(p) for p in self.store.list_custom_presets()]
        return [*builtins, *customs]

    def create_custom_preset(self, req: CreateCustomPresetRequest) -> StylePresetInfo:
        preset_id = f"custom_{uuid4().hex[:8]}"
        preset = CustomGlobalPreset(
            id=preset_id,
            name=req.name.strip(),
            description=req.description.strip(),
            recommended_mode=req.recommended_mode,
            base_preset=req.base_preset.strip(),
            style=req.style.model_copy(update={"preset": req.base_preset.strip()}),
            director_instruction=req.director_instruction.strip(),
            created_at=datetime.now(UTC).isoformat(),
        )
        saved = self.store.save_custom_preset(preset)
        return self._custom_preset_to_info(saved)

    def delete_custom_preset(self, preset_id: str) -> bool:
        return self.store.delete_custom_preset(preset_id)

    def export_config_bundle(self) -> ConfigBundle:
        """导出完整配置包（含脱敏 app_config，绝不导出明文 API Key）。"""
        safe_app_cfg = {
            "vts_ws_url": self.settings.vts_ws_url,
            "vts_default_mode": self.settings.vts_default_mode.value,
            "audio_offset_ms": self.settings.audio_offset_ms,
            "countdown_seconds": self.settings.countdown_seconds,
            "llm_enabled": self.settings.llm_enabled,
            "llm_base_url": self.settings.llm_base_url,
            "llm_model": self.settings.llm_model,
            "llm_timeout_sec": self.settings.llm_timeout_sec,
            "llm_temperature": self.settings.llm_temperature,
        }
        return ConfigBundle(
            version="1.0",
            exported_at=datetime.now(UTC).isoformat(),
            app_config=safe_app_cfg,
            vts_calibrations=self.store.load_all_calibrations(),
            custom_presets=self.store.list_custom_presets(),
            model_calibration_presets=self.store.list_calibration_presets(),
        )

    async def import_config_bundle(self, bundle: ConfigBundle) -> ConfigBundleImportResponse:
        """导入配置包：合并非密钥应用配置、多模型校准档案、自定义全局预设与模型适配预设，并热刷新 VTS。"""
        app_cfg = bundle.app_config or {}
        update_payload: dict[str, Any] = {}
        allowed_map = (
            "vts_ws_url",
            "vts_default_mode",
            "audio_offset_ms",
            "countdown_seconds",
            "llm_enabled",
            "llm_base_url",
            "llm_model",
            "llm_timeout_sec",
            "llm_temperature",
        )
        for key in allowed_map:
            if key in app_cfg and app_cfg[key] is not None:
                update_payload[key] = app_cfg[key]
        if update_payload:
            await self.update_config(ConfigUpdateRequest.model_validate(update_payload))

        imported_cals = self.store.merge_calibrations(bundle.vts_calibrations)
        imported_presets = self.store.merge_custom_presets(bundle.custom_presets)
        imported_cal_presets = self.store.merge_calibration_presets(bundle.model_calibration_presets)

        # 热刷新当前 VTS 模型校准
        active_cal = self.store.get_calibration(self._resolve_active_model_id())
        self._active_calibration = active_cal
        if self._vts_mapper is not None:
            set_cal = getattr(self._vts_mapper, "set_calibration", None)
            if callable(set_cal):
                set_cal(active_cal)
        if self._vts_status.connected and self._playback.state not in ("playing", "countdown"):
            await self._inject_motion_frame(self._last_sent_frame or MotionFrame.neutral())

        return ConfigBundleImportResponse(
            imported_calibrations=imported_cals,
            imported_presets=imported_presets,
            imported_calibration_presets=imported_cal_presets,
            config=self.get_public_config(),
            calibration=self.get_vts_calibration(),
            presets=self.list_all_presets(),
            calibration_presets=self.list_vts_calibration_presets().presets,
        )

    async def test_llm_connection(self, req: LLMTestRequest | None = None) -> LLMTestResponse:
        """测试 OpenAI 兼容 LLM 连通性与响应延迟（不泄露明文密钥）。"""
        payload = req or LLMTestRequest()
        base_url = (payload.llm_base_url or self.settings.llm_base_url).strip()
        model = (payload.llm_model or self.settings.llm_model).strip()
        timeout_sec = float(
            payload.llm_timeout_sec
            if payload.llm_timeout_sec is not None
            else self.settings.llm_timeout_sec
        )
        api_key = (
            payload.llm_api_key.strip()
            if (payload.llm_api_key is not None and payload.llm_api_key.strip())
            else self.settings.llm_api_key
        )

        if not api_key:
            return LLMTestResponse(
                ok=False,
                latency_ms=0.0,
                model=model,
                base_url=base_url,
                reply_preview="",
                error="尚未配置 LLM API Key（请填写后测试或先保存密钥）",
            )

        LLMDirector = _try_import_attr("live2d_director.director.llm_director", "LLMDirector")
        LLMDirectorConfig = _try_import_attr("live2d_director.director.llm_director", "LLMDirectorConfig")
        if LLMDirector is None or LLMDirectorConfig is None:
            return LLMTestResponse(
                ok=False,
                latency_ms=0.0,
                model=model,
                base_url=base_url,
                reply_preview="",
                error="LLM 导演模块尚未就绪",
            )

        cfg = LLMDirectorConfig(
            enabled=True,
            api_key=api_key,
            base_url=base_url,
            model=model,
            timeout_sec=timeout_sec,
            temperature=self.settings.llm_temperature,
        )
        director = LLMDirector(config=cfg)
        test_fn = getattr(director, "test_connection", None)
        if not callable(test_fn):
            return LLMTestResponse(
                ok=False,
                latency_ms=0.0,
                model=model,
                base_url=base_url,
                reply_preview="",
                error="当前 LLMDirector 尚未提供 test_connection 方法",
            )

        result = test_fn(config_override=cfg)
        if inspect.isawaitable(result):
            result = await result
        if isinstance(result, LLMTestResponse):
            return result
        if isinstance(result, dict):
            return LLMTestResponse(
                ok=bool(result.get("ok", False)),
                latency_ms=float(result.get("latency_ms", 0.0) or 0.0),
                model=str(result.get("model") or model),
                base_url=str(result.get("base_url") or base_url),
                reply_preview=str(result.get("reply_preview") or ""),
                error=str(result["error"]) if result.get("error") else None,
            )
        return LLMTestResponse.model_validate(result)

    async def shutdown(self) -> None:
        """应用退出时优雅释放后台任务、播放器与 VTS 连接。"""
        await self.stop_playback()
        if self._auto_connect_task is not None and not self._auto_connect_task.done():
            self._auto_connect_task.cancel()
            try:
                await self._auto_connect_task
            except (asyncio.CancelledError, Exception):
                pass
            self._auto_connect_task = None
        for task in list(self._job_tasks.values()):
            if not task.done():
                task.cancel()
        if self._job_tasks:
            await asyncio.gather(*self._job_tasks.values(), return_exceptions=True)
        await self.disconnect_vts()

    def _get_project_lock(self, project_id: str) -> asyncio.Lock:
        """返回指定工程的串行协程锁，确保剧本/风格/编排落盘严格有序不互相覆盖。"""
        lock = self._project_locks.get(project_id)
        if lock is None:
            lock = asyncio.Lock()
            self._project_locks[project_id] = lock
        return lock

    def _sync_track_events_with_script(
        self,
        project_id: str,
        *,
        script: PerformanceScript | None = None,
        track: MotionTrack | None = None,
    ) -> MotionTrack | None:
        """若 motion_track 中的表情/热键事件与 script.json 脱节，自动以 script.json 为准自愈同步并落盘。"""
        cur_script = script if script is not None else self.store.load_script(project_id)
        cur_track = track if track is not None else self.store.load_motion_track(project_id)
        if cur_script is None or cur_track is None:
            return cur_track

        expected_exprs = sorted(cur_script.expressions, key=lambda item: item.time)
        expected_hks = sorted(cur_script.hotkeys, key=lambda item: item.time)
        if cur_track.expression_events != expected_exprs or cur_track.hotkey_events != expected_hks:
            logger.info(
                "检测到工程 %s 的 motion_track 表情/热键与 script.json 不一致"
                "（expr %d vs %d, hk %d vs %d），已自动以 script.json 为准自愈同步",
                project_id,
                len(cur_track.expression_events),
                len(expected_exprs),
                len(cur_track.hotkey_events),
                len(expected_hks),
            )
            healed = cur_track.model_copy(
                update={
                    "expression_events": list(expected_exprs),
                    "hotkey_events": list(expected_hks),
                }
            )
            self.store.save_motion_track(project_id, healed)
            if self._playback.project_id == project_id:
                self._playback_track = healed
            return healed
        return cur_track

    def get_project_state(self, project_id: str) -> ProjectState | None:
        """读取工程完整聚合态，并在 script 与 motion_track 表情/热键脱节时自动自愈。"""
        active_job = self.get_project_active_job(project_id)
        state = self.store.get_project_state(project_id, active_job=active_job)
        if state is None:
            return None
        if state.has_script and state.has_motion and state.script is not None:
            healed = self._sync_track_events_with_script(project_id, script=state.script)
            if healed is not None:
                state = state.model_copy(update={"motion_summary": summarize_motion_track(healed)})
        return state

    async def auto_connect_vts_if_token_exists(self, timeout_sec: float = 3.5) -> bool:
        """启动时若本地已有 VTS 授权令牌，尝试单次轻量自动连接；VTS 未运行时静默跳过不报错。"""
        token_path = self.settings.resolved_token_path
        if self._vts_status.connected or not token_path.exists():
            return False
        try:
            status = await asyncio.wait_for(self.connect_vts(), timeout=timeout_sec)
            if status.connected:
                logger.info(
                    "启动自动重连 VTS 成功（模型：%s）",
                    status.model_info.model_name if status.model_info else "未知",
                )
                return True
        except (TimeoutError, asyncio.CancelledError):
            logger.debug("启动自动连接 VTS 超时或已取消，静默跳过")
        except Exception as exc:
            logger.debug("启动自动连接 VTS 失败（静默跳过）: %s", exc)

        # VTS 未启动时保持干净未连接态，不向前端展示误导性红字错误
        if not self._vts_status.connected and self._vts_status.last_error:
            self._vts_status = self._vts_status.model_copy(update={"last_error": None})
            await self.hub.broadcast("vts_status", self._vts_status.model_dump(mode="json"))
        return False

    def schedule_auto_connect_vts(self) -> None:
        """非阻塞调度一次启动自动重连 VTS（仅当本地存在 vts_token.json 时触发）。"""
        if not self.settings.resolved_token_path.exists():
            return
        if self._auto_connect_task is not None and not self._auto_connect_task.done():
            return
        self._auto_connect_task = asyncio.create_task(self.auto_connect_vts_if_token_exists())

    # ------------------------------------------------------------------
    # VTS 连接、双模式参数注册与单项测试脉冲
    # ------------------------------------------------------------------

    def get_vts_status(self) -> VTSConnectionStatus:
        return self._vts_status.model_copy(deep=True)

    def get_vts_capabilities(self) -> VTSModelCapabilities:
        return self._vts_capabilities.model_copy(deep=True)

    def get_binding_checklist(self) -> list[ParameterBindingCheckItem]:
        """构建前端 VTS 增强模式绑定核对清单。"""
        existing_names = {p.name for p in self._vts_capabilities.custom_parameters} | self._registered_custom_params
        return [
            ParameterBindingCheckItem(
                name=spec.name,
                explanation=spec.explanation,
                source_channel=spec.source_channel,
                recommended_live2d_target=spec.recommended_live2d_target,
                min=spec.min,
                max=spec.max,
                default_value=spec.default_value,
                registered=spec.name in existing_names,
            )
            for spec in ENHANCED_CUSTOM_PARAMETERS
        ]

    async def connect_vts(
        self, ws_url: str | None = None, driver_mode: VTSDriverMode | None = None
    ) -> VTSConnectionStatus:
        """连接并鉴权 VTube Studio（支持真实 VTS 与 Mock VTS WebSocket）。"""
        async with self._vts_lock:
            target_url = (ws_url or self.settings.vts_ws_url).strip()
            target_mode = driver_mode or self._vts_status.driver_mode

            # 先断开已有连接
            await self._disconnect_vts_unlocked()

            VTSClient = _try_import_attr("live2d_director.vts.client", "VTSClient")
            DualModeParameterMapper = _try_import_attr("live2d_director.vts.mapper", "DualModeParameterMapper")
            VTSParameterStreamer = _try_import_attr("live2d_director.vts.streamer", "VTSParameterStreamer")

            if VTSClient is None:
                self._vts_status = VTSConnectionStatus(
                    connected=False,
                    authenticated=False,
                    ws_url=target_url,
                    driver_mode=target_mode,
                    last_error="VTS 客户端模块尚未就绪",
                )
                await self.hub.broadcast("vts_status", self._vts_status.model_dump(mode="json"))
                return self.get_vts_status()

            try:
                client = self._instantiate_vts_client(VTSClient, target_url)
                connect_fn = getattr(client, "connect", None)
                if connect_fn is not None:
                    res = connect_fn()
                    if inspect.isawaitable(res):
                        await res

                self._vts_client = client
                if DualModeParameterMapper is not None:
                    self._vts_mapper = self._instantiate_mapper(DualModeParameterMapper, target_mode)
                if VTSParameterStreamer is not None and self._vts_mapper is not None:
                    self._vts_streamer = self._instantiate_streamer(
                        VTSParameterStreamer, client, self._vts_mapper
                    )

                await self._refresh_vts_capabilities_unlocked()

                client_status = getattr(client, "status", None)
                vts_version = getattr(client_status, "vts_version", "") or getattr(client, "vts_version", "")
                api_version = getattr(client_status, "api_version", "") or getattr(client, "api_version", "1.0")
                authenticated = bool(
                    getattr(client_status, "authenticated", None)
                    if client_status is not None
                    else getattr(client, "authenticated", True)
                )

                self._vts_status = VTSConnectionStatus(
                    connected=True,
                    authenticated=authenticated,
                    ws_url=target_url,
                    driver_mode=target_mode,
                    vts_version=str(vts_version or ""),
                    api_version=str(api_version or "1.0"),
                    model_info=self._vts_capabilities.model_info,
                    last_error=None,
                )
                # 确认已加载真实模型的持久化校准档案，并在空闲态立即推流一帧使重启恢复的校准可见
                active_model_id = self._resolve_active_model_id()
                self._active_calibration = self.store.get_calibration(active_model_id)
                if self._vts_mapper is not None:
                    set_cal = getattr(self._vts_mapper, "set_calibration", None)
                    if callable(set_cal):
                        set_cal(self._active_calibration)
                if self._playback.state not in ("playing", "countdown"):
                    await self._inject_motion_frame(MotionFrame.neutral())
            except Exception as exc:
                await self._disconnect_vts_unlocked()
                self._vts_status = VTSConnectionStatus(
                    connected=False,
                    authenticated=False,
                    ws_url=target_url,
                    driver_mode=target_mode,
                    last_error=f"连接 VTS 失败: {exc}",
                )

            await self.hub.broadcast("vts_status", self._vts_status.model_dump(mode="json"))
            return self.get_vts_status()

    def _instantiate_vts_client(self, cls: type[Any], ws_url: str) -> Any:
        sig = inspect.signature(cls.__init__)
        params = sig.parameters
        kwargs: dict[str, Any] = {}
        if "ws_url" in params:
            kwargs["ws_url"] = ws_url
        elif "url" in params:
            kwargs["url"] = ws_url
        if "plugin_name" in params:
            kwargs["plugin_name"] = self.settings.vts_plugin_name
        if "plugin_developer" in params:
            kwargs["plugin_developer"] = self.settings.vts_plugin_developer
        if "token_path" in params:
            kwargs["token_path"] = self.settings.resolved_token_path
        if "reconnect_base_delay" in params:
            kwargs["reconnect_base_delay"] = self.settings.vts_reconnect_base_delay
        if "reconnect_max_delay" in params:
            kwargs["reconnect_max_delay"] = self.settings.vts_reconnect_max_delay
        if "driver_mode" in params:
            kwargs["driver_mode"] = self._vts_status.driver_mode
        if "settings" in params and not kwargs:
            kwargs["settings"] = self.settings.model_copy(update={"vts_ws_url": ws_url})
        return cls(**kwargs)

    def _instantiate_mapper(self, cls: type[Any], mode: VTSDriverMode) -> Any:
        sig = inspect.signature(cls.__init__)
        params = sig.parameters
        kwargs: dict[str, Any] = {}
        if "mode" in params:
            kwargs["mode"] = mode
        elif "driver_mode" in params:
            kwargs["driver_mode"] = mode
        return cls(**kwargs)

    def _instantiate_streamer(self, cls: type[Any], client: Any, mapper: Any) -> Any:
        sig = inspect.signature(cls.__init__)
        params = sig.parameters
        kwargs: dict[str, Any] = {}
        if "client" in params:
            kwargs["client"] = client
        if "mapper" in params:
            kwargs["mapper"] = mapper
        if "fps" in params:
            kwargs["fps"] = self.settings.fps
        if "reset_duration_sec" in params:
            kwargs["reset_duration_sec"] = self.settings.reset_duration_sec
        return cls(**kwargs)

    async def _refresh_vts_capabilities_unlocked(self) -> VTSModelCapabilities:
        if self._vts_client is None:
            return self._vts_capabilities
        discover = getattr(self._vts_client, "discover_model_capabilities", None)
        if discover is not None:
            caps = discover()
            if inspect.isawaitable(caps):
                caps = await caps
            if isinstance(caps, VTSModelCapabilities):
                self._vts_capabilities = caps
            elif caps is not None:
                self._vts_capabilities = VTSModelCapabilities.model_validate(caps)

        self._registered_custom_params = {p.name for p in self._vts_capabilities.custom_parameters}
        active_model_id = self._resolve_active_model_id()
        self._active_calibration = self.store.get_calibration(active_model_id)
        if self._vts_mapper is not None:
            update_caps = getattr(self._vts_mapper, "update_capabilities", None) or getattr(
                self._vts_mapper, "set_capabilities", None
            )
            if callable(update_caps):
                update_caps(self._vts_capabilities)
            set_cal = getattr(self._vts_mapper, "set_calibration", None)
            if callable(set_cal):
                set_cal(self._active_calibration)
        return self._vts_capabilities

    def _resolve_active_model_id(self) -> str:
        info = self._vts_capabilities.model_info
        if self._vts_client is not None and info.model_loaded and info.model_id.strip():
            return info.model_id.strip()
        return "default"

    def _build_calibration_parameters(self) -> list[CalibrationParameterMeta]:
        live_bounds = {
            p.name: p
            for p in (
                *self._vts_capabilities.default_parameters,
                *self._vts_capabilities.custom_parameters,
            )
        }
        items: list[CalibrationParameterMeta] = []
        for meta in _CALIBRATION_PARAM_CATALOG:
            live = live_bounds.get(meta.param_id)
            if live is not None:
                base_min = float(live.min)
                base_max = float(live.max)
                default_val = float(live.default_value)
                # 对 EyeOpen 默认上限仍展示生理安全上限（1.0），但允许用户在 base_max 内自由覆写
                if meta.param_id in ("EyeOpenLeft", "EyeOpenRight"):
                    def_max = min(base_max, max(default_val, 1.0), 1.05)
                else:
                    def_max = base_max
                items.append(
                    meta.model_copy(
                        update={
                            "base_min": round(base_min, 3),
                            "base_max": round(base_max, 3),
                            "default_min": round(base_min, 3),
                            "default_max": round(def_max, 3),
                            "default_value": round(default_val, 3),
                        }
                    )
                )
            else:
                items.append(meta.model_copy(deep=True))
        return items

    def get_vts_calibration(self) -> CalibrationStateResponse:
        model_id = self._resolve_active_model_id()
        cal = self.store.get_calibration(model_id)
        self._active_calibration = cal
        if self._vts_mapper is not None:
            set_cal = getattr(self._vts_mapper, "set_calibration", None)
            if callable(set_cal):
                set_cal(cal)
        info = self._vts_capabilities.model_info
        model_name = (
            info.model_name
            if (self._vts_client is not None and info.model_loaded and info.model_name)
            else "默认校准档案"
        )
        return CalibrationStateResponse(
            model_id=model_id,
            model_name=model_name,
            connected=self._vts_status.connected,
            calibration=cal,
            parameters=self._build_calibration_parameters(),
        )

    async def update_vts_calibration(
        self,
        calibration: ModelCalibration,
        *,
        apply_neutral_preview: bool = True,
    ) -> CalibrationStateResponse:
        async with self._vts_lock:
            target_model_id = self._resolve_active_model_id()
            saved = self.store.save_calibration(calibration.model_copy(update={"model_id": target_model_id}))
            self._active_calibration = saved
            if self._vts_mapper is not None:
                set_cal = getattr(self._vts_mapper, "set_calibration", None)
                if callable(set_cal):
                    set_cal(saved)
            # 若当前非播放状态且 VTS 已连接，且未抑制中性预览，则立即推送一帧所见即所得预览
            if (
                apply_neutral_preview
                and self._vts_status.connected
                and self._playback.state not in ("playing", "countdown")
            ):
                preview_frame = self._last_sent_frame or MotionFrame.neutral()
                await self._inject_motion_frame(preview_frame)
            return self.get_vts_calibration()

    async def preview_vts_calibration_param(
        self,
        param_id: str,
        value: float,
        extra_values: dict[str, float] | None = None,
    ) -> CalibrationPreviewResponse:
        """临时把单个或多个联动参数设为指定边界值并叠加当前视觉中心，在单帧内原子注入 VTS 预览。"""
        params_meta = {item.param_id: item for item in self._build_calibration_parameters()}

        def _clamp_param(pid: str, raw_val: float) -> float:
            meta = params_meta.get(pid)
            v = float(raw_val)
            if meta is not None:
                v = max(meta.base_min, min(meta.base_max, v))
            return round(v, 4)

        overrides_map: dict[str, float] = {param_id: _clamp_param(param_id, value)}
        if extra_values:
            for extra_pid, extra_val in extra_values.items():
                if extra_pid:
                    overrides_map[extra_pid] = _clamp_param(extra_pid, extra_val)

        primary_val = overrides_map[param_id]

        if not self._vts_status.connected or self._vts_client is None:
            return CalibrationPreviewResponse(
                param_id=param_id,
                value=primary_val,
                applied_values=overrides_map,
                sent_to_vts=False,
            )

        base_frame = MotionFrame.neutral()
        if self._vts_mapper is not None:
            map_fn = getattr(self._vts_mapper, "map_frame", None)
            mapped = list(map_fn(base_frame)) if callable(map_fn) else self._fallback_map_frame(base_frame)
        else:
            mapped = self._fallback_map_frame(base_frame)

        seen: set[str] = set()
        new_values: list[Any] = []
        for entry in mapped:
            entry_id = entry.id if isinstance(entry, VTSParameterValue) else entry.get("id")
            if entry_id in overrides_map:
                new_values.append(VTSParameterValue(id=str(entry_id), value=overrides_map[str(entry_id)], weight=1.0))
                seen.add(str(entry_id))
            else:
                new_values.append(entry)
        for pid, pval in overrides_map.items():
            if pid not in seen:
                new_values.append(VTSParameterValue(id=pid, value=pval, weight=1.0))

        inject_fn = getattr(self._vts_client, "inject_parameters", None) or getattr(
            self._vts_client, "inject_parameter_data", None
        )
        sent = False
        if callable(inject_fn):
            res = inject_fn(new_values)
            if inspect.isawaitable(res):
                await res
            sent = True

        return CalibrationPreviewResponse(
            param_id=param_id,
            value=primary_val,
            applied_values=overrides_map,
            sent_to_vts=sent,
        )

    def _resolve_active_model_name(self) -> str:
        info = self._vts_capabilities.model_info
        if self._vts_client is not None and info.model_loaded and info.model_name.strip():
            return info.model_name.strip()
        return "默认模型"

    def list_vts_calibration_presets(self) -> CalibrationPresetListResponse:
        """返回按「匹配当前 Live2D 模型名优先 + 更新时间倒序」排序的全部模型适配预设。"""
        cur_name = self._resolve_active_model_name()
        cur_id = self._resolve_active_model_id()
        cur_name_lower = cur_name.lower()
        items = self.store.list_calibration_presets()
        items.sort(
            key=lambda item: (
                0 if item.model_name.strip().lower() == cur_name_lower else 1,
                -(datetime.fromisoformat(item.updated_at).timestamp() if item.updated_at else 0.0),
            )
        )
        return CalibrationPresetListResponse(
            current_model_name=cur_name,
            current_model_id=cur_id,
            presets=items,
        )

    def save_vts_calibration_preset(
        self, req: SaveCalibrationPresetRequest
    ) -> ModelCalibrationPreset:
        """按 Live2D 模型名保存或覆盖一条模型适配预设。"""
        model_name = (req.model_name or "").strip() or self._resolve_active_model_name()
        model_id = (req.model_id or "").strip() or self._resolve_active_model_id()
        cal = req.calibration or self.get_vts_calibration().calibration
        preset = ModelCalibrationPreset(
            id=f"mcal_{uuid4().hex[:8]}",
            name=req.name.strip(),
            model_name=model_name,
            model_id=model_id,
            calibration=cal.model_copy(update={"model_id": model_id}),
            updated_at=datetime.now(UTC).isoformat(),
        )
        return self.store.save_calibration_preset(preset)

    async def apply_vts_calibration_preset(self, preset_id: str) -> CalibrationStateResponse:
        """一键应用指定模型适配预设到当前模型校准，热更新 mapper 并即时推流 VTS 预览帧。"""
        preset = self.store.get_calibration_preset(preset_id)
        if preset is None:
            raise KeyError(f"模型适配预设不存在: {preset_id}")
        target_model_id = self._resolve_active_model_id()
        applied_cal = preset.calibration.model_copy(update={"model_id": target_model_id})
        return await self.update_vts_calibration(applied_cal, apply_neutral_preview=True)

    def delete_vts_calibration_preset(self, preset_id: str) -> bool:
        return self.store.delete_calibration_preset(preset_id)

    async def reset_vts_calibration(self) -> CalibrationStateResponse:
        async with self._vts_lock:
            target_model_id = self._resolve_active_model_id()
            reset_cal = self.store.reset_calibration(target_model_id)
            self._active_calibration = reset_cal
            if self._vts_mapper is not None:
                set_cal = getattr(self._vts_mapper, "set_calibration", None)
                if callable(set_cal):
                    set_cal(reset_cal)
            if self._vts_status.connected and self._playback.state not in ("playing", "countdown"):
                await self._inject_motion_frame(MotionFrame.neutral())
            return self.get_vts_calibration()

    async def refresh_vts_capabilities(self) -> VTSModelCapabilities:
        async with self._vts_lock:
            if self._vts_client is not None and self._vts_status.connected:
                await self._refresh_vts_capabilities_unlocked()
                self._vts_status = self._vts_status.model_copy(
                    update={"model_info": self._vts_capabilities.model_info}
                )
                await self.hub.broadcast("vts_status", self._vts_status.model_dump(mode="json"))
            return self.get_vts_capabilities()

    async def _disconnect_vts_unlocked(self) -> None:
        if self._vts_streamer is not None:
            stop_fn = getattr(self._vts_streamer, "stop", None)
            if callable(stop_fn):
                try:
                    sig = inspect.signature(stop_fn)
                    res = stop_fn(smooth_reset=False) if "smooth_reset" in sig.parameters else stop_fn()
                    if inspect.isawaitable(res):
                        await res
                except Exception:
                    pass
            self._vts_streamer = None
        if self._vts_client is not None:
            close_fn = getattr(self._vts_client, "disconnect", None) or getattr(self._vts_client, "close", None)
            if callable(close_fn):
                try:
                    res = close_fn()
                    if inspect.isawaitable(res):
                        await res
                except Exception:
                    pass
            self._vts_client = None
        self._vts_mapper = None

    async def disconnect_vts(self) -> VTSConnectionStatus:
        async with self._vts_lock:
            await self._disconnect_vts_unlocked()
            self._vts_status = self._vts_status.model_copy(
                update={
                    "connected": False,
                    "authenticated": False,
                    "last_error": None,
                }
            )
            await self.hub.broadcast("vts_status", self._vts_status.model_dump(mode="json"))
            return self.get_vts_status()

    async def set_vts_mode(self, mode: VTSDriverMode) -> VTSConnectionStatus:
        async with self._vts_lock:
            self._vts_status = self._vts_status.model_copy(update={"driver_mode": mode})
            self.settings = self.settings.model_copy(update={"vts_default_mode": mode})
            self._persist_runtime_config()
            if self._vts_mapper is not None:
                switch_mode = getattr(self._vts_mapper, "switch_mode", None)
                set_mode = getattr(self._vts_mapper, "set_mode", None)
                if callable(switch_mode):
                    res = switch_mode(mode, client=self._vts_client if self._vts_status.connected else None)
                    if inspect.isawaitable(res):
                        await res
                elif callable(set_mode):
                    set_mode(mode)
                elif hasattr(self._vts_mapper, "mode"):
                    self._vts_mapper.mode = mode
            await self.hub.broadcast("vts_status", self._vts_status.model_dump(mode="json"))
            return self.get_vts_status()

    async def register_enhanced_parameters(self) -> dict[str, Any]:
        """在 VTS 中幂等注册独立九轴 + VBridger 全部自定义参数并返回绑定核对清单。"""
        async with self._vts_lock:
            registered_now: list[str] = []
            errors: list[str] = []

            if self._vts_client is not None and self._vts_status.connected:
                # 优先使用 DualModeParameterMapper 的注册方法
                mapper_reg = (
                    getattr(self._vts_mapper, "ensure_enhanced_parameters", None)
                    or getattr(self._vts_mapper, "register_enhanced_parameters", None)
                    if self._vts_mapper is not None
                    else None
                )
                if callable(mapper_reg):
                    try:
                        res = mapper_reg(self._vts_client)
                        if inspect.isawaitable(res):
                            res = await res
                        await self._refresh_vts_capabilities_unlocked()
                        if isinstance(res, list) and all(isinstance(x, ParameterBindingCheckItem) for x in res):
                            return {
                                "connected": True,
                                "driver_mode": self._vts_status.driver_mode.value,
                                "registered_count": sum(1 for item in res if item.registered),
                                "total_count": len(res),
                                "checklist": [item.model_dump(mode="json") for item in res],
                                "errors": errors,
                            }
                    except Exception as exc:
                        errors.append(str(exc))

                # 兜底：逐个调用 VTSClient 的 create_custom_parameter / create_parameter
                create_fn = (
                    getattr(self._vts_client, "create_custom_parameter", None)
                    or getattr(self._vts_client, "create_parameter", None)
                    or getattr(self._vts_client, "register_custom_parameter", None)
                )
                existing_names = {p.name for p in self._vts_capabilities.custom_parameters}
                if callable(create_fn):
                    for spec in ENHANCED_CUSTOM_PARAMETERS:
                        if spec.name in existing_names:
                            self._registered_custom_params.add(spec.name)
                            continue
                        try:
                            sig = inspect.signature(create_fn)
                            if "spec" in sig.parameters:
                                r = create_fn(spec=spec)
                            else:
                                r = create_fn(
                                    parameter_name=spec.name,
                                    explanation=spec.explanation,
                                    min_value=spec.min,
                                    max_value=spec.max,
                                    default_value=spec.default_value,
                                )
                            if inspect.isawaitable(r):
                                await r
                            self._registered_custom_params.add(spec.name)
                            registered_now.append(spec.name)
                        except Exception as exc:
                            errors.append(f"{spec.name}: {exc}")
                    await self._refresh_vts_capabilities_unlocked()

            checklist = self.get_binding_checklist()
            return {
                "connected": self._vts_status.connected,
                "driver_mode": self._vts_status.driver_mode.value,
                "registered_now": registered_now,
                "registered_count": sum(1 for item in checklist if item.registered),
                "total_count": len(checklist),
                "checklist": [item.model_dump(mode="json") for item in checklist],
                "errors": errors,
            }

    async def _inject_motion_frame(
        self, frame: MotionFrame, *, fire_and_forget: bool = False
    ) -> bool:
        """将单帧 MotionFrame 映射并推流至 VTS（未连接时安全返回 False，带超时保护防卡死）。"""
        self._last_sent_frame = frame
        if not self._vts_status.connected or self._vts_client is None:
            return False

        # 高频 60fps 播放循环优先无阻塞发帧（wait_response=False）并受 0.15s 超时保护，避免卡死 pause 锁
        if fire_and_forget:
            values: list[Any]
            if self._vts_mapper is not None:
                map_fn = getattr(self._vts_mapper, "map_frame", None)
                values = map_fn(frame) if callable(map_fn) else self._fallback_map_frame(frame)
            else:
                values = self._fallback_map_frame(frame)

            inject_fn = getattr(self._vts_client, "inject_parameters", None) or getattr(
                self._vts_client, "inject_parameter_data", None
            )
            if callable(inject_fn):
                try:
                    sig = inspect.signature(inject_fn)
                    if "wait_response" in sig.parameters:
                        res = inject_fn(values, wait_response=False)
                    else:
                        res = inject_fn(values)
                    if inspect.isawaitable(res):
                        await asyncio.wait_for(res, timeout=0.15)
                    return True
                except Exception as exc:
                    logger.warning("VTS 高频推流帧异常/超时（已容错忽略）: %s", exc)
                    return False

        # 优先通过 streamer 单帧接口
        if self._vts_streamer is not None:
            inject_frame = getattr(self._vts_streamer, "send_frame", None) or getattr(
                self._vts_streamer, "inject_frame", None
            )
            if callable(inject_frame):
                try:
                    res = inject_frame(frame)
                    if inspect.isawaitable(res):
                        await asyncio.wait_for(res, timeout=0.25)
                    return True
                except Exception as exc:
                    logger.warning("VTS streamer 单帧注入异常/超时（已容错忽略）: %s", exc)
                    return False

        # 其次通过 mapper + client.inject_parameter_data
        values_sync: list[Any]
        if self._vts_mapper is not None:
            map_fn = getattr(self._vts_mapper, "map_frame", None)
            values_sync = map_fn(frame) if callable(map_fn) else self._fallback_map_frame(frame)
        else:
            values_sync = self._fallback_map_frame(frame)

        inject_fn = getattr(self._vts_client, "inject_parameter_data", None) or getattr(
            self._vts_client, "inject_parameters", None
        )
        if callable(inject_fn):
            try:
                res = inject_fn(values_sync)
                if inspect.isawaitable(res):
                    await asyncio.wait_for(res, timeout=0.25)
                return True
            except Exception as exc:
                logger.warning("VTS 参数注入异常/超时（已容错忽略）: %s", exc)
                return False
        return False

    def _fallback_map_frame(self, frame: MotionFrame) -> list[dict[str, Any]]:
        """轻量标准/增强参数映射（当 VTS mapper 尚未加载时使用）。"""
        items: list[dict[str, Any]] = [
            {"id": "FaceAngleX", "value": frame.head_x * 30.0, "weight": 1.0},
            {"id": "FaceAngleY", "value": frame.head_y * 30.0, "weight": 1.0},
            {"id": "FaceAngleZ", "value": frame.head_z * 30.0, "weight": 1.0},
            {"id": "FacePositionX", "value": frame.pos_x * 10.0, "weight": 1.0},
            {"id": "FacePositionY", "value": frame.pos_y * 10.0, "weight": 1.0},
            {"id": "FacePositionZ", "value": frame.pos_z * 10.0, "weight": 1.0},
            {"id": "MouthOpen", "value": frame.mouth_open, "weight": 1.0},
            {"id": "MouthSmile", "value": frame.mouth_smile, "weight": 1.0},
            {"id": "EyeOpenLeft", "value": frame.eye_open_left, "weight": 1.0},
            {"id": "EyeOpenRight", "value": frame.eye_open_right, "weight": 1.0},
            {"id": "EyeLeftX", "value": frame.eye_left_x, "weight": 1.0},
            {"id": "EyeLeftY", "value": frame.eye_left_y, "weight": 1.0},
            {"id": "EyeRightX", "value": frame.eye_right_x, "weight": 1.0},
            {"id": "EyeRightY", "value": frame.eye_right_y, "weight": 1.0},
            {"id": "Brows", "value": frame.brows, "weight": 1.0},
            {"id": "BrowLeftY", "value": frame.brow_left_y, "weight": 1.0},
            {"id": "BrowRightY", "value": frame.brow_right_y, "weight": 1.0},
            {"id": "FaceAngry", "value": frame.face_angry, "weight": 1.0},
        ]
        if self._vts_status.driver_mode == VTSDriverMode.ENHANCED:
            items.extend(
                [
                    {"id": "SimBodyAngleX", "value": frame.body_x * 10.0, "weight": 1.0},
                    {"id": "SimBodyAngleY", "value": frame.body_y * 10.0, "weight": 1.0},
                    {"id": "SimBodyAngleZ", "value": frame.body_z * 10.0, "weight": 1.0},
                    {"id": "SimBreath", "value": frame.breath, "weight": 1.0},
                    {"id": "SimJawOpen", "value": frame.jaw_open, "weight": 1.0},
                    {"id": "SimMouthFunnel", "value": frame.mouth_funnel, "weight": 1.0},
                    {"id": "SimMouthPucker", "value": frame.mouth_pucker, "weight": 1.0},
                    {"id": "SimMouthShrug", "value": frame.mouth_shrug, "weight": 1.0},
                    {"id": "SimMouthStretch", "value": frame.mouth_stretch, "weight": 1.0},
                    {"id": "SimMouthPress", "value": frame.mouth_press, "weight": 1.0},
                    {"id": "SimCheekPuff", "value": frame.cheek_puff, "weight": 1.0},
                    {"id": "SimBrowForm", "value": frame.brow_form, "weight": 1.0},
                ]
            )
        return items

    def _resolve_expression_file(self, expression_name: str) -> str | None:
        """将展示名或省略 `.exp3.json` 的表情名解析为当前 VTS 模型真实存在的 `file`。"""
        raw = expression_name.strip()
        if not raw:
            return None
        available = self._vts_capabilities.expressions
        if not available:
            return raw
        raw_lower = raw.lower()
        with_ext = raw_lower if raw_lower.endswith(".exp3.json") else f"{raw_lower}.exp3.json"
        for expr in available:
            f_lower = expr.file.lower()
            n_lower = expr.name.lower()
            stem_lower = f_lower[:-10] if f_lower.endswith(".exp3.json") else f_lower
            if raw_lower in (f_lower, n_lower, stem_lower) or with_ext == f_lower:
                return expr.file
        return None

    async def trigger_expression(
        self,
        expression_file: str,
        active: bool = True,
        fade_time: float = 0.25,
        *,
        from_playback: bool = False,
    ) -> bool:
        """向 VTS 安全触发 `.exp3.json` 表情切换（自动解析、保护锁拦截与异常容错防 651 崩溃）。"""
        if not self._vts_status.connected or self._vts_client is None:
            return False

        resolved = self._resolve_expression_file(expression_file)
        if resolved is None:
            logger.warning(
                "跳过不存在于当前 VTS 模型的表情触发: %r（避免 VTS error 651）",
                expression_file,
            )
            return False

        if from_playback:
            protected = {p.lower() for p in self._active_calibration.protected_expressions}
            if resolved.lower() in protected or expression_file.strip().lower() in protected:
                logger.info("表情 %r 处于换装/常驻保护锁中，播放循环已跳过触发", resolved)
                return False

        fn = getattr(self._vts_client, "activate_expression", None) or getattr(
            self._vts_client, "set_expression_state", None
        )
        if not callable(fn):
            return False
        try:
            res = fn(expression_file=resolved, active=active, fade_time=fade_time)
            if inspect.isawaitable(res):
                await res
            if active:
                self._active_expressions.add(resolved)
            else:
                self._active_expressions.discard(resolved)
            return True
        except Exception as exc:
            logger.warning("VTS 表情触发失败（已容错忽略，不中断播放）[%s]: %s", resolved, exc)
            return False

    async def trigger_hotkey(
        self,
        hotkey_id: str,
        *,
        from_playback: bool = False,
    ) -> bool:
        """向 VTS 安全触发模型热键（含保护锁拦截与异常容错）。"""
        if not self._vts_status.connected or self._vts_client is None:
            return False

        target_id = hotkey_id.strip()
        if not target_id:
            return False

        available_hks = self._vts_capabilities.hotkeys
        if available_hks and not any(hk.hotkey_id == target_id for hk in available_hks):
            logger.warning("跳过不存在于当前 VTS 模型的热键触发: %r", target_id)
            return False

        if from_playback:
            protected_hks = {h.lower() for h in self._active_calibration.protected_hotkeys}
            if target_id.lower() in protected_hks:
                logger.info("热键 %r 处于换装/配饰保护锁中，播放循环已跳过触发", target_id)
                return False

        fn = getattr(self._vts_client, "trigger_hotkey", None)
        if not callable(fn):
            return False
        try:
            res = fn(hotkey_id=target_id)
            if inspect.isawaitable(res):
                await res
            return True
        except Exception as exc:
            logger.warning("VTS 热键触发失败（已容错忽略，不中断播放）[%s]: %s", target_id, exc)
            return False

    async def send_test_pulse(
        self,
        pulse_type: Literal["nod", "blink", "lipsync", "smile", "body_sway"],
        duration_sec: float = 1.2,
    ) -> VTSTestPulseResponse:
        """生成并发送单项测试脉冲（点头/眨眼/口型/微笑/独立身体晃动）。"""
        fps = self.settings.fps
        num_frames = max(12, int(round(duration_sec * fps)))
        sent_to_vts = self._vts_status.connected and self._vts_client is not None
        frames_sent = 0
        start_wall = time.perf_counter()

        for i in range(num_frames):
            u = i / max(1, num_frames - 1)
            # 平滑包络（首尾自然归零）
            env = math.sin(math.pi * u)
            frame = MotionFrame.neutral(time=i / fps)

            if pulse_type == "nod":
                pitch = -0.58 * math.sin(2.0 * math.pi * u) * env
                frame = frame.model_copy(
                    update={
                        "head_y": max(-1.0, min(1.0, pitch)),
                        "body_y": max(-1.0, min(1.0, pitch * 0.35)),
                        "eye_left_y": max(-1.0, min(1.0, -pitch * 0.45)),
                        "eye_right_y": max(-1.0, min(1.0, -pitch * 0.45)),
                    }
                )
            elif pulse_type == "blink":
                # 快闭慢睁非对称眨眼
                if u < 0.25:
                    openness = 1.0 - (u / 0.25) ** 2
                elif u < 0.72:
                    openness = ((u - 0.25) / 0.47) ** 0.65
                else:
                    openness = 1.0
                openness = max(0.0, min(1.0, openness))
                frame = frame.model_copy(
                    update={
                        "eye_open_left": openness,
                        "eye_open_right": max(0.0, min(1.0, openness * 0.98 + 0.02)),
                    }
                )
            elif pulse_type == "lipsync":
                open_val = max(0.0, min(1.0, abs(math.sin(3.0 * math.pi * u)) * env * 0.9))
                funnel = max(0.0, min(1.0, max(0.0, math.sin(2.0 * math.pi * u)) * 0.75))
                stretch = max(0.0, min(1.0, max(0.0, -math.sin(2.0 * math.pi * u)) * 0.7))
                frame = frame.model_copy(
                    update={
                        "mouth_open": open_val,
                        "jaw_open": open_val * 0.92,
                        "mouth_funnel": funnel,
                        "mouth_stretch": stretch,
                        "voice_volume": open_val,
                    }
                )
            elif pulse_type == "smile":
                smile = max(0.0, min(1.0, 0.5 + 0.48 * env))
                eye_cap = max(0.35, 1.0 - 0.32 * env)
                frame = frame.model_copy(
                    update={
                        "mouth_smile": smile,
                        "mouth_open": 0.22 * env,
                        "mouth_shrug": 0.4 * env,
                        "eye_open_left": eye_cap,
                        "eye_open_right": eye_cap,
                        "brow_form": 0.65 * env,
                        "brows": 0.5 + 0.22 * env,
                        "brow_left_y": 0.5 + 0.22 * env,
                        "brow_right_y": 0.5 + 0.22 * env,
                    }
                )
            elif pulse_type == "body_sway":
                sway = math.sin(2.0 * math.pi * u) * env
                lagged = math.sin(2.0 * math.pi * max(0.0, u - 0.08)) * env
                frame = frame.model_copy(
                    update={
                        "body_z": max(-1.0, min(1.0, sway * 0.85)),
                        "body_x": max(-1.0, min(1.0, lagged * 0.55)),
                        "head_z": max(-1.0, min(1.0, -sway * 0.32)),
                        "pos_x": max(-1.0, min(1.0, sway * 0.4)),
                        "breath": max(0.0, min(1.0, 0.5 + 0.35 * env)),
                    }
                )

            if sent_to_vts:
                await self._inject_motion_frame(frame)
                target_wall = start_wall + (i + 1) / fps
                delay = target_wall - time.perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)
            frames_sent += 1

        if sent_to_vts:
            await self._inject_motion_frame(MotionFrame.neutral())

        labels = {
            "nod": "点头测试",
            "blink": "非对称眨眼测试",
            "lipsync": "口型张合测试",
            "smile": "微笑笑眼测试",
            "body_sway": "独立九轴身体律动测试",
        }
        status_note = "已实时推流至 VTS" if sent_to_vts else "当前未连接 VTS（已完成本地脉冲校验）"
        return VTSTestPulseResponse(
            pulse_type=pulse_type,
            duration_sec=duration_sec,
            frames_sent=frames_sent,
            sent_to_vts=sent_to_vts,
            message=f"{labels[pulse_type]}完成：{status_note}",
        )

    # ------------------------------------------------------------------
    # 异步音频分析与台本对齐任务
    # ------------------------------------------------------------------

    def get_job(self, job_id: str) -> JobProgress | None:
        return self._jobs.get(job_id)

    def get_project_active_job(self, project_id: str) -> JobProgress | None:
        job_id = self._project_latest_job.get(project_id)
        if not job_id:
            return None
        return self._jobs.get(job_id)

    async def _update_job(
        self,
        job_id: str,
        *,
        stage: str | None = None,
        status: JobStatus | None = None,
        progress: float | None = None,
        message: str | None = None,
        error: str | None = None,
    ) -> JobProgress:
        job = self._jobs[job_id]
        updates: dict[str, Any] = {"updated_at": datetime.now(UTC)}
        if stage is not None:
            updates["stage"] = stage
        if status is not None:
            updates["status"] = status
        if progress is not None:
            updates["progress"] = max(0.0, min(1.0, progress))
        if message is not None:
            updates["message"] = message
        if error is not None:
            updates["error"] = error
        updated = job.model_copy(update=updates)
        self._jobs[job_id] = updated
        await self.hub.broadcast("job_progress", updated.model_dump(mode="json"))
        return updated

    async def start_analyze_job(
        self,
        project_id: str,
        *,
        mode: AudioMode | None = None,
        separate_vocals: bool | None = None,
        script_text: str | None = None,
    ) -> JobProgress:
        meta = self.store.get_project_meta(project_id)
        if meta is None:
            raise KeyError(f"工程不存在: {project_id}")
        audio_path = self.store.get_audio_path(project_id)
        if audio_path is None:
            raise ValueError("请先上传音频文件后再执行分析")

        # 同步保存参数变更到工程元数据
        resolved_mode = mode or meta.mode
        resolved_separate = separate_vocals if separate_vocals is not None else meta.separate_vocals
        resolved_script = script_text if script_text is not None else meta.script_text
        self.store.update_project_meta(
            project_id,
            mode=resolved_mode,
            separate_vocals=resolved_separate,
            script_text=resolved_script,
        )

        job = JobProgress(
            project_id=project_id,
            stage="queued",
            status=JobStatus.PENDING,
            progress=0.02,
            message="任务已入队，准备预处理音频...",
        )
        self._jobs[job.job_id] = job
        self._project_latest_job[project_id] = job.job_id
        await self.hub.broadcast("job_progress", job.model_dump(mode="json"))

        task = asyncio.create_task(
            self._run_analyze_job(
                job.job_id,
                project_id,
                audio_path,
                resolved_mode,
                resolved_separate,
                resolved_script,
            )
        )
        self._job_tasks[job.job_id] = task
        return job

    async def _run_analyze_job(
        self,
        job_id: str,
        project_id: str,
        audio_path: Path,
        mode: AudioMode,
        separate_vocals: bool,
        script_text: str,
    ) -> None:
        loop = asyncio.get_running_loop()

        def sync_progress(stage: str, progress: float, message: str) -> None:
            asyncio.run_coroutine_threadsafe(
                self._update_job(
                    job_id,
                    stage=stage,
                    status=JobStatus.RUNNING,
                    progress=progress,
                    message=message,
                ),
                loop,
            )

        try:
            await self._update_job(
                job_id,
                stage="decode",
                status=JobStatus.RUNNING,
                progress=0.1,
                message="正在标准化解码音频并提取多分辨率波形...",
            )

            AudioPipeline = _try_import_attr("live2d_director.audio.pipeline", "AudioPipeline")
            if AudioPipeline is not None:
                analysis = await asyncio.to_thread(
                    self._invoke_audio_pipeline,
                    AudioPipeline,
                    audio_path,
                    script_text,
                    mode,
                    separate_vocals,
                    sync_progress,
                )
            else:
                analysis = await asyncio.to_thread(
                    self._fallback_analyze_audio,
                    audio_path,
                    script_text,
                    mode,
                    separate_vocals,
                    sync_progress,
                )

            await self._update_job(
                job_id,
                stage="save",
                status=JobStatus.RUNNING,
                progress=0.92,
                message="正在写入分析缓存并初始化表演轨迹...",
            )
            self.store.save_analysis(project_id, analysis)

            # 如果尚未有剧本，自动生成一版纯本地基线剧本 + 轨迹，做到“分析完立即可播”
            if self.store.load_script(project_id) is None:
                await self.generate_script(project_id, mode="local")

            has_manual_script = bool(script_text.strip())
            word_count = len(analysis.words)
            if word_count == 0:
                done_msg = f"纯声学分析完成（时长 {analysis.duration:.2f}s，已启用纯声学口型与九轴驱动）"
            elif has_manual_script:
                done_msg = f"音频分析与台本对齐完成（时长 {analysis.duration:.2f}s，对齐 {word_count} 词）"
            else:
                done_msg = f"音频分析完成（时长 {analysis.duration:.2f}s，ASR 自动识别 {word_count} 词）"

            await self._update_job(
                job_id,
                stage="completed",
                status=JobStatus.COMPLETED,
                progress=1.0,
                message=done_msg,
            )
        except asyncio.CancelledError:
            await self._update_job(
                job_id,
                stage="cancelled",
                status=JobStatus.CANCELLED,
                message="分析任务已取消",
            )
            raise
        except Exception as exc:
            await self._update_job(
                job_id,
                stage="failed",
                status=JobStatus.FAILED,
                message="音频分析失败",
                error=str(exc),
            )
        finally:
            self._job_tasks.pop(job_id, None)

    def _invoke_audio_pipeline(
        self,
        pipeline_cls: type[Any],
        audio_path: Path,
        script_text: str,
        mode: AudioMode,
        separate_vocals: bool,
        progress_cb: Any,
    ) -> AudioAnalysisResult:
        sig = inspect.signature(pipeline_cls.__init__)
        init_kwargs: dict[str, Any] = {}
        if "settings" in sig.parameters:
            init_kwargs["settings"] = self.settings
        elif "cache_dir" in sig.parameters:
            init_kwargs["cache_dir"] = self.settings.cache_dir
        if "use_asr" in sig.parameters:
            init_kwargs["use_asr"] = self._use_asr
        if "hardware_profile" in sig.parameters and self._hardware_profile_raw is not None:
            init_kwargs["hardware_profile"] = self._hardware_profile_raw
        pipeline = pipeline_cls(**init_kwargs)

        analyze_fn = pipeline.analyze
        a_sig = inspect.signature(analyze_fn)
        call_kwargs: dict[str, Any] = {}
        if "audio_path" in a_sig.parameters:
            call_kwargs["audio_path"] = audio_path
        if "script_text" in a_sig.parameters:
            call_kwargs["script_text"] = script_text
        if "mode" in a_sig.parameters:
            call_kwargs["mode"] = mode
        if "separate_vocals" in a_sig.parameters:
            call_kwargs["separate_vocals"] = separate_vocals
        if "progress_callback" in a_sig.parameters:
            call_kwargs["progress_callback"] = progress_cb
        result = analyze_fn(**call_kwargs)
        if isinstance(result, AudioAnalysisResult):
            return result
        return AudioAnalysisResult.model_validate(result)

    def _fallback_analyze_audio(
        self,
        audio_path: Path,
        script_text: str,
        mode: AudioMode,
        separate_vocals: bool,
        progress_cb: Any,
    ) -> AudioAnalysisResult:
        """零外部大模型依赖的确定性音频分析回退（用于独立测试或音频引擎并行开发阶段）。"""
        raw_bytes = audio_path.read_bytes()
        audio_sha256 = hashlib.sha256(raw_bytes).hexdigest()

        try:
            samples, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
            if samples.ndim > 1:
                samples = samples.mean(axis=1)
        except Exception:
            sr = 44100
            samples = np.zeros(sr * 2, dtype=np.float32)

        duration = max(0.5, float(len(samples)) / float(sr))
        fps = self.settings.fps
        num_frames = max(1, int(round(duration * fps)))

        # 波形峰值（最多 1200 桶）
        num_buckets = min(1200, max(64, int(duration * 120)))
        edges = np.linspace(0, len(samples), num_buckets + 1, dtype=int)
        mins: list[float] = []
        maxs: list[float] = []
        for idx in range(num_buckets):
            seg = samples[edges[idx] : max(edges[idx] + 1, edges[idx + 1])]
            if len(seg) == 0:
                mins.append(0.0)
                maxs.append(0.0)
            else:
                mins.append(round(float(np.min(seg)), 4))
                maxs.append(round(float(np.max(seg)), 4))

        progress_cb("features", 0.45, "正在提取 60fps 能量包络、基频与元音特征...")

        # 60fps 声学帧特征
        hop = max(1, len(samples) // num_frames)
        rms_raw = np.zeros(num_frames, dtype=np.float64)
        for i in range(num_frames):
            s0 = i * hop
            s1 = min(len(samples), s0 + hop)
            chunk = samples[s0:s1]
            rms_raw[i] = float(np.sqrt(np.mean(chunk * chunk))) if len(chunk) else 0.0

        # 非对称平滑 Attack/Release
        rms_smooth = np.zeros_like(rms_raw)
        attack_a = 1.0 - math.exp(-1.0 / (0.025 * fps))
        release_a = 1.0 - math.exp(-1.0 / (0.090 * fps))
        prev = 0.0
        for i, val in enumerate(rms_raw):
            alpha = attack_a if val > prev else release_a
            prev = prev + alpha * (val - prev)
            rms_smooth[i] = prev

        peak_rms = float(np.max(rms_smooth)) if len(rms_smooth) else 0.0
        rms_norm = (rms_smooth / peak_rms) if peak_rms > 1e-6 else np.zeros(num_frames)
        is_speech = [bool(v > 0.12) for v in rms_norm]
        is_breath = [
            bool((not is_speech[i]) and (i + 8 < num_frames) and is_speech[i + 8] and rms_norm[i] > 0.03)
            for i in range(num_frames)
        ]

        t_arr = np.arange(num_frames, dtype=np.float64) / fps
        f0_norm = [round(float(0.35 + 0.4 * v + 0.1 * math.sin(2.0 * math.pi * 0.4 * t)), 4) if sp else 0.0
                   for v, t, sp in zip(rms_norm, t_arr, is_speech, strict=True)]
        f0_hz = [round(150.0 + 240.0 * fn, 2) if fn > 0 else 0.0 for fn in f0_norm]
        vibrato = [round(float(0.25 * v if mode == AudioMode.SINGING and sp else 0.04 * v), 4)
                   for v, sp in zip(rms_norm, is_speech, strict=True)]
        vowel_open = [round(float(min(1.0, v * 0.95)), 4) for v in rms_norm]
        vowel_spread = [round(float(0.35 * v), 4) for v in rms_norm]
        vowel_round = [round(float(0.25 * v), 4) for v in rms_norm]

        # 节拍与段落
        bpm = 120.0 if mode == AudioMode.SINGING else 96.0
        beat_step = 60.0 / bpm
        beats = [round(i * beat_step, 4) for i in range(int(duration / beat_step) + 1) if i * beat_step <= duration]
        downbeats = beats[::4]
        onset_strength = [round(float(min(1.0, max(0.0, v * 0.8))), 4) for v in rms_norm]

        sections: list[MusicSection] = []
        if duration <= 4.0:
            sections.append(
                MusicSection(
                    section_type=MusicSectionType.CHORUS if mode == AudioMode.SINGING else MusicSectionType.VERSE,
                    start=0.0,
                    end=round(duration, 4),
                    energy_mean=round(float(np.mean(rms_norm)), 4),
                    label="主段",
                )
            )
        else:
            thirds = duration / 3.0
            sections = [
                MusicSection(
                    section_type=MusicSectionType.VERSE,
                    start=0.0,
                    end=round(thirds, 4),
                    energy_mean=round(float(np.mean(rms_norm[: num_frames // 3])), 4),
                    label="主歌 A",
                ),
                MusicSection(
                    section_type=MusicSectionType.CHORUS,
                    start=round(thirds, 4),
                    end=round(thirds * 2.0, 4),
                    energy_mean=round(float(np.mean(rms_norm[num_frames // 3 : 2 * num_frames // 3])), 4),
                    label="副歌",
                ),
                MusicSection(
                    section_type=MusicSectionType.OUTRO,
                    start=round(thirds * 2.0, 4),
                    end=round(duration, 4),
                    energy_mean=round(float(np.mean(rms_norm[2 * num_frames // 3 :])), 4),
                    label="尾声",
                ),
            ]

        progress_cb("align", 0.72, "正在解析台本标签并执行强制时间轴对齐...")

        # 解析内联标签
        inline_tags: list[InlineTag] = []
        clean_parts: list[str] = []
        last_idx = 0
        clean_len = 0
        for match in _INLINE_TAG_RE.finditer(script_text):
            prefix = script_text[last_idx : match.start()]
            clean_parts.append(prefix)
            clean_len += len(prefix)
            inline_tags.append(InlineTag(tag=match.group(1).strip(), char_offset=clean_len))
            last_idx = match.end()
        clean_parts.append(script_text[last_idx:])
        cleaned_script = "".join(clean_parts).strip()

        # 强制均匀/能量对齐词与音素
        tokens = [tok for tok in re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9']+|[ぁ-んァ-ヶー]", cleaned_script) if tok]
        words: list[AlignedWord] = []
        phonemes: list[PhonemeSegment] = []
        if tokens:
            span = max(0.2, duration * 0.9)
            offset_start = duration * 0.05
            step = span / len(tokens)
            cursor_char = 0
            for idx, tok in enumerate(tokens):
                ws = round(offset_start + idx * step, 4)
                we = round(min(duration, ws + step * 0.92), 4)
                pos = cleaned_script.find(tok, cursor_char)
                if pos < 0:
                    pos = cursor_char
                words.append(AlignedWord(text=tok, start=ws, end=we, confidence=0.92, char_offset=pos))
                cursor_char = pos + len(tok)

                lower = tok.lower()
                if lower.startswith(("b", "p", "m")) or tok in {"吧", "把", "不", "怕", "吗", "妈", "们", "美"}:
                    split_t = round(ws + (we - ws) * 0.25, 4)
                    phonemes.append(PhonemeSegment(phoneme=PhonemeType.BILABIAL, start=ws, end=split_t, word=tok))
                    phonemes.append(PhonemeSegment(phoneme=PhonemeType.A, start=split_t, end=we, word=tok))
                elif any(ch in lower for ch in ("i", "y")) or tok in {"你", "一", "里", "喜"}:
                    phonemes.append(PhonemeSegment(phoneme=PhonemeType.I, start=ws, end=we, word=tok))
                elif any(ch in lower for ch in ("u", "w")) or tok in {"我", "无", "不", "如"}:
                    phonemes.append(PhonemeSegment(phoneme=PhonemeType.U, start=ws, end=we, word=tok))
                elif "o" in lower or tok in {"喔", "哦", "多", "说"}:
                    phonemes.append(PhonemeSegment(phoneme=PhonemeType.O, start=ws, end=we, word=tok))
                elif "e" in lower or tok in {"的", "了", "歌", "这"}:
                    phonemes.append(PhonemeSegment(phoneme=PhonemeType.E, start=ws, end=we, word=tok))
                else:
                    phonemes.append(PhonemeSegment(phoneme=PhonemeType.A, start=ws, end=we, word=tok))

            total_chars = max(1, len(cleaned_script))
            for tag in inline_tags:
                ratio = min(1.0, tag.char_offset / total_chars)
                tag.time = round(offset_start + ratio * span, 4)
        else:
            for idx, tag in enumerate(inline_tags):
                tag.time = round(duration * (idx + 0.5) / max(1, len(inline_tags)), 4)

        return AudioAnalysisResult(
            audio_sha256=audio_sha256,
            mode=mode,
            duration=round(duration, 4),
            fps=fps,
            sample_rate=int(sr),
            vocals_separated=separate_vocals,
            waveform=WaveformPeaks(
                sample_rate=int(sr),
                duration=round(duration, 4),
                num_buckets=num_buckets,
                mins=mins,
                maxs=maxs,
            ),
            acoustic=AcousticFrames(
                fps=fps,
                num_frames=num_frames,
                rms=[round(float(v), 5) for v in rms_smooth],
                rms_norm=[round(float(v), 4) for v in rms_norm],
                is_speech=is_speech,
                is_breath=is_breath,
                f0_hz=f0_hz,
                f0_norm=f0_norm,
                vibrato=vibrato,
                vowel_open=vowel_open,
                vowel_spread=vowel_spread,
                vowel_round=vowel_round,
            ),
            beat_grid=BeatGrid(
                bpm=bpm,
                beats=beats,
                downbeats=downbeats,
                onset_strength=onset_strength,
            ),
            sections=sections,
            words=words,
            phonemes=phonemes,
            inline_tags=inline_tags,
            cleaned_script=cleaned_script,
            alignment_method="energy-fallback",
        )

    # ------------------------------------------------------------------
    # 混合导演编排与秒级轨迹重算
    # ------------------------------------------------------------------

    async def generate_script(
        self,
        project_id: str,
        *,
        mode: Literal["local", "llm", "hybrid"] = "local",
        preset: str | None = None,
        user_instruction: str | None = None,
    ) -> ScriptUpdateResponse:
        async with self._get_project_lock(project_id):
            return await self._generate_script_unlocked(
                project_id,
                mode=mode,
                preset=preset,
                user_instruction=user_instruction,
            )

    async def _generate_script_unlocked(
        self,
        project_id: str,
        *,
        mode: Literal["local", "llm", "hybrid"] = "local",
        preset: str | None = None,
        user_instruction: str | None = None,
    ) -> ScriptUpdateResponse:
        meta = self.store.get_project_meta(project_id)
        if meta is None:
            raise KeyError(f"工程不存在: {project_id}")
        analysis = self.store.load_analysis(project_id)
        if analysis is None:
            raise ValueError("请先执行音频分析后再生成导演剧本")

        # 持久化并解析附加导演提示词（未显式传入则读取工程已保存提示词）
        if user_instruction is not None:
            meta = self.store.update_project_meta(project_id, director_instruction=user_instruction)
            resolved_instruction = user_instruction.strip()
        else:
            resolved_instruction = str(getattr(meta, "director_instruction", "") or "").strip()

        existing_script = self.store.load_script(project_id)
        all_presets = self.list_all_presets()
        preset_map = {p.id: p for p in all_presets}
        project_seed = getattr(meta, "default_seed", None)
        if project_seed is None:
            project_seed = secrets.randbelow(899999) + 100000
            self.store.update_project_meta(project_id, default_seed=project_seed)

        if preset and preset in preset_map:
            chosen = preset_map[preset]
            seed_to_use = existing_script.style.seed if existing_script is not None else project_seed
            style = chosen.style.model_copy(
                update={
                    "preset": chosen.base_preset or chosen.style.preset,
                    "seed": seed_to_use,
                }
            )
            if not resolved_instruction and chosen.director_instruction:
                resolved_instruction = chosen.director_instruction
        elif existing_script is not None:
            style = existing_script.style.model_copy(deep=True)
        else:
            if analysis.mode == AudioMode.SINGING:
                default_preset = (
                    "user_tuned_singing"
                    if "user_tuned_singing" in preset_map
                    else (
                        "natural_cover_singing"
                        if "natural_cover_singing" in preset_map
                        else "energetic_singing"
                    )
                )
            else:
                default_preset = "natural_speech"
            style = preset_map[default_preset].style.model_copy(update={"seed": project_seed})

        t0 = time.perf_counter()
        fallback_reason: str | None = None

        protected_exprs = set(self._active_calibration.protected_expressions)
        protected_hks = set(self._active_calibration.protected_hotkeys)

        DirectorService = _try_import_attr("live2d_director.director.service", "DirectorService")
        if DirectorService is not None:
            script, fallback_reason = await self._invoke_director_service(
                DirectorService,
                analysis=analysis,
                mode=mode,
                style=style,
                user_instruction=resolved_instruction,
                protected_expressions=protected_exprs,
                protected_hotkeys=protected_hks,
            )
        else:
            if mode in ("llm", "hybrid") and not self.settings.llm_api_key:
                fallback_reason = "未配置 LLM API Key，已自动使用纯本地导演基线"
            script = self._fallback_direct_script(analysis, style)

        self.store.save_script(project_id, script)
        track = await asyncio.to_thread(self._synthesize_motion, analysis, script)
        self.store.save_motion_track(project_id, track)
        if self._playback.project_id == project_id:
            self._playback_track = track
        recompute_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return ScriptUpdateResponse(
            script=script,
            motion_summary=summarize_motion_track(track),
            recompute_ms=recompute_ms,
            fallback_reason=fallback_reason,
        )

    async def _invoke_director_service(
        self,
        service_cls: type[Any],
        *,
        analysis: AudioAnalysisResult,
        mode: str,
        style: StyleControls,
        user_instruction: str = "",
        protected_expressions: set[str] | None = None,
        protected_hotkeys: set[str] | None = None,
    ) -> tuple[PerformanceScript, str | None]:
        sig = inspect.signature(service_cls.__init__)
        init_kwargs: dict[str, Any] = {}
        if "settings" in sig.parameters:
            init_kwargs["settings"] = self.settings
        service = service_cls(**init_kwargs)
        gen_meta_fn = getattr(service, "generate_script_with_metadata", None)
        if callable(gen_meta_fn):
            gm_sig = inspect.signature(gen_meta_fn)
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in gm_sig.parameters.values()
            )
            gm_kwargs: dict[str, Any] = {
                "mode": mode,
                "capabilities": self._vts_capabilities,
                "style_override": style,
            }
            if "user_instruction" in gm_sig.parameters or has_var_kw:
                gm_kwargs["user_instruction"] = user_instruction
            if "protected_expressions" in gm_sig.parameters or has_var_kw:
                gm_kwargs["protected_expressions"] = protected_expressions or set()
            if "protected_hotkeys" in gm_sig.parameters or has_var_kw:
                gm_kwargs["protected_hotkeys"] = protected_hotkeys or set()
            res = gen_meta_fn(analysis, **gm_kwargs)
            if inspect.isawaitable(res):
                res = await res
            script_obj = getattr(res, "script", res)
            meta_obj = getattr(res, "metadata", None)
            fallback_reason = getattr(meta_obj, "fallback_reason", None)
            script = (
                script_obj
                if isinstance(script_obj, PerformanceScript)
                else PerformanceScript.model_validate(script_obj)
            )
            return script, fallback_reason

        gen_fn = service.generate_script
        g_sig = inspect.signature(gen_fn)
        kwargs: dict[str, Any] = {}
        if "analysis" in g_sig.parameters:
            kwargs["analysis"] = analysis
        if "mode" in g_sig.parameters:
            kwargs["mode"] = mode
        if "capabilities" in g_sig.parameters:
            kwargs["capabilities"] = self._vts_capabilities
        if "vts_capabilities" in g_sig.parameters:
            kwargs["vts_capabilities"] = self._vts_capabilities
        if "style_override" in g_sig.parameters:
            kwargs["style_override"] = style
        elif "style" in g_sig.parameters:
            kwargs["style"] = style
        if "user_instruction" in g_sig.parameters:
            kwargs["user_instruction"] = user_instruction
        if "protected_expressions" in g_sig.parameters:
            kwargs["protected_expressions"] = protected_expressions or set()
        if "protected_hotkeys" in g_sig.parameters:
            kwargs["protected_hotkeys"] = protected_hotkeys or set()

        result = gen_fn(**kwargs)
        if inspect.isawaitable(result):
            result = await result

        fallback_reason = None
        last_meta = getattr(service, "last_metadata", None)
        if last_meta is not None:
            fallback_reason = getattr(last_meta, "fallback_reason", None)
        if isinstance(result, PerformanceScript):
            script = result
        else:
            script = PerformanceScript.model_validate(result)
        return script, fallback_reason

    def _fallback_direct_script(
        self, analysis: AudioAnalysisResult, style: StyleControls
    ) -> PerformanceScript:
        """纯本地规则基线导演回退：解析内联标签、音乐段落与声学能量，输出完整剧本。"""
        rng = random.Random(style.seed)
        randomness = float(getattr(style, "randomness", 0.5))
        duration = max(0.1, analysis.duration)

        emotions: list[EmotionSpan] = []
        gestures: list[GestureEvent] = []
        gaze: list[GazeEvent] = []
        expressions: list[ExpressionEvent] = []

        # 1. 根据音乐段落生成底色情绪区间
        if analysis.sections:
            for sec in analysis.sections:
                if sec.section_type == MusicSectionType.CHORUS:
                    emo = EmotionLabel.EXCITED if analysis.mode == AudioMode.SINGING else EmotionLabel.HAPPY
                    intensity = min(1.0, 0.78 + 0.15 * randomness * rng.random())
                elif sec.section_type == MusicSectionType.PRE_CHORUS:
                    emo = EmotionLabel.TENDER
                    intensity = 0.72
                elif sec.section_type in (MusicSectionType.INTRO, MusicSectionType.OUTRO):
                    emo = EmotionLabel.TENDER if analysis.mode == AudioMode.SINGING else EmotionLabel.NEUTRAL
                    intensity = 0.58
                else:
                    emo = EmotionLabel.HAPPY if sec.energy_mean > 0.45 else EmotionLabel.NEUTRAL
                    intensity = 0.65
                emotions.append(
                    EmotionSpan(
                        start=sec.start,
                        end=sec.end,
                        emotion=emo,
                        intensity=round(intensity, 3),
                        reason=f"段落基调：{sec.label or sec.section_type.value}",
                    )
                )
        else:
            emotions.append(
                EmotionSpan(
                    start=0.0,
                    end=duration,
                    emotion=EmotionLabel.HAPPY if analysis.mode == AudioMode.SINGING else EmotionLabel.NEUTRAL,
                    intensity=0.7,
                    reason="默认基础情绪",
                )
            )

        # 2. 解析内联标签注入精准情绪/动作/表情事件
        avail_exprs = self._vts_capabilities.expressions
        for tag in analysis.inline_tags:
            t_start = max(0.0, min(duration - 0.1, tag.time if tag.time is not None else 0.0))
            t_end = min(duration, t_start + min(2.4, max(0.8, duration * 0.25)))
            key = tag.tag.strip().lower()
            if key in _TAG_TO_EMOTION:
                emotions.append(
                    EmotionSpan(
                        start=round(t_start, 3),
                        end=round(t_end, 3),
                        emotion=_TAG_TO_EMOTION[key],
                        intensity=0.85,
                        reason=f"台本标签 [{tag.tag}]",
                    )
                )
            if key in _TAG_TO_GESTURE:
                gestures.append(
                    GestureEvent(
                        start=round(t_start, 3),
                        end=round(min(duration, t_start + 1.2), 3),
                        intent=_TAG_TO_GESTURE[key],
                        intensity=0.85,
                        note=f"来自 [{tag.tag}]",
                    )
                )
            matched_expr = self._match_expression(key, avail_exprs)
            if matched_expr:
                expressions.append(
                    ExpressionEvent(time=round(t_start, 3), expression=matched_expr, active=True, fade_time=0.25)
                )
                if t_end < duration - 0.15:
                    expressions.append(
                        ExpressionEvent(time=round(t_end, 3), expression=matched_expr, active=False, fade_time=0.35)
                    )

        # 3. 根据节拍/高能段自动补充动作意图与视线
        step = max(1.2, min(3.2, duration / 4.0))
        t_cur = 0.25
        while t_cur < duration - 0.3:
            jitter = (rng.random() - 0.5) * 0.22 * randomness
            ev_start = max(0.0, min(duration - 0.25, t_cur + jitter))
            ev_end = min(duration, ev_start + min(1.4, step * 0.65))
            if analysis.mode == AudioMode.SINGING:
                intent = rng.choice(
                    [GestureIntent.SWAY_GROOVE, GestureIntent.HIGH_NOTE_LIFT, GestureIntent.HEAD_TILT_CURIOUS]
                )
                target = rng.choice([GazeTarget.CAMERA, GazeTarget.UP_RIGHT, GazeTarget.UP_LEFT])
            else:
                intent = rng.choice(
                    [GestureIntent.NOD_EMPHASIS, GestureIntent.HEAD_TILT_CURIOUS, GestureIntent.LEAN_IN]
                )
                target = GazeTarget.CAMERA if rng.random() < 0.72 else rng.choice([GazeTarget.LEFT, GazeTarget.RIGHT])

            gestures.append(
                GestureEvent(
                    start=round(ev_start, 3),
                    end=round(ev_end, 3),
                    intent=intent,
                    intensity=round(0.6 + 0.3 * rng.random(), 3),
                    direction=round((rng.random() - 0.5) * 1.4, 3),
                )
            )
            gaze.append(
                GazeEvent(
                    start=round(ev_start, 3),
                    end=round(ev_end, 3),
                    target=target,
                    strength=round(0.75 + 0.2 * rng.random(), 3),
                )
            )
            t_cur += step

        if not gaze:
            gaze.append(GazeEvent(start=0.0, end=duration, target=GazeTarget.CAMERA, strength=0.9))

        return PerformanceScript(
            mode=analysis.mode,
            duration=analysis.duration,
            source="local",
            summary=f"本地基线编排（{len(emotions)} 情绪段 / {len(gestures)} 动作意图 / {len(expressions)} 表情事件）",
            style=style,
            emotions=sorted(emotions, key=lambda item: item.start),
            gestures=sorted(gestures, key=lambda item: item.start),
            gaze=sorted(gaze, key=lambda item: item.start),
            expressions=sorted(expressions, key=lambda item: item.time),
            hotkeys=[],
        )

    @staticmethod
    def _match_expression(tag_lower: str, expressions: list[VTSExpressionInfo]) -> str | None:
        if not expressions:
            return None
        aliases: dict[str, tuple[str, ...]] = {
            "微笑": ("smile", "happy", "joy", "笑"),
            "开心": ("happy", "smile", "joy", "笑"),
            "害羞": ("shy", "blush", "脸红"),
            "惊讶": ("surprise", "shock", "惊"),
            "生气": ("angry", "mad", "怒"),
            "委屈": ("sad", "cry", "tear", "哭"),
            "wink": ("wink", "blink"),
        }
        keywords = aliases.get(tag_lower, (tag_lower,))
        for expr in expressions:
            haystack = f"{expr.name} {expr.file}".lower()
            if any(kw in haystack for kw in keywords):
                return expr.file
        return None

    async def update_script_and_recompute(
        self, project_id: str, script: PerformanceScript
    ) -> ScriptUpdateResponse:
        async with self._get_project_lock(project_id):
            return await self._update_script_and_recompute_unlocked(project_id, script)

    async def _update_script_and_recompute_unlocked(
        self, project_id: str, script: PerformanceScript
    ) -> ScriptUpdateResponse:
        meta = self.store.get_project_meta(project_id)
        if meta is None:
            raise KeyError(f"工程不存在: {project_id}")
        analysis = self.store.load_analysis(project_id)
        if analysis is None:
            raise ValueError("工程尚未完成音频分析，无法重算 60fps 轨迹")

        t0 = time.perf_counter()
        old_script = self.store.load_script(project_id)
        normalized_script = script.model_copy(
            update={
                "duration": analysis.duration,
                "emotions": sorted(script.emotions, key=lambda item: item.start),
                "gestures": sorted(script.gestures, key=lambda item: item.start),
                "gaze": sorted(script.gaze, key=lambda item: item.start),
                "expressions": sorted(script.expressions, key=lambda item: item.time),
                "hotkeys": sorted(script.hotkeys, key=lambda item: item.time),
            }
        )

        # 纯表情/热键/摘要改动且物理运动输入未变时，走零重算快路径瞬间同步落盘
        motion_unchanged = (
            old_script is not None
            and old_script.mode == normalized_script.mode
            and abs(old_script.duration - normalized_script.duration) < 1e-2
            and old_script.style == normalized_script.style
            and sorted(old_script.emotions, key=lambda item: item.start) == normalized_script.emotions
            and sorted(old_script.gestures, key=lambda item: item.start) == normalized_script.gestures
            and sorted(old_script.gaze, key=lambda item: item.start) == normalized_script.gaze
        )

        self.store.save_script(project_id, normalized_script)

        track: MotionTrack | None = None
        if motion_unchanged:
            existing_track = self.store.load_motion_track(project_id)
            if existing_track is not None and len(existing_track.frames) > 0:
                track = existing_track.model_copy(
                    update={
                        "expression_events": list(normalized_script.expressions),
                        "hotkey_events": list(normalized_script.hotkeys),
                    }
                )
                self.store.save_motion_track(project_id, track)

        if track is None:
            track = await asyncio.to_thread(self._synthesize_motion, analysis, normalized_script)
            self.store.save_motion_track(project_id, track)

        # 若当前播放器正加载该工程，实时刷新内存轨迹
        if self._playback.project_id == project_id:
            self._playback_track = track
        recompute_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return ScriptUpdateResponse(
            script=normalized_script,
            motion_summary=summarize_motion_track(track),
            recompute_ms=recompute_ms,
        )

    async def update_style_and_recompute(
        self, project_id: str, style: StyleControls
    ) -> ScriptUpdateResponse:
        async with self._get_project_lock(project_id):
            script = self.store.load_script(project_id)
            if script is None:
                # 还没有剧本时先自动生成，再覆写 style
                resp = await self._generate_script_unlocked(
                    project_id, mode="local", preset=style.preset
                )
                script = resp.script
            updated = script.model_copy(update={"style": style})
            return await self._update_script_and_recompute_unlocked(project_id, updated)

    def _synthesize_motion(
        self, analysis: AudioAnalysisResult, script: PerformanceScript
    ) -> MotionTrack:
        MotionSynthesizer = _try_import_attr("live2d_director.motion.engine", "MotionSynthesizer")
        if MotionSynthesizer is not None:
            synth = MotionSynthesizer()
            track = synth.synthesize(analysis, script)
            if isinstance(track, MotionTrack):
                return track
            return MotionTrack.model_validate(track)
        return self._fallback_synthesize_motion(analysis, script)

    def _fallback_synthesize_motion(
        self, analysis: AudioAnalysisResult, script: PerformanceScript
    ) -> MotionTrack:
        """确定性轻量仿生轨迹回退（支持全部 StyleControls 与 seed/randomness 调制）。"""
        fps = analysis.fps or self.settings.fps
        n = analysis.acoustic.num_frames or max(1, int(round(analysis.duration * fps)))
        style = script.style
        rng = random.Random(style.seed)
        randomness = float(getattr(style, "randomness", 0.5))

        amp = style.amplitude
        groove = style.groove
        energy = style.energy
        lip_gain = style.lipsync_gain
        phase_a = rng.uniform(0.0, 2.0 * math.pi)
        phase_b = rng.uniform(0.0, 2.0 * math.pi)
        drift_bias = rng.uniform(-0.12, 0.12) * randomness

        # 预生成自然眨眼时刻
        blink_times: list[float] = []
        t_blink = rng.uniform(0.6, 2.2) / max(0.2, style.blink_rate)
        while t_blink < analysis.duration:
            blink_times.append(t_blink)
            t_blink += max(0.7, rng.lognormvariate(math.log(3.2), 0.35) / max(0.2, style.blink_rate))

        frames: list[MotionFrame] = []
        for i in range(n):
            t = i / fps
            rms_v = analysis.acoustic.rms_norm[i] if i < len(analysis.acoustic.rms_norm) else 0.0
            f0_v = analysis.acoustic.f0_norm[i] if i < len(analysis.acoustic.f0_norm) else 0.4
            v_open = analysis.acoustic.vowel_open[i] if i < len(analysis.acoustic.vowel_open) else rms_v

            # 有机多频头部与滞后身体运动
            hx = max(-1.0, min(1.0, (0.28 * math.sin(1.4 * t + phase_a) + drift_bias) * amp))
            hy = max(-1.0, min(1.0, (0.22 * math.sin(2.1 * t + phase_b) + 0.18 * (f0_v - 0.45)) * amp))
            hz = max(-1.0, min(1.0, (0.25 * math.sin(1.1 * t + phase_a * 0.7)) * amp * groove))

            # 头身相位滞后 (~100ms) + 轻微反向平衡
            t_lag = max(0.0, t - 0.11)
            bx = max(-1.0, min(1.0, 0.22 * math.sin(1.4 * t_lag + phase_a) * amp * groove))
            by = max(-1.0, min(1.0, 0.15 * math.sin(2.1 * t_lag + phase_b) * amp))
            bz = max(-1.0, min(1.0, -0.18 * math.sin(1.1 * t_lag + phase_a * 0.7) * amp * groove))

            breath = max(0.0, min(1.0, 0.5 + 0.32 * math.sin(2.0 * math.pi * 0.26 * t)))
            mouth_open = max(0.0, min(1.0, v_open * lip_gain * (1.0 + 0.08 * randomness * math.sin(5.0 * t + phase_b))))
            smile = max(0.0, min(1.0, 0.52 + 0.22 * energy * (0.5 + 0.5 * math.sin(0.5 * t + phase_a))))

            # 非对称眨眼
            eye_l = 1.0
            eye_r = 1.0
            for bt in blink_times:
                dt = t - bt
                if 0.0 <= dt < 0.075:
                    val = 1.0 - (dt / 0.075) ** 2
                    eye_l = min(eye_l, val)
                elif 0.075 <= dt < 0.235:
                    val = ((dt - 0.075) / 0.16) ** 0.7
                    eye_l = min(eye_l, val)
                dt_r = t - (bt + 0.014)
                if 0.0 <= dt_r < 0.075:
                    val = 1.0 - (dt_r / 0.075) ** 2
                    eye_r = min(eye_r, val)
                elif 0.075 <= dt_r < 0.235:
                    val = ((dt_r - 0.075) / 0.16) ** 0.7
                    eye_r = min(eye_r, val)

            # VOR 反向眼神补偿
            vor = -0.35 if analysis.mode == AudioMode.SPEECH else -0.18
            ex = max(-1.0, min(1.0, hx * vor + 0.12 * style.gaze_activity * math.sin(0.9 * t + phase_b)))
            ey = max(-1.0, min(1.0, hy * vor + 0.08 * style.gaze_activity * math.cos(0.7 * t + phase_a)))

            frames.append(
                MotionFrame(
                    time=round(t, 4),
                    head_x=round(hx, 4),
                    head_y=round(hy, 4),
                    head_z=round(hz, 4),
                    body_x=round(bx, 4),
                    body_y=round(by, 4),
                    body_z=round(bz, 4),
                    pos_x=round(bx * 0.6, 4),
                    pos_y=round((breath - 0.5) * 0.25, 4),
                    pos_z=round(0.1 * math.sin(0.8 * t), 4),
                    breath=round(breath, 4),
                    mouth_open=round(mouth_open, 4),
                    mouth_smile=round(smile, 4),
                    voice_volume=round(rms_v, 4),
                    voice_frequency=round(f0_v, 4),
                    jaw_open=round(mouth_open * 0.9, 4),
                    mouth_funnel=round(mouth_open * 0.35, 4),
                    mouth_stretch=round(mouth_open * 0.28, 4),
                    eye_open_left=round(max(0.0, min(1.0, eye_l)), 4),
                    eye_open_right=round(max(0.0, min(1.0, eye_r)), 4),
                    eye_left_x=round(ex, 4),
                    eye_left_y=round(ey, 4),
                    eye_right_x=round(ex, 4),
                    eye_right_y=round(ey, 4),
                    brows=round(max(0.0, min(1.0, 0.5 + 0.18 * (f0_v - 0.4))), 4),
                    brow_left_y=round(max(0.0, min(1.0, 0.5 + 0.18 * (f0_v - 0.4))), 4),
                    brow_right_y=round(max(0.0, min(1.0, 0.5 + 0.16 * (f0_v - 0.4))), 4),
                    brow_form=round(max(-1.0, min(1.0, (smile - 0.5) * 0.9)), 4),
                )
            )

        return MotionTrack(
            fps=fps,
            duration=analysis.duration,
            frames=frames,
            expression_events=list(script.expressions),
            hotkey_events=list(script.hotkeys),
            preset=style.preset,
            seed=style.seed,
        )

    def get_waveform(self, project_id: str, buckets: int | None = None) -> WaveformPeaks:
        analysis = self.store.load_analysis(project_id)
        if analysis is None:
            raise ValueError("工程尚未完成音频分析")
        wf = analysis.waveform
        if buckets is None or buckets <= 0 or buckets >= wf.num_buckets or wf.num_buckets == 0:
            return wf
        edges = np.linspace(0, wf.num_buckets, buckets + 1, dtype=int)
        mins_arr = np.asarray(wf.mins, dtype=np.float64)
        maxs_arr = np.asarray(wf.maxs, dtype=np.float64)
        out_mins: list[float] = []
        out_maxs: list[float] = []
        for idx in range(buckets):
            s0 = edges[idx]
            s1 = max(s0 + 1, edges[idx + 1])
            out_mins.append(round(float(np.min(mins_arr[s0:s1])), 4))
            out_maxs.append(round(float(np.max(maxs_arr[s0:s1])), 4))
        return WaveformPeaks(
            sample_rate=wf.sample_rate,
            duration=wf.duration,
            num_buckets=buckets,
            mins=out_mins,
            maxs=out_maxs,
        )

    def get_preview_curves(
        self,
        project_id: str,
        channels: list[str] | None = None,
        max_points: int = 600,
    ) -> PreviewCurvesResponse:
        track = self.store.load_motion_track(project_id)
        if track is None:
            raise ValueError("工程尚未生成 60fps 动作轨迹")
        valid_fields = set(MotionFrame.model_fields.keys()) - {"time"}
        requested = [ch for ch in (channels or list(DEFAULT_CURVE_CHANNELS)) if ch in valid_fields]
        if not requested:
            requested = list(DEFAULT_CURVE_CHANNELS)

        total = len(track.frames)
        if total == 0:
            return PreviewCurvesResponse(
                fps=track.fps,
                duration=track.duration,
                num_frames=0,
                times=[],
                channels={ch: [] for ch in requested},
            )

        if total <= max_points:
            indices = list(range(total))
        else:
            indices = np.linspace(0, total - 1, max_points, dtype=int).tolist()

        times = [round(track.frames[idx].time, 4) for idx in indices]
        curve_map = {
            ch: [round(float(getattr(track.frames[idx], ch)), 4) for idx in indices]
            for ch in requested
        }
        return PreviewCurvesResponse(
            fps=track.fps,
            duration=track.duration,
            num_frames=total,
            times=times,
            channels=curve_map,
        )

    # ------------------------------------------------------------------
    # 高精度音画同步播放、Scrubbing 实时预览与倒计时录制控制
    # ------------------------------------------------------------------

    def get_playback_state(self) -> PlaybackStateResponse:
        return self._playback.model_copy(deep=True)

    def _commit_playback(self, **updates: Any) -> PlaybackStateResponse:
        """原子递增单调 state_seq 并更新当前播放状态快照。"""
        self._playback_seq += 1
        self._playback = self._playback.model_copy(
            update={**updates, "state_seq": self._playback_seq}
        )
        return self._playback

    async def _reconcile_expressions_at_time(
        self,
        track: MotionTrack,
        sampled_t: float,
        *,
        fade_time_override: float | None = 0.12,
    ) -> None:
        """按时间升序回溯重放 <= sampled_t 的表情事件，以差集精准开关 VTS 表情并预标已消费历史事件。"""
        protected = {p.lower() for p in self._active_calibration.protected_expressions}
        desired_active: dict[str, ExpressionEvent] = {}

        for ev in sorted(
            track.expression_events,
            key=lambda item: (item.time, 1 if item.active else 0),
        ):
            if ev.time > sampled_t:
                break
            resolved = self._resolve_expression_file(ev.expression)
            if resolved is None:
                continue
            if resolved.lower() in protected or ev.expression.strip().lower() in protected:
                continue
            if ev.active:
                desired_active[resolved] = ev
            else:
                desired_active.pop(resolved, None)

        # 预标 <= sampled_t 的历史表情与热键 ID，杜绝从中间起播或 seek 后狂闪历史旧事件
        self._triggered_expr_ids = {ev.id for ev in track.expression_events if ev.time <= sampled_t}
        self._triggered_hotkey_ids = {hk.id for hk in track.hotkey_events if hk.time <= sampled_t}

        if not self._vts_status.connected or self._vts_client is None:
            return

        current_active = set(self._active_expressions)
        desired_keys = set(desired_active.keys())
        to_deactivate = current_active - desired_keys
        to_activate = desired_keys - current_active

        for expr_file in sorted(to_deactivate):
            if expr_file.lower() in protected:
                continue
            await self.trigger_expression(
                expr_file,
                active=False,
                fade_time=fade_time_override if fade_time_override is not None else 0.12,
                from_playback=True,
            )

        for expr_file in sorted(to_activate):
            ev = desired_active[expr_file]
            fade = fade_time_override if fade_time_override is not None else ev.fade_time
            await self.trigger_expression(
                expr_file,
                active=True,
                fade_time=fade,
                from_playback=True,
            )

    async def play(self, req: PlaybackPlayRequest) -> PlaybackStateResponse:
        async with self._playback_lock:
            track = self.store.load_motion_track(req.project_id)
            if track is None:
                raise ValueError("当前工程尚未生成 60fps 动作轨迹，请先完成音频分析或导演编排")
            synced_track = self._sync_track_events_with_script(req.project_id, track=track)
            if synced_track is not None:
                track = synced_track

            await self._cancel_playback_task_unlocked()

            self._playback_track = track

            duration = track.duration
            is_looping = req.is_looping if req.is_looping is not None else self._playback.is_looping
            loop_start = req.loop_start if req.loop_start is not None else self._playback.loop_start
            loop_end = req.loop_end if req.loop_end is not None else (self._playback.loop_end or duration)
            loop_start = max(0.0, min(loop_start, duration))
            loop_end = max(loop_start, min(loop_end, duration))
            if loop_end <= loop_start:
                loop_start = 0.0
                loop_end = duration

            start_t = req.start_time if req.start_time is not None else (loop_start if is_looping else 0.0)
            start_t = max(0.0, min(start_t, duration))
            countdown_sec = (
                req.countdown_seconds
                if req.countdown_seconds is not None
                else (self.settings.countdown_seconds if req.recording_mode else 0.0)
            )
            av_offset = req.av_offset_ms if req.av_offset_ms is not None else self._playback.av_offset_ms
            clock_mode = req.clock_mode or self._playback.clock_mode

            # 起播前先回溯同步 start_t 处的真实 VTS 表情状态并预标已消费历史事件
            sampled_start = max(0.0, start_t + av_offset / 1000.0)
            await self._reconcile_expressions_at_time(track, sampled_start, fade_time_override=0.12)

            self._playback_epoch += 1
            epoch = self._playback_epoch
            self._playback_seq += 1
            self._playback = PlaybackStateResponse(
                state="countdown" if (req.recording_mode and countdown_sec > 0.0) else "playing",
                state_seq=self._playback_seq,
                project_id=req.project_id,
                current_time=round(start_t, 4),
                duration=round(duration, 4),
                is_looping=is_looping,
                loop_start=round(loop_start, 4),
                loop_end=round(loop_end, 4),
                av_offset_ms=av_offset,
                volume=self._playback.volume,
                countdown_seconds=countdown_sec,
                countdown_remaining=round(countdown_sec, 3) if (req.recording_mode and countdown_sec > 0.0) else 0.0,
                recording_mode=req.recording_mode,
                clock_mode=clock_mode,
            )

            self._playback_task = asyncio.create_task(
                self._playback_loop(
                    start_t,
                    epoch=epoch,
                    run_countdown=bool(req.recording_mode and countdown_sec > 0.0),
                )
            )
            await self.hub.broadcast("playback_state", self._playback.model_dump(mode="json"))
            return self.get_playback_state()

    async def pause_playback(self) -> PlaybackStateResponse:
        # 先递增代次，使任何在途循环在进入锁前即刻停止状态修改与广播
        self._playback_epoch += 1
        async with self._playback_lock:
            await self._cancel_playback_task_unlocked()
            next_state = "stopped" if self._playback.state == "stopped" else "paused"
            self._commit_playback(state=next_state, countdown_remaining=0.0)
            await self.hub.broadcast("playback_state", self._playback.model_dump(mode="json"))
            return self.get_playback_state()

    async def resume_playback(self) -> PlaybackStateResponse:
        async with self._playback_lock:
            if self._playback.state == "paused" and self._playback.project_id and self._playback_track is not None:
                await self._cancel_playback_task_unlocked()
                start_t = self._playback.current_time
                sampled_t = max(0.0, start_t + self._playback.av_offset_ms / 1000.0)
                await self._reconcile_expressions_at_time(
                    self._playback_track, sampled_t, fade_time_override=0.12
                )
                self._playback_epoch += 1
                epoch = self._playback_epoch
                self._commit_playback(state="playing", countdown_remaining=0.0)
                self._playback_task = asyncio.create_task(
                    self._playback_loop(start_t, epoch=epoch, run_countdown=False)
                )
                await self.hub.broadcast("playback_state", self._playback.model_dump(mode="json"))
            return self.get_playback_state()

    async def stop_playback(self) -> PlaybackStateResponse:
        self._playback_epoch += 1
        async with self._playback_lock:
            await self._cancel_playback_task_unlocked()
            self._commit_playback(
                state="stopped",
                current_time=0.0,
                countdown_remaining=0.0,
            )
            await self.hub.broadcast("playback_state", self._playback.model_dump(mode="json"))
            await self._smooth_reset_to_neutral()
            return self.get_playback_state()

    async def seek(self, req: PlaybackSeekRequest) -> PlaybackStateResponse:
        async with self._playback_lock:
            project_id = req.project_id or self._playback.project_id
            track = self._playback_track
            if project_id and (track is None or self._playback.project_id != project_id):
                track = self.store.load_motion_track(project_id)
                if track is not None:
                    synced = self._sync_track_events_with_script(project_id, track=track)
                    if synced is not None:
                        track = synced
                self._playback_track = track

            duration = track.duration if track is not None else self._playback.duration
            clamped_t = max(0.0, min(req.time_sec, duration)) if duration > 0 else max(0.0, req.time_sec)
            was_playing = self._playback.state == "playing"

            if was_playing:
                await self._cancel_playback_task_unlocked()

            self._commit_playback(
                project_id=project_id,
                current_time=round(clamped_t, 4),
                duration=round(duration, 4),
            )

            # Scrubbing 单帧实时推流与 VTS 表情状态回溯同步
            sampled_t = max(0.0, clamped_t + self._playback.av_offset_ms / 1000.0)
            if req.preview_vts and track is not None:
                sample_fn = _try_import_attr("live2d_director.sync.player", "sample_track_frame")
                frame = sample_fn(track, sampled_t) if callable(sample_fn) else track.frame_at_time(sampled_t)
                if frame is not None:
                    await self._inject_motion_frame(frame)
                await self._reconcile_expressions_at_time(track, sampled_t, fade_time_override=0.12)
            elif track is not None:
                # 即使未开启单帧推流，仍保持已消费事件集合与目标时刻一致
                self._triggered_expr_ids = {
                    ev.id for ev in track.expression_events if ev.time <= sampled_t
                }
                self._triggered_hotkey_ids = {
                    hk.id for hk in track.hotkey_events if hk.time <= sampled_t
                }

            if was_playing and track is not None:
                if not req.preview_vts:
                    await self._reconcile_expressions_at_time(
                        track, sampled_t, fade_time_override=0.12
                    )
                self._playback_epoch += 1
                epoch = self._playback_epoch
                self._playback_task = asyncio.create_task(
                    self._playback_loop(clamped_t, epoch=epoch, run_countdown=False)
                )

            await self.hub.broadcast("playback_state", self._playback.model_dump(mode="json"))
            return self.get_playback_state()

    async def update_playback_settings(self, req: PlaybackSettingsRequest) -> PlaybackStateResponse:
        async with self._playback_lock:
            updates: dict[str, Any] = {}
            if req.av_offset_ms is not None:
                updates["av_offset_ms"] = req.av_offset_ms
                self.settings = self.settings.model_copy(update={"audio_offset_ms": req.av_offset_ms})
                if self._playback.project_id:
                    try:
                        self.store.update_project_meta(
                            self._playback.project_id, audio_offset_ms=req.av_offset_ms
                        )
                    except KeyError:
                        pass
            if req.volume is not None:
                clamped_vol = max(0.0, min(1.0, float(req.volume)))
                updates["volume"] = clamped_vol
                self._apply_sync_engine_volume(clamped_vol)
            if req.is_looping is not None:
                updates["is_looping"] = req.is_looping
            if req.loop_start is not None:
                updates["loop_start"] = req.loop_start
            if req.loop_end is not None:
                updates["loop_end"] = req.loop_end
            if req.countdown_seconds is not None:
                updates["countdown_seconds"] = req.countdown_seconds
                self.settings = self.settings.model_copy(
                    update={"countdown_seconds": req.countdown_seconds}
                )
            if req.recording_mode is not None:
                updates["recording_mode"] = req.recording_mode
                self._persisted_recording_mode = bool(req.recording_mode)
            if req.clock_mode is not None:
                updates["clock_mode"] = req.clock_mode

            if updates:
                self._commit_playback(**updates)
                self._persist_runtime_config()
                await self.hub.broadcast("playback_state", self._playback.model_dump(mode="json"))
            return self.get_playback_state()

    def _apply_sync_engine_volume(self, volume: float) -> float:
        clamped = max(0.0, min(1.0, float(volume)))
        if self._sync_engine is not None:
            set_vol = getattr(self._sync_engine, "set_volume", None)
            if callable(set_vol):
                try:
                    return float(set_vol(clamped))
                except Exception:
                    pass
        return clamped

    async def set_playback_volume(self, volume: float) -> PlaybackStateResponse:
        async with self._playback_lock:
            applied = self._apply_sync_engine_volume(volume)
            self._commit_playback(volume=round(applied, 4))
            await self.hub.broadcast("playback_state", self._playback.model_dump(mode="json"))
            return self.get_playback_state()

    async def _cancel_playback_task_unlocked(self) -> None:
        self._playback_epoch += 1
        task = self._playback_task
        self._playback_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await asyncio.wait_for(task, timeout=0.5)
            except (asyncio.CancelledError, TimeoutError):
                pass

    async def _smooth_reset_to_neutral(self) -> None:
        """停止推流时在 VTS 已连接状态下执行平滑 ease-out 归位。"""
        if not self._vts_status.connected or self._vts_client is None:
            return
        neutral = MotionFrame.neutral()
        start_frame = self._last_sent_frame
        steps = max(4, int(round(min(0.45, self.settings.reset_duration_sec) * 30)))
        fields = [name for name in MotionFrame.model_fields if name != "time"]
        for i in range(1, steps + 1):
            u = 1.0 - (1.0 - i / steps) ** 2
            blended = {
                name: getattr(start_frame, name) + (getattr(neutral, name) - getattr(start_frame, name)) * u
                for name in fields
            }
            await self._inject_motion_frame(MotionFrame(time=0.0, **blended), fire_and_forget=True)
            await asyncio.sleep(1.0 / 30.0)
        # 关闭所有残留激活表情
        for expr in list(self._active_expressions):
            await self.trigger_expression(expr, active=False, fade_time=0.25)

    async def _playback_loop(
        self,
        start_time: float,
        *,
        epoch: int,
        run_countdown: bool = False,
    ) -> None:
        """单调时钟驱动的 60fps 推流 + 30fps WebSocket 游标广播循环（带 epoch 代次防护防回滚）。"""
        fps = self.settings.fps
        frame_dt = 1.0 / fps
        broadcast_interval = 1.0 / 30.0
        last_broadcast = 0.0

        try:
            # 1. 录制模式预备拍倒计时
            if run_countdown and self._playback.countdown_seconds > 0.0:
                cd_start = time.perf_counter()
                cd_total = self._playback.countdown_seconds
                while epoch == self._playback_epoch:
                    elapsed_cd = time.perf_counter() - cd_start
                    rem = max(0.0, cd_total - elapsed_cd)
                    if epoch != self._playback_epoch:
                        return
                    now = time.perf_counter()
                    if now - last_broadcast >= broadcast_interval:
                        if epoch != self._playback_epoch:
                            return
                        snap = self._commit_playback(state="countdown", countdown_remaining=round(rem, 3))
                        await self.hub.broadcast("playback_state", snap.model_dump(mode="json"))
                        last_broadcast = now
                    else:
                        self._playback = self._playback.model_copy(
                            update={"state": "countdown", "countdown_remaining": round(rem, 3)}
                        )
                    # 倒计时期间保持轻呼吸待机，防止 VTS 1 秒无推流超时
                    if self._vts_status.connected and epoch == self._playback_epoch:
                        idle_breath = 0.5 + 0.15 * math.sin(2.0 * math.pi * 0.25 * elapsed_cd)
                        idle_frame = MotionFrame.neutral().model_copy(update={"breath": idle_breath})
                        await self._inject_motion_frame(idle_frame, fire_and_forget=True)
                    if rem <= 0.0:
                        break
                    await asyncio.sleep(frame_dt)

            if epoch != self._playback_epoch:
                return
            snap_play = self._commit_playback(state="playing", countdown_remaining=0.0)
            await self.hub.broadcast("playback_state", snap_play.model_dump(mode="json"))

            # 2. 60fps 单调时钟主循环（支持首帧 0.45s 平滑 ease-in 与亚帧插值采样）
            sample_fn = _try_import_attr("live2d_director.sync.player", "sample_track_frame")
            blend_fn = _try_import_attr("live2d_director.sync.player", "blend_motion_frames")
            play_origin = time.perf_counter()
            base_time = start_time
            entry_frame = self._last_sent_frame
            ease_in_sec = 0.45
            while epoch == self._playback_epoch:
                track = self._playback_track
                if track is None:
                    break
                now = time.perf_counter()
                elapsed_play = now - play_origin
                cur_t = base_time + elapsed_play
                end_bound = (
                    self._playback.loop_end
                    if (self._playback.is_looping and self._playback.loop_end > self._playback.loop_start)
                    else track.duration
                )

                if cur_t >= end_bound:
                    if self._playback.is_looping and end_bound > self._playback.loop_start:
                        base_time = self._playback.loop_start
                        play_origin = now
                        cur_t = base_time
                        loop_sampled_t = max(0.0, base_time + self._playback.av_offset_ms / 1000.0)
                        await self._reconcile_expressions_at_time(
                            track, loop_sampled_t, fade_time_override=0.12
                        )
                    else:
                        if epoch != self._playback_epoch:
                            return
                        snap_stop = self._commit_playback(
                            state="stopped",
                            current_time=round(track.duration, 4),
                            countdown_remaining=0.0,
                        )
                        await self.hub.broadcast("playback_state", snap_stop.model_dump(mode="json"))
                        await self._smooth_reset_to_neutral()
                        break

                if epoch != self._playback_epoch:
                    return
                sampled_t = max(0.0, cur_t + self._playback.av_offset_ms / 1000.0)
                frame = sample_fn(track, sampled_t) if callable(sample_fn) else track.frame_at_time(sampled_t)
                if frame is not None and self._vts_status.connected:
                    if elapsed_play < ease_in_sec and callable(blend_fn):
                        u = elapsed_play / ease_in_sec
                        alpha = u * u * (3.0 - 2.0 * u)
                        frame = blend_fn(entry_frame, frame, alpha, time_sec=sampled_t)
                    await self._inject_motion_frame(frame, fire_and_forget=True)
                    # 准时触发离散表情与热键事件（内置保护锁拦截与异常容错，绝不中断 60fps 播放循环）
                    for ev in track.expression_events:
                        if epoch != self._playback_epoch:
                            return
                        if ev.id not in self._triggered_expr_ids and ev.time <= sampled_t:
                            self._triggered_expr_ids.add(ev.id)
                            await self.trigger_expression(
                                ev.expression,
                                active=ev.active,
                                fade_time=ev.fade_time,
                                from_playback=True,
                            )
                    for hk in track.hotkey_events:
                        if epoch != self._playback_epoch:
                            return
                        if hk.id not in self._triggered_hotkey_ids and hk.time <= sampled_t:
                            self._triggered_hotkey_ids.add(hk.id)
                            await self.trigger_hotkey(hk.hotkey_id, from_playback=True)

                if epoch != self._playback_epoch:
                    return
                if now - last_broadcast >= broadcast_interval:
                    snap_tick = self._commit_playback(current_time=round(cur_t, 4))
                    await self.hub.broadcast("playback_state", snap_tick.model_dump(mode="json"))
                    last_broadcast = now
                else:
                    self._playback = self._playback.model_copy(
                        update={"current_time": round(cur_t, 4)}
                    )

                next_tick = play_origin + ((cur_t - base_time) + frame_dt)
                sleep_s = next_tick - time.perf_counter()
                await asyncio.sleep(max(0.002, min(frame_dt, sleep_s)))
        except asyncio.CancelledError:
            raise
