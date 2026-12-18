"""API 请求与响应 DTO 定义。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from live2d_director.schemas import (
    AudioMode,
    ModelCalibration,
    ModelCalibrationPreset,
    PerformanceScript,
    StyleControls,
    VTSDriverMode,
)


class HardwareProfileResponse(BaseModel):
    """启动时探测到的本机硬件性能档位与多级兜底策略。"""

    tier: str = "cpu_lite"
    tier_label: str = "纯 CPU 轻量兜底"
    has_cuda: bool = False
    gpu_name: str = ""
    gpu_vram_gb: float = 0.0
    cpu_cores: int = 1
    ram_gb: float = 0.0
    asr_available: bool = False
    demucs_available: bool = False
    sounddevice_available: bool = False
    recommended_whisper_model: str = "tiny"
    recommended_whisper_device: str = "cpu"
    recommended_whisper_compute_type: str = "int8"
    recommended_separator_backend: str = "spectral_center"
    separator_device: str = "cpu"
    fallback_chain_summary: str = ""

    @field_validator("gpu_name", mode="before")
    @classmethod
    def _coerce_gpu_name(cls, v: Any) -> str:
        return "" if v is None else str(v)

    @field_validator("gpu_vram_gb", mode="before")
    @classmethod
    def _coerce_gpu_vram_gb(cls, v: Any) -> float:
        return 0.0 if v is None else float(v)


class HealthResponse(BaseModel):
    """系统健康检查响应。"""

    status: str = "ok"
    version: str = "0.1.0"
    vts_connected: bool = False
    vts_authenticated: bool = False
    driver_mode: VTSDriverMode = VTSDriverMode.STANDARD
    engines: dict[str, bool] = Field(default_factory=dict)
    capabilities: dict[str, bool] = Field(default_factory=dict)
    hardware: HardwareProfileResponse | None = None


class PublicConfigResponse(BaseModel):
    """对外暴露的运行时配置（永不返回明文 API Key）。"""

    vts_ws_url: str
    vts_default_mode: VTSDriverMode
    fps: int
    audio_offset_ms: float
    countdown_seconds: float
    llm_enabled: bool
    llm_base_url: str
    llm_model: str
    llm_timeout_sec: float
    llm_temperature: float
    llm_api_key_configured: bool
    llm_api_key_masked: str = ""
    whisper_model_size: str
    whisper_device: str


class ConfigUpdateRequest(BaseModel):
    """更新本机 VTS / LLM / 同步配置请求体。"""

    vts_ws_url: str | None = Field(default=None, min_length=5)
    vts_default_mode: VTSDriverMode | None = None
    audio_offset_ms: float | None = Field(default=None, ge=-2000.0, le=2000.0)
    countdown_seconds: float | None = Field(default=None, ge=0.0, le=10.0)
    llm_enabled: bool | None = None
    llm_api_key: str | None = None
    clear_llm_api_key: bool = False
    llm_base_url: str | None = None
    llm_model: str | None = None
    llm_timeout_sec: float | None = Field(default=None, ge=5.0, le=600.0)
    llm_temperature: float | None = Field(default=None, ge=0.0, le=2.0)


class LLMTestRequest(BaseModel):
    """测试 OpenAI 兼容 LLM 连通性请求体（支持表单临时覆盖，不传 key 则复用本机已保存密钥）。"""

    llm_base_url: str | None = None
    llm_model: str | None = None
    llm_api_key: str | None = None
    llm_timeout_sec: float | None = Field(default=None, ge=5.0, le=600.0)


class LLMTestResponse(BaseModel):
    """LLM 连通性测试结果（绝不回显 API Key）。"""

    ok: bool
    latency_ms: float = 0.0
    model: str = ""
    base_url: str = ""
    reply_preview: str = ""
    error: str | None = None


class StylePresetInfo(BaseModel):
    """风格预设元数据与默认参数（内置预设 + 用户自定义全局预设）。"""

    id: str
    name: str
    subtitle: str
    description: str
    recommended_mode: AudioMode
    accent_color: str
    style: StyleControls
    is_custom: bool = False
    base_preset: str = ""
    director_instruction: str = ""


class CreateCustomPresetRequest(BaseModel):
    """保存自定义全局预设请求体。"""

    name: str = Field(..., min_length=1, max_length=60)
    description: str = Field(default="", max_length=240)
    recommended_mode: Literal["singing", "speech"] = "singing"
    base_preset: str = Field(default="user_tuned_singing", min_length=1)
    style: StyleControls
    director_instruction: str = ""


class VTSConnectRequest(BaseModel):
    """连接 VTS WebSocket 请求体。"""

    ws_url: str | None = None
    driver_mode: VTSDriverMode | None = None


class VTSModeRequest(BaseModel):
    """切换 VTS 双驱动模式请求体。"""

    mode: VTSDriverMode


class VTSTestPulseRequest(BaseModel):
    """VTS 单项动作/表情测试脉冲请求体。"""

    pulse_type: Literal["nod", "blink", "lipsync", "smile", "body_sway"]
    duration_sec: float = Field(default=1.2, ge=0.3, le=5.0)


class VTSTestPulseResponse(BaseModel):
    """VTS 单项测试脉冲结果。"""

    pulse_type: str
    duration_sec: float
    frames_sent: int
    sent_to_vts: bool
    message: str


class VTSExpressionTriggerRequest(BaseModel):
    """手动测试切换 VTS 表情请求体。"""

    expression_file: str = Field(..., min_length=1)
    active: bool = True
    fade_time: float = Field(default=0.25, ge=0.0, le=2.0)


class VTSHotkeyTriggerRequest(BaseModel):
    """手动触发 VTS 热键请求体。"""

    hotkey_id: str = Field(..., min_length=1)


class CalibrationParameterMeta(BaseModel):
    """前端参数范围校准面板使用的单个参数分组与范围元数据。"""

    param_id: str
    label: str
    group: Literal["mouth", "eyes", "body"]
    group_label: str
    base_min: float
    base_max: float
    default_min: float
    default_max: float
    default_value: float
    step: float = 0.05
    enhanced_only: bool = False


class CalibrationStateResponse(BaseModel):
    """当前模型的校准配置与常用参数范围元数据响应。"""

    model_id: str
    model_name: str
    connected: bool
    calibration: ModelCalibration
    parameters: list[CalibrationParameterMeta]


class CalibrationPreviewRequest(BaseModel):
    """临时将单个或多个联动 VTS 参数设为指定边界值并注入预览的请求体。"""

    param_id: str = Field(..., min_length=1)
    value: float
    extra_values: dict[str, float] = Field(
        default_factory=dict,
        description="同帧联动的附加参数边界值（如左右眼联动同时预览 EyeOpenLeft 与 EyeOpenRight）",
    )


class CalibrationPreviewResponse(BaseModel):
    """单参数/联动参数边界预览响应。"""

    param_id: str
    value: float
    applied_values: dict[str, float] = Field(default_factory=dict)
    sent_to_vts: bool


class CalibrationPresetListResponse(BaseModel):
    """按 Live2D 模型名保存的模型适配预设列表响应。"""

    current_model_name: str
    current_model_id: str
    presets: list[ModelCalibrationPreset] = Field(default_factory=list)


class SaveCalibrationPresetRequest(BaseModel):
    """保存或覆盖基于 Live2D 模型名的适配预设请求体。"""

    name: str = Field(..., min_length=1, max_length=100)
    model_name: str | None = Field(default=None, max_length=120)
    model_id: str | None = None
    calibration: ModelCalibration | None = None


class ConfigBundleImportResponse(BaseModel):
    """导入配置包后的合并统计与最新状态快照。"""

    imported_calibrations: int
    imported_presets: int
    imported_calibration_presets: int = 0
    config: PublicConfigResponse
    calibration: CalibrationStateResponse
    presets: list[StylePresetInfo]
    calibration_presets: list[ModelCalibrationPreset] = Field(default_factory=list)


class CreateProjectRequest(BaseModel):
    """新建工程请求体。"""

    name: str = Field(..., min_length=1, max_length=120)
    mode: AudioMode = AudioMode.SPEECH
    script_text: str = ""
    director_instruction: str = ""
    separate_vocals: bool = False
    driver_mode: VTSDriverMode = VTSDriverMode.STANDARD


class UpdateProjectRequest(BaseModel):
    """更新工程元信息请求体。"""

    name: str | None = Field(default=None, min_length=1, max_length=120)
    mode: AudioMode | None = None
    script_text: str | None = None
    director_instruction: str | None = None
    separate_vocals: bool | None = None
    driver_mode: VTSDriverMode | None = None
    audio_offset_ms: float | None = Field(default=None, ge=-2000.0, le=2000.0)


class AnalyzeProjectRequest(BaseModel):
    """触发异步音频分析与台本对齐请求体。"""

    mode: AudioMode | None = None
    separate_vocals: bool | None = None
    script_text: str | None = None


class DirectProjectRequest(BaseModel):
    """触发本地/LLM 混合导演编排请求体。"""

    mode: Literal["local", "llm", "hybrid"] = "local"
    preset: str | None = None
    user_instruction: str | None = None


class ScriptUpdateResponse(BaseModel):
    """剧本/风格更新并重算轨迹后的响应。"""

    script: PerformanceScript
    motion_summary: dict[str, Any]
    recompute_ms: float
    fallback_reason: str | None = None


class PreviewCurvesResponse(BaseModel):
    """降采样 60fps 关键参数预览曲线响应。"""

    fps: int
    duration: float
    num_frames: int
    times: list[float]
    channels: dict[str, list[float]]


class PlaybackStateResponse(BaseModel):
    """实时同步播放与录制状态。"""

    state: Literal["stopped", "countdown", "playing", "paused"] = "stopped"
    state_seq: int = Field(default=0, ge=0, description="单调递增状态版本号，用于前端丢弃乱序旧帧")
    project_id: str | None = None
    current_time: float = 0.0
    duration: float = 0.0
    is_looping: bool = False
    loop_start: float = 0.0
    loop_end: float = 0.0
    av_offset_ms: float = 0.0
    volume: float = Field(default=1.0, ge=0.0, le=1.0)
    countdown_seconds: float = 3.0
    countdown_remaining: float = 0.0
    recording_mode: bool = False
    clock_mode: Literal["browser", "local_audio"] = "browser"


class PlaybackVolumeRequest(BaseModel):
    """实时调整播放输出音量请求体。"""

    volume: float = Field(..., ge=0.0, le=1.0)


class PlaybackPlayRequest(BaseModel):
    """启动同步播放/倒计时录制请求体。"""

    project_id: str
    start_time: float | None = Field(default=None, ge=0.0)
    is_looping: bool | None = None
    loop_start: float | None = Field(default=None, ge=0.0)
    loop_end: float | None = Field(default=None, ge=0.0)
    recording_mode: bool = False
    countdown_seconds: float | None = Field(default=None, ge=0.0, le=10.0)
    av_offset_ms: float | None = Field(default=None, ge=-2000.0, le=2000.0)
    clock_mode: Literal["browser", "local_audio"] | None = None


class PlaybackSeekRequest(BaseModel):
    """拖动/定位播放游标并实时推流预览请求体。"""

    project_id: str | None = None
    time_sec: float = Field(..., ge=0.0)
    preview_vts: bool = True


class PlaybackSettingsRequest(BaseModel):
    """调整播放循环、延迟补偿与录制参数请求体。"""

    av_offset_ms: float | None = Field(default=None, ge=-2000.0, le=2000.0)
    volume: float | None = Field(default=None, ge=0.0, le=1.0)
    is_looping: bool | None = None
    loop_start: float | None = Field(default=None, ge=0.0)
    loop_end: float | None = Field(default=None, ge=0.0)
    countdown_seconds: float | None = Field(default=None, ge=0.0, le=10.0)
    recording_mode: bool | None = None
    clock_mode: Literal["browser", "local_audio"] | None = None
