"""混合导演编排层（本地基线 + LLM）声明式表演剧本数据契约。"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator

from live2d_director.schemas.audio import AudioMode
from live2d_director.schemas.vts import ModelCalibration, ModelCalibrationPreset


def _short_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:8]}"


class EmotionLabel(StrEnum):
    """导演级分句基础情绪类别。"""

    NEUTRAL = "neutral"
    HAPPY = "happy"
    TENDER = "tender"
    EXCITED = "excited"
    SAD = "sad"
    SURPRISED = "surprised"
    ANGRY = "angry"
    SHY = "shy"
    PLAYFUL = "playful"
    FOCUSED = "focused"


class GestureIntent(StrEnum):
    """面向仿生运动链的高层语义动作意图。"""

    NONE = "none"
    NOD_EMPHASIS = "nod_emphasis"
    HEAD_TILT_CURIOUS = "head_tilt_curious"
    LEAN_IN = "lean_in"
    SWAY_GROOVE = "sway_groove"
    HIGH_NOTE_LIFT = "high_note_lift"
    EYES_CLOSED_SINGING = "eyes_closed_singing"
    BREATH_LIFT = "breath_lift"
    LOOK_AWAY_THINK = "look_away_think"


class GazeTarget(StrEnum):
    """视线焦点目标方位。"""

    CAMERA = "camera"
    UP_LEFT = "up_left"
    UP_RIGHT = "up_right"
    DOWN_LYRICS = "down_lyrics"
    LEFT = "left"
    RIGHT = "right"


class EmotionSpan(BaseModel):
    """时间轴上的分句/段落情绪区间。"""

    id: str = Field(default_factory=lambda: _short_id("emo"))
    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)
    emotion: EmotionLabel = Field(default=EmotionLabel.NEUTRAL)
    intensity: float = Field(default=0.7, ge=0.0, le=1.0)
    reason: str = Field(default="")

    @model_validator(mode="after")
    def validate_interval(self) -> EmotionSpan:
        if self.end < self.start:
            raise ValueError(f"EmotionSpan end ({self.end}) 不能小于 start ({self.start})")
        return self


class GestureEvent(BaseModel):
    """时间轴上的姿态/动作意图事件。"""

    id: str = Field(default_factory=lambda: _short_id("ges"))
    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)
    intent: GestureIntent = Field(default=GestureIntent.NONE)
    intensity: float = Field(default=0.7, ge=0.0, le=1.0)
    direction: float = Field(default=0.0, ge=-1.0, le=1.0, description="动作方向偏好（0 自动）")
    note: str = Field(default="")

    @model_validator(mode="after")
    def validate_interval(self) -> GestureEvent:
        if self.end < self.start:
            raise ValueError(f"GestureEvent end ({self.end}) 不能小于 start ({self.start})")
        return self


class GazeEvent(BaseModel):
    """时间轴上的视线转移事件。"""

    id: str = Field(default_factory=lambda: _short_id("gaz"))
    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)
    target: GazeTarget = Field(default=GazeTarget.CAMERA)
    strength: float = Field(default=0.8, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_interval(self) -> GazeEvent:
        if self.end < self.start:
            raise ValueError(f"GazeEvent end ({self.end}) 不能小于 start ({self.start})")
        return self


class ExpressionEvent(BaseModel):
    """VTS `.exp3.json` 表情（或逻辑表情名）淡入淡出事件。"""

    id: str = Field(default_factory=lambda: _short_id("exp"))
    time: float = Field(..., ge=0.0, description="触发时间戳（秒）")
    expression: str = Field(..., min_length=1, description=".exp3.json 文件名或逻辑表情名")
    active: bool = Field(default=True, description="True 为淡入激活，False 为淡出关闭")
    fade_time: float = Field(default=0.25, ge=0.0, le=2.0, description="VTS 表情渐变时长（秒）")


class HotkeyEvent(BaseModel):
    """VTS 模型热键触发事件。"""

    id: str = Field(default_factory=lambda: _short_id("hk"))
    time: float = Field(..., ge=0.0, description="触发时间戳（秒）")
    hotkey_id: str = Field(..., min_length=1, description="VTS 热键唯一 ID")
    label: str = Field(default="", description="可读热键备注")


class StyleControls(BaseModel):
    """全局表演风格预设与物理动力学调优参数。"""

    preset: str = Field(
        default="natural_speech",
        description="风格预设名称（如 natural_speech / passionate_speech / energetic_singing / ballad_singing）",
    )
    amplitude: float = Field(default=1.0, ge=0.0, le=2.0, description="整体头身动作幅度倍率")
    energy: float = Field(default=0.7, ge=0.0, le=1.5, description="表演活力与微表情张力")
    groove: float = Field(default=0.7, ge=0.0, le=2.0, description="节拍律动与呼吸摇摆强度")
    blink_rate: float = Field(default=1.0, ge=0.2, le=2.5, description="眨眼频率倍率")
    gaze_activity: float = Field(default=0.7, ge=0.0, le=2.0, description="视线微扫视与眼神活跃度")
    lipsync_gain: float = Field(default=1.0, ge=0.0, le=2.0, description="口型张合增益")
    smoothing: float = Field(default=0.5, ge=0.0, le=1.0, description="弹簧阻尼平滑偏好（越大越柔和）")
    randomness: float = Field(
        default=0.5, ge=0.0, le=1.0, description="真人面捕随机性与自然不确定性强度"
    )
    seed: int = Field(default=42, ge=0, description="确定性随机种子，保证合成可复现")


class PerformanceScript(BaseModel):
    """声明式多轨导演剧本，连接导演层、前端时间轴编辑器与仿生动作引擎。"""

    mode: AudioMode = Field(default=AudioMode.SPEECH)
    duration: float = Field(..., ge=0.0)
    source: Literal["local", "llm", "manual"] = Field(default="local")
    summary: str = Field(default="")
    style: StyleControls = Field(default_factory=StyleControls)
    emotions: list[EmotionSpan] = Field(default_factory=list)
    gestures: list[GestureEvent] = Field(default_factory=list)
    gaze: list[GazeEvent] = Field(default_factory=list)
    expressions: list[ExpressionEvent] = Field(default_factory=list)
    hotkeys: list[HotkeyEvent] = Field(default_factory=list)


class CustomGlobalPreset(BaseModel):
    """用户保存的全局自定义表演预设（可跨项目复用与导入导出）。"""

    id: str = Field(..., min_length=1, description="全局自定义预设唯一 ID")
    name: str = Field(..., min_length=1, max_length=80, description="预设显示名称")
    description: str = Field(default="", max_length=240, description="预设风格说明")
    recommended_mode: Literal["singing", "speech"] = Field(
        default="singing", description="推荐适用场景模式"
    )
    base_preset: str = Field(default="user_tuned_singing", description="所基于的内置物理预设 key")
    style: StyleControls = Field(default_factory=StyleControls)
    director_instruction: str = Field(default="", description="随预设保存的默认附加导演提示词")
    created_at: str = Field(default="", description="创建时间 ISO 字符串")


class ConfigBundle(BaseModel):
    """全局配置、模型校准与自定义预设一键导入导出包。"""

    version: str = Field(default="1.0", description="导出包格式版本")
    exported_at: str = Field(default="", description="导出时间 ISO 字符串")
    app_config: dict[str, Any] = Field(default_factory=dict, description="不含明文密钥的脱敏应用配置")
    vts_calibrations: dict[str, ModelCalibration] = Field(
        default_factory=dict, description="按 model_id 组织的全部模型参数校准档案"
    )
    custom_presets: list[CustomGlobalPreset] = Field(
        default_factory=list, description="用户保存的全局自定义表演预设列表"
    )
    model_calibration_presets: list[ModelCalibrationPreset] = Field(
        default_factory=list, description="按 Live2D 模型名保存的适配预设列表"
    )
