"""VTube Studio Public API 协议与双模式驱动数据契约。"""

from __future__ import annotations

import re
from enum import StrEnum

from pydantic import BaseModel, Field, field_validator, model_validator

VTS_CUSTOM_PARAM_NAME_PATTERN = re.compile(r"^[A-Za-z0-9]{4,32}$")


class VTSDriverMode(StrEnum):
    """VTS 驱动模式：标准默认追踪参数兼容模式 / 自定义九轴与 VBridger 增强模式。"""

    STANDARD = "standard"
    ENHANCED = "enhanced"


class VTSParameterInfo(BaseModel):
    """VTS Input 参数或底层 Live2D 参数的元数据与范围信息。"""

    name: str = Field(..., min_length=1, description="参数名称")
    added_by: str = Field(default="", description="创建该参数的插件名（默认参数为空）")
    value: float = Field(default=0.0, description="当前参数值")
    min: float = Field(default=-1.0, description="参数最小值")
    max: float = Field(default=1.0, description="参数最大值")
    default_value: float = Field(default=0.0, description="参数默认值")


class VTSExpressionInfo(BaseModel):
    """VTS 模型中的 `.exp3.json` 表情信息与当前激活状态。"""

    name: str = Field(..., description="表情显示名称")
    file: str = Field(..., min_length=1, description="表情文件名（通常以 .exp3.json 结尾）")
    active: bool = Field(default=False, description="当前是否激活")
    deactivate_when_key_is_let_go: bool = Field(default=False)
    auto_deactivate_after_seconds: bool = Field(default=False)
    seconds_remaining: float = Field(default=0.0, ge=0.0)
    used_in_hotkeys: list[dict[str, str]] = Field(default_factory=list)


class VTSHotkeyInfo(BaseModel):
    """VTS 当前模型可用的热键条目。"""

    name: str = Field(default="", description="热键名称")
    type: str = Field(default="", description="热键动作类型")
    description: str = Field(default="", description="热键描述")
    file: str = Field(default="", description="关联资源文件名")
    hotkey_id: str = Field(..., min_length=1, description="VTS 热键唯一 ID")
    key_combination: list[int] = Field(default_factory=list)
    on_screen_button_id: int = Field(default=-1)


class VTSModelInfo(BaseModel):
    """VTS 当前加载模型的基础元信息。"""

    model_loaded: bool = Field(default=False)
    model_name: str = Field(default="")
    model_id: str = Field(default="")
    vts_model_name: str = Field(default="")
    vts_model_icon_name: str = Field(default="")
    live2d_model_name: str = Field(default="")
    number_of_live2d_parameters: int = Field(default=0, ge=0)
    number_of_live2d_artmeshes: int = Field(default=0, ge=0)
    has_physics_file: bool = Field(default=False)


class VTSModelCapabilities(BaseModel):
    """动态探测到的当前模型完整能力快照。"""

    model_info: VTSModelInfo = Field(default_factory=VTSModelInfo)
    default_parameters: list[VTSParameterInfo] = Field(default_factory=list)
    custom_parameters: list[VTSParameterInfo] = Field(default_factory=list)
    live2d_parameters: list[VTSParameterInfo] = Field(default_factory=list)
    expressions: list[VTSExpressionInfo] = Field(default_factory=list)
    hotkeys: list[VTSHotkeyInfo] = Field(default_factory=list)


class VTSConnectionStatus(BaseModel):
    """VTS WebSocket 连接与鉴权状态快照。"""

    connected: bool = Field(default=False)
    authenticated: bool = Field(default=False)
    ws_url: str = Field(default="ws://127.0.0.1:8001")
    driver_mode: VTSDriverMode = Field(default=VTSDriverMode.STANDARD)
    vts_version: str = Field(default="")
    api_version: str = Field(default="")
    model_info: VTSModelInfo | None = Field(default=None)
    last_error: str | None = Field(default=None)


class VTSParameterValue(BaseModel):
    """单条待注入 VTS 的输入参数数值。"""

    id: str = Field(..., min_length=1, description="VTS Input Parameter 名称")
    value: float = Field(..., description="目标参数值")
    weight: float = Field(default=1.0, ge=0.0, le=1.0, description="注入混合权重")


class CustomParameterSpec(BaseModel):
    """通过 `ParameterCreationRequest` 注册的 VTS 自定义参数规范。

    VTS API 严格要求自定义参数名称为 4-32 位纯字母数字，不含空格与特殊符号。
    """

    name: str = Field(..., description="自定义参数名（4-32 位纯字母数字）")
    explanation: str = Field(default="", max_length=256, description="在 VTS 界面展示的参数说明")
    min: float = Field(..., description="参数最小值")
    max: float = Field(..., description="参数最大值")
    default_value: float = Field(..., description="参数默认值")
    source_channel: str = Field(default="", description="对应的 MotionFrame 逻辑通道名")
    recommended_live2d_target: str = Field(
        default="", description="推荐用户在 VTS 中绑定的目标 Live2D 参数"
    )

    @field_validator("name")
    @classmethod
    def validate_vts_custom_name(cls, value: str) -> str:
        if not VTS_CUSTOM_PARAM_NAME_PATTERN.match(value):
            raise ValueError(
                f"VTS 自定义参数名 '{value}' 非法：必须为 4-32 位纯字母数字（^[A-Za-z0-9]{{4,32}}$）"
            )
        return value

    @model_validator(mode="after")
    def validate_bounds(self) -> CustomParameterSpec:
        if self.min >= self.max:
            raise ValueError(f"自定义参数 '{self.name}' 的 min ({self.min}) 必须小于 max ({self.max})")
        if not (self.min <= self.default_value <= self.max):
            raise ValueError(
                f"自定义参数 '{self.name}' 的 default_value ({self.default_value}) "
                f"必须落在 [{self.min}, {self.max}] 区间内"
            )
        return self


class ParameterBindingCheckItem(BaseModel):
    """前端绑定核对向导使用的自定义参数状态条目。"""

    name: str
    explanation: str
    source_channel: str
    recommended_live2d_target: str
    min: float
    max: float
    default_value: float
    registered: bool = Field(default=False, description="是否已在当前 VTS 会话中成功注册")


class ParameterRangeOverride(BaseModel):
    """单个 VTS 参数的用户实时输出范围校准与偏移覆写。"""

    param_id: str = Field(..., min_length=1, description="目标 VTS Input Parameter 名称")
    enabled: bool = Field(default=True, description="是否启用该参数覆写")
    out_min: float = Field(..., description="校准后的输出下限")
    out_max: float = Field(..., description="校准后的输出上限")
    offset: float = Field(default=0.0, description="输出基准附加偏移量")

    @model_validator(mode="after")
    def validate_output_bounds(self) -> ParameterRangeOverride:
        if self.out_min > self.out_max:
            raise ValueError(
                f"参数校准 '{self.param_id}' 的 out_min ({self.out_min}) 不能大于 out_max ({self.out_max})"
            )
        return self


class VisualCenterConfig(BaseModel):
    """模型视觉注视中心与基础头姿偏移校准配置。"""

    gaze_x: float = Field(default=0.0, ge=-0.6, le=0.6, description="水平视觉中心偏移 [-0.6, 0.6]")
    gaze_y: float = Field(default=0.0, ge=-0.6, le=0.6, description="垂直视觉中心偏移 [-0.6, 0.6]")
    head_x: float = Field(default=0.0, ge=-15.0, le=15.0, description="头部水平基准偏角（度）")
    head_y: float = Field(default=0.0, ge=-15.0, le=15.0, description="头部俯仰基准偏角（度）")
    head_z: float = Field(default=0.0, ge=-15.0, le=15.0, description="头部歪头基准偏角（度）")
    link_head_to_gaze: bool = Field(
        default=True, description="是否随视觉中心偏移联动微调头部朝向"
    )


class ModelCalibration(BaseModel):
    """按模型维度的实时参数范围校准与视觉中心配置。"""

    model_id: str = Field(default="default", min_length=1, description="目标 VTS 模型 ID")
    visual_center: VisualCenterConfig = Field(default_factory=VisualCenterConfig)
    overrides: dict[str, ParameterRangeOverride] = Field(default_factory=dict)
    protected_expressions: list[str] = Field(
        default_factory=list,
        description="禁止导演自动触发/关闭的保留表情（如换装/发饰/常驻表情）",
    )
    protected_hotkeys: list[str] = Field(
        default_factory=list,
        description="禁止导演自动触发的保留热键（如衣服/配饰开关）",
    )


class ModelCalibrationPreset(BaseModel):
    """按 Live2D 模型名保存的可复用适配预设（视觉中心 + 参数范围 + 保护锁）。"""

    id: str = Field(..., min_length=1, description="适配预设唯一 ID")
    name: str = Field(..., min_length=1, max_length=100, description="预设显示名称")
    model_name: str = Field(default="默认模型", min_length=1, description="绑定的 Live2D 模型名称")
    model_id: str = Field(default="", description="可选记录的 VTS model_id")
    calibration: ModelCalibration = Field(
        default_factory=ModelCalibration, description="包含视觉中心、参数 Min/Max 与保留表情保护锁的校准数据"
    )
    updated_at: str = Field(default="", description="最近更新 ISO 时间戳")


# 独立九轴 + VBridger 精细口型增强模式的全部自定义参数规范
ENHANCED_CUSTOM_PARAMETERS: tuple[CustomParameterSpec, ...] = (
    CustomParameterSpec(
        name="SimBodyAngleX",
        explanation="Independent torso yaw driven by Live2D Motion Director",
        min=-10.0,
        max=10.0,
        default_value=0.0,
        source_channel="body_x",
        recommended_live2d_target="ParamBodyAngleX",
    ),
    CustomParameterSpec(
        name="SimBodyAngleY",
        explanation="Independent torso pitch driven by Live2D Motion Director",
        min=-10.0,
        max=10.0,
        default_value=0.0,
        source_channel="body_y",
        recommended_live2d_target="ParamBodyAngleY",
    ),
    CustomParameterSpec(
        name="SimBodyAngleZ",
        explanation="Independent torso roll driven by Live2D Motion Director",
        min=-10.0,
        max=10.0,
        default_value=0.0,
        source_channel="body_z",
        recommended_live2d_target="ParamBodyAngleZ",
    ),
    CustomParameterSpec(
        name="SimBreath",
        explanation="Physiological breathing and inhalation chest lift",
        min=0.0,
        max=1.0,
        default_value=0.5,
        source_channel="breath",
        recommended_live2d_target="ParamBreath",
    ),
    CustomParameterSpec(
        name="SimJawOpen",
        explanation="VBridger jaw opening channel",
        min=0.0,
        max=1.0,
        default_value=0.0,
        source_channel="jaw_open",
        recommended_live2d_target="ParamJawOpen",
    ),
    CustomParameterSpec(
        name="SimMouthFunnel",
        explanation="VBridger mouth funnel shape for rounded vowels (O/U)",
        min=0.0,
        max=1.0,
        default_value=0.0,
        source_channel="mouth_funnel",
        recommended_live2d_target="ParamMouthFunnel",
    ),
    CustomParameterSpec(
        name="SimMouthPucker",
        explanation="VBridger lip pucker channel for U/O vowels",
        min=0.0,
        max=1.0,
        default_value=0.0,
        source_channel="mouth_pucker",
        recommended_live2d_target="ParamMouthPucker",
    ),
    CustomParameterSpec(
        name="SimMouthShrug",
        explanation="VBridger upper lip shrug expression",
        min=0.0,
        max=1.0,
        default_value=0.0,
        source_channel="mouth_shrug",
        recommended_live2d_target="ParamMouthShrug",
    ),
    CustomParameterSpec(
        name="SimMouthStretch",
        explanation="VBridger horizontal mouth stretch for I/E vowels",
        min=0.0,
        max=1.0,
        default_value=0.0,
        source_channel="mouth_stretch",
        recommended_live2d_target="ParamMouthStretch",
    ),
    CustomParameterSpec(
        name="SimMouthPress",
        explanation="VBridger bilabial lip press closure channel (b/p/m)",
        min=0.0,
        max=1.0,
        default_value=0.0,
        source_channel="mouth_press",
        recommended_live2d_target="ParamMouthPressLipOpen",
    ),
    CustomParameterSpec(
        name="SimCheekPuff",
        explanation="Cheek puff micro-expression channel",
        min=0.0,
        max=1.0,
        default_value=0.0,
        source_channel="cheek_puff",
        recommended_live2d_target="ParamCheekPuff",
    ),
    CustomParameterSpec(
        name="SimBrowForm",
        explanation="Eyebrow deformation form (-1 sad/furrow, +1 cheerful)",
        min=-1.0,
        max=1.0,
        default_value=0.0,
        source_channel="brow_form",
        recommended_live2d_target="ParamBrowLForm / ParamBrowRForm",
    ),
)

ENHANCED_CUSTOM_PARAMETER_MAP: dict[str, CustomParameterSpec] = {
    spec.name: spec for spec in ENHANCED_CUSTOM_PARAMETERS
}
