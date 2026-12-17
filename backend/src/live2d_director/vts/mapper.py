"""VTube Studio 双模式参数映射器（标准兼容模式 & 独立九轴/VBridger 增强模式）。"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from live2d_director.schemas.motion import MotionFrame
from live2d_director.schemas.vts import (
    ENHANCED_CUSTOM_PARAMETERS,
    CustomParameterSpec,
    ParameterBindingCheckItem,
    VTSDriverMode,
    VTSModelCapabilities,
    VTSParameterInfo,
    VTSParameterValue,
)

from .client import VTSClient
from .protocol import VTSAPIError

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ParameterBounds:
    """单个 VTS 输入参数的数值上下界与默认值。"""

    min: float
    max: float
    default: float


# 当尚未连接实测模型时的 VTS 默认追踪参数回退范围
DEFAULT_STANDARD_PARAMETER_BOUNDS: dict[str, ParameterBounds] = {
    "FaceAngleX": ParameterBounds(-30.0, 30.0, 0.0),
    "FaceAngleY": ParameterBounds(-30.0, 30.0, 0.0),
    "FaceAngleZ": ParameterBounds(-30.0, 30.0, 0.0),
    "FacePositionX": ParameterBounds(-10.0, 10.0, 0.0),
    "FacePositionY": ParameterBounds(-10.0, 10.0, 0.0),
    "FacePositionZ": ParameterBounds(-10.0, 10.0, 0.0),
    "MouthOpen": ParameterBounds(0.0, 1.0, 0.0),
    "MouthSmile": ParameterBounds(0.0, 1.0, 0.5),
    "EyeOpenLeft": ParameterBounds(0.0, 1.0, 1.0),
    "EyeOpenRight": ParameterBounds(0.0, 1.0, 1.0),
    "EyeLeftX": ParameterBounds(-1.0, 1.0, 0.0),
    "EyeLeftY": ParameterBounds(-1.0, 1.0, 0.0),
    "EyeRightX": ParameterBounds(-1.0, 1.0, 0.0),
    "EyeRightY": ParameterBounds(-1.0, 1.0, 0.0),
    "Brows": ParameterBounds(0.0, 1.0, 0.5),
    "BrowLeftY": ParameterBounds(0.0, 1.0, 0.5),
    "BrowRightY": ParameterBounds(0.0, 1.0, 0.5),
    "CheekPuff": ParameterBounds(0.0, 1.0, 0.0),
    "FaceAngry": ParameterBounds(0.0, 1.0, 0.0),
    "VoiceVolume": ParameterBounds(0.0, 1.0, 0.0),
    "VoiceFrequency": ParameterBounds(0.0, 1.0, 0.0),
}

STANDARD_PARAMETER_ORDER: tuple[str, ...] = tuple(DEFAULT_STANDARD_PARAMETER_BOUNDS.keys())

# 哪些增强自定义参数对应 [-1, 1] 双极性通道（其余为 [0, 1] 单极性通道）
BIPOLAR_ENHANCED_PARAMS: frozenset[str] = frozenset(
    {"SimBodyAngleX", "SimBodyAngleY", "SimBodyAngleZ", "SimBrowForm"}
)

# 眼睑睁开度参数：真实 VTS 上限常为 1.5~1.9（默认睁眼 1.0），超出 1.0 为瞪眼区间
EYE_OPEN_PARAMS: frozenset[str] = frozenset({"EyeOpenLeft", "EyeOpenRight"})
EYE_OPEN_SAFE_MAX: float = 1.05


def _clamp(value: float, low: float, high: float) -> float:
    return low if value < low else (high if value > high else value)


def _map_bipolar(norm_value: float, bounds: ParameterBounds) -> float:
    """将 [-1, 1] 归一化值围绕 default 映射至 [min, max] 并严格限幅。"""
    u = _clamp(float(norm_value), -1.0, 1.0)
    if u >= 0.0:
        mapped = bounds.default + u * (bounds.max - bounds.default)
    else:
        mapped = bounds.default + u * (bounds.default - bounds.min)
    return _clamp(mapped, bounds.min, bounds.max)


def _map_unipolar(norm_value: float, bounds: ParameterBounds) -> float:
    """将 [0, 1] 归一化值线性映射至 [min, max] 并严格限幅。"""
    u = _clamp(float(norm_value), 0.0, 1.0)
    mapped = bounds.min + u * (bounds.max - bounds.min)
    return _clamp(mapped, bounds.min, bounds.max)


def _map_eye_open(norm_value: float, bounds: ParameterBounds) -> float:
    """将眼睑睁开度 [0, 1] 映射至生理安全区间，防止 VTS max=1.5~1.9 拉伸导致瞪眼。"""
    u = _clamp(float(norm_value), 0.0, 1.0)
    if bounds.max > 1.0:
        safe_max = min(bounds.max, max(bounds.default, 1.0), EYE_OPEN_SAFE_MAX)
        if safe_max <= bounds.min:
            safe_max = bounds.max
    else:
        safe_max = bounds.max
    mapped = bounds.min + u * (safe_max - bounds.min)
    return _clamp(mapped, bounds.min, safe_max)


class DualModeParameterMapper:
    """VTS 双模式（`standard` / `enhanced`）归一化动作帧参数映射器。"""

    def __init__(
        self,
        *,
        mode: VTSDriverMode = VTSDriverMode.STANDARD,
        capabilities: VTSModelCapabilities | None = None,
        custom_specs: Sequence[CustomParameterSpec] = ENHANCED_CUSTOM_PARAMETERS,
    ) -> None:
        self.mode = mode
        self._custom_specs: tuple[CustomParameterSpec, ...] = tuple(custom_specs)
        self._bounds: dict[str, ParameterBounds] = dict(DEFAULT_STANDARD_PARAMETER_BOUNDS)
        for spec in self._custom_specs:
            self._bounds[spec.name] = ParameterBounds(spec.min, spec.max, spec.default_value)

        self._registered_custom_params: set[str] = set()
        self._available_default_params: set[str] | None = None
        self._capabilities: VTSModelCapabilities | None = None

        if capabilities is not None:
            self.update_capabilities(capabilities)

    @property
    def capabilities(self) -> VTSModelCapabilities | None:
        return self._capabilities

    @property
    def custom_specs(self) -> tuple[CustomParameterSpec, ...]:
        return self._custom_specs

    @property
    def registered_custom_parameters(self) -> frozenset[str]:
        return frozenset(self._registered_custom_params)

    @property
    def binding_checklist(self) -> list[ParameterBindingCheckItem]:
        """生成可供前端绑定核对向导展示的增强参数状态清单。"""
        return [
            ParameterBindingCheckItem(
                name=spec.name,
                explanation=spec.explanation,
                source_channel=spec.source_channel,
                recommended_live2d_target=spec.recommended_live2d_target,
                min=self._bounds[spec.name].min,
                max=self._bounds[spec.name].max,
                default_value=self._bounds[spec.name].default,
                registered=spec.name in self._registered_custom_params,
            )
            for spec in self._custom_specs
        ]

    def set_mode(self, mode: VTSDriverMode) -> None:
        """同步切换当前映射器的驱动模式。"""
        self.mode = mode

    def update_capabilities(self, capabilities: VTSModelCapabilities) -> None:
        """用 VTS 实测模型能力刷新默认/自定义参数的精确上下界与已注册状态。"""
        self._capabilities = capabilities
        if capabilities.default_parameters:
            self._available_default_params = {p.name for p in capabilities.default_parameters}
        else:
            self._available_default_params = None

        for param in capabilities.default_parameters:
            self._register_bounds_from_info(param)
        for param in capabilities.custom_parameters:
            self._register_bounds_from_info(param)
            self._registered_custom_params.add(param.name)

    def _register_bounds_from_info(self, info: VTSParameterInfo) -> None:
        if info.min < info.max:
            default_clamped = _clamp(info.default_value, info.min, info.max)
            self._bounds[info.name] = ParameterBounds(info.min, info.max, default_clamped)

    def get_bounds(self, param_name: str) -> ParameterBounds:
        """获取指定参数的当前生效上下界。"""
        return self._bounds[param_name]

    async def ensure_enhanced_parameters(
        self,
        client: VTSClient,
        *,
        specs: Sequence[CustomParameterSpec] | None = None,
    ) -> list[ParameterBindingCheckItem]:
        """在增强模式下幂等注册所有自定义参数：已存在则跳过，缺失则调用 `ParameterCreationRequest`。"""
        target_specs = tuple(specs) if specs is not None else self._custom_specs
        default_params, existing_customs = await client.get_input_parameters()

        if default_params:
            self._available_default_params = {p.name for p in default_params}
            for param in default_params:
                self._register_bounds_from_info(param)

        existing_map: dict[str, VTSParameterInfo] = {p.name: p for p in existing_customs}
        for name, info in existing_map.items():
            self._register_bounds_from_info(info)
            self._registered_custom_params.add(name)

        for spec in target_specs:
            if spec.name in existing_map:
                self._registered_custom_params.add(spec.name)
                continue
            try:
                await client.create_custom_parameter(spec)
                self._registered_custom_params.add(spec.name)
                self._bounds[spec.name] = ParameterBounds(spec.min, spec.max, spec.default_value)
            except VTSAPIError as exc:
                logger.warning("注册 VTS 自定义参数 %s 失败 (%d): %s", spec.name, exc.error_id, exc.message)
                self._registered_custom_params.discard(spec.name)

        return self.binding_checklist

    async def switch_mode(
        self,
        mode: VTSDriverMode,
        *,
        client: VTSClient | None = None,
    ) -> list[ParameterBindingCheckItem]:
        """切换驱动模式；切至增强模式且提供已连接客户端时自动完成自定义参数注册。"""
        self.mode = mode
        if client is not None:
            client.driver_mode = mode
            if mode == VTSDriverMode.ENHANCED and client.is_authenticated:
                return await self.ensure_enhanced_parameters(client)
        return self.binding_checklist

    def _is_default_param_available(self, name: str) -> bool:
        if self._available_default_params is None:
            return True
        return name in self._available_default_params

    def map_frame(
        self,
        frame: MotionFrame,
        *,
        mode: VTSDriverMode | None = None,
    ) -> list[VTSParameterValue]:
        """将一帧归一化 `MotionFrame` 映射为限幅后的 VTS 输入参数列表。"""
        active_mode = mode or self.mode
        if active_mode == VTSDriverMode.ENHANCED:
            return self._map_enhanced(frame)
        return self._map_standard(frame)

    def neutral_values(self, *, mode: VTSDriverMode | None = None) -> list[VTSParameterValue]:
        """返回当前驱动模式对应的中性归位参数值列表。"""
        return self.map_frame(MotionFrame.neutral(), mode=mode)

    def _emit_bipolar(
        self,
        out: list[VTSParameterValue],
        param_name: str,
        norm_value: float,
        *,
        check_default_availability: bool = True,
    ) -> None:
        if check_default_availability and not self._is_default_param_available(param_name):
            return
        bounds = self._bounds[param_name]
        out.append(VTSParameterValue(id=param_name, value=_map_bipolar(norm_value, bounds)))

    def _emit_unipolar(
        self,
        out: list[VTSParameterValue],
        param_name: str,
        norm_value: float,
        *,
        check_default_availability: bool = True,
    ) -> None:
        if check_default_availability and not self._is_default_param_available(param_name):
            return
        bounds = self._bounds[param_name]
        out.append(VTSParameterValue(id=param_name, value=_map_unipolar(norm_value, bounds)))

    def _emit_eye_open(
        self,
        out: list[VTSParameterValue],
        param_name: str,
        norm_value: float,
        *,
        check_default_availability: bool = True,
    ) -> None:
        if check_default_availability and not self._is_default_param_available(param_name):
            return
        bounds = self._bounds[param_name]
        out.append(VTSParameterValue(id=param_name, value=_map_eye_open(norm_value, bounds)))

    def _map_standard(self, frame: MotionFrame) -> list[VTSParameterValue]:
        """标准兼容模式：将身体三轴与呼吸柔化耦合进 FacePosition / FaceAngle，并将 VBridger 口型降级融合。"""
        breath_delta = frame.breath - 0.5  # 中性 0.5 时为 0.0

        # 无独立身体轴时，将部分身体律动柔化耦合进头部角与空间位移补偿
        eff_head_x = _clamp(frame.head_x + 0.18 * frame.body_x, -1.0, 1.0)
        eff_head_y = _clamp(frame.head_y + 0.14 * frame.body_y + 0.06 * breath_delta, -1.0, 1.0)
        eff_head_z = _clamp(frame.head_z + 0.22 * frame.body_z, -1.0, 1.0)

        eff_pos_x = _clamp(frame.pos_x + 0.35 * frame.body_x + 0.20 * frame.body_z, -1.0, 1.0)
        eff_pos_y = _clamp(frame.pos_y + 0.25 * frame.body_y + 0.16 * breath_delta, -1.0, 1.0)
        eff_pos_z = _clamp(frame.pos_z + 0.22 * frame.body_y, -1.0, 1.0)

        # VBridger 扩展口型降级融合至 MouthOpen / MouthSmile（保留闭唇强约束）
        raw_open = max(frame.mouth_open, 0.85 * frame.jaw_open)
        eff_mouth_open = _clamp(raw_open * (1.0 - 0.75 * frame.mouth_press), 0.0, 1.0)
        eff_mouth_smile = _clamp(
            frame.mouth_smile
            + 0.18 * frame.mouth_stretch
            - 0.20 * frame.mouth_pucker
            - 0.12 * frame.mouth_funnel,
            0.0,
            1.0,
        )

        # 眉形轻微融合至双眉高度，保持中性 brow_form=0 时零偏移
        eff_brow_l = _clamp(frame.brow_left_y + 0.08 * frame.brow_form, 0.0, 1.0)
        eff_brow_r = _clamp(frame.brow_right_y + 0.08 * frame.brow_form, 0.0, 1.0)
        eff_brows = _clamp(frame.brows + 0.08 * frame.brow_form, 0.0, 1.0)

        values: list[VTSParameterValue] = []
        self._emit_bipolar(values, "FaceAngleX", eff_head_x)
        self._emit_bipolar(values, "FaceAngleY", eff_head_y)
        self._emit_bipolar(values, "FaceAngleZ", eff_head_z)
        self._emit_bipolar(values, "FacePositionX", eff_pos_x)
        self._emit_bipolar(values, "FacePositionY", eff_pos_y)
        self._emit_bipolar(values, "FacePositionZ", eff_pos_z)

        self._emit_unipolar(values, "MouthOpen", eff_mouth_open)
        self._emit_unipolar(values, "MouthSmile", eff_mouth_smile)
        self._emit_eye_open(values, "EyeOpenLeft", frame.eye_open_left)
        self._emit_eye_open(values, "EyeOpenRight", frame.eye_open_right)

        self._emit_bipolar(values, "EyeLeftX", frame.eye_left_x)
        self._emit_bipolar(values, "EyeLeftY", frame.eye_left_y)
        self._emit_bipolar(values, "EyeRightX", frame.eye_right_x)
        self._emit_bipolar(values, "EyeRightY", frame.eye_right_y)

        self._emit_unipolar(values, "Brows", eff_brows)
        self._emit_unipolar(values, "BrowLeftY", eff_brow_l)
        self._emit_unipolar(values, "BrowRightY", eff_brow_r)
        self._emit_unipolar(values, "CheekPuff", frame.cheek_puff)
        self._emit_unipolar(values, "FaceAngry", frame.face_angry)
        self._emit_unipolar(values, "VoiceVolume", frame.voice_volume)
        self._emit_unipolar(values, "VoiceFrequency", frame.voice_frequency)
        return values

    def _map_enhanced(self, frame: MotionFrame) -> list[VTSParameterValue]:
        """增强模式：完全解耦头部/身体/位移九轴并输出全部 VBridger 自定义扩展通道。"""
        values: list[VTSParameterValue] = []

        # 标准输入通道（无头身耦合，头部三轴与空间位移保持纯粹独立）
        self._emit_bipolar(values, "FaceAngleX", frame.head_x)
        self._emit_bipolar(values, "FaceAngleY", frame.head_y)
        self._emit_bipolar(values, "FaceAngleZ", frame.head_z)
        self._emit_bipolar(values, "FacePositionX", frame.pos_x)
        self._emit_bipolar(values, "FacePositionY", frame.pos_y)
        self._emit_bipolar(values, "FacePositionZ", frame.pos_z)

        self._emit_unipolar(values, "MouthOpen", frame.mouth_open)
        self._emit_unipolar(values, "MouthSmile", frame.mouth_smile)
        self._emit_eye_open(values, "EyeOpenLeft", frame.eye_open_left)
        self._emit_eye_open(values, "EyeOpenRight", frame.eye_open_right)

        self._emit_bipolar(values, "EyeLeftX", frame.eye_left_x)
        self._emit_bipolar(values, "EyeLeftY", frame.eye_left_y)
        self._emit_bipolar(values, "EyeRightX", frame.eye_right_x)
        self._emit_bipolar(values, "EyeRightY", frame.eye_right_y)

        self._emit_unipolar(values, "Brows", frame.brows)
        self._emit_unipolar(values, "BrowLeftY", frame.brow_left_y)
        self._emit_unipolar(values, "BrowRightY", frame.brow_right_y)
        self._emit_unipolar(values, "CheekPuff", frame.cheek_puff)
        self._emit_unipolar(values, "FaceAngry", frame.face_angry)
        self._emit_unipolar(values, "VoiceVolume", frame.voice_volume)
        self._emit_unipolar(values, "VoiceFrequency", frame.voice_frequency)

        # 独立九轴与 VBridger 自定义扩展参数通道
        for spec in self._custom_specs:
            raw_val = float(getattr(frame, spec.source_channel))
            if spec.name in BIPOLAR_ENHANCED_PARAMS or spec.min < 0.0:
                self._emit_bipolar(values, spec.name, raw_val, check_default_availability=False)
            else:
                self._emit_unipolar(values, spec.name, raw_val, check_default_availability=False)

        return values
