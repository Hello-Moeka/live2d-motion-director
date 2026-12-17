"""VTS-03 测试：双模式参数映射、实测范围动态归一化与增强模式幂等自定义参数注册。"""

from __future__ import annotations

import re

import pytest

from live2d_director.schemas.motion import MotionFrame
from live2d_director.schemas.vts import (
    ENHANCED_CUSTOM_PARAMETERS,
    VTSDriverMode,
    VTSModelCapabilities,
    VTSParameterInfo,
)
from live2d_director.vts import (
    STANDARD_PARAMETER_ORDER,
    DualModeParameterMapper,
    MockVTSServer,
    VTSClient,
    default_vts_input_parameters,
)


def _to_dict(values) -> dict[str, float]:
    return {item.id: item.value for item in values}


def test_standard_mode_neutral_and_full_parameter_coverage() -> None:
    """标准兼容模式覆盖全部 21 个 VTS 默认追踪输入，且中性帧精确归位。"""
    mapper = DualModeParameterMapper(mode=VTSDriverMode.STANDARD)
    mapped = _to_dict(mapper.map_frame(MotionFrame.neutral()))

    assert set(mapped.keys()) == set(STANDARD_PARAMETER_ORDER)
    assert mapped["FaceAngleX"] == pytest.approx(0.0)
    assert mapped["FaceAngleY"] == pytest.approx(0.0)
    assert mapped["FaceAngleZ"] == pytest.approx(0.0)
    assert mapped["FacePositionX"] == pytest.approx(0.0)
    assert mapped["FacePositionY"] == pytest.approx(0.0)
    assert mapped["FacePositionZ"] == pytest.approx(0.0)
    assert mapped["MouthOpen"] == pytest.approx(0.0)
    assert mapped["MouthSmile"] == pytest.approx(0.5)
    assert mapped["EyeOpenLeft"] == pytest.approx(1.0)
    assert mapped["EyeOpenRight"] == pytest.approx(1.0)
    assert mapped["Brows"] == pytest.approx(0.5)
    assert mapped["FaceAngry"] == pytest.approx(0.0)


def test_standard_mode_body_soft_coupling_and_vbridger_degradation() -> None:
    """标准模式下身体三轴柔化耦合进 FacePosition/FaceAngle，且闭唇约束优先生效。"""
    mapper = DualModeParameterMapper(mode=VTSDriverMode.STANDARD)

    frame_body = MotionFrame(body_x=0.8, body_y=0.5, body_z=-0.6, breath=1.0)
    mapped_body = _to_dict(mapper.map_frame(frame_body))
    assert mapped_body["FacePositionX"] > 0.0
    assert mapped_body["FacePositionY"] > 0.0
    assert mapped_body["FaceAngleX"] > 0.0
    assert mapped_body["FaceAngleZ"] < 0.0

    # VBridger 双唇闭合音（mouth_press=1.0）应显著压低 MouthOpen
    frame_bilabial = MotionFrame(mouth_open=0.8, jaw_open=0.8, mouth_press=1.0)
    mapped_bilabial = _to_dict(mapper.map_frame(frame_bilabial))
    assert mapped_bilabial["MouthOpen"] <= 0.25

    # VBridger 展唇（mouth_stretch）提升 MouthSmile，圆唇撅嘴（mouth_pucker）降低 MouthSmile
    smile_stretch = _to_dict(mapper.map_frame(MotionFrame(mouth_stretch=1.0)))["MouthSmile"]
    smile_pucker = _to_dict(mapper.map_frame(MotionFrame(mouth_pucker=1.0)))["MouthSmile"]
    assert smile_stretch > 0.5 > smile_pucker


def test_dynamic_range_normalization_and_clamping() -> None:
    """根据 VTS 实测 min/max/defaultValue 动态映射并严格限幅，不越界。"""
    custom_defaults = [
        VTSParameterInfo(name="FaceAngleX", min=-45.0, max=45.0, default_value=0.0),
        VTSParameterInfo(name="FaceAngleY", min=-20.0, max=40.0, default_value=0.0),
        VTSParameterInfo(name="MouthOpen", min=0.0, max=1.5, default_value=0.0),
        VTSParameterInfo(name="EyeOpenLeft", min=0.0, max=1.2, default_value=1.0),
    ]
    caps = VTSModelCapabilities(default_parameters=custom_defaults)
    mapper = DualModeParameterMapper(mode=VTSDriverMode.STANDARD, capabilities=caps)

    frame_pos = MotionFrame(head_x=0.5, head_y=1.0, mouth_open=1.0, eye_open_left=1.0)
    vals_pos = _to_dict(mapper.map_frame(frame_pos))
    assert vals_pos["FaceAngleX"] == pytest.approx(22.5)
    assert vals_pos["FaceAngleY"] == pytest.approx(40.0)
    assert vals_pos["MouthOpen"] == pytest.approx(1.5)
    # EyeOpenLeft 上限 1.2 (>1.0) 受生理安全上限保护，映射到默认正常睁眼 1.0 而非瞪眼 1.2
    assert vals_pos["EyeOpenLeft"] == pytest.approx(1.0)

    # 非对称负半轴测试：head_y=-1.0 应精确映射到 min=-20.0，且叠加 body_y=-1.0 仍被严格限幅
    frame_neg = MotionFrame(head_x=-1.0, body_x=-1.0, head_y=-1.0, body_y=-1.0)
    vals_neg = _to_dict(mapper.map_frame(frame_neg))
    assert vals_neg["FaceAngleX"] == pytest.approx(-45.0)
    assert vals_neg["FaceAngleY"] == pytest.approx(-20.0)


@pytest.mark.parametrize("mode", [VTSDriverMode.STANDARD, VTSDriverMode.ENHANCED])
def test_eye_open_physiological_safe_mapping_prevents_wide_eye(mode: VTSDriverMode) -> None:
    """当 VTS 返回 EyeOpenLeft/Right 范围为 (0.0, 1.9, 1.0) 时，正常睁眼绝不被拉伸到瞪眼区间。"""
    vts_eye_defaults = [
        VTSParameterInfo(name="EyeOpenLeft", min=0.0, max=1.9, default_value=1.0),
        VTSParameterInfo(name="EyeOpenRight", min=0.0, max=1.9, default_value=1.0),
    ]
    caps = VTSModelCapabilities(default_parameters=vts_eye_defaults)
    mapper = DualModeParameterMapper(mode=mode, capabilities=caps)

    # 正常睁眼 eye_open=0.82 保持在 <= 0.86，绝不放大至 0.82 * 1.9 = 1.558
    normal_vals = _to_dict(mapper.map_frame(MotionFrame(eye_open_left=0.82, eye_open_right=0.82)))
    assert normal_vals["EyeOpenLeft"] == pytest.approx(0.82)
    assert normal_vals["EyeOpenRight"] == pytest.approx(0.82)
    assert normal_vals["EyeOpenLeft"] <= 0.86
    assert normal_vals["EyeOpenRight"] <= 0.86

    # 满值 1.0 也绝不超过 1.05
    max_vals = _to_dict(mapper.map_frame(MotionFrame(eye_open_left=1.0, eye_open_right=1.0)))
    assert max_vals["EyeOpenLeft"] <= 1.05
    assert max_vals["EyeOpenRight"] <= 1.05

    # 完全闭眼 0.0 仍精确映射为 0.0
    closed_vals = _to_dict(mapper.map_frame(MotionFrame(eye_open_left=0.0, eye_open_right=0.0)))
    assert closed_vals["EyeOpenLeft"] == pytest.approx(0.0)
    assert closed_vals["EyeOpenRight"] == pytest.approx(0.0)

    # 即使 VTS 默认值高于 1.0（如 default=1.3, max=1.9），硬上限仍不超过 1.05
    high_default_caps = VTSModelCapabilities(
        default_parameters=[
            VTSParameterInfo(name="EyeOpenLeft", min=0.0, max=1.9, default_value=1.3),
            VTSParameterInfo(name="EyeOpenRight", min=0.0, max=1.5, default_value=1.2),
        ]
    )
    high_mapper = DualModeParameterMapper(mode=mode, capabilities=high_default_caps)
    high_vals = _to_dict(high_mapper.map_frame(MotionFrame(eye_open_left=1.0, eye_open_right=1.0)))
    assert high_vals["EyeOpenLeft"] <= 1.05
    assert high_vals["EyeOpenRight"] <= 1.05


async def test_enhanced_mode_idempotent_registration_and_9axis_decoupling() -> None:
    """增强模式幂等注册全部 12 个 Sim* 自定义参数、生成核对清单并完全解耦头身九轴。"""
    # 验证全部自定义参数名严格满足 4-32 位纯字母数字
    pattern = re.compile(r"^[A-Za-z0-9]{4,32}$")
    for spec in ENHANCED_CUSTOM_PARAMETERS:
        assert pattern.match(spec.name), f"非法参数名: {spec.name}"

    # 预先修改一个默认参数范围，确保客户端探测后能同步感知
    custom_default_params = default_vts_input_parameters()
    for p in custom_default_params:
        if p["name"] == "FaceAngleX":
            p["min"], p["max"] = -40.0, 40.0

    async with MockVTSServer(default_parameters=custom_default_params) as server:
        async with VTSClient(ws_url=server.url) as client:
            caps = await client.discover_model_capabilities()
            mapper = DualModeParameterMapper(mode=VTSDriverMode.STANDARD, capabilities=caps)

            # 首次切换至增强模式：应注册全部 12 个自定义参数
            checklist_1 = await mapper.switch_mode(VTSDriverMode.ENHANCED, client=client)
            assert len(checklist_1) == len(ENHANCED_CUSTOM_PARAMETERS) == 12
            assert all(item.registered for item in checklist_1)
            assert len(server.parameter_creation_requests) == 12
            assert set(server.custom_parameters.keys()) == {
                spec.name for spec in ENHANCED_CUSTOM_PARAMETERS
            }

            # 二次调用 ensure_enhanced_parameters：已存在则全部跳过，不重复发送 ParameterCreationRequest
            checklist_2 = await mapper.ensure_enhanced_parameters(client)
            assert all(item.registered for item in checklist_2)
            assert len(server.parameter_creation_requests) == 12

            # 独立九轴解耦断言：body_x/y/z 仅驱动 SimBodyAngleX/Y/Z，不污染 FaceAngle/FacePosition
            frame = MotionFrame(
                head_x=0.5,
                body_x=-0.8,
                body_y=0.6,
                body_z=0.5,
                pos_x=0.2,
                breath=0.9,
                jaw_open=0.75,
                mouth_funnel=0.4,
                mouth_pucker=0.3,
                mouth_shrug=0.2,
                mouth_stretch=0.6,
                mouth_press=0.1,
                cheek_puff=0.5,
                brow_form=-0.7,
            )
            vals = _to_dict(mapper.map_frame(frame))
            assert vals["FaceAngleX"] == pytest.approx(20.0)  # 0.5 * 40.0，未被 body_x 污染
            assert vals["FacePositionX"] == pytest.approx(2.0)  # 0.2 * 10.0，未被 body_x 污染
            assert vals["SimBodyAngleX"] == pytest.approx(-8.0)
            assert vals["SimBodyAngleY"] == pytest.approx(6.0)
            assert vals["SimBodyAngleZ"] == pytest.approx(5.0)
            assert vals["SimBreath"] == pytest.approx(0.9)
            assert vals["SimJawOpen"] == pytest.approx(0.75)
            assert vals["SimMouthFunnel"] == pytest.approx(0.4)
            assert vals["SimMouthPucker"] == pytest.approx(0.3)
            assert vals["SimMouthShrug"] == pytest.approx(0.2)
            assert vals["SimMouthStretch"] == pytest.approx(0.6)
            assert vals["SimMouthPress"] == pytest.approx(0.1)
            assert vals["SimCheekPuff"] == pytest.approx(0.5)
            assert vals["SimBrowForm"] == pytest.approx(-0.7)

            # 实际注入 MockVTSServer 验证服务端收到的自定义参数值准确落位
            await client.inject_parameters(mapper.map_frame(frame))
            assert server.get_parameter_value("SimBodyAngleX") == pytest.approx(-8.0)
            assert server.get_parameter_value("SimBrowForm") == pytest.approx(-0.7)
