"""VTS-03 测试：双模式参数映射、实测范围动态归一化与增强模式幂等自定义参数注册。"""

from __future__ import annotations

import re

import pytest

from live2d_director.schemas.motion import MotionFrame
from live2d_director.schemas.vts import (
    ENHANCED_CUSTOM_PARAMETERS,
    ModelCalibration,
    ParameterRangeOverride,
    VisualCenterConfig,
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


@pytest.mark.parametrize("mode", [VTSDriverMode.STANDARD, VTSDriverMode.ENHANCED])
def test_calibration_parameter_range_overrides_and_hardware_clamping(mode: VTSDriverMode) -> None:
    """自定义 MouthOpen / EyeOpenLeft / FaceAngleX / SimBodyAngleX Min-Max 覆写与硬件钳位生效。"""
    caps = VTSModelCapabilities(
        default_parameters=[
            VTSParameterInfo(name="MouthOpen", min=0.0, max=1.0, default_value=0.0),
            VTSParameterInfo(name="EyeOpenLeft", min=0.0, max=1.9, default_value=1.0),
            VTSParameterInfo(name="EyeOpenRight", min=0.0, max=1.9, default_value=1.0),
            VTSParameterInfo(name="FaceAngleX", min=-30.0, max=30.0, default_value=0.0),
            VTSParameterInfo(name="FaceAngleY", min=-30.0, max=30.0, default_value=0.0),
            VTSParameterInfo(name="FaceAngleZ", min=-30.0, max=30.0, default_value=0.0),
        ]
    )
    calibration = ModelCalibration(
        model_id="mdl-custom",
        overrides={
            # 嘴部输出收敛到 [0.05, 0.75] 并叠加 +0.05 基准偏移
            "MouthOpen": ParameterRangeOverride(
                param_id="MouthOpen", enabled=True, out_min=0.05, out_max=0.75, offset=0.05
            ),
            # 显式启用 EyeOpenLeft 覆写时，尊重用户自调的 [0.1, 1.35] 适配特殊模型
            "EyeOpenLeft": ParameterRangeOverride(
                param_id="EyeOpenLeft", enabled=True, out_min=0.1, out_max=1.35, offset=0.0
            ),
            # 禁用状态的 EyeOpenRight 应回退到默认生理防瞪眼上限（1.0）
            "EyeOpenRight": ParameterRangeOverride(
                param_id="EyeOpenRight", enabled=False, out_min=0.0, out_max=1.8, offset=0.0
            ),
            # FaceAngleX 限制为 [-15, 15]，且测试极端 offset 仍安全钳位在硬件 [-30, 30]
            "FaceAngleX": ParameterRangeOverride(
                param_id="FaceAngleX", enabled=True, out_min=-15.0, out_max=15.0, offset=2.0
            ),
            "SimBodyAngleX": ParameterRangeOverride(
                param_id="SimBodyAngleX", enabled=True, out_min=-6.0, out_max=6.0, offset=0.0
            ),
        },
    )
    mapper = DualModeParameterMapper(mode=mode, capabilities=caps, calibration=calibration)

    # 校验 MouthOpen 与 EyeOpenLeft/Right 覆写结果
    frame = MotionFrame(
        mouth_open=0.5,
        eye_open_left=1.0,
        eye_open_right=0.82,
        head_x=1.0,
        body_x=1.0,
    )
    vals = _to_dict(mapper.map_frame(frame))
    assert vals["MouthOpen"] == pytest.approx(0.05 + 0.5 * 0.70 + 0.05)  # 0.45
    assert vals["EyeOpenLeft"] == pytest.approx(1.35)
    assert vals["EyeOpenRight"] == pytest.approx(0.82)
    assert vals["FaceAngleX"] == pytest.approx(17.0)  # 15.0 + 2.0
    if mode == VTSDriverMode.ENHANCED:
        assert vals["SimBodyAngleX"] == pytest.approx(6.0)

    # 覆写超出 VTS 硬件上下界时，最终仍安全钳位在 [bounds.min, bounds.max]
    extreme_cal = ModelCalibration(
        overrides={
            "MouthOpen": ParameterRangeOverride(
                param_id="MouthOpen", enabled=True, out_min=0.0, out_max=2.5, offset=0.2
            ),
            "EyeOpenLeft": ParameterRangeOverride(
                param_id="EyeOpenLeft", enabled=True, out_min=0.0, out_max=3.0, offset=0.0
            ),
        }
    )
    mapper.set_calibration(extreme_cal)
    clamped_vals = _to_dict(mapper.map_frame(MotionFrame(mouth_open=1.0, eye_open_left=1.0)))
    assert clamped_vals["MouthOpen"] == pytest.approx(1.0)
    assert clamped_vals["EyeOpenLeft"] == pytest.approx(1.9)


@pytest.mark.parametrize("mode", [VTSDriverMode.STANDARD, VTSDriverMode.ENHANCED])
def test_calibration_visual_center_and_hot_update(mode: VTSDriverMode) -> None:
    """验证视觉中心 XY、头部基准角与 link_head_to_gaze 联动偏移以及 set_calibration 热更新。"""
    mapper = DualModeParameterMapper(mode=mode)

    # 初始无偏移时中性帧精准为 0
    base_vals = _to_dict(mapper.map_frame(MotionFrame.neutral()))
    assert base_vals["EyeLeftX"] == pytest.approx(0.0)
    assert base_vals["FaceAngleX"] == pytest.approx(0.0)
    assert base_vals["FaceAngleY"] == pytest.approx(0.0)

    # 热更新视觉中心（link_head_to_gaze=True）：头角叠加 head_x/y/z + gaze_x*9° / gaze_y*6°
    cal_linked = ModelCalibration(
        model_id="mdl-vc",
        visual_center=VisualCenterConfig(
            gaze_x=0.4,
            gaze_y=-0.25,
            head_x=3.0,
            head_y=-2.0,
            head_z=1.5,
            link_head_to_gaze=True,
        ),
    )
    mapper.set_calibration(cal_linked)
    assert mapper.calibration.model_id == "mdl-vc"

    linked_vals = _to_dict(mapper.map_frame(MotionFrame.neutral()))
    assert linked_vals["EyeLeftX"] == pytest.approx(0.4)
    assert linked_vals["EyeRightX"] == pytest.approx(0.4)
    assert linked_vals["EyeLeftY"] == pytest.approx(-0.25)
    assert linked_vals["EyeRightY"] == pytest.approx(-0.25)
    assert linked_vals["FaceAngleX"] == pytest.approx(3.0 + 0.4 * 9.0)  # 6.6
    assert linked_vals["FaceAngleY"] == pytest.approx(-2.0 + (-0.25) * 6.0)  # -3.5
    assert linked_vals["FaceAngleZ"] == pytest.approx(1.5)

    # 视线接近极限时平滑限幅在 [-1, 1] 内
    extreme_eye = _to_dict(mapper.map_frame(MotionFrame(eye_left_x=0.9, eye_right_x=0.9)))
    assert 0.85 < extreme_eye["EyeLeftX"] <= 1.0
    assert 0.85 < extreme_eye["EyeRightX"] <= 1.0

    # 热更新关闭 link_head_to_gaze=False：仅保留显式 head_x/y/z，不再叠加 gaze 联动角度
    cal_unlinked = ModelCalibration(
        model_id="mdl-vc",
        visual_center=VisualCenterConfig(
            gaze_x=0.4,
            gaze_y=-0.25,
            head_x=3.0,
            head_y=-2.0,
            head_z=1.5,
            link_head_to_gaze=False,
        ),
    )
    mapper.set_calibration(cal_unlinked)
    unlinked_vals = _to_dict(mapper.map_frame(MotionFrame.neutral()))
    assert unlinked_vals["EyeLeftX"] == pytest.approx(0.4)
    assert unlinked_vals["FaceAngleX"] == pytest.approx(3.0)
    assert unlinked_vals["FaceAngleY"] == pytest.approx(-2.0)
    assert unlinked_vals["FaceAngleZ"] == pytest.approx(1.5)

    # 热更新重置为 None 时立即恢复中性零偏移
    mapper.set_calibration(None)
    reset_vals = _to_dict(mapper.map_frame(MotionFrame.neutral()))
    assert reset_vals["EyeLeftX"] == pytest.approx(0.0)
    assert reset_vals["FaceAngleX"] == pytest.approx(0.0)
    assert reset_vals["FaceAngleY"] == pytest.approx(0.0)
    assert reset_vals["FaceAngleZ"] == pytest.approx(0.0)
