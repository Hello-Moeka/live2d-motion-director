"""全局 Pydantic v2 Schema 契约与 AppSettings 单元测试。"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from live2d_director import AppSettings, __version__
from live2d_director.schemas import (
    ENHANCED_CUSTOM_PARAMETER_MAP,
    ENHANCED_CUSTOM_PARAMETERS,
    VTS_CUSTOM_PARAM_NAME_PATTERN,
    AcousticFrames,
    AlignedWord,
    AudioAnalysisResult,
    AudioMode,
    ConfigBundle,
    CustomGlobalPreset,
    CustomParameterSpec,
    EmotionLabel,
    EmotionSpan,
    ExpressionEvent,
    GazeEvent,
    GazeTarget,
    GestureEvent,
    GestureIntent,
    HotkeyEvent,
    JobProgress,
    JobStatus,
    ModelCalibration,
    ModelCalibrationPreset,
    MotionFrame,
    MotionTrack,
    ParameterRangeOverride,
    PerformanceScript,
    PhonemeSegment,
    PhonemeType,
    ProjectMeta,
    ProjectState,
    StyleControls,
    VisualCenterConfig,
    VTSConnectionStatus,
    VTSDriverMode,
    VTSParameterValue,
    WaveformPeaks,
)


def test_package_version_and_settings_defaults(tmp_settings: AppSettings) -> None:
    assert __version__ == "0.1.0"
    assert tmp_settings.vts_ws_url == "ws://127.0.0.1:8001"
    assert tmp_settings.fps == 60
    assert tmp_settings.llm_timeout_sec == pytest.approx(120.0)
    assert tmp_settings.performance_profile == "auto"
    assert tmp_settings.whisper_model_size == "auto"
    assert tmp_settings.vts_default_mode is VTSDriverMode.STANDARD
    assert tmp_settings.projects_dir.exists()
    assert tmp_settings.cache_dir.exists()
    assert tmp_settings.resolved_token_path.parent.exists()

    assert AppSettings(performance_profile="cpu_lite", whisper_model_size="small").performance_profile == "cpu_lite"
    with pytest.raises(ValidationError):
        AppSettings(performance_profile="invalid_tier")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        AppSettings(llm_timeout_sec=601.0)


def test_settings_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LIVE2D_DIRECTOR_VTS_WS_URL", "ws://127.0.0.1:9001")
    monkeypatch.setenv("LIVE2D_DIRECTOR_AUDIO_OFFSET_MS", "45.5")
    monkeypatch.setenv("LIVE2D_DIRECTOR_LLM_ENABLED", "true")
    monkeypatch.setenv("LIVE2D_DIRECTOR_LLM_MODEL", "deepseek-chat")
    monkeypatch.setenv("LIVE2D_DIRECTOR_DATA_DIR", str(tmp_path / "custom_data"))

    cfg = AppSettings()
    assert cfg.vts_ws_url == "ws://127.0.0.1:9001"
    assert cfg.audio_offset_ms == pytest.approx(45.5)
    assert cfg.llm_enabled is True
    assert cfg.llm_model == "deepseek-chat"
    assert cfg.resolved_token_path == tmp_path / "custom_data" / "vts_token.json"


def test_enhanced_custom_parameters_conform_to_vts_rules() -> None:
    expected_names = {
        "SimBodyAngleX",
        "SimBodyAngleY",
        "SimBodyAngleZ",
        "SimBreath",
        "SimJawOpen",
        "SimMouthFunnel",
        "SimMouthPucker",
        "SimMouthShrug",
        "SimMouthStretch",
        "SimMouthPress",
        "SimCheekPuff",
        "SimBrowForm",
    }
    actual_names = {spec.name for spec in ENHANCED_CUSTOM_PARAMETERS}
    assert expected_names == actual_names
    assert set(ENHANCED_CUSTOM_PARAMETER_MAP.keys()) == expected_names

    # 验证每一个 source_channel 都真实存在于 MotionFrame 中
    frame_fields = set(MotionFrame.model_fields.keys())
    for spec in ENHANCED_CUSTOM_PARAMETERS:
        assert VTS_CUSTOM_PARAM_NAME_PATTERN.match(spec.name)
        assert 4 <= len(spec.name) <= 32
        assert spec.name.isalnum()
        assert spec.min < spec.max
        assert spec.min <= spec.default_value <= spec.max
        assert spec.source_channel in frame_fields


@pytest.mark.parametrize("bad_name", ["abc", "Sim_Body", "Sim Body", "A" * 33, "Sim-Jaw"])
def test_custom_parameter_spec_rejects_invalid_vts_names(bad_name: str) -> None:
    with pytest.raises(ValidationError):
        CustomParameterSpec(name=bad_name, min=0.0, max=1.0, default_value=0.5)


def test_custom_parameter_spec_rejects_invalid_bounds() -> None:
    with pytest.raises(ValidationError):
        CustomParameterSpec(name="SimTestParam", min=1.0, max=1.0, default_value=1.0)
    with pytest.raises(ValidationError):
        CustomParameterSpec(name="SimTestParam", min=0.0, max=1.0, default_value=1.5)


def test_vts_status_and_parameter_value_validation() -> None:
    status = VTSConnectionStatus(connected=True, authenticated=True, driver_mode=VTSDriverMode.ENHANCED)
    assert status.driver_mode is VTSDriverMode.ENHANCED

    val = VTSParameterValue(id="FaceAngleX", value=12.5, weight=0.9)
    assert val.value == pytest.approx(12.5)

    with pytest.raises(ValidationError):
        VTSParameterValue(id="FaceAngleX", value=0.0, weight=1.5)


def test_acoustic_frames_enforces_equal_lengths(sample_acoustic_frames: AcousticFrames) -> None:
    assert sample_acoustic_frames.num_frames == 60
    assert sample_acoustic_frames.fps == 60

    with pytest.raises(ValidationError):
        AcousticFrames(
            fps=60,
            rms=[0.1, 0.2],
            rms_norm=[0.1],
            is_speech=[True, True],
            is_breath=[False, False],
            f0_hz=[200.0, 210.0],
            f0_norm=[0.5, 0.5],
            vibrato=[0.0, 0.0],
            vowel_open=[0.5, 0.5],
            vowel_spread=[0.2, 0.2],
            vowel_round=[0.2, 0.2],
        )


def test_waveform_and_interval_validations() -> None:
    with pytest.raises(ValidationError):
        WaveformPeaks(sample_rate=44100, duration=1.0, num_buckets=3, mins=[0.0, 0.0], maxs=[0.1, 0.1])

    with pytest.raises(ValidationError):
        AlignedWord(text="测试", start=2.0, end=1.0)

    with pytest.raises(ValidationError):
        PhonemeSegment(phoneme=PhonemeType.BILABIAL, start=0.5, end=0.2)


def test_script_and_motion_track_roundtrip(
    sample_audio_analysis: AudioAnalysisResult,
    sample_performance_script: PerformanceScript,
    sample_motion_track: MotionTrack,
) -> None:
    # 枚举完整性校验
    assert len(EmotionLabel) == 10
    assert len(GestureIntent) == 9
    assert len(GazeTarget) == 6
    assert len(PhonemeType) == 8

    # JSON 序列化与反序列化闭环
    raw_script = sample_performance_script.model_dump_json()
    restored_script = PerformanceScript.model_validate_json(raw_script)
    assert restored_script.mode is AudioMode.SPEECH
    assert restored_script.emotions[0].emotion is EmotionLabel.HAPPY
    assert restored_script.gestures[0].intent is GestureIntent.NOD_EMPHASIS
    assert restored_script.gaze[0].target is GazeTarget.CAMERA

    # MotionTrack 定位与边界校验
    assert sample_motion_track.num_frames == 60
    mid = sample_motion_track.frame_at_time(0.5)
    assert mid is not None
    assert mid.time == pytest.approx(0.5, abs=1 / 60)

    with pytest.raises(ValidationError):
        MotionFrame(head_x=1.5)
    with pytest.raises(ValidationError):
        MotionFrame(mouth_open=-0.1)

    with pytest.raises(ValidationError):
        EmotionSpan(start=2.0, end=1.0)
    with pytest.raises(ValidationError):
        GestureEvent(start=1.0, end=0.5)
    with pytest.raises(ValidationError):
        GazeEvent(start=1.0, end=0.5)

    # ProjectState 聚合序列化
    meta = ProjectMeta(
        name="测试歌切工程",
        mode=AudioMode.SINGING,
        separate_vocals=True,
        director_instruction="偏高冷御姐，副歌轻扬嘴角不要大幅甩头",
    )
    assert meta.director_instruction == "偏高冷御姐，副歌轻扬嘴角不要大幅甩头"
    assert ProjectMeta(name="默认工程").director_instruction == ""
    job = JobProgress(project_id=meta.project_id, stage="analyze", status=JobStatus.RUNNING, progress=0.5)
    state = ProjectState(
        meta=meta,
        has_analysis=True,
        has_script=True,
        has_motion=True,
        analysis=sample_audio_analysis,
        script=restored_script,
        motion_summary={"num_frames": sample_motion_track.num_frames, "fps": 60},
        active_job=job,
    )
    reloaded = ProjectState.model_validate_json(state.model_dump_json())
    assert reloaded.meta.project_id == meta.project_id
    assert reloaded.active_job is not None
    assert reloaded.active_job.status is JobStatus.RUNNING

    # ExpressionEvent / HotkeyEvent 校验
    exp = ExpressionEvent(time=0.5, expression="shy.exp3.json", active=True, fade_time=0.3)
    hk = HotkeyEvent(time=1.0, hotkey_id="hk-001", label="比心")
    assert exp.fade_time == pytest.approx(0.3)
    assert hk.hotkey_id == "hk-001"


def test_style_controls_randomness_validation() -> None:
    default_style = StyleControls()
    assert default_style.randomness == pytest.approx(0.5)

    assert StyleControls(randomness=0.0).randomness == pytest.approx(0.0)
    assert StyleControls(randomness=1.0).randomness == pytest.approx(1.0)

    with pytest.raises(ValidationError):
        StyleControls(randomness=-0.01)
    with pytest.raises(ValidationError):
        StyleControls(randomness=1.01)


def test_model_calibration_and_visual_center_validation() -> None:
    default_cal = ModelCalibration()
    assert default_cal.model_id == "default"
    assert default_cal.visual_center.gaze_x == pytest.approx(0.0)
    assert default_cal.visual_center.link_head_to_gaze is True
    assert default_cal.overrides == {}

    cal = ModelCalibration(
        model_id="model_abc",
        visual_center=VisualCenterConfig(
            gaze_x=0.25, gaze_y=-0.15, head_x=5.0, head_y=-3.0, head_z=2.0, link_head_to_gaze=False
        ),
        overrides={
            "MouthOpen": ParameterRangeOverride(
                param_id="MouthOpen", enabled=True, out_min=0.05, out_max=0.85, offset=0.02
            ),
            "EyeOpenLeft": ParameterRangeOverride(
                param_id="EyeOpenLeft", enabled=True, out_min=0.0, out_max=0.92
            ),
        },
    )
    reloaded = ModelCalibration.model_validate_json(cal.model_dump_json())
    assert reloaded.model_id == "model_abc"
    assert reloaded.visual_center.gaze_x == pytest.approx(0.25)
    assert reloaded.visual_center.link_head_to_gaze is False
    assert reloaded.overrides["MouthOpen"].out_max == pytest.approx(0.85)

    with pytest.raises(ValidationError):
        ParameterRangeOverride(param_id="MouthOpen", out_min=0.8, out_max=0.2)
    with pytest.raises(ValidationError):
        VisualCenterConfig(gaze_x=0.7)
    with pytest.raises(ValidationError):
        VisualCenterConfig(head_y=-16.0)


def test_protected_items_default_seed_custom_preset_and_config_bundle() -> None:
    cal = ModelCalibration(
        model_id="m01",
        protected_expressions=["jacket_off.exp3.json", "glasses.exp3.json"],
        protected_hotkeys=["hk-coat-toggle"],
    )
    assert cal.protected_expressions == ["jacket_off.exp3.json", "glasses.exp3.json"]
    assert cal.protected_hotkeys == ["hk-coat-toggle"]

    meta = ProjectMeta(name="随机种子工程", default_seed=345678)
    assert meta.default_seed == 345678
    assert ProjectMeta(name="默认无种子").default_seed is None
    with pytest.raises(ValidationError):
        ProjectMeta(name="非法负种子", default_seed=-1)

    custom_preset = CustomGlobalPreset(
        id="custom_live_v1",
        name="我的精调演唱",
        description="偏舒缓自然口型清晰",
        recommended_mode="singing",
        base_preset="user_tuned_singing",
        style=StyleControls(
            preset="user_tuned_singing",
            amplitude=1.0,
            energy=0.85,
            groove=0.8,
            blink_rate=1.2,
            gaze_activity=1.05,
            lipsync_gain=1.35,
            smoothing=0.5,
            randomness=0.72,
            seed=123456,
        ),
        director_instruction="副歌柔和微笑不要频繁甩头",
        created_at="2026-12-17T16:00:00Z",
    )
    model_preset = ModelCalibrationPreset(
        id="cal_preset_hiyori",
        name="Hiyori · 唱歌机位",
        model_name="Hiyori",
        model_id="m01",
        calibration=cal,
        updated_at="2026-12-18T15:00:00Z",
    )
    bundle = ConfigBundle(
        version="1.0",
        exported_at="2026-12-17T16:00:00Z",
        app_config={"vts_ws_url": "ws://127.0.0.1:8001", "llm_model": "gpt-4o-mini"},
        vts_calibrations={"m01": cal},
        custom_presets=[custom_preset],
        model_calibration_presets=[model_preset],
    )
    restored = ConfigBundle.model_validate_json(bundle.model_dump_json())
    assert restored.version == "1.0"
    assert restored.vts_calibrations["m01"].protected_hotkeys == ["hk-coat-toggle"]
    assert restored.custom_presets[0].id == "custom_live_v1"
    assert restored.custom_presets[0].style.lipsync_gain == pytest.approx(1.35)
    assert len(restored.model_calibration_presets) == 1
    assert restored.model_calibration_presets[0].model_name == "Hiyori"
    assert restored.model_calibration_presets[0].calibration.protected_expressions == [
        "jacket_off.exp3.json",
        "glasses.exp3.json",
    ]
