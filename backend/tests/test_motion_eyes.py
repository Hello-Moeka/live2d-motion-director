"""测试生理眨眼分布、非对称快闭慢睁曲线、行为耦合（笑眼/转头/闭眼唱歌）与 VOR 反向补偿。"""

from __future__ import annotations

import numpy as np

from live2d_director.motion.eyes import EyeEngine
from live2d_director.motion.presets import PRESETS, get_preset
from live2d_director.schemas.audio import AcousticFrames, AudioAnalysisResult, AudioMode
from live2d_director.schemas.script import (
    GazeEvent,
    GazeTarget,
    GestureEvent,
    GestureIntent,
    PerformanceScript,
    StyleControls,
)


def _blank_analysis(duration: float, mode: AudioMode = AudioMode.SPEECH) -> AudioAnalysisResult:
    n = int(round(duration * 60))
    return AudioAnalysisResult(
        mode=mode,
        duration=duration,
        fps=60,
        acoustic=AcousticFrames(
            fps=60,
            rms=[0.2] * n,
            rms_norm=[0.3] * n,
            is_speech=[True] * n,
            is_breath=[False] * n,
            f0_hz=[220.0] * n,
            f0_norm=[0.45] * n,
            vibrato=[0.0] * n,
            vowel_open=[0.3] * n,
            vowel_spread=[0.3] * n,
            vowel_round=[0.2] * n,
        ),
    )


class TestEyeEngine:
    def test_lognormal_blink_distribution_and_asymmetric_curve(self) -> None:
        """验证对数正态眨眼分布、三段式谷底完全闭合停顿（Bottom Dwell）与双目同步（0–4ms）。"""
        duration = 180.0
        n = int(duration * 60)
        analysis = _blank_analysis(duration, AudioMode.SPEECH)
        script = PerformanceScript(
            mode=AudioMode.SPEECH,
            duration=duration,
            style=StyleControls(preset="natural_speech", seed=42),
        )
        preset = get_preset("natural_speech")
        zeros = np.zeros(n, dtype=np.float64)
        smile = np.full(n, 0.5, dtype=np.float64)

        out = EyeEngine().synthesize(
            analysis=analysis,
            script=script,
            preset=preset,
            head_x=zeros,
            head_y=zeros,
            mouth_smile=smile,
            num_frames=n,
            seed=42,
        )

        # 应产生足够样本量的眨眼（180s 均值 ~3.5s）
        assert len(out.blink_records) >= 32
        primary_times = [r.time for r in out.blink_records if not r.is_double]
        intervals = np.diff(primary_times)
        assert 2.2 <= float(np.mean(intervals)) <= 4.8
        # 非固定周期：标准差显著 > 0.7s，且防抽搐最小间距 >= 0.85s
        assert float(np.std(intervals)) > 0.7
        assert float(np.min(intervals)) >= 0.84
        # 应包含自然低频连眨（double-blink）
        double_count = sum(1 for r in out.blink_records if r.is_double)
        assert double_count >= 1

        # 检查每一次眨眼的三段式参数范围与双目同步（0–4ms）
        for rec in out.blink_records:
            assert 0.062 <= rec.close_duration_s <= 0.076
            assert 0.026 <= rec.dwell_duration_s <= 0.042
            assert 0.130 <= rec.open_duration_s <= 0.165
            assert rec.open_duration_s > rec.close_duration_s * 1.65
            assert 0.0 <= abs(rec.lr_offset_s) <= 0.004

        # 在真实渲染出的 60fps 曲线上核实首次主眨眼的谷底完全闭合帧数、快闭慢睁与双目同帧同步
        first_rec = next(r for r in out.blink_records if not r.is_double)
        i_start = max(0, int(first_rec.time * 60) - 2)
        i_end = min(n, int((first_rec.time + 0.35) * 60))
        seg_l = out.eye_open_left[i_start:i_end]
        seg_r = out.eye_open_right[i_start:i_end]

        # 谷底停顿相（26–42ms）：至少连续 2 帧实打实闭严（< 0.03），杜绝单帧尖刺被 VTS 吞成抽搐
        closed_frames_l = int(np.sum(seg_l < 0.03))
        closed_frames_r = int(np.sum(seg_r < 0.03))
        assert closed_frames_l >= 2
        assert closed_frames_r >= 2

        idx_min_l = int(np.argmin(seg_l))
        idx_min_r = int(np.argmin(seg_r))
        # 双目同步开合（最低点差 <= 1 帧）
        assert abs(idx_min_l - idx_min_r) <= 1

        # 闭合相帧数应明显短于睁回相帧数
        baseline = float(np.percentile(seg_l, 95))
        close_frames = idx_min_l - int(np.argmax(seg_l[: idx_min_l + 1] < baseline * 0.88))
        post = seg_l[idx_min_l:]
        open_frames = int(np.argmax(post > baseline * 0.85))
        assert open_frames > close_frames

    def test_vor_counter_rotation_sign_and_mode_strength(self) -> None:
        """VOR 前庭眼动反射：头向右/上转时眼球必须向左/下反向补偿，且演说模式补偿强于唱歌模式。"""
        duration = 4.0
        n = int(duration * 60)
        head_x = np.full(n, 0.70, dtype=np.float64)
        head_y = np.full(n, 0.55, dtype=np.float64)
        smile = np.full(n, 0.50, dtype=np.float64)

        speech_analysis = _blank_analysis(duration, AudioMode.SPEECH)
        speech_script = PerformanceScript(
            mode=AudioMode.SPEECH,
            duration=duration,
            style=StyleControls(preset="natural_speech", gaze_activity=0.0, seed=10),
            gaze=[GazeEvent(start=0.0, end=duration, target=GazeTarget.CAMERA, strength=1.0)],
        )
        speech_out = EyeEngine().synthesize(
            analysis=speech_analysis,
            script=speech_script,
            preset=get_preset("natural_speech"),
            head_x=head_x,
            head_y=head_y,
            mouth_smile=smile,
            num_frames=n,
            seed=10,
        )

        # 反向补偿符号必须为负
        assert float(np.mean(speech_out.eye_left_x[30:])) < -0.35
        assert float(np.mean(speech_out.eye_right_x[30:])) < -0.35
        assert float(np.mean(speech_out.eye_left_y[30:])) < -0.25
        assert float(np.mean(speech_out.eye_right_y[30:])) < -0.25

        # 唱歌沉浸模式 VOR 补偿弱于演说模式
        sing_analysis = _blank_analysis(duration, AudioMode.SINGING)
        sing_script = PerformanceScript(
            mode=AudioMode.SINGING,
            duration=duration,
            style=StyleControls(preset="ballad_singing", gaze_activity=0.0, seed=10),
            gaze=[GazeEvent(start=0.0, end=duration, target=GazeTarget.CAMERA, strength=1.0)],
        )
        sing_out = EyeEngine().synthesize(
            analysis=sing_analysis,
            script=sing_script,
            preset=get_preset("ballad_singing"),
            head_x=head_x,
            head_y=head_y,
            mouth_smile=smile,
            num_frames=n,
            seed=10,
        )
        assert float(np.mean(sing_out.eye_left_x[30:])) < -0.10
        assert abs(float(np.mean(speech_out.eye_left_x[30:]))) > abs(float(np.mean(sing_out.eye_left_x[30:]))) + 0.15

    def test_behavior_couplings_head_turn_smile_and_closed_singing(self) -> None:
        """验证大幅转头协同眨眼、笑眼上限压低、唱歌闭眼意图与 GazeEvent 扫视。"""
        duration = 6.0
        n = int(duration * 60)
        t = np.arange(n, dtype=np.float64) / 60.0

        # 在 t = 2.0s 施加一次真正急转头（峰值角速度 ~5.0/s > 2.1 阈值）
        head_x = 0.7 * np.tanh((t - 2.0) / 0.14)
        head_y = np.zeros(n, dtype=np.float64)

        analysis = _blank_analysis(duration, AudioMode.SINGING)
        script = PerformanceScript(
            mode=AudioMode.SINGING,
            duration=duration,
            style=StyleControls(preset="ballad_singing", seed=99),
            gestures=[
                GestureEvent(start=3.5, end=5.0, intent=GestureIntent.EYES_CLOSED_SINGING, intensity=1.0)
            ],
            gaze=[
                GazeEvent(start=0.5, end=1.4, target=GazeTarget.UP_RIGHT, strength=1.0),
            ],
        )
        preset = get_preset("ballad_singing")

        # 对比中性微笑 vs 灿烂笑眼
        out_neutral = EyeEngine().synthesize(
            analysis, script, preset, head_x, head_y, np.full(n, 0.50), n, seed=99
        )
        out_smile = EyeEngine().synthesize(
            analysis, script, preset, head_x, head_y, np.full(n, 0.96), n, seed=99
        )

        # 1. 大幅快速转头应触发协同眨眼
        coupled = [r for r in out_neutral.blink_records if r.is_head_coupled and abs(r.time - 2.0) < 0.35]
        assert len(coupled) >= 1

        # 2. 笑眼压低睁眼上限（取非闭眼非眨眼的稳态高分位数比较）
        q90_neutral = float(np.percentile(out_neutral.eye_open_left[:180], 90))
        q90_smile = float(np.percentile(out_smile.eye_open_left[:180], 90))
        assert q90_smile < q90_neutral - 0.12

        # 3. 唱歌闭眼意图段（3.8s - 4.7s）双眼柔和闭合
        assert float(np.mean(out_neutral.eye_open_left[235:280])) < 0.18
        assert float(np.mean(out_neutral.eye_open_right[235:280])) < 0.18

        # 4. GazeEvent UP_RIGHT 期间视线克制偏向右上（收敛焦点区，绝不拉到 ±0.6 眼角翻白眼）
        # 注意 t=0.5~1.4s 时 head_x≈-0.7 叠有正向 VOR 补偿，故验证右上方且收敛合理
        assert float(np.mean(out_neutral.eye_left_x[40:80])) > 0.15
        assert 0.10 < float(np.mean(out_neutral.eye_left_y[40:80])) < 0.30

    def test_eye_open_ceiling_prevents_wide_eyed_glare(self) -> None:
        """所有 7 套预设在正常与惊讶状态下睁眼上限均严格 <= 0.90 防瞪眼，酷飒预设眼神更慵懒克制。"""
        duration = 8.0
        n = int(duration * 60)
        zeros = np.zeros(n, dtype=np.float64)
        neutral_smile = np.full(n, 0.50, dtype=np.float64)
        surprise = np.ones(n, dtype=np.float64)

        resting_q90: dict[str, float] = {}
        for name, preset in PRESETS.items():
            mode = AudioMode.SINGING if preset.recommended_mode == "singing" else AudioMode.SPEECH
            analysis = _blank_analysis(duration, mode)
            script = PerformanceScript(
                mode=mode,
                duration=duration,
                style=StyleControls(preset=name, seed=42),
            )
            out_normal = EyeEngine().synthesize(
                analysis, script, preset, zeros, zeros, neutral_smile, n, seed=42
            )
            out_surprised = EyeEngine().synthesize(
                analysis,
                script,
                preset,
                zeros,
                zeros,
                neutral_smile,
                n,
                emotion_surprise=surprise,
                seed=42,
            )

            assert float(np.max(out_normal.eye_open_left)) <= 0.90
            assert float(np.max(out_normal.eye_open_right)) <= 0.90
            assert float(np.max(out_surprised.eye_open_left)) <= 0.90
            assert float(np.max(out_surprised.eye_open_right)) <= 0.90
            resting_q90[name] = float(np.percentile(out_normal.eye_open_left, 90))

        # 酷飒御姐预设（eye_open_ceiling=0.75）明显比元气偶像（0.83–0.84）更慵懒沉稳
        assert resting_q90["cool_stage_singing"] < 0.79
        assert resting_q90["cool_stage_singing"] < resting_q90["idol_fresh_singing"] - 0.04

    def test_focused_gaze_range_and_eyelid_vertical_coupling(self) -> None:
        """验证强镜头聚焦防乱飘、收敛的视线范围，以及向下看微垂眼睑/向上看轻提眼睑的垂直联动。"""
        duration = 12.0
        n = int(duration * 60)
        zeros = np.zeros(n, dtype=np.float64)
        neutral_smile = np.full(n, 0.50, dtype=np.float64)
        analysis = _blank_analysis(duration, AudioMode.SPEECH)
        preset = get_preset("natural_speech")

        # 1. 全程注视 CAMERA 时眼神稳稳聚焦在中心附近，绝不四处乱飘
        cam_script = PerformanceScript(
            mode=AudioMode.SPEECH,
            duration=duration,
            style=StyleControls(preset="natural_speech", seed=42),
            gaze=[GazeEvent(start=0.0, end=duration, target=GazeTarget.CAMERA, strength=1.0)],
        )
        out_cam = EyeEngine().synthesize(
            analysis, cam_script, preset, zeros, zeros, neutral_smile, n, seed=42
        )
        assert float(np.std(out_cam.eye_left_x)) < 0.035
        assert float(np.max(np.abs(out_cam.eye_left_x))) < 0.12
        assert float(np.max(np.abs(out_cam.eye_left_y))) < 0.10

        # 2. 对比向下看（DOWN_LYRICS）与向上微看（UP_RIGHT）的收敛偏角与眼睑垂直联动
        gaze_script = PerformanceScript(
            mode=AudioMode.SPEECH,
            duration=duration,
            style=StyleControls(preset="natural_speech", randomness=0.0, seed=42),
            gaze=[
                GazeEvent(start=0.5, end=5.5, target=GazeTarget.DOWN_LYRICS, strength=1.0),
                GazeEvent(start=6.5, end=11.5, target=GazeTarget.UP_RIGHT, strength=1.0),
            ],
        )
        out_gaze = EyeEngine().synthesize(
            analysis, gaze_script, preset, zeros, zeros, neutral_smile, n, seed=42
        )

        # 收敛后的偏角范围自然克制（绝不到 ±0.5+ 眼角翻白眼）
        down_y = float(np.mean(out_gaze.eye_left_y[60:300]))
        up_x = float(np.mean(out_gaze.eye_left_x[420:660]))
        up_y = float(np.mean(out_gaze.eye_left_y[420:660]))
        assert -0.32 < down_y < -0.18
        assert 0.15 < up_x < 0.30
        assert 0.12 < up_y < 0.25

        # 眼睑-视线垂直联动：向下看时稳态睁眼上界自然低于向上看时（取 85 分位避开眨眼谷）
        open_down = float(np.percentile(out_gaze.eye_open_left[60:300], 85))
        open_up = float(np.percentile(out_gaze.eye_open_left[420:660], 85))
        assert open_down < open_up - 0.02
