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
        """验证长时长下的对数正态非均匀眨眼分布、连眨机制、快闭慢睁非对称性与左右眼 10–18ms 微差。"""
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

        # 应产生足够样本量的眨眼（180s 均值 ~3.4s，约 40–75 次含连眨）
        assert len(out.blink_records) >= 35
        primary_times = [r.time for r in out.blink_records if not r.is_double]
        intervals = np.diff(primary_times)
        assert 2.2 <= float(np.mean(intervals)) <= 4.6
        # 非固定周期：标准差显著 > 0.7s
        assert float(np.std(intervals)) > 0.7
        # 应包含自然连眨（double-blink）
        double_count = sum(1 for r in out.blink_records if r.is_double)
        assert double_count >= 1

        # 检查每一次眨眼的快闭慢睁非对称性与 10–18ms 左右眼微差
        for rec in out.blink_records:
            assert 0.065 <= rec.close_duration_s <= 0.088
            assert 0.140 <= rec.open_duration_s <= 0.190
            assert rec.open_duration_s > rec.close_duration_s * 1.7
            assert 0.010 <= abs(rec.lr_offset_s) <= 0.018

        # 在真实渲染出的 60fps 曲线上核实首次主眨眼的快闭慢睁与左右微异步
        first_rec = next(r for r in out.blink_records if not r.is_double)
        i_start = max(0, int(first_rec.time * 60) - 2)
        i_end = min(n, int((first_rec.time + 0.35) * 60))
        seg_l = out.eye_open_left[i_start:i_end]
        seg_r = out.eye_open_right[i_start:i_end]
        idx_min_l = int(np.argmin(seg_l))
        idx_min_r = int(np.argmin(seg_r))
        assert seg_l[idx_min_l] < 0.15
        # 闭眼段帧数应明显短于睁回段帧数（按实际放松睁眼基线相对阈值测量）
        baseline = float(np.percentile(seg_l, 95))
        close_frames = idx_min_l - int(np.argmax(seg_l[: idx_min_l + 1] < baseline * 0.88))
        post = seg_l[idx_min_l:]
        open_frames = int(np.argmax(post > baseline * 0.85))
        assert open_frames > close_frames
        # 左右眼最低点有轻微时差或幅值差（绝不机械完全一致）
        assert not np.allclose(seg_l, seg_r)
        assert abs(idx_min_l - idx_min_r) <= 3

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

        # 在 t = 2.0s 施加一次快速大幅转头（-0.7 -> +0.7 耗时 ~0.3s）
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

        # 4. GazeEvent UP_RIGHT 期间视线朝右上方移动
        assert float(np.mean(out_neutral.eye_left_x[40:80])) > 0.35
        assert float(np.mean(out_neutral.eye_left_y[40:80])) > 0.25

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
