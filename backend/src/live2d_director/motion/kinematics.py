"""有机九轴运动链（头部 XYZ / 身体 XYZ / 位移 XYZ + 呼吸）与双场景表演策略。

实现：
- 多倍频 Perlin 噪声重心微漂移 + 非等周期呼吸振荡（杜绝静音与间奏期僵硬站桩）；
- 头身 80–130ms 相位滞后 + 低频高阻尼躯干跟随 + 反向平衡（counter-balance），彻底解耦头身；
- 演说/杂谈策略（``speech``）：句首与重音能量峰触发自然点头、疑问/转折歪头与挑眉、换气微抬复位；
- 唱歌策略（``singing``）：锚定 ``BeatGrid`` 节拍的有机 8 字/钟摆律动（副歌放大/主歌克制/间奏沉浸摇摆）、
  高音（``f0_norm > 0.72``）仰头前倾挑眉、颤音微共振。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from live2d_director.motion.dynamics import (
    BreathOscillator,
    FloatArray,
    MarkovDirectionChain,
    OrnsteinUhlenbeckProcess,
    PerlinNoise1D,
    PinkNoise1F,
    SecondOrderFilter,
    asymmetric_smooth,
    derive_child_seeds,
    fractional_delay,
)
from live2d_director.motion.presets import MotionPreset
from live2d_director.schemas.audio import (
    AcousticFrames,
    AudioAnalysisResult,
    AudioMode,
    BeatGrid,
    MusicSection,
    MusicSectionType,
)
from live2d_director.schemas.script import (
    EmotionLabel,
    GestureIntent,
    PerformanceScript,
)

# 音乐段落能量/律动倍率表（唱歌模式）
_SECTION_GROOVE_SCALE: dict[MusicSectionType, float] = {
    MusicSectionType.INTRO: 0.62,
    MusicSectionType.VERSE: 0.72,
    MusicSectionType.PRE_CHORUS: 1.08,
    MusicSectionType.CHORUS: 1.38,
    MusicSectionType.INSTRUMENTAL: 1.18,
    MusicSectionType.OUTRO: 0.58,
}

# 情绪对基础姿态的柔和偏置：(head_y_bias, head_z_bias, pos_z_bias, arousal_boost)
_EMOTION_POSTURE_BIAS: dict[EmotionLabel, tuple[float, float, float, float]] = {
    EmotionLabel.NEUTRAL: (0.00, 0.00, 0.00, 0.00),
    EmotionLabel.HAPPY: (0.08, 0.06, 0.08, 0.18),
    EmotionLabel.TENDER: (-0.04, 0.12, 0.06, -0.10),
    EmotionLabel.EXCITED: (0.12, 0.04, 0.16, 0.30),
    EmotionLabel.SAD: (-0.18, -0.08, -0.10, -0.22),
    EmotionLabel.SURPRISED: (0.14, 0.00, -0.12, 0.25),
    EmotionLabel.ANGRY: (-0.08, -0.04, 0.18, 0.28),
    EmotionLabel.SHY: (-0.12, 0.16, -0.14, -0.05),
    EmotionLabel.PLAYFUL: (0.06, 0.18, 0.10, 0.20),
    EmotionLabel.FOCUSED: (-0.03, 0.00, 0.10, 0.05),
}


@dataclass(frozen=True)
class KinematicsOutput:
    """60fps 九轴运动链、呼吸与泊松自发微动作耦合输出。"""

    head_x: FloatArray
    head_y: FloatArray
    head_z: FloatArray
    body_x: FloatArray
    body_y: FloatArray
    body_z: FloatArray
    pos_x: FloatArray
    pos_y: FloatArray
    pos_z: FloatArray
    breath: FloatArray
    brow_kinematic_lift: FloatArray
    """由高音仰头、疑问歪头与换气上抬共同贡献的眉毛联动抬升信号 [-0.5, 1.0]。"""
    spontaneous_brow_asym: FloatArray
    """泊松自发单侧挑眉/思考微动作驱动的左右眉不对称偏移 [-0.25, 0.25]。"""
    spontaneous_smirk: FloatArray
    """泊松自发短暂嘴角微扬偏移 [0, 0.20]。"""
    spontaneous_lip_part: FloatArray
    """泊松自发话前微张嘴预备信号 [0, 0.20]。"""
    spontaneous_gaze_x: FloatArray
    """泊松自发微歪头思考伴随的水平轻瞥偏移 [-0.35, 0.35]。"""
    spontaneous_gaze_y: FloatArray
    """泊松自发微歪头思考伴随的垂直轻瞥偏移 [-0.35, 0.35]。"""


def _align_array(values: list[float] | list[bool], num_frames: int, default: float = 0.0) -> FloatArray:
    if not values:
        return np.full(num_frames, default, dtype=np.float64)
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape[0] == num_frames:
        return arr
    if arr.shape[0] > num_frames:
        return arr[:num_frames].copy()
    out = np.full(num_frames, default, dtype=np.float64)
    out[: arr.shape[0]] = arr
    return out


class KinematicsEngine:
    """有机九轴运动链与演说/唱歌双场景表演合成器。"""

    def synthesize(
        self,
        analysis: AudioAnalysisResult,
        script: PerformanceScript,
        preset: MotionPreset,
        num_frames: int,
        seed: int = 42,
    ) -> KinematicsOutput:
        """合成完整 60fps 九轴姿态与呼吸轨迹。"""
        if num_frames <= 0:
            empty = np.empty(0, dtype=np.float64)
            return KinematicsOutput(
                head_x=empty,
                head_y=empty.copy(),
                head_z=empty.copy(),
                body_x=empty.copy(),
                body_y=empty.copy(),
                body_z=empty.copy(),
                pos_x=empty.copy(),
                pos_y=empty.copy(),
                pos_z=empty.copy(),
                breath=empty.copy(),
                brow_kinematic_lift=empty.copy(),
                spontaneous_brow_asym=empty.copy(),
                spontaneous_smirk=empty.copy(),
                spontaneous_lip_part=empty.copy(),
                spontaneous_gaze_x=empty.copy(),
                spontaneous_gaze_y=empty.copy(),
            )

        fps = float(analysis.fps or 60)
        dt = 1.0 / fps
        times = np.arange(num_frames, dtype=np.float64) * dt
        ac: AcousticFrames = analysis.acoustic
        rand = float(np.clip(preset.randomness, 0.0, 1.0))

        # 从主种子派生相互统计独立的子种子（同 seed 100% 复现，换 seed 如同真人重录新 Take）
        child_seeds = derive_child_seeds(seed + 1103, 18)
        (
            s_breath,
            s_perlin,
            s_ou_hx,
            s_ou_hy,
            s_ou_hz,
            s_ou_bx,
            s_ou_bz,
            s_ou_px,
            s_speech,
            s_sing,
            s_ges,
            s_poisson,
            s_tr_hx,
            s_tr_hy,
            s_tr_hz,
            s_tr_bx,
            s_tr_bz,
            s_tr_px,
        ) = child_seeds

        rms_norm = np.clip(_align_array(ac.rms_norm, num_frames, 0.0), 0.0, 1.0)
        is_speech = np.clip(_align_array(ac.is_speech, num_frames, 0.0), 0.0, 1.0)
        is_breath = np.clip(_align_array(ac.is_breath, num_frames, 0.0), 0.0, 1.0)
        f0_norm = np.clip(_align_array(ac.f0_norm, num_frames, 0.5), 0.0, 1.0)
        vibrato = np.clip(_align_array(ac.vibrato, num_frames, 0.0), 0.0, 1.0)

        # 1. 非等周期动态呼吸振荡器（响应 is_breath 换气段）
        breath_osc = BreathOscillator(
            base_freq_hz=preset.breath_base_freq_hz,
            freq_drift_ratio=0.06 + 0.14 * rand,
            seed=s_breath,
        )
        breath_out = breath_osc.generate(
            num_frames=num_frames,
            fps=fps,
            is_breath=is_breath,
            energy=rms_norm,
        )
        breath = np.clip(0.5 + (breath_out.breath - 0.5) * preset.breath_depth, 0.0, 1.0)
        inhale_pulse = breath_out.inhale_pulse

        # 2. 多倍频 Perlin 噪声微漂移 + OU 均值回归基准漂移（数十秒慢速偏移几度再无意识回归）
        drift_scale = preset.idle_drift_strength * (0.22 + 0.98 * rand)
        p_hx = PerlinNoise1D(s_perlin + 1).fbm(times, base_freq=0.19, octaves=3, phase_offset=1.3)
        p_hy = PerlinNoise1D(s_perlin + 2).fbm(times, base_freq=0.15, octaves=3, phase_offset=4.7)
        p_hz = PerlinNoise1D(s_perlin + 3).fbm(times, base_freq=0.13, octaves=3, phase_offset=8.2)
        p_bx = PerlinNoise1D(s_perlin + 4).fbm(times, base_freq=0.09, octaves=2, phase_offset=2.9)
        p_bz = PerlinNoise1D(s_perlin + 5).fbm(times, base_freq=0.08, octaves=2, phase_offset=6.1)
        p_px = PerlinNoise1D(s_perlin + 6).fbm(times, base_freq=0.08, octaves=2, phase_offset=9.5)

        if rand > 0.0:
            # OU 基准姿态漂移：等效 ±2°~5° 在 10–25 秒尺度缓慢游走并向中轴均值回归
            ou_hx = OrnsteinUhlenbeckProcess(tau_s=9.5, sigma=0.17 * rand, seed=s_ou_hx).generate(num_frames, fps)
            ou_hy = OrnsteinUhlenbeckProcess(tau_s=11.0, sigma=0.11 * rand, seed=s_ou_hy).generate(num_frames, fps)
            ou_hz = OrnsteinUhlenbeckProcess(tau_s=10.5, sigma=0.16 * rand, seed=s_ou_hz).generate(num_frames, fps)
            ou_bx = OrnsteinUhlenbeckProcess(tau_s=13.5, sigma=0.14 * rand, seed=s_ou_bx).generate(num_frames, fps)
            ou_bz = OrnsteinUhlenbeckProcess(tau_s=13.5, sigma=0.15 * rand, seed=s_ou_bz).generate(num_frames, fps)
            ou_px = OrnsteinUhlenbeckProcess(tau_s=15.0, sigma=0.13 * rand, seed=s_ou_px).generate(num_frames, fps)
        else:
            ou_hx = np.zeros(num_frames, dtype=np.float64)
            ou_hy = np.zeros(num_frames, dtype=np.float64)
            ou_hz = np.zeros(num_frames, dtype=np.float64)
            ou_bx = np.zeros(num_frames, dtype=np.float64)
            ou_bz = np.zeros(num_frames, dtype=np.float64)
            ou_px = np.zeros(num_frames, dtype=np.float64)

        head_intent_x = p_hx * 0.14 * drift_scale + ou_hx
        head_intent_y = p_hy * 0.10 * drift_scale + ou_hy + (breath - 0.5) * 0.07 + inhale_pulse * 0.14
        head_intent_z = p_hz * 0.12 * drift_scale + ou_hz

        body_extra_x = p_bx * 0.10 * drift_scale + ou_bx
        body_extra_y = (breath - 0.5) * 0.10 + inhale_pulse * 0.12
        body_extra_z = p_bz * 0.14 * drift_scale + ou_bz

        pos_extra_x = p_px * 0.12 * drift_scale + ou_px
        pos_extra_y = (breath - 0.5) * 0.16 + inhale_pulse * 0.12
        pos_extra_z = np.zeros(num_frames, dtype=np.float64)

        brow_kinematic_lift = inhale_pulse * 0.16

        # 2.5 泊松偶发微动作（Spontaneous Micro-Behaviors：微歪头思考/不对称微扬/单侧挑眉/话前微启唇/深呼吸换姿）
        (
            sp_hz,
            sp_by,
            sp_bz,
            sp_breath,
            sp_brow_asym,
            sp_smirk,
            sp_lip_part,
            sp_gx,
            sp_gy,
        ) = self._generate_spontaneous_micro_behaviors(
            times=times,
            rms_norm=rms_norm,
            is_speech=is_speech,
            randomness=rand,
            seed=s_poisson,
        )
        head_intent_z += sp_hz
        body_extra_y += sp_by
        body_extra_z += sp_bz
        breath = np.clip(breath + sp_breath, 0.0, 1.0)
        pos_extra_y += sp_breath * 0.10

        # 3. 情绪姿态基线（柔和连续过渡）
        emo_hy, emo_hz, emo_pz = self._compute_emotion_posture(script, times, dt)
        head_intent_y += emo_hy
        head_intent_z += emo_hz
        pos_extra_z += emo_pz

        # 4. 双场景核心表演策略（speech vs singing）
        is_singing = analysis.mode == AudioMode.SINGING or script.mode == AudioMode.SINGING
        if is_singing:
            (
                s_hx,
                s_hy,
                s_hz,
                s_bx,
                s_by,
                s_bz,
                s_px,
                s_py,
                s_pz,
                s_brow,
            ) = self._singing_strategy(
                analysis=analysis,
                preset=preset,
                times=times,
                dt=dt,
                rms_norm=rms_norm,
                is_speech=is_speech,
                f0_norm=f0_norm,
                vibrato=vibrato,
                seed=s_sing,
            )
            head_intent_x += s_hx
            head_intent_y += s_hy
            head_intent_z += s_hz
            body_extra_x += s_bx
            body_extra_y += s_by
            body_extra_z += s_bz
            pos_extra_x += s_px
            pos_extra_y += s_py
            pos_extra_z += s_pz
            brow_kinematic_lift += s_brow
        else:
            (
                sp_hx,
                sp_hy,
                sp_hz,
                sp_by,
                sp_pz,
                sp_brow,
            ) = self._speech_strategy(
                preset=preset,
                times=times,
                dt=dt,
                rms_norm=rms_norm,
                is_speech=is_speech,
                is_breath=is_breath,
                seed=s_speech,
            )
            head_intent_x += sp_hx
            head_intent_y += sp_hy
            head_intent_z += sp_hz
            body_extra_y += sp_by
            pos_extra_z += sp_pz
            brow_kinematic_lift += sp_brow

        # 5. 叠加声明式剧本 GestureEvent（点头强调、歪头疑问、身体前倾、节拍摇摆、高音抬头、思考转头等）
        (
            g_hx,
            g_hy,
            g_hz,
            g_by,
            g_bz,
            g_pz,
            g_brow,
        ) = self._apply_gesture_events(script, preset, times, dt, s_ges)
        head_intent_x += g_hx
        head_intent_y += g_hy
        head_intent_z += g_hz
        body_extra_y += g_by
        body_extra_z += g_bz
        pos_extra_z += g_pz
        brow_kinematic_lift += g_brow

        # 按预设幅度缩放头部意图
        head_intent_x = np.clip(head_intent_x * preset.head_amplitude, -1.0, 1.0)
        head_intent_y = np.clip(head_intent_y * preset.head_amplitude, -1.0, 1.0)
        head_intent_z = np.clip(head_intent_z * preset.head_amplitude, -1.0, 1.0)

        # 6. 头部独立二阶弹簧阻尼动力学（灵动轻盈，自然微回弹）
        hf, hzeta, hr = preset.head_dynamics
        head_x = np.clip(SecondOrderFilter(hf, hzeta, hr).process_array(head_intent_x, dt=dt), -1.0, 1.0)
        head_y = np.clip(
            SecondOrderFilter(hf * 1.06, max(0.45, hzeta * 0.96), hr).process_array(head_intent_y, dt=dt),
            -1.0,
            1.0,
        )
        head_z = np.clip(
            SecondOrderFilter(hf * 0.92, hzeta * 1.02, hr * 0.85).process_array(head_intent_z, dt=dt),
            -1.0,
            1.0,
        )

        # 7. 头身相位滞后链（80–130ms 延迟）+ 反向平衡（Counter-Balance）+ 低频高阻尼躯干动力学
        delay_ms = float(np.clip(preset.head_body_delay_ms, 80.0, 130.0))
        delay_frames = delay_ms * fps / 1000.0

        delayed_hx = fractional_delay(head_intent_x, delay_frames)
        delayed_hy = fractional_delay(head_intent_y, delay_frames)
        delayed_hz = fractional_delay(head_intent_z, delay_frames)

        follow = preset.body_follow_ratio
        cb = preset.counter_balance_ratio

        # 身体追踪延迟后的头部趋势，同时引入跨轴反向平衡防止“纸片刚体平移”
        body_target_x = (
            delayed_hx * follow
            - head_z * cb * 0.45
            + body_extra_x
        ) * preset.body_amplitude
        body_target_y = (
            delayed_hy * (follow * 0.72)
            + body_extra_y
        ) * preset.body_amplitude
        body_target_z = (
            delayed_hz * (follow * 0.55)
            - head_x * cb * 0.55
            + body_extra_z
        ) * preset.body_amplitude

        bf, bzeta, br = preset.body_dynamics
        body_x = np.clip(SecondOrderFilter(bf, bzeta, br).process_array(body_target_x, dt=dt), -1.0, 1.0)
        body_y = np.clip(SecondOrderFilter(bf, bzeta, br).process_array(body_target_y, dt=dt), -1.0, 1.0)
        body_z = np.clip(
            SecondOrderFilter(bf * 0.94, min(1.5, bzeta * 1.04), br).process_array(body_target_z, dt=dt),
            -1.0,
            1.0,
        )

        # 8. 空间位移三轴（重心平移、呼吸与律动垂直起伏、景深前倾拉近）
        pos_target_x = (pos_extra_x + body_z * 0.32 - head_x * cb * 0.18) * preset.pos_amplitude
        pos_target_y = (pos_extra_y + body_y * 0.22 - np.abs(body_z) * 0.08) * preset.pos_amplitude
        pos_target_z = (pos_extra_z + body_y * 0.18) * preset.pos_amplitude

        pf, pzeta, pr = preset.pos_dynamics
        pos_x = np.clip(SecondOrderFilter(pf, pzeta, pr).process_array(pos_target_x, dt=dt), -1.0, 1.0)
        pos_y = np.clip(SecondOrderFilter(pf * 1.05, pzeta, pr).process_array(pos_target_y, dt=dt), -1.0, 1.0)
        pos_z_flt = SecondOrderFilter(pf * 0.90, min(1.5, pzeta * 1.05), pr)
        pos_z = np.clip(pos_z_flt.process_array(pos_target_z, dt=dt), -1.0, 1.0)

        # 9. 低通 <3Hz 1/f 生理微震颤（等效 0.2°–0.6° 极微幅生命感，严禁 >4Hz 高频毛刺抽搐）
        if rand > 0.0:
            tr_head_amp = 0.018 * rand  # 约 0.54° 等效峰值（头轴 ±30° 空间）
            tr_body_amp = 0.012 * rand
            tr_pos_amp = 0.010 * rand
            head_x = np.clip(
                head_x + PinkNoise1F(cutoff_hz=2.5, seed=s_tr_hx).generate(num_frames, fps) * tr_head_amp,
                -1.0,
                1.0,
            )
            head_y = np.clip(
                head_y + PinkNoise1F(cutoff_hz=2.5, seed=s_tr_hy).generate(num_frames, fps) * tr_head_amp,
                -1.0,
                1.0,
            )
            head_z = np.clip(
                head_z + PinkNoise1F(cutoff_hz=2.4, seed=s_tr_hz).generate(num_frames, fps) * tr_head_amp,
                -1.0,
                1.0,
            )
            body_x = np.clip(
                body_x + PinkNoise1F(cutoff_hz=2.2, seed=s_tr_bx).generate(num_frames, fps) * tr_body_amp,
                -1.0,
                1.0,
            )
            body_z = np.clip(
                body_z + PinkNoise1F(cutoff_hz=2.2, seed=s_tr_bz).generate(num_frames, fps) * tr_body_amp,
                -1.0,
                1.0,
            )
            pos_x = np.clip(
                pos_x + PinkNoise1F(cutoff_hz=2.0, seed=s_tr_px).generate(num_frames, fps) * tr_pos_amp,
                -1.0,
                1.0,
            )

        brow_kinematic_lift = np.clip(
            SecondOrderFilter(3.5, 0.88, 0.05).process_array(brow_kinematic_lift, dt=dt),
            -0.5,
            1.0,
        )

        return KinematicsOutput(
            head_x=head_x,
            head_y=head_y,
            head_z=head_z,
            body_x=body_x,
            body_y=body_y,
            body_z=body_z,
            pos_x=pos_x,
            pos_y=pos_y,
            pos_z=pos_z,
            breath=breath,
            brow_kinematic_lift=brow_kinematic_lift,
            spontaneous_brow_asym=sp_brow_asym,
            spontaneous_smirk=sp_smirk,
            spontaneous_lip_part=sp_lip_part,
            spontaneous_gaze_x=sp_gx,
            spontaneous_gaze_y=sp_gy,
        )

    def _compute_emotion_posture(
        self,
        script: PerformanceScript,
        times: FloatArray,
        dt: float,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """根据情绪区间生成柔和连续的头部俯仰/歪头与前后倾向基线。"""
        n = times.shape[0]
        hy = np.zeros(n, dtype=np.float64)
        hz = np.zeros(n, dtype=np.float64)
        pz = np.zeros(n, dtype=np.float64)

        for span in script.emotions:
            bias = _EMOTION_POSTURE_BIAS.get(span.emotion, (0.0, 0.0, 0.0, 0.0))
            mask = (times >= span.start) & (times <= span.end)
            if np.any(mask):
                w = float(span.intensity)
                hy[mask] = bias[0] * w
                hz[mask] = bias[1] * w
                pz[mask] = bias[2] * w

        flt = SecondOrderFilter(1.2, 0.95, 0.0)
        hy = flt.process_array(hy, dt=dt)
        hz = SecondOrderFilter(1.2, 0.95, 0.0).process_array(hz, dt=dt)
        pz = SecondOrderFilter(1.1, 0.95, 0.0).process_array(pz, dt=dt)
        return hy, hz, pz

    def _speech_strategy(
        self,
        preset: MotionPreset,
        times: FloatArray,
        dt: float,
        rms_norm: FloatArray,
        is_speech: FloatArray,
        is_breath: FloatArray,
        seed: int,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
        """演说/杂谈策略：句首与重音点头、语段微转头与轻歪头、换气抬升复位。"""
        n = times.shape[0]
        rng = np.random.default_rng(seed + 313)

        hx = np.zeros(n, dtype=np.float64)
        hy = np.zeros(n, dtype=np.float64)
        hz = np.zeros(n, dtype=np.float64)
        by = np.zeros(n, dtype=np.float64)
        pz = np.zeros(n, dtype=np.float64)
        brow = np.zeros(n, dtype=np.float64)

        # 平滑语音包络用于检测句首与重音能量峰
        rms_smooth = asymmetric_smooth(rms_norm, dt=dt, attack_s=0.04, release_s=0.14)
        speech_active = (is_speech > 0.5) | (rms_smooth > 0.14)

        # 检测语段起止（句首/句尾）与局部能量重音峰
        nod_events: list[tuple[float, float]] = []  # (time_s, strength)
        phrase_spans: list[tuple[float, float]] = []
        last_nod_t = -1.0
        prev_active = False
        cur_phrase_start: float | None = None

        for i in range(1, n - 1):
            active = bool(speech_active[i])
            t_cur = float(times[i])

            # 句首检测：从静音进入发声
            if active and not prev_active:
                cur_phrase_start = t_cur
                if t_cur - last_nod_t >= 0.35:
                    nod_events.append((t_cur + 0.03, 0.45 + 0.30 * float(rms_smooth[i])))
                    last_nod_t = t_cur
            elif not active and prev_active and cur_phrase_start is not None:
                phrase_spans.append((cur_phrase_start, t_cur))
                cur_phrase_start = None
            prev_active = active

            # 重音能量峰检测（允许句首 0.28s 后的强重音继续自然触发强调点头）
            val = float(rms_smooth[i])
            if (
                active
                and val >= 0.42
                and val >= float(rms_smooth[i - 1])
                and val >= float(rms_smooth[i + 1])
                and (t_cur - last_nod_t) >= 0.28
            ):
                nod_events.append((t_cur, min(1.15, 0.55 + 0.72 * val)))
                last_nod_t = t_cur

        if cur_phrase_start is not None:
            phrase_spans.append((cur_phrase_start, float(times[-1]) + dt))

        # 渲染点头脉冲（叠加 -35ms~+55ms 人类反应时间微抖动与 ±18%~30% 幅值起伏）
        rand = float(np.clip(preset.randomness, 0.0, 1.0))
        nod_gain = 0.48 * preset.nod_strength
        for t_nod, strength in nod_events:
            t_jitter = float(np.clip(rng.normal(0.010, 0.022), -0.035, 0.055)) * rand
            amp_jitter = 1.0 + float(rng.uniform(-0.24, 0.28)) * rand
            t_eff = t_nod + t_jitter
            s_eff = strength * amp_jitter
            rel = times - t_eff
            window = (rel >= -0.02) & (rel <= 0.26)
            if np.any(window):
                u = np.clip((rel[window] + 0.02) / 0.28, 0.0, 1.0)
                pulse = -np.sin(math.pi * np.power(u, 0.72)) + 0.18 * np.sin(2.0 * math.pi * u)
                hy[window] += pulse * nod_gain * s_eff
                by[window] += -0.12 * np.sin(math.pi * u) * s_eff
                brow[window] += 0.16 * np.sin(math.pi * u) * s_eff

        # 句间自然对话视线姿态切换（马尔可夫非机械方向转移，语段结束后自然回中）
        if phrase_spans:
            markov = MarkovDirectionChain(randomness=rand, seed=seed + 17)
            for t_start, t_end in phrase_spans:
                direction = markov.next_direction()
                base_yaw = 0.14 if rand == 0.0 else float(rng.uniform(0.11, 0.26))
                base_tilt = 0.10 if rand == 0.0 else float(rng.uniform(0.07, 0.20))
                cur_yaw = direction * base_yaw
                cur_tilt = -direction * base_tilt * preset.tilt_strength
                mask = (times >= t_start) & (times <= t_end + 0.35)
                if np.any(mask):
                    hx[mask] += cur_yaw
                    hz[mask] += cur_tilt

        # 发声时轻微身体前倾增强交流感，换气段轻微抬升复位
        talk_presence = asymmetric_smooth(speech_active.astype(np.float64), dt=dt, attack_s=0.18, release_s=0.35)
        pz += 0.14 * talk_presence * (0.4 + 0.6 * rms_smooth)

        breath_lift = asymmetric_smooth(is_breath, dt=dt, attack_s=0.06, release_s=0.22)
        hy += 0.16 * breath_lift
        brow += 0.12 * breath_lift

        return hx, hy, hz, by, pz, brow

    def _singing_strategy(
        self,
        analysis: AudioAnalysisResult,
        preset: MotionPreset,
        times: FloatArray,
        dt: float,
        rms_norm: FloatArray,
        is_speech: FloatArray,
        f0_norm: FloatArray,
        vibrato: FloatArray,
        seed: int,
    ) -> tuple[
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
    ]:
        """唱歌策略：锚定 BeatGrid 节拍 8 字/钟摆律动、段落强弱自适应、高音仰头前倾与颤音共振。"""
        n = times.shape[0]
        duration = n * dt

        # 1. 构建严格锚定 BeatGrid 的连续节拍相位 beta(t)（每拍递增 1.0）
        beat_phase, onset_env = self._build_beat_phase(analysis.beat_grid, times, duration, dt)

        # 2. 按音乐段落（副歌放大 / 主歌克制 / 间奏沉浸摇摆）计算平滑律动增益
        section_scale = self._compute_section_scale(analysis.sections, times, dt)

        # 叠加有机 Perlin 幅度呼吸与随机起伏，杜绝绝对等幅的机械正弦感
        rand = float(np.clip(preset.randomness, 0.0, 1.0))
        amp_var = 0.88 + (0.12 + 0.20 * rand) * PerlinNoise1D(seed + 401).fbm(times, base_freq=0.14, octaves=2)
        phase_jitter = (0.04 + 0.14 * rand) * PerlinNoise1D(seed + 409).fbm(times, base_freq=0.11, octaves=2)

        groove = preset.groove_strength * section_scale * amp_var
        theta = math.pi * beat_phase + phase_jitter

        # 柔和 8 字形 / 钟摆律动（水平 1x 节拍半周期，垂直 2x 节拍形成经典 Lissajous 8 字轨迹）
        sway_horiz = np.sin(theta)
        sway_roll = np.sin(theta - 0.35)
        bounce_vert = -np.cos(2.0 * theta)  # 强拍微沉、反拍轻扬

        # 头部与身体协同形成分层律动（身体偏重左右钟摆，头部兼顾 8 字起伏与节奏微点）
        hx = 0.24 * groove * np.sin(theta + 0.22)
        hy = 0.14 * groove * bounce_vert - 0.12 * onset_env * preset.nod_strength * section_scale
        hz = 0.30 * groove * sway_roll * preset.tilt_strength

        bx = 0.18 * groove * sway_horiz
        by = 0.12 * groove * bounce_vert
        bz = 0.38 * groove * sway_horiz

        px = 0.26 * groove * sway_horiz
        py = 0.14 * groove * bounce_vert
        pz = 0.10 * (section_scale - 0.85) + 0.12 * asymmetric_smooth(rms_norm, dt=dt, attack_s=0.15, release_s=0.35)

        # 3. 高音张力（f0_norm > 0.72）：头部微仰 + 身体微前倾拉近 Z + 挑眉
        vocal_active = np.maximum(is_speech, (rms_norm > 0.12).astype(np.float64))
        high_raw = np.clip((f0_norm - 0.72) / 0.28, 0.0, 1.0) * vocal_active * (0.45 + 0.55 * rms_norm)
        high_env = asymmetric_smooth(high_raw, dt=dt, attack_s=0.09, release_s=0.26)

        lift = preset.high_note_lift
        hy += 0.44 * lift * high_env
        by += 0.16 * lift * high_env
        pz += 0.34 * lift * high_env
        brow = 0.52 * lift * high_env

        # 4. 颤音段头部细微共振微动（~5.8Hz，幅度克制自然）
        vib_env = asymmetric_smooth(vibrato * vocal_active, dt=dt, attack_s=0.08, release_s=0.18)
        vib_osc = np.sin(2.0 * math.pi * 5.8 * times + 0.5 * phase_jitter)
        vib_amp = 0.045 * preset.vibrato_resonance * vib_env
        hz += vib_amp * vib_osc
        hy += 0.65 * vib_amp * np.cos(2.0 * math.pi * 5.8 * times)

        return hx, hy, hz, bx, by, bz, px, py, pz, brow

    def _build_beat_phase(
        self,
        beat_grid: BeatGrid,
        times: FloatArray,
        duration: float,
        dt: float,
    ) -> tuple[FloatArray, FloatArray]:
        """根据 BeatGrid 的真实节拍时间点构造连续节拍相位与打击点强度包络。"""
        n = times.shape[0]
        beats = sorted(float(b) for b in beat_grid.beats if b >= 0.0)

        if len(beats) >= 2:
            # 在首尾外推一拍，保证整段音频任意时刻都平滑连续锚定真实节拍
            avg_step = float(np.median(np.diff(beats)))
            avg_step = max(0.20, min(1.50, avg_step))
            ext_beats = [beats[0] - avg_step] + beats + [beats[-1] + avg_step]
            while ext_beats[0] > 0.0:
                ext_beats.insert(0, ext_beats[0] - avg_step)
            while ext_beats[-1] < duration + avg_step:
                ext_beats.append(ext_beats[-1] + avg_step)

            beat_indices = np.arange(len(ext_beats), dtype=np.float64)
            beat_phase = np.interp(times, np.asarray(ext_beats, dtype=np.float64), beat_indices)
        else:
            bpm = float(beat_grid.bpm) if beat_grid.bpm > 20.0 else 96.0
            beat_phase = times * (bpm / 60.0)

        # 打击点强度（优先使用 BeatGrid.onset_strength，缺失时由节拍脉冲合成）
        if beat_grid.onset_strength:
            raw_onset = np.clip(_align_array(beat_grid.onset_strength, n, 0.0), 0.0, 1.0)
        else:
            # 在每拍附近形成温和的节奏强调脉冲
            frac = beat_phase - np.floor(beat_phase)
            raw_onset = np.exp(-((frac / 0.14) ** 2)) * 0.55

        onset_env = asymmetric_smooth(raw_onset, dt=dt, attack_s=0.025, release_s=0.14)
        return beat_phase, onset_env

    def _compute_section_scale(
        self,
        sections: list[MusicSection],
        times: FloatArray,
        dt: float,
    ) -> FloatArray:
        """按音乐段落生成平滑的律动幅度倍率曲线（副歌 > 间奏 > 预副歌 > 主歌）。"""
        n = times.shape[0]
        raw_scale = np.ones(n, dtype=np.float64)
        if not sections:
            return raw_scale

        for sec in sections:
            base = _SECTION_GROOVE_SCALE.get(sec.section_type, 1.0)
            # 融合段落均值能量微调（能量越高律动越饱满）
            scale = base * (0.88 + 0.24 * float(sec.energy_mean))
            mask = (times >= sec.start) & (times <= sec.end)
            if np.any(mask):
                raw_scale[mask] = scale

        return SecondOrderFilter(0.95, 0.96, 0.0).process_array(raw_scale, dt=dt)

    def _apply_gesture_events(
        self,
        script: PerformanceScript,
        preset: MotionPreset,
        times: FloatArray,
        dt: float,
        seed: int,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
        """将剧本中的高层语义 GestureEvent 渲染为平滑的九轴增量与挑眉联动。"""
        n = times.shape[0]
        hx = np.zeros(n, dtype=np.float64)
        hy = np.zeros(n, dtype=np.float64)
        hz = np.zeros(n, dtype=np.float64)
        by = np.zeros(n, dtype=np.float64)
        bz = np.zeros(n, dtype=np.float64)
        pz = np.zeros(n, dtype=np.float64)
        brow = np.zeros(n, dtype=np.float64)

        if not script.gestures:
            return hx, hy, hz, by, bz, pz, brow

        rng = np.random.default_rng(seed + 521)
        rand = float(np.clip(preset.randomness, 0.0, 1.0))
        markov = MarkovDirectionChain(randomness=rand, seed=seed + 541)

        for ges in script.gestures:
            if ges.intent in (GestureIntent.NONE, GestureIntent.EYES_CLOSED_SINGING):
                continue

            # 叠加 -35ms~+55ms 人类反应时间微抖动与 ±18%~30% 幅值自然起伏
            t_jitter = float(np.clip(rng.normal(0.010, 0.022), -0.035, 0.055)) * rand
            start = max(0.0, float(ges.start) + t_jitter)
            end = max(float(ges.end) + t_jitter, start + 0.25)
            mask = (times >= start) & (times <= end)
            if not np.any(mask):
                continue

            u = np.clip((times[mask] - start) / max(end - start, 1e-6), 0.0, 1.0)
            # 平滑淡入淡出窗（sin 拱形或平滑梯形，绝无生硬方波）
            env = np.sin(math.pi * u)
            trapezoid = np.minimum(1.0, np.minimum(u / 0.18, (1.0 - u) / 0.22))
            trapezoid = trapezoid * trapezoid * (3.0 - 2.0 * trapezoid)

            amp_var = 1.0 + float(rng.uniform(-0.22, 0.26)) * rand
            amp = float(ges.intensity) * amp_var
            direction = markov.next_direction(preferred=float(ges.direction))

            if ges.intent == GestureIntent.NOD_EMPHASIS:
                # 干脆点头强调：前半段下压、后半段回弹
                nod_wave = -np.sin(math.pi * np.power(u, 0.70))
                hy[mask] += 0.42 * amp * preset.nod_strength * nod_wave
                by[mask] += -0.14 * amp * env
                brow[mask] += 0.18 * amp * env

            elif ges.intent == GestureIntent.HEAD_TILT_CURIOUS:
                # 疑问/转折歪头 + 挑眉
                hz[mask] += 0.48 * amp * preset.tilt_strength * direction * trapezoid
                hx[mask] += 0.10 * amp * direction * trapezoid
                hy[mask] += 0.10 * amp * trapezoid
                brow[mask] += 0.36 * amp * trapezoid

            elif ges.intent == GestureIntent.LEAN_IN:
                # 身体前倾靠近镜头，增强对话亲近感或高潮压迫感
                pz[mask] += 0.46 * amp * trapezoid
                by[mask] += 0.18 * amp * trapezoid
                hy[mask] += 0.06 * amp * trapezoid

            elif ges.intent == GestureIntent.SWAY_GROOVE:
                # 主动沉浸摇摆
                cycles = max(1.0, round((end - start) * 0.9))
                sway = np.sin(2.0 * math.pi * cycles * u) * trapezoid
                hz[mask] += 0.28 * amp * sway
                bz[mask] += 0.36 * amp * sway
                hx[mask] += 0.16 * amp * sway

            elif ges.intent == GestureIntent.HIGH_NOTE_LIFT:
                # 高音抬头 + 前倾 + 挑眉
                hy[mask] += 0.46 * amp * trapezoid
                by[mask] += 0.18 * amp * trapezoid
                pz[mask] += 0.32 * amp * trapezoid
                brow[mask] += 0.48 * amp * trapezoid

            elif ges.intent == GestureIntent.BREATH_LIFT:
                # 换气轻抬复位
                hy[mask] += 0.22 * amp * env
                by[mask] += 0.12 * amp * env
                brow[mask] += 0.15 * amp * env

            elif ges.intent == GestureIntent.LOOK_AWAY_THINK:
                # 思考轻移头角与微微仰头
                hx[mask] += 0.28 * amp * direction * trapezoid
                hy[mask] += 0.12 * amp * trapezoid
                hz[mask] += 0.16 * amp * direction * trapezoid

        return hx, hy, hz, by, bz, pz, brow

    def _generate_spontaneous_micro_behaviors(
        self,
        times: FloatArray,
        rms_norm: FloatArray,
        is_speech: FloatArray,
        randomness: float,
        seed: int,
    ) -> tuple[
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
    ]:
        """泊松偶发微动作生成器（低强度间隙穿插真实小习惯）。

        包含 5 类人类无意识微习惯：
        1. ``micro_think_tilt``：微歪头思考 + 轻瞥眼神
        2. ``asymmetric_smirk``：短暂嘴角不对称微扬 + 轻挑单眉
        3. ``single_brow_raise``：单侧微挑眉
        4. ``pre_speech_lip_part``：话前微张嘴预备
        5. ``deep_breath_shift``：偶发深呼吸换姿
        """
        n = times.shape[0]
        hz = np.zeros(n, dtype=np.float64)
        by = np.zeros(n, dtype=np.float64)
        bz = np.zeros(n, dtype=np.float64)
        breath_add = np.zeros(n, dtype=np.float64)
        brow_asym = np.zeros(n, dtype=np.float64)
        smirk = np.zeros(n, dtype=np.float64)
        lip_part = np.zeros(n, dtype=np.float64)
        gaze_x = np.zeros(n, dtype=np.float64)
        gaze_y = np.zeros(n, dtype=np.float64)

        if randomness <= 0.0 or n < 30:
            return hz, by, bz, breath_add, brow_asym, smirk, lip_part, gaze_x, gaze_y

        dt = float(times[1] - times[0]) if n > 1 else 1.0 / 60.0
        duration = n * dt
        rng = np.random.default_rng(seed)

        # 泊松过程到达率：randomness=0.5 约每 8s 一次，randomness=1.0 约每 4s 一次
        rate_hz = 0.24 * randomness
        t_cur = float(rng.exponential(1.0 / max(rate_hz, 1e-4))) * 0.65

        while t_cur < duration - 0.5:
            idx = min(n - 1, max(0, int(round(t_cur / dt))))
            # 优先在低强度间隙发生（高能强发声段降低触发概率，避免抢戏）
            is_low_energy = float(rms_norm[idx]) < 0.62
            if is_low_energy or rng.random() < 0.28:
                dur = float(rng.uniform(0.55, 1.25))
                t_end = min(duration, t_cur + dur)
                mask = (times >= t_cur) & (times <= t_end)
                if np.any(mask):
                    u = np.clip((times[mask] - t_cur) / max(t_end - t_cur, 1e-6), 0.0, 1.0)
                    # 平滑 C^1 钟形窗 sin^2(pi*u)
                    bell = np.sin(math.pi * u) ** 2
                    side = 1.0 if rng.random() < 0.5 else -1.0
                    scale = (0.65 + 0.55 * randomness) * float(rng.uniform(0.8, 1.2))

                    kind = int(rng.integers(0, 5))
                    if kind == 0:
                        # 微歪头思考 + 轻瞥眼神
                        hz[mask] += side * 0.18 * scale * bell
                        gaze_x[mask] += side * 0.16 * scale * bell
                        gaze_y[mask] += 0.12 * scale * bell
                    elif kind == 1:
                        # 短暂嘴角不对称微扬 + 轻挑单眉
                        smirk[mask] += 0.09 * scale * bell
                        brow_asym[mask] += side * 0.08 * scale * bell
                    elif kind == 2:
                        # 单侧微挑眉
                        brow_asym[mask] += side * 0.11 * scale * bell
                    elif kind == 3:
                        # 话前微张嘴预备（仅在非强发声段生效）
                        if float(is_speech[idx]) < 0.5:
                            lip_part[mask] += 0.11 * scale * bell
                        else:
                            brow_asym[mask] += side * 0.07 * scale * bell
                    else:
                        # 偶发深呼吸换姿
                        breath_add[mask] += 0.24 * scale * bell
                        by[mask] += 0.09 * scale * bell
                        bz[mask] += side * 0.12 * scale * bell

            t_cur += float(rng.exponential(1.0 / max(rate_hz, 1e-4)))

        return (
            hz,
            by,
            bz,
            np.clip(breath_add, 0.0, 0.45),
            np.clip(brow_asym, -0.25, 0.25),
            np.clip(smirk, 0.0, 0.20),
            np.clip(lip_part, 0.0, 0.20),
            np.clip(gaze_x, -0.35, 0.35),
            np.clip(gaze_y, -0.35, 0.35),
        )
