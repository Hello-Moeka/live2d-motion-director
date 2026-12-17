"""音素 + 共振峰双通道融合口型合成器（标准口型 + VBridger 精细通道）。

核心特性：
- 协同发音前瞻（Coarticulation ~35ms 平滑过渡），消除音素切换时的机械阶跃；
- 双唇音（``BILABIAL``: b/p/m）强闭口约束，精准压低 ``mouth_open`` / ``jaw_open`` 并抬升 ``mouth_press``，
  杜绝“全程大张嘴”；
- 融合干声包络 ``rms_norm``、共振峰 ``vowel_open``/``vowel_spread``/``vowel_round``、颤音 ``vibrato`` 与换气微张唇；
- 独立高频二阶阻尼平滑（快开自然合），同步输出标准通道与 VBridger 精细通道。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from live2d_director.motion.dynamics import (
    FloatArray,
    OrnsteinUhlenbeckProcess,
    PerlinNoise1D,
    SecondOrderFilter,
    asymmetric_smooth,
    derive_child_seeds,
)
from live2d_director.motion.presets import MotionPreset
from live2d_director.schemas.audio import (
    AcousticFrames,
    AudioAnalysisResult,
    PhonemeSegment,
    PhonemeType,
)

# 音素静态口型原型表：
# (open, jaw, funnel, pucker, shrug, stretch, press, smile_delta)
_PHONEME_PROFILES: dict[PhonemeType, tuple[float, ...]] = {
    PhonemeType.SIL: (0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.04, 0.00),
    PhonemeType.BILABIAL: (0.00, 0.00, 0.00, 0.10, 0.00, 0.00, 0.90, -0.05),
    PhonemeType.A: (0.94, 0.92, 0.16, 0.00, 0.22, 0.12, 0.00, 0.06),
    PhonemeType.I: (0.34, 0.26, 0.00, 0.00, 0.12, 0.90, 0.00, 0.16),
    PhonemeType.U: (0.30, 0.24, 0.58, 0.94, 0.05, 0.00, 0.04, -0.10),
    PhonemeType.E: (0.64, 0.56, 0.06, 0.00, 0.18, 0.66, 0.00, 0.10),
    PhonemeType.O: (0.74, 0.70, 0.90, 0.52, 0.10, 0.00, 0.00, -0.06),
    PhonemeType.FRICATIVE: (0.24, 0.18, 0.08, 0.10, 0.16, 0.38, 0.24, 0.02),
}


@dataclass(frozen=True)
class LipSyncOutput:
    """60fps 标准 + VBridger 口型合成输出。"""

    mouth_open: FloatArray
    mouth_smile: FloatArray
    voice_volume: FloatArray
    voice_frequency: FloatArray
    jaw_open: FloatArray
    mouth_funnel: FloatArray
    mouth_pucker: FloatArray
    mouth_shrug: FloatArray
    mouth_stretch: FloatArray
    mouth_press: FloatArray
    cheek_puff: FloatArray


def _extract_acoustic_array(
    values: list[float] | list[bool],
    num_frames: int,
    default: float = 0.0,
) -> FloatArray:
    """安全对齐声学数组长度至 ``num_frames``。"""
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


class LipSyncSynthesizer:
    """音素与声学共振峰双通道融合口型合成器。"""

    def __init__(
        self,
        coarticulation_ms: float = 35.0,
        bilabial_max_open: float = 0.035,
    ) -> None:
        self.coarticulation_s = max(0.010, float(coarticulation_ms) / 1000.0)
        self.bilabial_max_open = float(np.clip(bilabial_max_open, 0.0, 0.10))

    def synthesize(
        self,
        analysis: AudioAnalysisResult,
        preset: MotionPreset,
        num_frames: int,
        emotion_smile_offset: FloatArray | None = None,
        emotion_cheek_puff: FloatArray | None = None,
        emotion_mouth_press: FloatArray | None = None,
        spontaneous_lip_part: FloatArray | None = None,
        spontaneous_smirk: FloatArray | None = None,
        seed: int = 42,
    ) -> LipSyncOutput:
        """合成完整 60fps 口型参数序列。"""
        if num_frames <= 0:
            empty = np.empty(0, dtype=np.float64)
            return LipSyncOutput(
                mouth_open=empty,
                mouth_smile=empty.copy(),
                voice_volume=empty.copy(),
                voice_frequency=empty.copy(),
                jaw_open=empty.copy(),
                mouth_funnel=empty.copy(),
                mouth_pucker=empty.copy(),
                mouth_shrug=empty.copy(),
                mouth_stretch=empty.copy(),
                mouth_press=empty.copy(),
                cheek_puff=empty.copy(),
            )

        fps = float(analysis.fps or 60)
        dt = 1.0 / fps
        times = np.arange(num_frames, dtype=np.float64) * dt
        ac: AcousticFrames = analysis.acoustic
        rand = float(np.clip(preset.randomness, 0.0, 1.0))
        s_phoneme, s_effort, s_smile, s_vib = derive_child_seeds(seed + 1301, 4)

        rms_norm = np.clip(_extract_acoustic_array(ac.rms_norm, num_frames, 0.0), 0.0, 1.0)
        is_speech = np.clip(_extract_acoustic_array(ac.is_speech, num_frames, 0.0), 0.0, 1.0)
        is_breath = np.clip(_extract_acoustic_array(ac.is_breath, num_frames, 0.0), 0.0, 1.0)
        f0_norm = np.clip(_extract_acoustic_array(ac.f0_norm, num_frames, 0.5), 0.0, 1.0)
        vibrato = np.clip(_extract_acoustic_array(ac.vibrato, num_frames, 0.0), 0.0, 1.0)
        vowel_open = np.clip(_extract_acoustic_array(ac.vowel_open, num_frames, 0.0), 0.0, 1.0)
        vowel_spread = np.clip(_extract_acoustic_array(ac.vowel_spread, num_frames, 0.0), 0.0, 1.0)
        vowel_round = np.clip(_extract_acoustic_array(ac.vowel_round, num_frames, 0.0), 0.0, 1.0)

        # 语音能量快开（~20ms）自然合（~75ms）包络
        energy_env = asymmetric_smooth(rms_norm, dt=dt, attack_s=0.020, release_s=0.075)
        speech_gate = asymmetric_smooth(
            np.maximum(is_speech, (rms_norm > 0.04).astype(np.float64)),
            dt=dt,
            attack_s=0.018,
            release_s=0.090,
        )
        breath_env = asymmetric_smooth(is_breath, dt=dt, attack_s=0.045, release_s=0.140)

        # 通道 1：声学共振峰推断的目标口型
        formant_open = np.clip(
            energy_env * (0.45 + 0.72 * vowel_open),
            0.0,
            1.0,
        )
        formant_jaw = np.clip(formant_open * 0.92, 0.0, 1.0)
        formant_funnel = np.clip(vowel_round * (0.35 + 0.65 * energy_env) * speech_gate, 0.0, 1.0)
        formant_pucker = np.clip(
            vowel_round * (1.0 - 0.55 * vowel_open) * (0.35 + 0.65 * energy_env) * speech_gate,
            0.0,
            1.0,
        )
        formant_stretch = np.clip(vowel_spread * (0.30 + 0.70 * energy_env) * speech_gate, 0.0, 1.0)
        formant_shrug = np.clip(
            (0.20 * vowel_open + 0.18 * vowel_spread) * energy_env,
            0.0,
            0.75,
        )

        # 通道 2：音素序列协同发音（~35ms 窗口平滑过渡）+ 闭唇强约束掩码 + 发声临场力度微扰（±8%~15%）
        phonemes = analysis.phonemes
        (
            has_phoneme,
            ph_open,
            ph_jaw,
            ph_funnel,
            ph_pucker,
            ph_shrug,
            ph_stretch,
            ph_press,
            ph_smile_delta,
            bilabial_closure,
            plosive_puff,
        ) = self._rasterize_phonemes(phonemes, times, dt, randomness=rand, rng_seed=s_phoneme)

        # 双通道动态融合：有音素覆盖处以音素塑形为主（75%）+ 共振峰微调（25%），避免双重稀释
        loudness_scale = np.clip(0.35 + 0.85 * np.power(energy_env + 1e-6, 0.78), 0.0, 1.18)
        # 在音素明确为非静音且处于发声段时，确保即使轻声也有清晰字形
        active_ph_open = ph_open * loudness_scale * np.maximum(speech_gate, 0.22 * has_phoneme)
        active_ph_jaw = ph_jaw * loudness_scale * np.maximum(speech_gate, 0.20 * has_phoneme)
        shape_drive = np.maximum(0.42, energy_env)

        blend = 0.76 * has_phoneme
        raw_open = (1.0 - blend) * formant_open + blend * active_ph_open
        raw_jaw = (1.0 - blend) * formant_jaw + blend * active_ph_jaw
        raw_funnel = (1.0 - blend) * formant_funnel + blend * (ph_funnel * shape_drive)
        raw_pucker = (1.0 - blend) * formant_pucker + blend * (ph_pucker * shape_drive)
        raw_stretch = (1.0 - blend) * formant_stretch + blend * (ph_stretch * shape_drive)
        raw_shrug = (1.0 - blend) * formant_shrug + blend * (ph_shrug * shape_drive)
        raw_press = ph_press * np.maximum(0.35, has_phoneme)

        # 换气微张唇 + 泊松自发话前微张嘴预备（不被强闭唇覆盖）
        breath_open = 0.17 * breath_env * (1.0 - speech_gate) * (1.0 - bilabial_closure)
        if spontaneous_lip_part is not None and len(spontaneous_lip_part) == num_frames:
            pre_open = spontaneous_lip_part * (1.0 - speech_gate) * (1.0 - bilabial_closure)
            breath_open = np.maximum(breath_open, pre_open)
        raw_open = np.maximum(raw_open, breath_open)
        raw_jaw = np.maximum(raw_jaw, breath_open * 0.82)

        # 发声力度慢速临场微扰（±8%~14% 自然起伏，确保同元音/纯共振峰段也不会机械等幅）
        if rand > 0.0:
            effort_mod = 1.0 + 0.12 * rand * PerlinNoise1D(s_effort).fbm(times, base_freq=1.35, octaves=2)
            raw_open = raw_open * effort_mod
            raw_jaw = raw_jaw * (0.5 + 0.5 * effort_mod)

        # 唱歌长音颤音共振微动（~5.8Hz 细微嘴唇共鸣起伏）
        vib_noise = PerlinNoise1D(s_vib).fbm(times, base_freq=1.2, octaves=2)
        vib_wave = np.sin(2.0 * math.pi * 5.8 * times + 0.6 * vib_noise)
        vib_mod = 0.045 * vibrato * energy_env * vib_wave
        raw_open = np.clip((raw_open + vib_mod) * preset.lipsync_gain, 0.0, 1.0)
        raw_jaw = np.clip((raw_jaw + 0.85 * vib_mod) * preset.lipsync_gain, 0.0, 1.0)

        # 独立高频二阶弹簧阻尼平滑（快开自然合）
        mf, mzeta, mr = preset.mouth_dynamics
        open_shaped = asymmetric_smooth(raw_open, dt=dt, attack_s=0.016, release_s=0.052)
        jaw_shaped = asymmetric_smooth(raw_jaw, dt=dt, attack_s=0.018, release_s=0.058)

        mouth_open = SecondOrderFilter(mf, mzeta, mr).process_array(open_shaped, dt=dt)
        jaw_open = SecondOrderFilter(mf * 0.92, min(1.3, mzeta * 1.04), mr * 0.8).process_array(
            jaw_shaped, dt=dt
        )
        mouth_funnel = SecondOrderFilter(mf * 0.88, mzeta, mr * 0.6).process_array(raw_funnel, dt=dt)
        mouth_pucker = SecondOrderFilter(mf * 0.88, mzeta, mr * 0.6).process_array(raw_pucker, dt=dt)
        mouth_stretch = SecondOrderFilter(mf * 0.90, mzeta, mr * 0.6).process_array(raw_stretch, dt=dt)
        mouth_shrug = SecondOrderFilter(mf * 0.82, min(1.3, mzeta * 1.05), mr * 0.4).process_array(
            raw_shrug, dt=dt
        )
        mouth_press = SecondOrderFilter(mf * 1.10, mzeta * 0.95, mr * 0.5).process_array(
            raw_press, dt=dt
        )

        # === 闭唇强约束（BILABIAL b/p/m）===
        # 在二阶滤波之后施加平滑但果断的闭唇门控，保证双唇音核心区必然精准闭口而非拖尾大张嘴
        closure_gate = 1.0 - (1.0 - self.bilabial_max_open) * bilabial_closure
        mouth_open = np.clip(mouth_open * closure_gate, 0.0, 1.0)
        jaw_open = np.clip(jaw_open * closure_gate * (1.0 - 0.15 * bilabial_closure), 0.0, 1.0)
        # 双唇闭合瞬间压低漏斗形，抬升紧抿压唇度
        mouth_funnel = np.clip(mouth_funnel * (1.0 - 0.85 * bilabial_closure), 0.0, 1.0)
        mouth_press = np.clip(np.maximum(mouth_press, 0.82 * bilabial_closure), 0.0, 1.0)

        # 融合外部情绪的抿嘴偏移
        if emotion_mouth_press is not None and len(emotion_mouth_press) == num_frames:
            mouth_press = np.clip(
                mouth_press + 0.55 * emotion_mouth_press * (1.0 - mouth_open),
                0.0,
                1.0,
            )

        # 嘴角微笑度（0.5 中性，>0.5 微笑，<0.5 严肃/圆唇收敛），叠加缓慢随机演变的嘴角偏置与自发微扬
        smile_target = np.full(num_frames, preset.mouth_smile_base, dtype=np.float64)
        smile_target += 0.22 * mouth_stretch - 0.14 * mouth_pucker - 0.08 * mouth_funnel
        smile_target += 0.35 * ph_smile_delta * has_phoneme
        if rand > 0.0:
            smile_drift = OrnsteinUhlenbeckProcess(tau_s=14.0, sigma=0.042 * rand, seed=s_smile).generate(
                num_frames, fps=fps
            )
            smile_target += smile_drift
        if spontaneous_smirk is not None and len(spontaneous_smirk) == num_frames:
            smile_target += spontaneous_smirk
        if emotion_smile_offset is not None and len(emotion_smile_offset) == num_frames:
            smile_target += emotion_smile_offset
        smile_target = np.clip(smile_target, 0.0, 1.0)
        mouth_smile = np.clip(
            SecondOrderFilter(3.8, 0.88, 0.05).process_array(smile_target, dt=dt),
            0.0,
            1.0,
        )

        # 鼓腮（爆破双唇音瞬间微气压 + 调皮/害羞情绪微表情）
        raw_cheek = plosive_puff * 0.28 * preset.cheek_puff_gain
        if emotion_cheek_puff is not None and len(emotion_cheek_puff) == num_frames:
            raw_cheek = raw_cheek + emotion_cheek_puff * preset.cheek_puff_gain
        cheek_puff = np.clip(
            SecondOrderFilter(4.5, 0.85, 0.10).process_array(raw_cheek, dt=dt),
            0.0,
            1.0,
        )

        # 标准语音辅助通道
        voice_volume = np.clip(energy_env * (1.0 - 0.45 * bilabial_closure), 0.0, 1.0)
        voice_frequency = np.clip(
            SecondOrderFilter(5.0, 0.90, 0.0).process_array(f0_norm, dt=dt),
            0.0,
            1.0,
        )

        return LipSyncOutput(
            mouth_open=np.clip(mouth_open, 0.0, 1.0),
            mouth_smile=mouth_smile,
            voice_volume=voice_volume,
            voice_frequency=voice_frequency,
            jaw_open=np.clip(jaw_open, 0.0, 1.0),
            mouth_funnel=np.clip(mouth_funnel, 0.0, 1.0),
            mouth_pucker=np.clip(mouth_pucker, 0.0, 1.0),
            mouth_shrug=np.clip(mouth_shrug, 0.0, 1.0),
            mouth_stretch=np.clip(mouth_stretch, 0.0, 1.0),
            mouth_press=np.clip(mouth_press, 0.0, 1.0),
            cheek_puff=cheek_puff,
        )

    def _rasterize_phonemes(
        self,
        phonemes: list[PhonemeSegment],
        times: FloatArray,
        dt: float,
        randomness: float = 0.5,
        rng_seed: int = 42,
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
        FloatArray,
    ]:
        """将音素时间段光栅化到 60fps 时间轴，并施加 ~35ms 协同发音前瞻平滑与闭唇掩码。"""
        n = times.shape[0]
        weight_sum = np.zeros(n, dtype=np.float64)
        channels = np.zeros((8, n), dtype=np.float64)
        bilabial_closure = np.zeros(n, dtype=np.float64)
        plosive_puff = np.zeros(n, dtype=np.float64)

        if not phonemes:
            return (
                weight_sum,
                channels[0],
                channels[1],
                channels[2],
                channels[3],
                channels[4],
                channels[5],
                channels[6],
                channels[7],
                bilabial_closure,
                plosive_puff,
            )

        half_coart = self.coarticulation_s * 0.72  # 前瞻/拖尾平滑半径（约 25ms，双向叠合约 35-50ms）
        t_end_max = float(times[-1]) + dt
        ph_rng = np.random.default_rng(rng_seed)

        for seg in phonemes:
            start = float(seg.start)
            end = max(float(seg.end), start + dt * 0.5)
            if end < -half_coart or start > t_end_max + half_coart:
                continue

            profile = _PHONEME_PROFILES.get(seg.phoneme, _PHONEME_PROFILES[PhonemeType.SIL])
            # 同音素发声临场微扰：±8%~15% 自然力度起伏（双唇音保持严格闭合力度）
            if randomness > 0.0 and seg.phoneme not in (PhonemeType.SIL, PhonemeType.BILABIAL):
                effort_jitter = 1.0 + float(ph_rng.uniform(-0.14, 0.14)) * randomness
            else:
                effort_jitter = 1.0
            intensity = float(np.clip(float(seg.intensity) * effort_jitter, 0.0, 1.15))

            if seg.phoneme == PhonemeType.BILABIAL:
                # 双唇音闭口掩码：提前 ~18ms 迅速合唇，段内维持满闭口，段尾迅速爆破松开
                ramp_in = min(0.020, max(dt, (end - start) * 0.30))
                ramp_out = min(0.018, max(dt, (end - start) * 0.25))
                i0 = max(0, int(math.floor((start - ramp_in) / dt)))
                i1 = min(n, int(math.ceil((end + ramp_out) / dt)) + 1)
                if i1 <= i0:
                    continue
                seg_t = times[i0:i1]
                w = np.ones_like(seg_t)
                before = seg_t < start
                if np.any(before):
                    u = np.clip((seg_t[before] - (start - ramp_in)) / max(ramp_in, 1e-6), 0.0, 1.0)
                    w[before] = 0.5 - 0.5 * np.cos(math.pi * u)
                after = seg_t > end
                if np.any(after):
                    u = np.clip((seg_t[after] - end) / max(ramp_out, 1e-6), 0.0, 1.0)
                    w[after] = 0.5 + 0.5 * np.cos(math.pi * u)

                closure_w = w * max(0.75, intensity)
                bilabial_closure[i0:i1] = np.maximum(bilabial_closure[i0:i1], closure_w)
                # 爆破瞬间轻微气压鼓腮
                plosive_puff[i0:i1] = np.maximum(plosive_puff[i0:i1], closure_w * 0.65)
                weight_sum[i0:i1] += w
                for c_idx in range(8):
                    channels[c_idx, i0:i1] += w * profile[c_idx] * intensity
                continue

            # 普通音素：带 ~35ms 协同发音余弦梯形窗
            # 前瞻略早于实际起始（人类发声器官会提前预摆口型）
            lead = half_coart * 1.10
            trail = half_coart * 0.90
            i0 = max(0, int(math.floor((start - lead) / dt)))
            i1 = min(n, int(math.ceil((end + trail) / dt)) + 1)
            if i1 <= i0:
                continue

            seg_t = times[i0:i1]
            w = np.ones_like(seg_t)
            before = seg_t < start
            if np.any(before):
                u = np.clip((seg_t[before] - (start - lead)) / max(lead, 1e-6), 0.0, 1.0)
                w[before] = 0.5 - 0.5 * np.cos(math.pi * u)
            after = seg_t > end
            if np.any(after):
                u = np.clip((seg_t[after] - end) / max(trail, 1e-6), 0.0, 1.0)
                w[after] = 0.5 + 0.5 * np.cos(math.pi * u)

            if seg.phoneme == PhonemeType.SIL:
                # 静音段提供温和回归权重，不强行截断相邻元音的自然收口
                w *= 0.65

            weight_sum[i0:i1] += w
            for c_idx in range(8):
                channels[c_idx, i0:i1] += w * profile[c_idx] * intensity

        has_phoneme = np.clip(weight_sum, 0.0, 1.0)
        safe_denom = np.where(weight_sum > 1e-6, weight_sum, 1.0)
        for c_idx in range(8):
            channels[c_idx] = channels[c_idx] / safe_denom

        return (
            has_phoneme,
            channels[0],
            channels[1],
            channels[2],
            channels[3],
            channels[4],
            channels[5],
            channels[6],
            channels[7],
            np.clip(bilabial_closure, 0.0, 1.0),
            np.clip(plosive_puff, 0.0, 1.0),
        )
