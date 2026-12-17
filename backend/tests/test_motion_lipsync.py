"""测试音素 + 共振峰双通道口型合成器（含双唇音闭口强约束与 VBridger 通道）。"""

from __future__ import annotations

import numpy as np

from live2d_director.motion.lipsync import LipSyncSynthesizer
from live2d_director.motion.presets import get_preset
from live2d_director.schemas.audio import (
    AcousticFrames,
    AudioAnalysisResult,
    AudioMode,
    PhonemeSegment,
    PhonemeType,
)


def _make_analysis(
    duration: float,
    phonemes: list[PhonemeSegment],
    rms_val: float = 0.88,
    vowel_open: float = 0.65,
    vowel_spread: float = 0.25,
    vowel_round: float = 0.20,
    is_breath_slice: tuple[int, int] | None = None,
    vibrato_val: float = 0.0,
) -> AudioAnalysisResult:
    n = int(round(duration * 60))
    is_breath = [False] * n
    is_speech = [rms_val > 0.05] * n
    rms_norm = [rms_val] * n
    if is_breath_slice is not None:
        s, e = is_breath_slice
        for i in range(s, min(e, n)):
            is_breath[i] = True
            is_speech[i] = False
            rms_norm[i] = 0.04

    return AudioAnalysisResult(
        mode=AudioMode.SPEECH,
        duration=duration,
        fps=60,
        acoustic=AcousticFrames(
            fps=60,
            rms=rms_norm,
            rms_norm=rms_norm,
            is_speech=is_speech,
            is_breath=is_breath,
            f0_hz=[240.0] * n,
            f0_norm=[0.55] * n,
            vibrato=[vibrato_val] * n,
            vowel_open=[vowel_open] * n,
            vowel_spread=[vowel_spread] * n,
            vowel_round=[vowel_round] * n,
        ),
        phonemes=phonemes,
    )


class TestLipSyncSynthesizer:
    def test_bilabial_closure_strong_constraint(self) -> None:
        """即使干声能量持续很高，遇 BILABIAL（b/p/m）音素必须精准压低 mouth_open/jaw_open 并抬升 mouth_press。"""
        phonemes = [
            PhonemeSegment(phoneme=PhonemeType.A, start=0.00, end=0.45, intensity=0.95, word="巴"),
            PhonemeSegment(phoneme=PhonemeType.BILABIAL, start=0.45, end=0.58, intensity=1.0, word="爸"),
            PhonemeSegment(phoneme=PhonemeType.A, start=0.58, end=1.00, intensity=0.95, word="爸"),
        ]
        analysis = _make_analysis(duration=1.0, phonemes=phonemes, rms_val=0.92, vowel_open=0.85)
        preset = get_preset("natural_speech")
        out = LipSyncSynthesizer().synthesize(analysis, preset, num_frames=60, seed=42)

        # 前后 A 元音应明显张大嘴
        assert float(np.max(out.mouth_open[8:24])) > 0.58
        assert float(np.max(out.mouth_open[40:56])) > 0.58

        # BILABIAL 核心段（0.48s - 0.55s -> 帧 29..33）必须精准闭口，杜绝全程大张嘴
        mid_slice = slice(29, 34)
        assert float(np.min(out.mouth_open[mid_slice])) < 0.05
        assert float(np.min(out.jaw_open[mid_slice])) < 0.05
        assert float(np.max(out.mouth_press[mid_slice])) > 0.65

    def test_vbridger_distinct_vowel_shapes_and_coarticulation(self) -> None:
        """不同元音（A/I/U/O）应正确驱动对应 VBridger 通道，且相邻音素间平滑过渡无阶跃。"""
        phonemes = [
            PhonemeSegment(phoneme=PhonemeType.A, start=0.0, end=0.5, intensity=0.95),
            PhonemeSegment(phoneme=PhonemeType.I, start=0.5, end=1.0, intensity=0.95),
            PhonemeSegment(phoneme=PhonemeType.U, start=1.0, end=1.5, intensity=0.95),
            PhonemeSegment(phoneme=PhonemeType.O, start=1.5, end=2.0, intensity=0.95),
        ]
        analysis = _make_analysis(duration=2.0, phonemes=phonemes, rms_val=0.85, vowel_open=0.5)
        preset = get_preset("energetic_singing")
        out = LipSyncSynthesizer().synthesize(analysis, preset, num_frames=120, seed=42)

        a_idx, i_idx, u_idx, o_idx = slice(10, 26), slice(40, 56), slice(70, 86), slice(100, 116)

        # A: 最大下颌开合
        assert float(np.mean(out.jaw_open[a_idx])) > float(np.mean(out.jaw_open[i_idx])) + 0.20
        # I: 明显横向展唇 & 微笑度高于 U
        assert float(np.mean(out.mouth_stretch[i_idx])) > float(np.mean(out.mouth_stretch[u_idx])) + 0.35
        assert float(np.mean(out.mouth_smile[i_idx])) > float(np.mean(out.mouth_smile[u_idx])) + 0.05
        # U: 强烈撅嘴聚拢
        assert float(np.mean(out.mouth_pucker[u_idx])) > float(np.mean(out.mouth_pucker[a_idx])) + 0.40
        # O: 明显圆唇漏斗
        assert float(np.mean(out.mouth_funnel[o_idx])) > float(np.mean(out.mouth_funnel[i_idx])) + 0.40

        # 协同发音平滑性：不存在单帧 > 0.35 的瞬时硬跳变
        assert float(np.max(np.abs(np.diff(out.mouth_open)))) < 0.30
        assert float(np.max(np.abs(np.diff(out.mouth_pucker)))) < 0.30

    def test_acoustic_only_fallback_and_breath_parting(self) -> None:
        """无音素对齐时应平滑回退至纯共振峰口型，并在换气段自然微启双唇。"""
        analysis = _make_analysis(
            duration=2.0,
            phonemes=[],
            rms_val=0.75,
            vowel_open=0.80,
            vowel_round=0.75,
            is_breath_slice=(0, 35),
        )
        preset = get_preset("ballad_singing")
        out = LipSyncSynthesizer().synthesize(analysis, preset, num_frames=120, seed=7)

        # 换气段嘴唇轻启（0.08 ~ 0.30）
        assert 0.05 < float(np.max(out.mouth_open[8:32])) < 0.35
        # 发声段依据共振峰顺利张嘴与圆唇
        assert float(np.mean(out.mouth_open[50:110])) > 0.45
        assert float(np.mean(out.mouth_funnel[50:110])) > 0.40

        for arr in (
            out.mouth_open,
            out.mouth_smile,
            out.voice_volume,
            out.voice_frequency,
            out.jaw_open,
            out.mouth_funnel,
            out.mouth_pucker,
            out.mouth_shrug,
            out.mouth_stretch,
            out.mouth_press,
            out.cheek_puff,
        ):
            assert np.all(np.isfinite(arr))
            assert float(np.min(arr)) >= 0.0
            assert float(np.max(arr)) <= 1.0

    def test_vocal_improvisation_perturbation_and_bilabial_safety(self) -> None:
        """相同元音在 randomness=0.8 下开口度应有自然起伏，同时双唇音闭口约束依然坚不可摧。"""
        phonemes = [
            PhonemeSegment(phoneme=PhonemeType.A, start=0.1, end=0.45, intensity=0.9),
            PhonemeSegment(phoneme=PhonemeType.BILABIAL, start=0.45, end=0.58, intensity=1.0),
            PhonemeSegment(phoneme=PhonemeType.A, start=0.58, end=0.95, intensity=0.9),
            PhonemeSegment(phoneme=PhonemeType.BILABIAL, start=0.95, end=1.08, intensity=1.0),
            PhonemeSegment(phoneme=PhonemeType.A, start=1.08, end=1.45, intensity=0.9),
            PhonemeSegment(phoneme=PhonemeType.A, start=1.55, end=1.90, intensity=0.9),
        ]
        analysis = _make_analysis(duration=2.0, phonemes=phonemes, rms_val=0.88, vowel_open=0.75)
        from dataclasses import replace

        p_det = replace(get_preset("natural_speech"), randomness=0.0)
        p_rand = replace(get_preset("natural_speech"), randomness=0.9)

        out_det = LipSyncSynthesizer().synthesize(analysis, p_det, num_frames=120, seed=42)
        out_rand = LipSyncSynthesizer().synthesize(analysis, p_rand, num_frames=120, seed=42)

        # 4 个相同 A 元音段的峰值开口在 randomness=0.9 时呈现自然差异（非完全复制粘贴）
        a_windows = [slice(10, 24), slice(39, 53), slice(69, 83), slice(97, 111)]
        peaks_rand = [float(np.max(out_rand.mouth_open[w])) for w in a_windows]
        peaks_det = [float(np.max(out_det.mouth_open[w])) for w in a_windows]
        assert float(np.std(peaks_rand)) > float(np.std(peaks_det)) + 0.015

        # 高随机度下双唇音依然必须精准闭口
        assert float(np.min(out_rand.mouth_open[29:34])) < 0.05
        assert float(np.min(out_rand.mouth_open[59:64])) < 0.05
