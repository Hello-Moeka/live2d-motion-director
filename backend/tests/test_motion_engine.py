"""测试总合成引擎 MotionSynthesizer：头身相位滞后、演说/唱歌策略差异、微表情、复现性与 60fps 性能。"""

from __future__ import annotations

import time

import numpy as np

from live2d_director.motion import (
    PRESETS,
    SINGING_MOTIF_NAMES,
    MotionSynthesizer,
    list_presets,
)
from live2d_director.schemas.audio import (
    AcousticFrames,
    AudioAnalysisResult,
    AudioMode,
    BeatGrid,
    MusicSection,
    MusicSectionType,
    PhonemeSegment,
    PhonemeType,
)
from live2d_director.schemas.motion import MotionTrack
from live2d_director.schemas.script import (
    EmotionLabel,
    EmotionSpan,
    ExpressionEvent,
    GazeEvent,
    GazeTarget,
    GestureEvent,
    GestureIntent,
    HotkeyEvent,
    PerformanceScript,
    StyleControls,
)


def _build_speech_analysis(duration: float = 10.0) -> AudioAnalysisResult:
    fps = 60
    n = int(round(duration * fps))
    t = np.arange(n, dtype=np.float64) / fps

    # 构造 4 个明显语段 + 重音能量峰 + 句间换气段
    rms_norm = np.zeros(n, dtype=np.float64)
    is_speech = np.zeros(n, dtype=np.bool_)
    is_breath = np.zeros(n, dtype=np.bool_)
    for phrase_start in (0.6, 3.0, 5.4, 7.6):
        mask = (t >= phrase_start) & (t < phrase_start + 1.8)
        local = t[mask] - phrase_start
        # 语段内含两个显著重音能量峰
        env = 0.35 + 0.55 * np.exp(-((local - 0.35) / 0.14) ** 2) + 0.50 * np.exp(-((local - 1.15) / 0.14) ** 2)
        rms_norm[mask] = np.clip(env, 0.0, 1.0)
        is_speech[mask] = True
        b_mask = (t >= phrase_start - 0.28) & (t < phrase_start - 0.04)
        is_breath[b_mask] = True

    phonemes: list[PhonemeSegment] = []
    seq = [PhonemeType.BILABIAL, PhonemeType.A, PhonemeType.I, PhonemeType.O, PhonemeType.U]
    cur = 0.6
    idx = 0
    while cur < duration - 0.4:
        ph = seq[idx % len(seq)]
        dur = 0.10 if ph == PhonemeType.BILABIAL else 0.22
        phonemes.append(PhonemeSegment(phoneme=ph, start=cur, end=cur + dur, intensity=0.9))
        cur += dur + 0.06
        idx += 1

    return AudioAnalysisResult(
        mode=AudioMode.SPEECH,
        duration=duration,
        fps=fps,
        acoustic=AcousticFrames(
            fps=fps,
            rms=rms_norm.tolist(),
            rms_norm=rms_norm.tolist(),
            is_speech=is_speech.tolist(),
            is_breath=is_breath.tolist(),
            f0_hz=(180.0 + 40.0 * rms_norm).tolist(),
            f0_norm=(0.35 + 0.25 * rms_norm).tolist(),
            vibrato=[0.0] * n,
            vowel_open=(0.55 * rms_norm).tolist(),
            vowel_spread=(0.35 * rms_norm).tolist(),
            vowel_round=(0.20 * rms_norm).tolist(),
        ),
        phonemes=phonemes,
    )


def _build_singing_analysis(duration: float = 16.0, bpm: float = 120.0) -> AudioAnalysisResult:
    fps = 60
    n = int(round(duration * fps))
    t = np.arange(n, dtype=np.float64) / fps

    beat_step = 60.0 / bpm
    beats = [round(i * beat_step, 4) for i in range(int(duration / beat_step) + 1)]
    downbeats = beats[::4]
    onset = np.zeros(n, dtype=np.float64)
    for b in beats:
        onset += np.exp(-(((t - b) / 0.045) ** 2))
    onset = np.clip(onset, 0.0, 1.0)

    # 段落：0-4s 主歌，4-8s 副歌（含高音 + 颤音），8-12s 纯间奏（人声静音），12-16s 副歌高潮
    rms_norm = np.zeros(n, dtype=np.float64)
    is_speech = np.zeros(n, dtype=np.bool_)
    is_breath = np.zeros(n, dtype=np.bool_)
    f0_norm = np.full(n, 0.45, dtype=np.float64)
    vibrato = np.zeros(n, dtype=np.float64)

    verse_m = (t >= 0.3) & (t < 3.8)
    chorus1_m = (t >= 4.2) & (t < 7.8)
    chorus2_m = (t >= 12.2) & (t < 15.6)

    rms_norm[verse_m] = 0.55
    is_speech[verse_m] = True
    f0_norm[verse_m] = 0.48

    rms_norm[chorus1_m] = 0.88
    is_speech[chorus1_m] = True
    f0_norm[chorus1_m] = 0.88  # 高音区 > 0.72
    vibrato[chorus1_m] = 0.70

    rms_norm[chorus2_m] = 0.90
    is_speech[chorus2_m] = True
    f0_norm[chorus2_m] = 0.85
    vibrato[chorus2_m] = 0.60

    is_breath[(t >= 3.9) & (t < 4.18)] = True

    sections = [
        MusicSection(section_type=MusicSectionType.VERSE, start=0.0, end=4.0, energy_mean=0.45),
        MusicSection(section_type=MusicSectionType.CHORUS, start=4.0, end=8.0, energy_mean=0.92),
        MusicSection(section_type=MusicSectionType.INSTRUMENTAL, start=8.0, end=12.0, energy_mean=0.72),
        MusicSection(section_type=MusicSectionType.CHORUS, start=12.0, end=duration, energy_mean=0.95),
    ]

    return AudioAnalysisResult(
        mode=AudioMode.SINGING,
        duration=duration,
        fps=fps,
        acoustic=AcousticFrames(
            fps=fps,
            rms=rms_norm.tolist(),
            rms_norm=rms_norm.tolist(),
            is_speech=is_speech.tolist(),
            is_breath=is_breath.tolist(),
            f0_hz=(220.0 + 260.0 * f0_norm).tolist(),
            f0_norm=f0_norm.tolist(),
            vibrato=vibrato.tolist(),
            vowel_open=(0.75 * rms_norm).tolist(),
            vowel_spread=(0.30 * rms_norm).tolist(),
            vowel_round=(0.35 * rms_norm).tolist(),
        ),
        beat_grid=BeatGrid(bpm=bpm, beats=beats, downbeats=downbeats, onset_strength=onset.tolist()),
        sections=sections,
    )


class TestMotionSynthesizer:
    def test_head_body_phase_lag_correlation(self) -> None:
        """身体三轴应滞后于头部转动（80–130ms 延迟 + 低频高阻尼），互相关峰值位于正滞后窗口。"""
        duration = 10.0
        analysis = _build_speech_analysis(duration)
        # 注入明确的左右转头激励，清晰测量头身相位滞后
        gestures = [
            GestureEvent(
                start=1.0 + i * 1.4,
                end=1.8 + i * 1.4,
                intent=GestureIntent.LOOK_AWAY_THINK,
                intensity=0.95,
                direction=1.0 if i % 2 == 0 else -1.0,
            )
            for i in range(5)
        ]
        script = PerformanceScript(
            mode=AudioMode.SPEECH,
            duration=duration,
            style=StyleControls(preset="natural_speech", seed=42),
            gestures=gestures,
        )
        track = MotionSynthesizer().synthesize(analysis, script)

        hx = np.array([f.head_x for f in track.frames], dtype=np.float64)
        bx = np.array([f.body_x for f in track.frames], dtype=np.float64)
        hx = hx - np.mean(hx)
        bx = bx - np.mean(bx)

        # 搜索 lag ∈ [-15, +25] 帧（正 lag 表示 body 滞后于 head）
        best_lag = 0
        best_corr = -1e9
        for lag in range(-15, 26):
            if lag >= 0:
                c = float(np.dot(hx[: len(hx) - lag], bx[lag:]))
            else:
                c = float(np.dot(hx[-lag:], bx[: len(bx) + lag]))
            if c > best_corr:
                best_corr = c
                best_lag = lag

        # 106ms 延迟（~6.4 帧）叠加低频躯干滤波惯性 -> 峰值应严格为正且位于 4..20 帧（~67..333ms）
        assert 4 <= best_lag <= 20
        assert best_corr > 0.0

    def test_speech_vs_singing_distinct_behaviors(self) -> None:
        """验证演说模式与唱歌模式的显著行为差异：节拍律动、副歌放大、间奏不呆站、高音仰头挑眉。"""
        sing_analysis = _build_singing_analysis(duration=16.0, bpm=120.0)
        sing_script = PerformanceScript(
            mode=AudioMode.SINGING,
            duration=16.0,
            style=StyleControls(preset="energetic_singing", seed=42),
        )
        sing_track = MotionSynthesizer().synthesize(sing_analysis, sing_script)

        speech_analysis = _build_speech_analysis(duration=16.0)
        speech_script = PerformanceScript(
            mode=AudioMode.SPEECH,
            duration=16.0,
            style=StyleControls(preset="natural_speech", seed=42),
        )
        speech_track = MotionSynthesizer().synthesize(speech_analysis, speech_script)

        sing_bz = np.array([f.body_z for f in sing_track.frames])
        speech_bz = np.array([f.body_z for f in speech_track.frames])
        sing_hy = np.array([f.head_y for f in sing_track.frames])
        sing_pz = np.array([f.pos_z for f in sing_track.frames])
        sing_brows = np.array([f.brows for f in sing_track.frames])

        # 1. 唱歌模式身体钟摆律动显著强于演说模式
        assert float(np.std(sing_bz)) > float(np.std(speech_bz)) * 1.45

        # 2. 唱歌模式：副歌（4-8s 与 12-16s）综合动作张力显著大于主歌（0.5-3.8s）
        sing_hx = np.array([f.head_x for f in sing_track.frames])
        sing_hz = np.array([f.head_z for f in sing_track.frames])
        verse_energy = float(
            np.std(sing_hx[30:228]) + np.std(sing_hy[30:228]) + np.std(sing_hz[30:228]) + np.std(sing_bz[30:228])
        )
        chorus_mask = np.zeros(len(sing_bz), dtype=np.bool_)
        chorus_mask[252:470] = True
        chorus_mask[732:940] = True
        chorus_energy = float(
            np.std(sing_hx[chorus_mask])
            + np.std(sing_hy[chorus_mask])
            + np.std(sing_hz[chorus_mask])
            + np.std(sing_bz[chorus_mask])
        )
        assert chorus_energy > verse_energy * 1.15

        # 3. 唱歌间奏（8.2-11.8s，无人声静音）仍保持舒适区沉浸摇摆/侧颜律动，绝不呆站
        inst_amp = float(np.std(sing_bz[492:708]))
        inst_motion = float(np.std(sing_hx[492:708]) + np.std(sing_hz[492:708]) + inst_amp)
        assert inst_amp > 0.03
        assert inst_motion > 0.10

        # 4. 唱歌高音段（4.5-7.5s, f0_norm=0.88 > 0.72）比主歌（0.5-3.5s）自然仰头、拉近 Z 并挑眉
        assert float(np.mean(sing_hy[270:450])) > float(np.mean(sing_hy[30:210])) + 0.05
        assert float(np.mean(sing_pz[270:450])) > float(np.mean(sing_pz[30:210])) + 0.04
        assert float(np.mean(sing_brows[270:450])) > float(np.mean(sing_brows[30:210])) + 0.05

        # 5. 演说模式重音点头：在重音峰（t≈0.95s, 3.35s）附近头部 pitch 出现明显向下点头波谷
        speech_hy = np.array([f.head_y for f in speech_track.frames])
        assert float(np.min(speech_hy[50:80])) < -0.10

    def test_all_presets_seed_reproducibility_and_micro_expressions(self) -> None:
        """8 套预设（6 唱歌 + 2 演说，首位为 user_tuned_singing）全部可用且睁眼不超 0.90，同 seed 完全可复现。"""
        all_presets = list_presets()
        assert len(all_presets) == 8
        assert all_presets[0].name == "user_tuned_singing"
        assert set(PRESETS.keys()) == {
            "user_tuned_singing",
            "natural_cover_singing",
            "idol_fresh_singing",
            "energetic_singing",
            "ballad_singing",
            "cool_stage_singing",
            "natural_speech",
            "passionate_speech",
        }
        assert sum(1 for p in all_presets if p.recommended_mode == "singing") == 6
        assert sum(1 for p in all_presets if p.recommended_mode == "speech") == 2

        # 验证 user_tuned_singing 的实机精调默认滑块组合完整精确
        tuned = PRESETS["user_tuned_singing"]
        assert tuned.default_controls == {
            "amplitude": 1.00,
            "energy": 0.85,
            "groove": 0.80,
            "blink_rate": 1.20,
            "gaze_activity": 1.05,
            "lipsync_gain": 1.35,
            "smoothing": 0.50,
            "randomness": 0.72,
        }

        analysis = _build_speech_analysis(duration=6.0)
        script = PerformanceScript(
            mode=AudioMode.SPEECH,
            duration=6.0,
            style=StyleControls(preset="passionate_speech", seed=2026),
            emotions=[
                EmotionSpan(start=0.0, end=2.0, emotion=EmotionLabel.HAPPY, intensity=0.9),
                EmotionSpan(start=2.0, end=4.0, emotion=EmotionLabel.ANGRY, intensity=0.95),
                EmotionSpan(start=4.0, end=6.0, emotion=EmotionLabel.PLAYFUL, intensity=0.9),
            ],
            expressions=[
                ExpressionEvent(time=2.5, expression="angry.exp3.json", active=True, fade_time=0.2),
                ExpressionEvent(time=0.2, expression="smile.exp3.json", active=True, fade_time=0.3),
            ],
            hotkeys=[
                HotkeyEvent(time=1.0, hotkey_id="hk_wave", label="挥手"),
            ],
        )

        synth = MotionSynthesizer()
        t1 = synth.synthesize(analysis, script)
        t2 = synth.synthesize(analysis, script)
        assert t1.model_dump() == t2.model_dump()

        # 不同 seed 产生自然差异
        script_diff_seed = script.model_copy(
            update={"style": script.style.model_copy(update={"seed": 999})}
        )
        t3 = synth.synthesize(analysis, script_diff_seed)
        assert [f.head_x for f in t1.frames] != [f.head_x for f in t3.frames]

        # 情绪微表情验证：HAPPY 微笑高 & 挑眉；ANGRY 怒容高 & 皱眉；PLAYFUL 鼓腮高
        happy_slice = t1.frames[30:105]
        angry_slice = t1.frames[150:225]
        playful_slice = t1.frames[270:345]

        assert np.mean([f.mouth_smile for f in happy_slice]) > np.mean([f.mouth_smile for f in angry_slice]) + 0.25
        assert np.mean([f.face_angry for f in angry_slice]) > 0.55
        assert np.mean([f.brow_form for f in angry_slice]) < -0.45
        assert np.mean([f.brow_form for f in happy_slice]) > 0.30
        assert np.mean([f.cheek_puff for f in playful_slice]) > 0.08

        # 离散事件按时间升序透传
        assert [e.expression for e in t1.expression_events] == ["smile.exp3.json", "angry.exp3.json"]
        assert len(t1.hotkey_events) == 1
        assert t1.hotkey_events[0].hotkey_id == "hk_wave"

        # 全部 8 套预设均可正常合成，且任意情绪下睁眼上限均严格 <= 0.90 防瞪眼
        surprise_script = script.model_copy(
            update={
                "emotions": [
                    EmotionSpan(start=0.0, end=6.0, emotion=EmotionLabel.SURPRISED, intensity=1.0),
                ]
            }
        )
        for preset_name in PRESETS:
            s_p = surprise_script.model_copy(update={"style": StyleControls(preset=preset_name, seed=42)})
            tr = synth.synthesize(analysis, s_p)
            assert tr.num_frames == 360
            assert tr.preset == preset_name
            assert max(f.eye_open_left for f in tr.frames) <= 0.90
            assert max(f.eye_open_right for f in tr.frames) <= 0.90

    def test_60s_audio_exact_frame_count_schema_validity_and_speed(self) -> None:
        """1 分钟（60.0s）完整合成帧数严格等于 3600、全量通过 Pydantic 校验且耗时 < 0.5 秒。"""
        duration = 60.0
        analysis = _build_singing_analysis(duration=duration, bpm=126.0)
        # 构造丰富音素、情绪、意图与视线事件
        phonemes = [
            PhonemeSegment(
                phoneme=[PhonemeType.BILABIAL, PhonemeType.A, PhonemeType.I, PhonemeType.O, PhonemeType.U][i % 5],
                start=i * 0.25,
                end=i * 0.25 + 0.18,
                intensity=0.9,
            )
            for i in range(220)
        ]
        analysis = analysis.model_copy(update={"phonemes": phonemes})

        script = PerformanceScript(
            mode=AudioMode.SINGING,
            duration=duration,
            style=StyleControls(preset="energetic_singing", seed=42),
            emotions=[
                EmotionSpan(start=0.0, end=20.0, emotion=EmotionLabel.TENDER, intensity=0.8),
                EmotionSpan(start=20.0, end=45.0, emotion=EmotionLabel.EXCITED, intensity=0.9),
                EmotionSpan(start=45.0, end=60.0, emotion=EmotionLabel.HAPPY, intensity=0.85),
            ],
            gestures=[
                GestureEvent(start=10.0, end=13.0, intent=GestureIntent.EYES_CLOSED_SINGING, intensity=0.9),
                GestureEvent(start=25.0, end=28.0, intent=GestureIntent.HIGH_NOTE_LIFT, intensity=0.9),
                GestureEvent(start=40.0, end=42.0, intent=GestureIntent.HEAD_TILT_CURIOUS, intensity=0.8),
            ],
            gaze=[
                GazeEvent(start=5.0, end=8.0, target=GazeTarget.UP_LEFT, strength=0.8),
                GazeEvent(start=30.0, end=33.0, target=GazeTarget.RIGHT, strength=0.8),
            ],
        )

        synth = MotionSynthesizer()
        # 预热一次消除首次导入波动影响，或直接计时验证冷启动亦远低于 0.5s
        t0 = time.perf_counter()
        track = synth.synthesize(analysis, script)
        elapsed = time.perf_counter() - t0

        assert track.fps == 60
        assert track.num_frames == 3600
        assert abs(track.frames[-1].time - (3599 / 60.0)) < 1e-6
        # 性能硬约束：1 分钟 3600 帧合成 < 0.5 秒
        assert elapsed < 0.5, f"60 秒音频合成耗时 {elapsed:.3f}s 超过 0.5s 阈值"

        # 严格全量 Pydantic v2 Schema 边界校验（逐帧验证全部 30 个通道范围与有限性）
        validated = MotionTrack.model_validate(track.model_dump())
        assert validated.num_frames == 3600

    def test_human_mocap_randomness_takes_asymmetry_and_no_high_freq_jitter(self) -> None:
        """验证真人面捕随机性：同 seed 逐帧一致、换 seed 新 Take、方差与非对称递增且无 >4Hz 抽搐。"""
        duration = 24.0
        analysis = _build_speech_analysis(duration=duration)
        base_gestures = [
            GestureEvent(start=2.0, end=3.2, intent=GestureIntent.HEAD_TILT_CURIOUS, intensity=0.8),
            GestureEvent(start=6.0, end=7.0, intent=GestureIntent.NOD_EMPHASIS, intensity=0.8),
            GestureEvent(start=11.0, end=12.5, intent=GestureIntent.LOOK_AWAY_THINK, intensity=0.75),
        ]

        script_r0 = PerformanceScript(
            mode=AudioMode.SPEECH,
            duration=duration,
            style=StyleControls(preset="natural_speech", randomness=0.0, seed=100),
            gestures=base_gestures,
        )
        script_r8_s1 = PerformanceScript(
            mode=AudioMode.SPEECH,
            duration=duration,
            style=StyleControls(preset="natural_speech", randomness=0.8, seed=100),
            gestures=base_gestures,
        )
        script_r8_s2 = PerformanceScript(
            mode=AudioMode.SPEECH,
            duration=duration,
            style=StyleControls(preset="natural_speech", randomness=0.8, seed=2025),
            gestures=base_gestures,
        )

        synth = MotionSynthesizer()
        tr_r0 = synth.synthesize(analysis, script_r0)
        tr_r8_a = synth.synthesize(analysis, script_r8_s1)
        tr_r8_b = synth.synthesize(analysis, script_r8_s1)
        tr_r8_take2 = synth.synthesize(analysis, script_r8_s2)

        # 1. 同 seed 输出逐帧完全一致
        assert tr_r8_a.model_dump() == tr_r8_b.model_dump()

        # 2. 不同 seed 如同真人重录新一条 Take，存在显著自然轨迹差异
        hx_a = np.array([f.head_x for f in tr_r8_a.frames])
        hx_t2 = np.array([f.head_x for f in tr_r8_take2.frames])
        hz_a = np.array([f.head_z for f in tr_r8_a.frames])
        hz_t2 = np.array([f.head_z for f in tr_r8_take2.frames])
        assert float(np.mean(np.abs(hx_a - hx_t2))) > 0.04
        assert float(np.mean(np.abs(hz_a - hz_t2))) > 0.04

        # 3. randomness=0.8 相较 randomness=0.0：整体多轴姿态方差与面部左右非对称度显著递增
        hx_r0 = np.array([f.head_x for f in tr_r0.frames])
        hz_r0 = np.array([f.head_z for f in tr_r0.frames])
        bx_r0 = np.array([f.body_x for f in tr_r0.frames])
        bz_r0 = np.array([f.body_z for f in tr_r0.frames])
        bx_a = np.array([f.body_x for f in tr_r8_a.frames])
        bz_a = np.array([f.body_z for f in tr_r8_a.frames])

        total_var_r0 = float(np.var(hx_r0) + np.var(hz_r0) + np.var(bx_r0) + np.var(bz_r0))
        total_var_r8 = float(np.var(hx_a) + np.var(hz_a) + np.var(bx_a) + np.var(bz_a))
        assert total_var_r8 > total_var_r0 * 1.35
        assert float(np.std(bz_a)) > float(np.std(bz_r0)) * 2.0

        brow_asym_r0 = float(np.mean([abs(f.brow_left_y - f.brow_right_y) for f in tr_r0.frames]))
        brow_asym_r8 = float(np.mean([abs(f.brow_left_y - f.brow_right_y) for f in tr_r8_a.frames]))
        assert brow_asym_r8 > brow_asym_r0 + 0.02

        # 选取双眼睁开稳态帧（避开眨眼瞬时异步）验证动态左右眼睑微差显著增大
        eye_asym_r0 = float(
            np.mean([abs(f.eye_open_left - f.eye_open_right) for f in tr_r0.frames if f.eye_open_left > 0.65])
        )
        eye_asym_r8 = float(
            np.mean([abs(f.eye_open_left - f.eye_open_right) for f in tr_r8_a.frames if f.eye_open_left > 0.65])
        )
        assert eye_asym_r8 > eye_asym_r0 * 5.0
        assert 0.005 < eye_asym_r8 < 0.030

        # 4. 严禁 >4Hz 高频抽搐毛刺：检查头身主轴频谱 >4Hz 能量占比极低
        freqs = np.fft.rfftfreq(len(hx_a), d=1.0 / 60.0)
        for ch in (hx_a, hz_a, bz_a):
            ac = ch - float(np.mean(ch))
            power = np.abs(np.fft.rfft(ac)) ** 2
            total_p = float(np.sum(power[1:]))
            hf_p = float(np.sum(power[freqs > 4.0]))
            assert hf_p / max(total_p, 1e-12) < 0.015

        # 5. 纯静音片段在 randomness=0.8 下也不会退化为 0.000 笔直死线
        n_sil = 600
        silent_analysis = AudioAnalysisResult(
            mode=AudioMode.SPEECH,
            duration=10.0,
            fps=60,
            acoustic=AcousticFrames(
                fps=60,
                rms=[0.0] * n_sil,
                rms_norm=[0.0] * n_sil,
                is_speech=[False] * n_sil,
                is_breath=[False] * n_sil,
                f0_hz=[0.0] * n_sil,
                f0_norm=[0.5] * n_sil,
                vibrato=[0.0] * n_sil,
                vowel_open=[0.0] * n_sil,
                vowel_spread=[0.0] * n_sil,
                vowel_round=[0.0] * n_sil,
            ),
        )
        sil_script = PerformanceScript(
            mode=AudioMode.SPEECH,
            duration=10.0,
            style=StyleControls(preset="natural_speech", randomness=0.8, seed=77),
        )
        sil_track = synth.synthesize(silent_analysis, sil_script)
        sil_hx = np.array([f.head_x for f in sil_track.frames])
        assert float(np.std(sil_hx)) > 0.02
        assert float(np.max(np.abs(np.diff(sil_hx)))) < 0.025

    def test_singing_phrase_motifs_and_restrained_vup_amplitude(self) -> None:
        """唱歌模式应通过 8–16 拍从容乐句状态机在多语汇间自然切换，且幅值克制在真实面捕舒适区。"""
        duration = 48.0
        analysis = _build_singing_analysis(duration=duration, bpm=120.0)
        synth = MotionSynthesizer()

        tuned_controls = PRESETS["user_tuned_singing"].default_controls
        assert tuned_controls is not None
        tuned_script = PerformanceScript(
            mode=AudioMode.SINGING,
            duration=duration,
            style=StyleControls(preset="user_tuned_singing", seed=42, **tuned_controls),
        )
        energetic_script = PerformanceScript(
            mode=AudioMode.SINGING,
            duration=duration,
            style=StyleControls(preset="energetic_singing", seed=42),
        )
        cover_script = PerformanceScript(
            mode=AudioMode.SINGING,
            duration=duration,
            style=StyleControls(preset="natural_cover_singing", seed=42),
        )
        cool_script = PerformanceScript(
            mode=AudioMode.SINGING,
            duration=duration,
            style=StyleControls(preset="cool_stage_singing", seed=42),
        )

        tr_energetic = synth.synthesize(analysis, energetic_script)
        assert synth.last_diagnostics is not None
        timeline = synth.last_diagnostics.kinematics.motif_timeline

        # 1. 48 秒内应从容调度多段乐句，覆盖 >= 3 种不同动作语汇，无相邻重复，且非留白语汇均 >= 3.8s
        assert 6 <= len(timeline) <= 16
        visited = {name for _, _, name in timeline}
        assert visited.issubset(set(SINGING_MOTIF_NAMES))
        assert len(visited) >= 3
        for idx in range(1, len(timeline)):
            assert timeline[idx][2] != timeline[idx - 1][2]

        # 常规语汇放宽至 8–16 拍（>= 3.8s，杜绝高频切招）；stillness_pocket 保持 1.4–2.5s 呼吸留白
        for start_s, end_s, name in timeline[:-1]:
            dur = end_s - start_s
            if name == "stillness_pocket":
                assert 1.35 <= dur <= 2.55
            else:
                assert 3.75 <= dur <= 8.60

        # 2. user_tuned_singing 套用其精调滑块后舒展从容、防瞪眼且口型活跃清晰
        tr_tuned = synth.synthesize(analysis, tuned_script)
        tuned_hx = np.array([abs(f.head_x) for f in tr_tuned.frames])
        tuned_bz = np.array([abs(f.body_z) for f in tr_tuned.frames])
        assert float(np.percentile(tuned_hx, 95)) < 0.55
        assert float(np.percentile(tuned_bz, 95)) < 0.50
        assert max(f.eye_open_left for f in tr_tuned.frames) <= 0.90
        assert max(f.eye_open_right for f in tr_tuned.frames) <= 0.90

        # 3. energetic_singing 幅度收敛在真实 VUP 面捕舒适区（95 分位绝不出现 >0.55 甩头）
        hx = np.array([abs(f.head_x) for f in tr_energetic.frames])
        hz = np.array([abs(f.head_z) for f in tr_energetic.frames])
        bz = np.array([abs(f.body_z) for f in tr_energetic.frames])
        assert float(np.percentile(hx, 95)) < 0.55
        assert float(np.percentile(hz, 95)) < 0.50
        assert float(np.percentile(bz, 95)) < 0.50

        # 4. natural_cover_singing 比 energetic_singing 更加克制柔和
        tr_cover = synth.synthesize(analysis, cover_script)
        cover_bz = np.array([f.body_z for f in tr_cover.frames])
        energetic_bz = np.array([f.body_z for f in tr_energetic.frames])
        assert float(np.std(cover_bz)) < float(np.std(energetic_bz))

        # 5. cool_stage_singing 眼神更慵懒克制、微笑度低于 energetic_singing
        tr_cool = synth.synthesize(analysis, cool_script)
        assert float(np.percentile([f.eye_open_left for f in tr_cool.frames], 90)) < 0.79
        assert float(np.mean([f.mouth_smile for f in tr_cool.frames])) < float(
            np.mean([f.mouth_smile for f in tr_energetic.frames])
        ) - 0.08

    def test_speech_merges_short_gaps_for_calm_head_turns(self) -> None:
        """演说策略应合并间隔 < 0.70s 的相邻短语段，避免连续短句导致高频碎动来回转头。"""
        fps = 60
        duration = 6.0
        n = int(duration * fps)
        t = np.arange(n, dtype=np.float64) / fps

        # 构造 4 段仅相隔 0.25s（< 0.70s）的短促发声段（应合并为一个连贯语段，仅 1 次主转向）
        rms_norm = np.zeros(n, dtype=np.float64)
        is_speech = np.zeros(n, dtype=np.bool_)
        for start in (0.5, 1.45, 2.40, 3.35):
            mask = (t >= start) & (t < start + 0.70)
            rms_norm[mask] = 0.60
            is_speech[mask] = True

        analysis = AudioAnalysisResult(
            mode=AudioMode.SPEECH,
            duration=duration,
            fps=fps,
            acoustic=AcousticFrames(
                fps=fps,
                rms=rms_norm.tolist(),
                rms_norm=rms_norm.tolist(),
                is_speech=is_speech.tolist(),
                is_breath=[False] * n,
                f0_hz=[200.0] * n,
                f0_norm=[0.45] * n,
                vibrato=[0.0] * n,
                vowel_open=(0.5 * rms_norm).tolist(),
                vowel_spread=(0.3 * rms_norm).tolist(),
                vowel_round=(0.2 * rms_norm).tolist(),
            ),
        )
        script = PerformanceScript(
            mode=AudioMode.SPEECH,
            duration=duration,
            style=StyleControls(preset="natural_speech", randomness=0.0, seed=42),
        )
        track = MotionSynthesizer().synthesize(analysis, script)
        hx = np.array([f.head_x for f in track.frames])
        # 在 0.8s–4.0s 连续说话期间，因短间隔被合并，头部水平朝向保持一致（不应来回过零碎动）
        active_hx = hx[60:240]
        zero_crossings = int(np.sum(np.diff(np.signbit(active_hx))))
        assert zero_crossings <= 1
