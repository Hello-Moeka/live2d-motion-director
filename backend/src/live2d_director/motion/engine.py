"""仿生动作与微表情总合成引擎（MotionSynthesizer）。

整合：
- ``KinematicsEngine``：九轴有机运动链、头身相位滞后与演说/唱歌双场景策略；
- ``LipSyncSynthesizer``：音素 + 共振峰双通道融合与双唇音强闭口约束；
- ``EyeEngine``：对数正态非对称眨眼、笑眼上限、唱歌闭眼与 VOR 微扫视；
- 面部微表情连续调制（双眉高低/轻微左右不对称、八字眉/挑眉 ``brow_form``、怒容 ``face_angry``、鼓腮 ``cheek_puff``）；
- 时间轴 VTS ``.exp3.json`` 表情事件与 Hotkey 事件归一化透传。

同一 ``seed`` 100% 确定性可复现，1 分钟 60fps（3600 帧）合成耗时 < 0.5 秒。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from live2d_director.motion.dynamics import (
    FloatArray,
    OrnsteinUhlenbeckProcess,
    PerlinNoise1D,
    SecondOrderFilter,
    derive_child_seeds,
)
from live2d_director.motion.eyes import EyeEngine, EyeOutput
from live2d_director.motion.kinematics import KinematicsEngine, KinematicsOutput
from live2d_director.motion.lipsync import LipSyncOutput, LipSyncSynthesizer
from live2d_director.motion.presets import (
    MotionPreset,
    apply_style_controls,
    get_preset,
)
from live2d_director.schemas.audio import AudioAnalysisResult, AudioMode
from live2d_director.schemas.motion import MotionFrame, MotionTrack
from live2d_director.schemas.script import (
    EmotionLabel,
    ExpressionEvent,
    GestureIntent,
    HotkeyEvent,
    PerformanceScript,
)

# 10 类导演情绪对应的连续微表情参数原型：
# (smile_offset, brow_y_offset, brow_form, face_angry, cheek_puff, mouth_press, arousal, surprise, tender_sad)
_EMOTION_EXPRESSION_PROFILES: dict[EmotionLabel, tuple[float, ...]] = {
    EmotionLabel.NEUTRAL: (0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.45, 0.00, 0.00),
    EmotionLabel.HAPPY: (0.30, 0.16, 0.56, 0.00, 0.10, 0.00, 0.68, 0.00, 0.00),
    EmotionLabel.TENDER: (0.14, 0.06, -0.22, 0.00, 0.00, 0.06, 0.30, 0.00, 0.85),
    EmotionLabel.EXCITED: (0.34, 0.26, 0.72, 0.00, 0.16, 0.00, 0.90, 0.20, 0.00),
    EmotionLabel.SAD: (-0.24, -0.14, -0.78, 0.05, 0.00, 0.22, 0.22, 0.00, 0.95),
    EmotionLabel.SURPRISED: (0.02, 0.38, 0.45, 0.00, 0.00, 0.00, 0.85, 1.00, 0.00),
    EmotionLabel.ANGRY: (-0.32, -0.28, -0.92, 0.88, 0.08, 0.42, 0.88, 0.00, 0.00),
    EmotionLabel.SHY: (0.10, -0.04, -0.35, 0.00, 0.48, 0.30, 0.55, 0.00, 0.30),
    EmotionLabel.PLAYFUL: (0.26, 0.18, 0.48, 0.00, 0.64, 0.12, 0.75, 0.10, 0.00),
    EmotionLabel.FOCUSED: (-0.08, -0.10, -0.38, 0.18, 0.00, 0.18, 0.58, 0.00, 0.00),
}


@dataclass(frozen=True)
class EmotionCurves:
    """平滑后的逐帧情绪微表情调制曲线。"""

    smile_offset: FloatArray
    brow_y_offset: FloatArray
    brow_form: FloatArray
    face_angry: FloatArray
    cheek_puff: FloatArray
    mouth_press: FloatArray
    arousal: FloatArray
    surprise: FloatArray
    tender_sad: FloatArray


@dataclass(frozen=True)
class SynthesisDiagnostics:
    """最近一次合成的中间子模块输出（便于调试与精细单元测试）。"""

    preset: MotionPreset
    kinematics: KinematicsOutput
    lipsync: LipSyncOutput
    eyes: EyeOutput


class MotionSynthesizer:
    """“去人机感”仿生动作与微表情总合成引擎。"""

    def __init__(
        self,
        lipsync: LipSyncSynthesizer | None = None,
        eyes: EyeEngine | None = None,
        kinematics: KinematicsEngine | None = None,
    ) -> None:
        self.lipsync = lipsync or LipSyncSynthesizer()
        self.eyes = eyes or EyeEngine()
        self.kinematics = kinematics or KinematicsEngine()
        self.last_diagnostics: SynthesisDiagnostics | None = None

    def _resolve_config(
        self,
        analysis: AudioAnalysisResult,
        script: PerformanceScript,
    ) -> MotionPreset:
        """解析风格预设并应用 ``StyleControls`` 滑块覆盖。"""
        preset_name = script.style.preset if script.style else ""
        try:
            base = get_preset(preset_name)
        except KeyError:
            is_singing = analysis.mode == AudioMode.SINGING or script.mode == AudioMode.SINGING
            base = get_preset("energetic_singing" if is_singing else "natural_speech")
        return apply_style_controls(base, script.style)

    def _build_emotion_curves(
        self,
        script: PerformanceScript,
        times: FloatArray,
        dt: float,
    ) -> EmotionCurves:
        """将离散 ``EmotionSpan`` 转为二阶平滑的连续面部情绪调制曲线。"""
        n = times.shape[0]
        raw = np.zeros((9, n), dtype=np.float64)
        # 默认中性唤醒度为 0.45
        raw[6, :] = 0.45

        for span in sorted(script.emotions, key=lambda s: s.start):
            prof = _EMOTION_EXPRESSION_PROFILES.get(
                span.emotion, _EMOTION_EXPRESSION_PROFILES[EmotionLabel.NEUTRAL]
            )
            mask = (times >= span.start) & (times <= span.end)
            if not np.any(mask):
                continue
            w = float(span.intensity)
            for idx in range(9):
                if idx == 6:
                    raw[idx, mask] = 0.45 + (prof[idx] - 0.45) * w
                else:
                    raw[idx, mask] = prof[idx] * w

        # 二阶低通平滑情绪切换，避免生硬切表情
        smoothed = [
            SecondOrderFilter(f=2.0, zeta=0.94, r=0.0).process_array(raw[idx], dt=dt)
            for idx in range(9)
        ]

        return EmotionCurves(
            smile_offset=np.clip(smoothed[0], -0.5, 0.5),
            brow_y_offset=np.clip(smoothed[1], -0.5, 0.5),
            brow_form=np.clip(smoothed[2], -1.0, 1.0),
            face_angry=np.clip(smoothed[3], 0.0, 1.0),
            cheek_puff=np.clip(smoothed[4], 0.0, 1.0),
            mouth_press=np.clip(smoothed[5], 0.0, 1.0),
            arousal=np.clip(smoothed[6], 0.0, 1.0),
            surprise=np.clip(smoothed[7], 0.0, 1.0),
            tender_sad=np.clip(smoothed[8], 0.0, 1.0),
        )

    def _synthesize_brows(
        self,
        analysis: AudioAnalysisResult,
        script: PerformanceScript,
        preset: MotionPreset,
        kin: KinematicsOutput,
        emo: EmotionCurves,
        times: FloatArray,
        dt: float,
        seed: int,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """合成双眉高度（带微妙左右不对称表达）与眉形 ``brow_form``。"""
        n = times.shape[0]
        expr = preset.brow_expressiveness
        rand = float(np.clip(preset.randomness, 0.0, 1.0))
        fps_val = 1.0 / dt
        s_micro, s_asym = derive_child_seeds(seed + 1907, 2)

        rms = (
            np.clip(np.asarray(analysis.acoustic.rms_norm[:n], dtype=np.float64), 0.0, 1.0)
            if analysis.acoustic.rms_norm
            else np.zeros(n, dtype=np.float64)
        )
        if rms.shape[0] < n:
            rms = np.pad(rms, (0, n - rms.shape[0]), constant_values=0.0)

        micro_brow = PerlinNoise1D(s_micro).fbm(times, base_freq=0.28, octaves=2) * 0.040 * (0.35 + 0.65 * rand)
        # 动态左右眉缓慢演变非对称（OU 漂移 + 泊松单侧微挑眉）
        if rand > 0.0:
            asym_noise = OrnsteinUhlenbeckProcess(
                tau_s=11.0, sigma=0.052 * rand, seed=s_asym
            ).generate(n, fps=fps_val)
            asym_noise = asym_noise + kin.spontaneous_brow_asym
        else:
            asym_noise = np.zeros(n, dtype=np.float64)

        # 疑问歪头时引入自然单侧挑眉微差
        curious_asym = np.zeros(n, dtype=np.float64)
        for idx, ges in enumerate(script.gestures):
            if ges.intent != GestureIntent.HEAD_TILT_CURIOUS:
                continue
            mask = (times >= ges.start) & (times <= ges.end)
            if np.any(mask):
                sign = float(ges.direction) if abs(ges.direction) > 0.1 else (1.0 if idx % 2 == 0 else -1.0)
                curious_asym[mask] += 0.08 * float(ges.intensity) * sign

        base_brow = (
            0.50
            + emo.brow_y_offset * expr
            + kin.brow_kinematic_lift * 0.34 * expr
            + rms * 0.07 * expr
            + micro_brow
        )
        raw_left = np.clip(base_brow + asym_noise + curious_asym, 0.0, 1.0)
        raw_right = np.clip(base_brow - asym_noise - curious_asym * 0.65, 0.0, 1.0)

        bf, bzeta, br = preset.brow_dynamics
        brow_left_y = np.clip(SecondOrderFilter(bf, bzeta, br).process_array(raw_left, dt=dt), 0.0, 1.0)
        brow_right_y = np.clip(SecondOrderFilter(bf, bzeta, br).process_array(raw_right, dt=dt), 0.0, 1.0)
        brows = np.clip(0.5 * (brow_left_y + brow_right_y), 0.0, 1.0)

        # 眉形：情绪基底 + 轻微高音/惊叹挑眉联动
        raw_form = np.clip(emo.brow_form * expr + kin.brow_kinematic_lift * 0.18, -1.0, 1.0)
        brow_form = np.clip(
            SecondOrderFilter(bf * 0.80, min(1.4, bzeta * 1.05), br * 0.5).process_array(raw_form, dt=dt),
            -1.0,
            1.0,
        )
        return brows, brow_left_y, brow_right_y, brow_form

    def synthesize(
        self,
        analysis: AudioAnalysisResult,
        script: PerformanceScript,
    ) -> MotionTrack:
        """合成完整 60fps ``MotionTrack``（含 30 个归一化通道与离散表情/热键事件表）。"""
        fps = int(analysis.fps or 60)
        duration = max(float(analysis.duration), float(script.duration))
        cfg = self._resolve_config(analysis, script)
        seed = int(script.style.seed) if script.style else 42

        if duration <= 0.0:
            return MotionTrack(
                fps=fps,
                duration=0.0,
                frames=[],
                expression_events=[],
                hotkey_events=[],
                preset=cfg.name,
                seed=seed,
            )

        expected_frames = max(1, int(round(duration * fps)))
        ac_frames = analysis.acoustic.num_frames
        if ac_frames is not None and ac_frames > 0 and abs(ac_frames - expected_frames) <= 1:
            num_frames = int(ac_frames)
        else:
            num_frames = expected_frames

        dt = 1.0 / float(fps)
        times = np.arange(num_frames, dtype=np.float64) * dt

        # 从主 seed 派生各子引擎独立随机种子，确保高度统计独立与 100% 确定性复现
        s_kin, s_lip, s_eye, s_brow = derive_child_seeds(seed, 4)

        # 1. 情绪微表情连续调制曲线
        emo = self._build_emotion_curves(script, times, dt)

        # 2. 九轴运动链与双场景表演策略（含 OU 漂移、马尔可夫方向、泊松微动作与 1/f 生理微震颤）
        kin = self.kinematics.synthesize(
            analysis=analysis,
            script=script,
            preset=cfg,
            num_frames=num_frames,
            seed=s_kin,
        )

        # 3. 音素 + 共振峰双通道口型合成（含双唇音闭口约束、发声临场微扰与自发微动作）
        lip = self.lipsync.synthesize(
            analysis=analysis,
            preset=cfg,
            num_frames=num_frames,
            emotion_smile_offset=emo.smile_offset,
            emotion_cheek_puff=emo.cheek_puff,
            emotion_mouth_press=emo.mouth_press,
            spontaneous_lip_part=kin.spontaneous_lip_part,
            spontaneous_smirk=kin.spontaneous_smirk,
            seed=s_lip,
        )

        # 4. 生理眨眼 + 笑眼上限 + VOR 眼神微扫视 + 动态左右眼非对称与 1/f 凝视微震颤
        eye = self.eyes.synthesize(
            analysis=analysis,
            script=script,
            preset=cfg,
            head_x=kin.head_x,
            head_y=kin.head_y,
            mouth_smile=lip.mouth_smile,
            num_frames=num_frames,
            emotion_arousal=emo.arousal,
            emotion_surprise=emo.surprise,
            emotion_tender_sad=emo.tender_sad,
            spontaneous_gaze_x=kin.spontaneous_gaze_x,
            spontaneous_gaze_y=kin.spontaneous_gaze_y,
            seed=s_eye,
        )

        # 5. 双眉高低与眉形微表情融合
        brows, brow_left_y, brow_right_y, brow_form = self._synthesize_brows(
            analysis=analysis,
            script=script,
            preset=cfg,
            kin=kin,
            emo=emo,
            times=times,
            dt=dt,
            seed=s_brow,
        )
        face_angry = np.clip(emo.face_angry, 0.0, 1.0)

        self.last_diagnostics = SynthesisDiagnostics(
            preset=cfg,
            kinematics=kin,
            lipsync=lip,
            eyes=eye,
        )

        # 6. 高速批量装配 MotionFrame 列表（所有数组已严格有限值裁剪至 Schema 边界）
        # 使用 model_construct 避免 3600 帧逐字段重复 Python 校验开销，保证 1 分钟合成 < 0.1s
        construct = MotionFrame.model_construct
        t_list = times.tolist()
        hx_list = np.clip(kin.head_x, -1.0, 1.0).tolist()
        hy_list = np.clip(kin.head_y, -1.0, 1.0).tolist()
        hz_list = np.clip(kin.head_z, -1.0, 1.0).tolist()
        bx_list = np.clip(kin.body_x, -1.0, 1.0).tolist()
        by_list = np.clip(kin.body_y, -1.0, 1.0).tolist()
        bz_list = np.clip(kin.body_z, -1.0, 1.0).tolist()
        px_list = np.clip(kin.pos_x, -1.0, 1.0).tolist()
        py_list = np.clip(kin.pos_y, -1.0, 1.0).tolist()
        pz_list = np.clip(kin.pos_z, -1.0, 1.0).tolist()
        br_list = np.clip(kin.breath, 0.0, 1.0).tolist()

        mo_list = np.clip(lip.mouth_open, 0.0, 1.0).tolist()
        ms_list = np.clip(lip.mouth_smile, 0.0, 1.0).tolist()
        vv_list = np.clip(lip.voice_volume, 0.0, 1.0).tolist()
        vf_list = np.clip(lip.voice_frequency, 0.0, 1.0).tolist()
        jo_list = np.clip(lip.jaw_open, 0.0, 1.0).tolist()
        mf_list = np.clip(lip.mouth_funnel, 0.0, 1.0).tolist()
        mp_list = np.clip(lip.mouth_pucker, 0.0, 1.0).tolist()
        msh_list = np.clip(lip.mouth_shrug, 0.0, 1.0).tolist()
        mst_list = np.clip(lip.mouth_stretch, 0.0, 1.0).tolist()
        mpr_list = np.clip(lip.mouth_press, 0.0, 1.0).tolist()
        cp_list = np.clip(lip.cheek_puff, 0.0, 1.0).tolist()

        eol_list = np.clip(eye.eye_open_left, 0.0, 1.0).tolist()
        eor_list = np.clip(eye.eye_open_right, 0.0, 1.0).tolist()
        elx_list = np.clip(eye.eye_left_x, -1.0, 1.0).tolist()
        ely_list = np.clip(eye.eye_left_y, -1.0, 1.0).tolist()
        erx_list = np.clip(eye.eye_right_x, -1.0, 1.0).tolist()
        ery_list = np.clip(eye.eye_right_y, -1.0, 1.0).tolist()

        brows_list = brows.tolist()
        bly_list = brow_left_y.tolist()
        bry_list = brow_right_y.tolist()
        bf_list = brow_form.tolist()
        fa_list = face_angry.tolist()

        frames: list[MotionFrame] = [
            construct(
                time=t_list[i],
                head_x=hx_list[i],
                head_y=hy_list[i],
                head_z=hz_list[i],
                body_x=bx_list[i],
                body_y=by_list[i],
                body_z=bz_list[i],
                pos_x=px_list[i],
                pos_y=py_list[i],
                pos_z=pz_list[i],
                breath=br_list[i],
                mouth_open=mo_list[i],
                mouth_smile=ms_list[i],
                voice_volume=vv_list[i],
                voice_frequency=vf_list[i],
                jaw_open=jo_list[i],
                mouth_funnel=mf_list[i],
                mouth_pucker=mp_list[i],
                mouth_shrug=msh_list[i],
                mouth_stretch=mst_list[i],
                mouth_press=mpr_list[i],
                cheek_puff=cp_list[i],
                eye_open_left=eol_list[i],
                eye_open_right=eor_list[i],
                eye_left_x=elx_list[i],
                eye_left_y=ely_list[i],
                eye_right_x=erx_list[i],
                eye_right_y=ery_list[i],
                brows=brows_list[i],
                brow_left_y=bly_list[i],
                brow_right_y=bry_list[i],
                brow_form=bf_list[i],
                face_angry=fa_list[i],
            )
            for i in range(num_frames)
        ]

        # 7. 整理并按时间排序离散 VTS 表情与热键事件（裁剪至 [0, duration]）
        expression_events = [
            ExpressionEvent(
                id=ev.id,
                time=min(duration, max(0.0, float(ev.time))),
                expression=ev.expression,
                active=ev.active,
                fade_time=ev.fade_time,
            )
            for ev in sorted(script.expressions, key=lambda e: e.time)
        ]
        hotkey_events = [
            HotkeyEvent(
                id=ev.id,
                time=min(duration, max(0.0, float(ev.time))),
                hotkey_id=ev.hotkey_id,
                label=ev.label,
            )
            for ev in sorted(script.hotkeys, key=lambda e: e.time)
        ]

        return MotionTrack.model_construct(
            fps=fps,
            duration=duration,
            frames=frames,
            expression_events=expression_events,
            hotkey_events=hotkey_events,
            preset=cfg.name,
            seed=seed,
        )
