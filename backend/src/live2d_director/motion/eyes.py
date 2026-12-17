"""生理眨眼与强镜头聚焦 VOR 眼动引擎。

针对实机 VTube Studio 面捕手感深度调校：
- **强镜头聚焦防眼神乱飘**：收敛目标视线偏角（±0.18~0.26，拒绝眼角翻白眼）、微扫视紧贴当前焦点
  （±0.015~0.045、间隔 1.4–3.4s）、大幅收敛漂移与震颤并强化 VOR 镜头锁定；
- **三段式真实停顿眨眼 + 双目同步**：
  1. 平滑余弦闭合相（62–76ms）
  2. 谷底完全闭合停顿相（Bottom Dwell 26–42ms，约 2 帧实打实闭严防 VTS 平滑吞成抽搐）
  3. 柔和弹性睁开相（130–165ms）
  左右眼异步收紧至 0–4ms（同帧开合防大小眼）、幅值差 ±0.008、防抽搐最小间距 0.85s、
  高阈值（2.1）转头协同眨眼；
- **眼睑-视线垂直联动 + 神态微呼应**：向下看自然微垂上眼睑（-0.095*|y|），向上看/句首重音/微笑
  细腻呼应眼睑开合，彻底消除“眼珠动眼皮不动”的塑料呆滞感，同时严守睁眼硬顶 <= 0.90 防瞪眼。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from live2d_director.motion.dynamics import (
    FloatArray,
    OrnsteinUhlenbeckProcess,
    PerlinNoise1D,
    PinkNoise1F,
    SecondOrderFilter,
    asymmetric_smooth,
    derive_child_seeds,
)
from live2d_director.motion.presets import MotionPreset
from live2d_director.schemas.audio import AudioAnalysisResult, AudioMode
from live2d_director.schemas.script import (
    GazeTarget,
    GestureIntent,
    PerformanceScript,
)

# 克制自然的视线焦点目标坐标（收敛至 Live2D 眼眶自然注视区，杜绝 ±0.6 眼角翻白眼）
_GAZE_TARGET_COORDS: dict[GazeTarget, tuple[float, float]] = {
    GazeTarget.CAMERA: (0.0, 0.0),
    GazeTarget.UP_LEFT: (-0.22, 0.18),
    GazeTarget.UP_RIGHT: (0.22, 0.18),
    GazeTarget.DOWN_LYRICS: (0.0, -0.24),
    GazeTarget.LEFT: (-0.26, 0.0),
    GazeTarget.RIGHT: (0.26, 0.0),
}


@dataclass(frozen=True)
class BlinkRecord:
    """单次三段式生理眨眼记录（便于统计检验与调试可视化）。"""

    time: float
    close_duration_s: float
    dwell_duration_s: float
    open_duration_s: float
    is_double: bool
    is_head_coupled: bool
    lr_offset_s: float


@dataclass(frozen=True)
class EyeOutput:
    """60fps 眼睑与双目视线合成输出。"""

    eye_open_left: FloatArray
    eye_open_right: FloatArray
    eye_left_x: FloatArray
    eye_left_y: FloatArray
    eye_right_x: FloatArray
    eye_right_y: FloatArray
    blink_records: list[BlinkRecord]


class EyeEngine:
    """生理三段停顿眨眼、强镜头聚焦 VOR 与眼睑视线联动引擎。"""

    def __init__(
        self,
        lognormal_sigma: float = 0.44,
        saccade_duration_s: float = 0.045,
        head_turn_blink_speed: float = 2.1,
    ) -> None:
        self.lognormal_sigma = float(lognormal_sigma)
        self.saccade_duration_s = float(saccade_duration_s)
        self.head_turn_blink_speed = float(head_turn_blink_speed)

    def synthesize(
        self,
        analysis: AudioAnalysisResult,
        script: PerformanceScript,
        preset: MotionPreset,
        head_x: FloatArray,
        head_y: FloatArray,
        mouth_smile: FloatArray,
        num_frames: int,
        emotion_arousal: FloatArray | None = None,
        emotion_surprise: FloatArray | None = None,
        emotion_tender_sad: FloatArray | None = None,
        spontaneous_gaze_x: FloatArray | None = None,
        spontaneous_gaze_y: FloatArray | None = None,
        seed: int = 42,
    ) -> EyeOutput:
        """合成 60fps 眼睑开合与双目视线通道。"""
        if num_frames <= 0:
            empty = np.empty(0, dtype=np.float64)
            return EyeOutput(
                eye_open_left=empty,
                eye_open_right=empty.copy(),
                eye_left_x=empty.copy(),
                eye_left_y=empty.copy(),
                eye_right_x=empty.copy(),
                eye_right_y=empty.copy(),
                blink_records=[],
            )

        fps = float(analysis.fps or 60)
        dt = 1.0 / fps
        duration = num_frames * dt
        times = np.arange(num_frames, dtype=np.float64) * dt
        rand = float(np.clip(preset.randomness, 0.0, 1.0))
        s_blink, s_micro, s_asym, s_gaze, s_tremor = derive_child_seeds(seed + 1701, 5)
        rng = np.random.default_rng(s_blink)

        # 1. 计算头部瞬时角速度（仅真正大幅急转头 speed >= 2.1 时触发协同眨眼）
        dhx = np.gradient(head_x, dt) if num_frames > 1 else np.zeros(num_frames, dtype=np.float64)
        dhy = np.gradient(head_y, dt) if num_frames > 1 else np.zeros(num_frames, dtype=np.float64)
        head_speed = np.hypot(dhx, dhy)

        # 2. 计算主动闭眼/半眯眼包络（eyes_closed_singing 意图 + 高音深情段）
        voluntary_close = self._compute_voluntary_eye_close(
            analysis=analysis,
            script=script,
            preset=preset,
            times=times,
            dt=dt,
            emotion_tender_sad=emotion_tender_sad,
        )

        # 3. 先生成强聚焦视线与 VOR 轨迹（供后续眼睑-视线垂直联动直接读取 combined_y）
        eye_left_x, eye_left_y, eye_right_x, eye_right_y = self._synthesize_gaze_and_vor(
            analysis=analysis,
            script=script,
            preset=preset,
            head_x=head_x,
            head_y=head_y,
            voluntary_close=voluntary_close,
            times=times,
            dt=dt,
            rng=np.random.default_rng(s_gaze),
            seed=s_gaze,
            tremor_seed=s_tremor,
            spontaneous_gaze_x=spontaneous_gaze_x,
            spontaneous_gaze_y=spontaneous_gaze_y,
        )

        # 4. 调度对数正态非均匀眨眼 + 低频自然连眨 + 大幅急转头协同眨眼
        blink_records = self._schedule_blinks(
            duration=duration,
            times=times,
            dt=dt,
            preset=preset,
            head_speed=head_speed,
            voluntary_close=voluntary_close,
            emotion_arousal=emotion_arousal,
            rng=rng,
        )

        # 5. 渲染双目同步三段式生理眨眼曲线（平滑闭 + 26–42ms 谷底完全闭合停顿 + 柔和弹开）
        blink_left, blink_right = self._render_blink_curves(
            times=times,
            blink_records=blink_records,
            rng=rng,
        )

        # 6. 生理眼睑-视线垂直联动 + 笑眼 + 声学神态微呼应（严格硬顶 <= 0.90 防瞪眼）
        eye_micro = PerlinNoise1D(s_micro).fbm(times, base_freq=0.30, octaves=2)
        smile_excess = np.clip((mouth_smile - 0.50) * 2.0, 0.0, 1.0)
        squint_from_smile = preset.smile_eye_squint * smile_excess

        # 视线垂直联动：向下看（y < 0）上眼睑自然微垂，向上微望（y > 0）上眼睑轻提
        gaze_y_avg = 0.5 * (eye_left_y + eye_right_y)
        eyelid_gaze_coupling = (
            -0.095 * np.maximum(0.0, -gaze_y_avg) + 0.045 * np.maximum(0.0, gaze_y_avg)
        )
        eyelid_gaze_coupling = SecondOrderFilter(f=6.5, zeta=0.95, r=0.0).process_array(
            eyelid_gaze_coupling, dt=dt
        )

        # 句首重音/发声瞬间极柔和神态微亮（消除眼皮纹丝不动的塑料呆滞感）
        vocal_accent = np.zeros(num_frames, dtype=np.float64)
        if len(analysis.acoustic.rms_norm) >= num_frames:
            rms = np.clip(np.asarray(analysis.acoustic.rms_norm[:num_frames], dtype=np.float64), 0.0, 1.0)
            fast_rms = asymmetric_smooth(rms, dt=dt, attack_s=0.04, release_s=0.18)
            slow_rms = asymmetric_smooth(rms, dt=dt, attack_s=0.25, release_s=0.45)
            vocal_accent = np.clip(fast_rms - slow_rms, 0.0, 1.0) * 0.030

        ceiling_base = float(np.clip(preset.eye_open_ceiling, 0.70, 0.86))
        base_ceiling = (
            ceiling_base
            + 0.018 * (0.4 + 0.6 * rand) * eye_micro
            - squint_from_smile
            + eyelid_gaze_coupling
            + vocal_accent
        )
        if emotion_surprise is not None and len(emotion_surprise) == num_frames:
            base_ceiling = base_ceiling + 0.06 * emotion_surprise
        base_ceiling = np.clip(base_ceiling, 0.45, 0.89)

        # 缓慢随机演变的克制左右眼睑微差（保持自然灵动而非大小眼抽搐）
        if rand > 0.0:
            lr_eye_asym = OrnsteinUhlenbeckProcess(
                tau_s=14.0, sigma=0.024 * rand, seed=s_asym
            ).generate(num_frames, fps=fps)
        else:
            lr_eye_asym = np.zeros(num_frames, dtype=np.float64)

        open_target_l = np.clip(
            (base_ceiling + 0.5 * lr_eye_asym) * (1.0 - 0.95 * voluntary_close),
            0.0,
            0.90,
        )
        open_target_r = np.clip(
            (base_ceiling - 0.5 * lr_eye_asym) * (1.0 - 0.95 * voluntary_close),
            0.0,
            0.90,
        )

        # 与三段式眨眼闭合度融合
        eye_open_left = np.clip(open_target_l * (1.0 - blink_left), 0.0, 0.90)
        eye_open_right = np.clip(open_target_r * (1.0 - blink_right), 0.0, 0.90)

        return EyeOutput(
            eye_open_left=eye_open_left,
            eye_open_right=eye_open_right,
            eye_left_x=eye_left_x,
            eye_left_y=eye_left_y,
            eye_right_x=eye_right_x,
            eye_right_y=eye_right_y,
            blink_records=blink_records,
        )

    def _compute_voluntary_eye_close(
        self,
        analysis: AudioAnalysisResult,
        script: PerformanceScript,
        preset: MotionPreset,
        times: FloatArray,
        dt: float,
        emotion_tender_sad: FloatArray | None,
    ) -> FloatArray:
        """计算唱歌闭眼意图与深情高音半眯眼的连续闭眼权重 [0, 1]。"""
        n = times.shape[0]
        raw_close = np.zeros(n, dtype=np.float64)

        for ges in script.gestures:
            if ges.intent != GestureIntent.EYES_CLOSED_SINGING:
                continue
            mask = (times >= ges.start) & (times <= ges.end)
            if np.any(mask):
                raw_close[mask] = np.maximum(raw_close[mask], 0.92 * float(ges.intensity))

        is_singing = analysis.mode == AudioMode.SINGING or script.mode == AudioMode.SINGING
        if is_singing and preset.singing_eye_close_tendency > 0.05:
            ac = analysis.acoustic
            if len(ac.f0_norm) == n and len(ac.rms_norm) == n:
                f0 = np.asarray(ac.f0_norm, dtype=np.float64)
                rms = np.asarray(ac.rms_norm, dtype=np.float64)
                vib = (
                    np.asarray(ac.vibrato, dtype=np.float64)
                    if len(ac.vibrato) == n
                    else np.zeros(n, dtype=np.float64)
                )
                high_note = np.clip((f0 - 0.72) / 0.28, 0.0, 1.0) * np.clip(
                    (rms - 0.35) / 0.45, 0.0, 1.0
                )
                tender_boost = (
                    0.35 * emotion_tender_sad
                    if emotion_tender_sad is not None and len(emotion_tender_sad) == n
                    else 0.0
                )
                sustained = asymmetric_smooth(
                    high_note * (0.65 + 0.35 * vib) + tender_boost * np.clip(rms, 0.0, 1.0) * 0.45,
                    dt=dt,
                    attack_s=0.32,
                    release_s=0.35,
                )
                auto_close = np.clip(sustained * preset.singing_eye_close_tendency * 0.72, 0.0, 0.78)
                raw_close = np.maximum(raw_close, auto_close)

        return np.clip(
            asymmetric_smooth(raw_close, dt=dt, attack_s=0.20, release_s=0.28),
            0.0,
            1.0,
        )

    def _schedule_blinks(
        self,
        duration: float,
        times: FloatArray,
        dt: float,
        preset: MotionPreset,
        head_speed: FloatArray,
        voluntary_close: FloatArray,
        emotion_arousal: FloatArray | None,
        rng: np.random.Generator,
    ) -> list[BlinkRecord]:
        """生成对数正态间隔眨眼、低频自然连眨及大幅急转头协同眨眼事件表。"""
        n = times.shape[0]
        mean_interval = max(1.2, float(preset.blink_mean_interval_s))
        sigma = self.lognormal_sigma
        mu = math.log(mean_interval) - 0.5 * sigma * sigma

        records: list[BlinkRecord] = []
        first_wait = float(np.clip(rng.lognormal(mu, sigma) * 0.65, 0.55, max(1.4, mean_interval)))
        next_blink_t = first_wait
        last_blink_t = -10.0

        # 仅检测真正大幅快速转头峰值（冷却 1.1s 防连环狂眨）
        head_turn_times: list[float] = []
        last_turn_t = -10.0
        for i in range(1, n - 1):
            spd = float(head_speed[i])
            if (
                spd >= self.head_turn_blink_speed
                and spd >= float(head_speed[i - 1])
                and spd >= float(head_speed[i + 1])
                and (times[i] - last_turn_t) >= 1.10
            ):
                head_turn_times.append(float(times[i]))
                last_turn_t = float(times[i])

        turn_idx = 0
        min_gap_s = 0.85
        double_prob = float(np.clip(preset.double_blink_prob, 0.0, 0.12))

        def _make_record(t_blink: float, is_double: bool, is_head_coupled: bool) -> BlinkRecord:
            # 三段式生理眨眼：快闭 62–76ms + 谷底完全闭合停顿 26–42ms + 柔和睁开 130–165ms
            close_dur = float(rng.uniform(0.062, 0.076))
            dwell_dur = float(rng.uniform(0.026, 0.042))
            open_dur = float(rng.uniform(0.130, 0.165))
            # 双目几乎同步（0–4ms 极微自然感，保证 60fps 同帧开合杜绝大小眼抽搐）
            lr_sign = 1.0 if rng.random() < 0.5 else -1.0
            lr_offset = lr_sign * float(rng.uniform(0.0, 0.004))
            return BlinkRecord(
                time=t_blink,
                close_duration_s=close_dur,
                dwell_duration_s=dwell_dur,
                open_duration_s=open_dur,
                is_double=is_double,
                is_head_coupled=is_head_coupled,
                lr_offset_s=lr_offset,
            )

        while next_blink_t < duration - 0.18 or turn_idx < len(head_turn_times):
            has_turn = turn_idx < len(head_turn_times)
            turn_t = head_turn_times[turn_idx] if has_turn else float("inf")

            if has_turn and turn_t < next_blink_t and turn_t < duration - 0.18:
                turn_idx += 1
                f_idx = min(n - 1, max(0, int(round(turn_t / dt))))
                if (turn_t - last_blink_t) >= min_gap_s and voluntary_close[f_idx] < 0.55:
                    records.append(_make_record(turn_t, is_double=False, is_head_coupled=True))
                    last_blink_t = turn_t
                    interval = float(np.clip(rng.lognormal(mu, sigma), 0.95, 11.5))
                    next_blink_t = turn_t + interval
                continue

            if next_blink_t >= duration - 0.18:
                break

            t_cur = next_blink_t
            f_idx = min(n - 1, max(0, int(round(t_cur / dt))))

            if voluntary_close[f_idx] < 0.65 and (t_cur - last_blink_t) >= min_gap_s:
                records.append(_make_record(t_cur, is_double=False, is_head_coupled=False))
                last_blink_t = t_cur

                # ~8% 概率自然连眨（间隔 0.32–0.42s，节奏舒缓不抽搐）
                if rng.random() < double_prob:
                    t_second = t_cur + float(rng.uniform(0.32, 0.42))
                    if t_second < duration - 0.22:
                        f2 = min(n - 1, max(0, int(round(t_second / dt))))
                        if voluntary_close[f2] < 0.65:
                            records.append(_make_record(t_second, is_double=True, is_head_coupled=False))
                            last_blink_t = t_second

            interval = float(np.clip(rng.lognormal(mu, sigma), 0.95, 11.5))
            if emotion_arousal is not None and len(emotion_arousal) == n:
                arousal = float(emotion_arousal[f_idx])
                rate_mod = 1.0 + 0.16 * (arousal - 0.5)
                interval = interval / max(0.80, min(1.22, rate_mod))

            next_blink_t = last_blink_t + interval

        return records

    def _render_blink_curves(
        self,
        times: FloatArray,
        blink_records: list[BlinkRecord],
        rng: np.random.Generator,
    ) -> tuple[FloatArray, FloatArray]:
        """渲染双目同步三段式生理眨眼闭合度曲线（平滑闭 + 谷底完全闭合停顿 + 柔和弹开）。"""
        n = times.shape[0]
        blink_l = np.zeros(n, dtype=np.float64)
        blink_r = np.zeros(n, dtype=np.float64)
        if not blink_records:
            return blink_l, blink_r

        dt = float(times[1] - times[0]) if n > 1 else 1.0 / 60.0
        exp_k = 3.4
        exp_norm = 1.0 - math.exp(-exp_k)

        for rec in blink_records:
            # 主眨眼实打实闭严（0.992~1.0），连眨第二下略轻柔（0.94~0.98）；左右幅值差收紧至 ±0.008
            base_amp = float(rng.uniform(0.94, 0.98) if rec.is_double else rng.uniform(0.992, 1.00))
            amp_diff = float(rng.uniform(-0.008, 0.008))
            amp_l = min(1.0, max(0.90, base_amp + amp_diff * 0.5))
            amp_r = min(1.0, max(0.90, base_amp - amp_diff * 0.5))

            t_l = rec.time
            t_r = rec.time + rec.lr_offset_s
            c_dur = rec.close_duration_s
            d_dur = rec.dwell_duration_s
            o_dur = rec.open_duration_s
            cd_end = c_dur + d_dur
            total_dur = cd_end + o_dur

            for target_arr, t_start, amp in ((blink_l, t_l, amp_l), (blink_r, t_r, amp_r)):
                i0 = max(0, int(math.floor(t_start / dt)))
                i1 = min(n, int(math.ceil((t_start + total_dur) / dt)) + 1)
                if i1 <= i0:
                    continue
                rel = times[i0:i1] - t_start
                curve = np.zeros_like(rel)

                # 第 1 段：快速平滑闭合相（余弦缓入缓出 0.5*(1 - cos(pi*u))）
                closing = (rel >= 0.0) & (rel < c_dur)
                if np.any(closing):
                    u = rel[closing] / c_dur
                    curve[closing] = 0.5 * (1.0 - np.cos(math.pi * u)) * amp

                # 第 2 段：谷底完全闭合停顿相（Bottom Dwell，约 2 帧保持闭严防被 VTS 吞成抽搐）
                dwelling = (rel >= c_dur) & (rel < cd_end)
                if np.any(dwelling):
                    curve[dwelling] = amp

                # 第 3 段：柔和弹性睁开相（平滑指数缓出回弹）
                opening = (rel >= cd_end) & (rel <= total_dur)
                if np.any(opening):
                    v = (rel[opening] - cd_end) / o_dur
                    # 结合轻微余弦起步避免停顿出口折角，随后指数缓出柔顺回位
                    smooth_v = 0.25 * (0.5 * (1.0 - np.cos(math.pi * v))) + 0.75 * (
                        (1.0 - np.exp(-exp_k * v)) / exp_norm
                    )
                    curve[opening] = (1.0 - smooth_v) * amp

                target_arr[i0:i1] = np.maximum(target_arr[i0:i1], curve)

        return np.clip(blink_l, 0.0, 1.0), np.clip(blink_r, 0.0, 1.0)

    def _synthesize_gaze_and_vor(
        self,
        analysis: AudioAnalysisResult,
        script: PerformanceScript,
        preset: MotionPreset,
        head_x: FloatArray,
        head_y: FloatArray,
        voluntary_close: FloatArray,
        times: FloatArray,
        dt: float,
        rng: np.random.Generator,
        seed: int,
        tremor_seed: int = 809,
        spontaneous_gaze_x: FloatArray | None = None,
        spontaneous_gaze_y: FloatArray | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """融合强镜头聚焦 GazeEvent、克制微扫视、低幅漂移与强化 VOR 镜头锁定。"""
        n = times.shape[0]
        duration = n * dt

        # 1. 目标视线序列（收敛偏角在自然注视区 ±0.26 内，绝不翻白眼）
        raw_gx = np.zeros(n, dtype=np.float64)
        raw_gy = np.zeros(n, dtype=np.float64)
        camera_focus = np.ones(n, dtype=np.float64)

        for idx, ges in enumerate(script.gestures):
            if ges.intent != GestureIntent.LOOK_AWAY_THINK:
                continue
            mask = (times >= ges.start) & (times <= ges.end)
            if np.any(mask):
                dir_x = float(ges.direction) if abs(ges.direction) > 0.1 else (1.0 if idx % 2 == 0 else -1.0)
                raw_gx[mask] = 0.20 * dir_x * float(ges.intensity)
                raw_gy[mask] = 0.14 * float(ges.intensity)
                camera_focus[mask] = np.clip(1.0 - 0.55 * float(ges.intensity), 0.40, 1.0)

        for ev in sorted(script.gaze, key=lambda e: e.start):
            tx, ty = _GAZE_TARGET_COORDS.get(ev.target, (0.0, 0.0))
            strength = float(ev.strength)
            mask = (times >= ev.start) & (times <= ev.end)
            if np.any(mask):
                raw_gx[mask] = tx * strength
                raw_gy[mask] = ty * strength
                if ev.target == GazeTarget.CAMERA:
                    camera_focus[mask] = 1.0
                else:
                    camera_focus[mask] = np.clip(1.0 - 0.55 * strength, 0.40, 1.0)

        # 2. 克制聚焦微扫视（72% 回归中心 ±0.015，其余 ±0.020~0.045，间隔 1.4–3.4s 绝不乱跳）
        micro_x = np.zeros(n, dtype=np.float64)
        micro_y = np.zeros(n, dtype=np.float64)
        gaze_act = float(preset.gaze_activity)
        if gaze_act > 0.02:
            act_scale = min(1.05, max(0.35, gaze_act))
            t_ms = float(rng.uniform(0.8, 1.8))
            saccade_points: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
            while t_ms < duration:
                if rng.random() < 0.72:
                    cur_mx = float(rng.uniform(-0.015, 0.015)) * act_scale
                    cur_my = float(rng.uniform(-0.012, 0.012)) * act_scale
                else:
                    sx = 1.0 if rng.random() < 0.5 else -1.0
                    sy = 1.0 if rng.random() < 0.5 else -1.0
                    cur_mx = sx * float(rng.uniform(0.020, 0.045)) * act_scale
                    cur_my = sy * float(rng.uniform(0.015, 0.032)) * act_scale
                saccade_points.append((t_ms, cur_mx, cur_my))
                t_ms += float(rng.uniform(1.4, 3.4)) / max(0.65, min(1.25, gaze_act))

            for idx, (t_start, mx, my) in enumerate(saccade_points):
                t_end = saccade_points[idx + 1][0] if idx + 1 < len(saccade_points) else duration + dt
                i0 = max(0, int(math.floor(t_start / dt)))
                i1 = min(n, int(math.ceil(t_end / dt)))
                if i1 > i0:
                    micro_x[i0:i1] = mx
                    micro_y[i0:i1] = my

        # 3. 弹道快速扫视滤波（~45ms 平滑到达焦点）
        saccade_freq = 0.50 / max(0.025, self.saccade_duration_s)
        target_x = raw_gx + micro_x
        target_y = raw_gy + micro_y
        if spontaneous_gaze_x is not None and len(spontaneous_gaze_x) == n:
            target_x = target_x + spontaneous_gaze_x
        if spontaneous_gaze_y is not None and len(spontaneous_gaze_y) == n:
            target_y = target_y + spontaneous_gaze_y
        gaze_x = SecondOrderFilter(f=saccade_freq, zeta=0.96, r=0.10).process_array(target_x, dt=dt)
        gaze_y = SecondOrderFilter(f=saccade_freq, zeta=0.96, r=0.10).process_array(target_y, dt=dt)

        # 4. 大幅收敛（约 60%）的凝视微漂移与 <3Hz 1/f 生理微震颤，确保视线稳稳有焦点
        rand = float(np.clip(preset.randomness, 0.0, 1.0))
        drift_x = PerlinNoise1D(seed + 761).fbm(times, base_freq=0.18, octaves=2) * 0.016 * gaze_act
        drift_y = PerlinNoise1D(seed + 787).fbm(times, base_freq=0.16, octaves=2) * 0.013 * gaze_act
        if rand > 0.0:
            fps_val = 1.0 / dt
            tx = PinkNoise1F(cutoff_hz=2.4, seed=tremor_seed).generate(n, fps=fps_val) * 0.010 * rand
            ty = PinkNoise1F(cutoff_hz=2.4, seed=tremor_seed + 19).generate(n, fps=fps_val) * 0.008 * rand
            drift_x = drift_x + tx
            drift_y = drift_y + ty

        # 5. 强化 VOR 前庭眼动反射反向镜头锁定
        is_singing = analysis.mode == AudioMode.SINGING or script.mode == AudioMode.SINGING
        mode_vor_scale = 0.94 if is_singing else 1.08
        vor_gain = np.clip(preset.vor_gain * mode_vor_scale, 0.25, 0.94)
        vor_weight = vor_gain * camera_focus * (1.0 - 0.72 * voluntary_close)

        vor_x = -vor_weight * head_x
        vor_y = -vor_weight * 0.86 * head_y

        combined_x = gaze_x + drift_x + vor_x
        combined_y = gaze_y + drift_y + vor_y

        # 双目极紧密汇聚（0.004 微差，保证双目聚焦同一点不显涣散）
        vergence = PerlinNoise1D(seed + 811).fbm(times, base_freq=0.15, octaves=2) * 0.004
        eye_left_x = np.clip(combined_x + vergence, -1.0, 1.0)
        eye_right_x = np.clip(combined_x - vergence, -1.0, 1.0)
        eye_left_y = np.clip(combined_y + 0.002 * vergence, -1.0, 1.0)
        eye_right_y = np.clip(combined_y - 0.002 * vergence, -1.0, 1.0)

        return eye_left_x, eye_left_y, eye_right_x, eye_right_y
