"""生理眨眼与 VOR 前庭眼动反射 + 微扫视引擎。

彻底杜绝“定时机械眨眼”与“死鱼眼”：
- 对数正态非均匀眨眼间隔（均值 ~3.4s），~12% 概率自然连眨（double-blink）；
- 快闭（~75ms，二次缓入）+ 慢睁（~160ms，指数缓出）非对称生理曲线，左右眼带 10–18ms 异步微差；
- 头部快速大幅转向自动触发协同眨眼；笑度升高自动压低睁眼上限（笑眼）；
  唱歌 ``eyes_closed_singing`` 或高音深情段平滑闭眼/半眯眼；
- 基于 ``GazeEvent`` 的 ~45ms 快速扫视 + 凝视微漂移 + 反向 VOR 补偿（演说强交流 / 唱歌适度沉浸）。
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

# 视线焦点方位映射表：(eye_x, eye_y) 归一化目标坐标
_GAZE_TARGET_COORDS: dict[GazeTarget, tuple[float, float]] = {
    GazeTarget.CAMERA: (0.0, 0.0),
    GazeTarget.UP_LEFT: (-0.58, 0.48),
    GazeTarget.UP_RIGHT: (0.58, 0.48),
    GazeTarget.DOWN_LYRICS: (0.0, -0.52),
    GazeTarget.LEFT: (-0.68, 0.0),
    GazeTarget.RIGHT: (0.68, 0.0),
}


@dataclass(frozen=True)
class BlinkRecord:
    """单次生理眨眼记录（便于统计检验与调试可视化）。"""

    time: float
    close_duration_s: float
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
    """生理眨眼与 VOR 眼神微扫视合成引擎。"""

    def __init__(
        self,
        lognormal_sigma: float = 0.46,
        saccade_duration_s: float = 0.045,
        head_turn_blink_speed: float = 1.35,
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

        # 1. 计算头部瞬时角速度（用于检测大幅快速转头触发协同眨眼）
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

        # 3. 调度对数正态非均匀眨眼 + 连眨 + 大幅转头协同眨眼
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

        # 4. 渲染左右眼非对称生理眨眼曲线（快闭 ~75ms 二次缓入 + 慢睁 ~160ms 指数缓出）
        blink_left, blink_right = self._render_blink_curves(
            times=times,
            blink_records=blink_records,
            rng=rng,
        )

        # 5. 计算睁眼上限：以 preset.eye_open_ceiling 为自然放松基准（0.74–0.84），
        #    笑眼压低 + 惊讶仅轻柔微亮（+0.06）+ 极柔和微波动（±0.02），严格硬顶 <= 0.90 杜绝瞪眼
        eye_micro = PerlinNoise1D(s_micro).fbm(times, base_freq=0.32, octaves=2)
        smile_excess = np.clip((mouth_smile - 0.50) * 2.0, 0.0, 1.0)
        squint_from_smile = preset.smile_eye_squint * smile_excess

        ceiling_base = float(np.clip(preset.eye_open_ceiling, 0.70, 0.86))
        base_ceiling = ceiling_base + 0.02 * (0.4 + 0.6 * rand) * eye_micro - squint_from_smile
        if emotion_surprise is not None and len(emotion_surprise) == num_frames:
            base_ceiling = base_ceiling + 0.06 * emotion_surprise
        base_ceiling = np.clip(base_ceiling, 0.48, 0.89)

        # 缓慢随机演变的左右眼睑微差（randomness=0 时趋于对称，随 randomness 柔和增强）
        if rand > 0.0:
            lr_eye_asym = OrnsteinUhlenbeckProcess(
                tau_s=13.0, sigma=0.032 * rand, seed=s_asym
            ).generate(num_frames, fps=fps)
        else:
            lr_eye_asym = np.zeros(num_frames, dtype=np.float64)

        # 叠加唱歌闭眼/深情半眯眼，并严格限制双目睁眼上限绝不超过 0.90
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

        # 与眨眼闭合深度融合（眨眼乘性压低当前睁眼值）
        eye_open_left = np.clip(open_target_l * (1.0 - blink_left), 0.0, 0.90)
        eye_open_right = np.clip(open_target_r * (1.0 - blink_right), 0.0, 0.90)

        # 6. 生成视线轨迹：GazeEvent 快速扫视（~45ms）+ 微扫视 + 凝视漂移 + 1/f 微震颤 + 反向 VOR 补偿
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

        # 来自剧本的显式闭眼歌唱意图
        for ges in script.gestures:
            if ges.intent != GestureIntent.EYES_CLOSED_SINGING:
                continue
            mask = (times >= ges.start) & (times <= ges.end)
            if np.any(mask):
                raw_close[mask] = np.maximum(raw_close[mask], 0.92 * float(ges.intensity))

        # 唱歌模式下高音深情长音段自然柔和半眯眼/闭眼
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
                # 仅在持续高音/颤音时温柔闭目或半眯
                sustained = asymmetric_smooth(
                    high_note * (0.65 + 0.35 * vib) + tender_boost * np.clip(rms, 0.0, 1.0) * 0.45,
                    dt=dt,
                    attack_s=0.32,
                    release_s=0.35,
                )
                auto_close = np.clip(sustained * preset.singing_eye_close_tendency * 0.72, 0.0, 0.78)
                raw_close = np.maximum(raw_close, auto_close)

        # 平滑过渡：闭眼 0.20s，舒缓睁开 0.28s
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
        """生成对数正态间隔眨眼、自然连眨及头部大幅快速转向协同眨眼事件表。"""
        n = times.shape[0]
        mean_interval = max(1.0, float(preset.blink_mean_interval_s))
        sigma = self.lognormal_sigma
        mu = math.log(mean_interval) - 0.5 * sigma * sigma

        records: list[BlinkRecord] = []
        # 首次眨眼在 0.6s ~ mean_interval * 0.85 之间自然发生
        first_wait = float(np.clip(rng.lognormal(mu, sigma) * 0.65, 0.45, max(1.2, mean_interval)))
        next_blink_t = first_wait
        last_blink_t = -10.0

        # 预先找出头部快速大幅转向峰值候选时刻（冷却 0.7s）
        head_turn_times: list[float] = []
        last_turn_t = -10.0
        for i in range(1, n - 1):
            spd = float(head_speed[i])
            if (
                spd >= self.head_turn_blink_speed
                and spd >= float(head_speed[i - 1])
                and spd >= float(head_speed[i + 1])
                and (times[i] - last_turn_t) >= 0.75
            ):
                head_turn_times.append(float(times[i]))
                last_turn_t = float(times[i])

        turn_idx = 0
        min_gap_s = 0.48

        def _make_record(t_blink: float, is_double: bool, is_head_coupled: bool) -> BlinkRecord:
            # 快闭 ~75ms（68-84ms），慢睁 ~160ms（142-186ms）
            close_dur = float(rng.uniform(0.068, 0.084))
            open_dur = float(rng.uniform(0.145, 0.185))
            # 左右眼 10–22ms 动态微异步（随 randomness 扩展至最高 22ms，方向自然演变）
            rand = float(np.clip(preset.randomness, 0.0, 1.0))
            max_async = 0.014 + 0.008 * rand  # randomness=0 -> 10-14ms; 0.5 -> 10-18ms; 1.0 -> 10-22ms
            lr_sign = 1.0 if rng.random() < 0.5 else -1.0
            lr_offset = lr_sign * float(rng.uniform(0.010, max_async))
            return BlinkRecord(
                time=t_blink,
                close_duration_s=close_dur,
                open_duration_s=open_dur,
                is_double=is_double,
                is_head_coupled=is_head_coupled,
                lr_offset_s=lr_offset,
            )

        while next_blink_t < duration - 0.12 or turn_idx < len(head_turn_times):
            # 判断下一个到来的是自然对数正态眨眼，还是头部快速转向协同眨眼
            has_turn = turn_idx < len(head_turn_times)
            turn_t = head_turn_times[turn_idx] if has_turn else float("inf")

            if has_turn and turn_t < next_blink_t and turn_t < duration - 0.12:
                turn_idx += 1
                f_idx = min(n - 1, max(0, int(round(turn_t / dt))))
                # 头部快速转头且距上次眨眼足够久、且当前未主动闭眼时，高概率触发协同眨眼
                if (turn_t - last_blink_t) >= min_gap_s and voluntary_close[f_idx] < 0.55:
                    records.append(_make_record(turn_t, is_double=False, is_head_coupled=True))
                    last_blink_t = turn_t
                    # 协同眨眼后顺延下一次自然眨眼间隔
                    interval = float(np.clip(rng.lognormal(mu, sigma), 0.70, 11.5))
                    next_blink_t = turn_t + interval
                continue

            if next_blink_t >= duration - 0.12:
                break

            t_cur = next_blink_t
            f_idx = min(n - 1, max(0, int(round(t_cur / dt))))

            # 若当前处于主动深度闭眼段则跳过此次自然眨眼
            if voluntary_close[f_idx] < 0.65 and (t_cur - last_blink_t) >= min_gap_s:
                records.append(_make_record(t_cur, is_double=False, is_head_coupled=False))
                last_blink_t = t_cur

                # ~12% 概率自然连眨（double-blink），间隔 0.23–0.32s
                if rng.random() < preset.double_blink_prob:
                    t_second = t_cur + float(rng.uniform(0.23, 0.32))
                    if t_second < duration - 0.15:
                        f2 = min(n - 1, max(0, int(round(t_second / dt))))
                        if voluntary_close[f2] < 0.65:
                            records.append(_make_record(t_second, is_double=True, is_head_coupled=False))
                            last_blink_t = t_second

            # 采样下一次对数正态眨眼间隔，并受当前情绪唤醒度轻度调节
            interval = float(np.clip(rng.lognormal(mu, sigma), 0.70, 11.5))
            if emotion_arousal is not None and len(emotion_arousal) == n:
                arousal = float(emotion_arousal[f_idx])
                # 紧张/高唤醒略微加快眨眼（最多缩短 18%），沉静/专注略微放慢
                rate_mod = 1.0 + 0.18 * (arousal - 0.5)
                interval = interval / max(0.78, min(1.25, rate_mod))

            next_blink_t = last_blink_t + interval

        return records

    def _render_blink_curves(
        self,
        times: FloatArray,
        blink_records: list[BlinkRecord],
        rng: np.random.Generator,
    ) -> tuple[FloatArray, FloatArray]:
        """渲染左右眼非对称眨眼闭合度曲线（0=睁开，1=完全闭合）。"""
        n = times.shape[0]
        blink_l = np.zeros(n, dtype=np.float64)
        blink_r = np.zeros(n, dtype=np.float64)
        if not blink_records:
            return blink_l, blink_r

        dt = float(times[1] - times[0]) if n > 1 else 1.0 / 60.0
        exp_k = 3.8
        exp_norm = 1.0 - math.exp(-exp_k)

        for rec in blink_records:
            # 连眨第二下略柔和（90%~96% 闭合），主眨眼 97%~100% 闭合
            base_amp = float(rng.uniform(0.88, 0.96) if rec.is_double else rng.uniform(0.97, 1.00))
            amp_diff = float(rng.uniform(-0.025, 0.025))
            amp_l = min(1.0, max(0.82, base_amp + amp_diff * 0.5))
            amp_r = min(1.0, max(0.82, base_amp - amp_diff * 0.5))

            t_l = rec.time
            t_r = rec.time + rec.lr_offset_s
            c_dur = rec.close_duration_s
            o_dur = rec.open_duration_s
            total_dur = c_dur + o_dur

            for target_arr, t_start, amp in ((blink_l, t_l, amp_l), (blink_r, t_r, amp_r)):
                i0 = max(0, int(math.floor(t_start / dt)))
                i1 = min(n, int(math.ceil((t_start + total_dur) / dt)) + 1)
                if i1 <= i0:
                    continue
                rel = times[i0:i1] - t_start
                curve = np.zeros_like(rel)

                # 闭眼相：二次缓入（u^2，快速有力闭合）
                closing = (rel >= 0.0) & (rel < c_dur)
                if np.any(closing):
                    u = rel[closing] / c_dur
                    curve[closing] = (u * u) * amp

                # 睁眼相：指数缓出（1 - (1 - exp(-k*v)) / (1 - exp(-k))，柔缓回弹）
                opening = (rel >= c_dur) & (rel <= total_dur)
                if np.any(opening):
                    v = (rel[opening] - c_dur) / o_dur
                    open_progress = (1.0 - np.exp(-exp_k * v)) / exp_norm
                    curve[opening] = (1.0 - open_progress) * amp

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
        """融合 GazeEvent 快速扫视（~45ms）、微扫视、凝视漂移与 VOR 反向补偿。"""
        n = times.shape[0]
        duration = n * dt

        # 1. 目标视线序列（来自 GazeEvent 与 LOOK_AWAY_THINK 意图）
        raw_gx = np.zeros(n, dtype=np.float64)
        raw_gy = np.zeros(n, dtype=np.float64)
        camera_focus = np.ones(n, dtype=np.float64)

        # 思考移开视线意图（较低优先级，可被显式 GazeEvent 覆盖）
        for idx, ges in enumerate(script.gestures):
            if ges.intent != GestureIntent.LOOK_AWAY_THINK:
                continue
            mask = (times >= ges.start) & (times <= ges.end)
            if np.any(mask):
                dir_x = float(ges.direction) if abs(ges.direction) > 0.1 else (1.0 if idx % 2 == 0 else -1.0)
                raw_gx[mask] = 0.48 * dir_x * float(ges.intensity)
                raw_gy[mask] = 0.36 * float(ges.intensity)
                camera_focus[mask] = 1.0 - 0.65 * float(ges.intensity)

        # 显式 GazeEvent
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
                    camera_focus[mask] = np.clip(1.0 - 0.70 * strength, 0.25, 1.0)

        # 2. 生成快速生理微扫视（Micro-saccades）阶跃序列
        micro_x = np.zeros(n, dtype=np.float64)
        micro_y = np.zeros(n, dtype=np.float64)
        gaze_act = float(preset.gaze_activity)
        if gaze_act > 0.02:
            t_ms = float(rng.uniform(0.35, 1.15))
            cur_mx = 0.0
            cur_my = 0.0
            saccade_points: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
            while t_ms < duration:
                # 多数时间围绕注视点小幅微跳，偶尔回归中心保持自然眼神接触
                if rng.random() < 0.38:
                    cur_mx = float(rng.uniform(-0.025, 0.025)) * gaze_act
                    cur_my = float(rng.uniform(-0.020, 0.020)) * gaze_act
                else:
                    cur_mx = float(rng.uniform(-0.11, 0.11)) * gaze_act
                    cur_my = float(rng.uniform(-0.08, 0.08)) * gaze_act
                saccade_points.append((t_ms, cur_mx, cur_my))
                t_ms += float(rng.uniform(0.75, 2.35)) / max(0.45, gaze_act)

            for idx, (t_start, mx, my) in enumerate(saccade_points):
                t_end = saccade_points[idx + 1][0] if idx + 1 < len(saccade_points) else duration + dt
                i0 = max(0, int(math.floor(t_start / dt)))
                i1 = min(n, int(math.ceil(t_end / dt)))
                if i1 > i0:
                    micro_x[i0:i1] = mx
                    micro_y[i0:i1] = my

        # 3. 弹道快速扫视滤波（~45ms 到达目标，自然频率 ~11Hz 临界阻尼）
        saccade_freq = 0.50 / max(0.025, self.saccade_duration_s)  # ~11.1Hz -> ~45ms 90% 上升时间
        target_x = raw_gx + micro_x
        target_y = raw_gy + micro_y
        if spontaneous_gaze_x is not None and len(spontaneous_gaze_x) == n:
            target_x = target_x + spontaneous_gaze_x
        if spontaneous_gaze_y is not None and len(spontaneous_gaze_y) == n:
            target_y = target_y + spontaneous_gaze_y
        gaze_x = SecondOrderFilter(f=saccade_freq, zeta=0.96, r=0.10).process_array(target_x, dt=dt)
        gaze_y = SecondOrderFilter(f=saccade_freq, zeta=0.96, r=0.10).process_array(target_y, dt=dt)

        # 4. 凝视有机微漂移 + 低通 <3Hz 1/f 生理眼动微震颤（消除锁定死线，严禁高频毛刺）
        rand = float(np.clip(preset.randomness, 0.0, 1.0))
        drift_x = PerlinNoise1D(seed + 761).fbm(times, base_freq=0.22, octaves=2) * 0.045 * gaze_act
        drift_y = PerlinNoise1D(seed + 787).fbm(times, base_freq=0.19, octaves=2) * 0.035 * gaze_act
        if rand > 0.0:
            fps_val = 1.0 / dt
            tx = PinkNoise1F(cutoff_hz=2.5, seed=tremor_seed).generate(n, fps=fps_val) * 0.028 * rand
            ty = PinkNoise1F(cutoff_hz=2.5, seed=tremor_seed + 19).generate(n, fps=fps_val) * 0.022 * rand
            drift_x = drift_x + tx
            drift_y = drift_y + ty

        # 5. VOR 前庭眼动反射反向补偿
        # 头部向右转 (head_x > 0) -> 眼球向左补偿 (vor_x < 0)，保持与观众眼神交流
        # 头部向上仰 (head_y > 0) -> 眼球向下补偿 (vor_y < 0)
        is_singing = analysis.mode == AudioMode.SINGING or script.mode == AudioMode.SINGING
        mode_vor_scale = 0.88 if is_singing else 1.05
        vor_gain = np.clip(preset.vor_gain * mode_vor_scale, 0.15, 0.92)
        # 闭眼或主动移开视线时适度减弱 VOR
        vor_weight = vor_gain * camera_focus * (1.0 - 0.75 * voluntary_close)

        vor_x = -vor_weight * head_x
        vor_y = -vor_weight * 0.85 * head_y

        combined_x = gaze_x + drift_x + vor_x
        combined_y = gaze_y + drift_y + vor_y

        # 极微弱双眼有机视差（不产生斗鸡眼，同时消除机械完全同步）
        vergence = PerlinNoise1D(seed + 811).fbm(times, base_freq=0.15, octaves=2) * 0.012
        eye_left_x = np.clip(combined_x + vergence, -1.0, 1.0)
        eye_right_x = np.clip(combined_x - vergence, -1.0, 1.0)
        eye_left_y = np.clip(combined_y + 0.006 * vergence, -1.0, 1.0)
        eye_right_y = np.clip(combined_y - 0.006 * vergence, -1.0, 1.0)

        return eye_left_x, eye_left_y, eye_right_x, eye_right_y
