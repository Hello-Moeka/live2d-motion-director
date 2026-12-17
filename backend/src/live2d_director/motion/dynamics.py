"""生物力学动力学基元：二阶弹簧阻尼滤波器、多倍频 Perlin 噪声与非等周期呼吸振荡器。

所有基元均为纯 NumPy / Python 数值实现，确定性可复现，
并在 60fps 时间步下具备严格的数值稳定性保证。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


class SecondOrderFilter:
    """二阶弹簧阻尼动力学滤波器。

    求解微分方程::

        y + k1 * y' + k2 * y'' = x + k3 * x'

    其中由物理直观参数 ``(f, zeta, r)`` 导出::

        k1 = zeta / (pi * f)
        k2 = 1 / (2 * pi * f)^2
        k3 = (r * zeta) / (2 * pi * f)

    - ``f`` (Hz): 自然频率，控制响应速度与振动节律。
    - ``zeta``: 阻尼比；``< 1`` 欠阻尼（轻微回弹过冲），``= 1`` 临界阻尼，``> 1`` 过阻尼。
    - ``r``: 初始响应系数；``0`` 平滑启动，``> 1`` 抢先加速过冲，``< 0`` 预备反向蓄力（anticipation）。

    内部采用临界步长检测 + 子步迭代与极点保护，保证任意合理参数在 60fps 下绝不发散。
    """

    def __init__(
        self,
        f: float = 2.0,
        zeta: float = 0.75,
        r: float = 0.0,
        x0: float = 0.0,
    ) -> None:
        self._f = 2.0
        self._zeta = 0.75
        self._r = 0.0
        self._k1 = 0.0
        self._k2 = 0.0
        self._k3 = 0.0
        self._t_crit = 0.0
        self.configure(f, zeta, r)

        self._xp = float(x0)
        self._y = float(x0)
        self._yd = 0.0

    @property
    def f(self) -> float:
        return self._f

    @property
    def zeta(self) -> float:
        return self._zeta

    @property
    def r(self) -> float:
        return self._r

    @property
    def k1(self) -> float:
        return self._k1

    @property
    def k2(self) -> float:
        return self._k2

    @property
    def k3(self) -> float:
        return self._k3

    @property
    def value(self) -> float:
        return self._y

    @property
    def velocity(self) -> float:
        return self._yd

    def configure(self, f: float, zeta: float, r: float) -> None:
        """动态更新动力学参数 ``(f, zeta, r)``，保持当前位置与速度连续。"""
        if f <= 0.0:
            raise ValueError(f"自然频率 f 必须大于 0，收到: {f}")
        if zeta < 0.0:
            raise ValueError(f"阻尼比 zeta 不能为负数，收到: {zeta}")

        self._f = float(f)
        self._zeta = float(zeta)
        self._r = float(r)

        pi_f = math.pi * self._f
        two_pi_f = 2.0 * pi_f
        self._k1 = self._zeta / pi_f
        self._k2 = 1.0 / (two_pi_f * two_pi_f)
        self._k3 = (self._r * self._zeta) / two_pi_f
        # 半隐式欧拉稳定性临界步长（保留 0.8 安全裕度）
        self._t_crit = 0.8 * (math.sqrt(4.0 * self._k2 + self._k1 * self._k1) - self._k1)

    def reset(self, x0: float = 0.0) -> None:
        """重置滤波器内部状态至静态值 ``x0``。"""
        val = float(x0)
        self._xp = val
        self._y = val
        self._yd = 0.0

    def update(self, x: float, dt: float, xd: float | None = None) -> float:
        """推进一步二阶动力学响应。

        Args:
            x: 当前目标输入值。
            dt: 时间步长（秒），例如 60fps 下为 ``1/60``。
            xd: 可选的显式输入速度；为 ``None`` 时由前后帧差分估计。

        Returns:
            平滑后的当前输出值 ``y``。
        """
        if dt <= 0.0:
            return self._y

        x_val = float(x)
        x_prev = self._xp
        if xd is None:
            xd_val = (x_val - x_prev) / dt
        else:
            xd_val = float(xd)
        self._xp = x_val

        # 根据临界步长计算子步数，兼顾高频保真与绝不发散
        if self._t_crit > 1e-9 and dt > self._t_crit:
            substeps = min(64, max(1, int(math.ceil(dt / self._t_crit))))
        else:
            substeps = 1

        sub_dt = dt / substeps
        k1 = self._k1
        k2 = self._k2
        k3 = self._k3
        # 极端参数下的兜底极点钳位，杜绝任何 NaN / Inf
        k2_stable = max(k2, sub_dt * sub_dt * 0.5 + sub_dt * k1 * 0.5, sub_dt * k1)
        inv_k2 = 1.0 / k2_stable

        y = self._y
        yd = self._yd

        if substeps == 1:
            y = y + sub_dt * yd
            yd = yd + sub_dt * (x_val + k3 * xd_val - y - k1 * yd) * inv_k2
        else:
            inv_sub = 1.0 / substeps
            dx = x_val - x_prev
            for step in range(1, substeps + 1):
                x_sub = x_prev + dx * (step * inv_sub)
                y = y + sub_dt * yd
                yd = yd + sub_dt * (x_sub + k3 * xd_val - y - k1 * yd) * inv_k2

        self._y = y
        self._yd = yd
        return y

    def process_array(
        self,
        xs: NDArray[np.floating] | list[float],
        dt: float = 1.0 / 60.0,
        reset_to_first: bool = True,
    ) -> FloatArray:
        """批量处理一维时间序列，返回同长度浮点数组。"""
        arr = np.asarray(xs, dtype=np.float64)
        n = arr.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.float64)

        if reset_to_first:
            self.reset(float(arr[0]))

        out = np.empty(n, dtype=np.float64)
        out[0] = self._y

        if self._t_crit > 1e-9 and dt > self._t_crit:
            substeps = min(64, max(1, int(math.ceil(dt / self._t_crit))))
        else:
            substeps = 1

        sub_dt = dt / substeps
        k1 = self._k1
        k2 = self._k2
        k3 = self._k3
        k2_stable = max(k2, sub_dt * sub_dt * 0.5 + sub_dt * k1 * 0.5, sub_dt * k1)
        inv_k2 = 1.0 / k2_stable
        inv_dt = 1.0 / dt

        xp = self._xp
        y = self._y
        yd = self._yd

        if substeps == 1:
            for i in range(1, n):
                x_val = float(arr[i])
                xd_val = (x_val - xp) * inv_dt
                xp = x_val
                y = y + sub_dt * yd
                yd = yd + sub_dt * (x_val + k3 * xd_val - y - k1 * yd) * inv_k2
                out[i] = y
        else:
            inv_sub = 1.0 / substeps
            for i in range(1, n):
                x_val = float(arr[i])
                dx = x_val - xp
                xd_val = dx * inv_dt
                x_prev = xp
                xp = x_val
                for step in range(1, substeps + 1):
                    x_sub = x_prev + dx * (step * inv_sub)
                    y = y + sub_dt * yd
                    yd = yd + sub_dt * (x_sub + k3 * xd_val - y - k1 * yd) * inv_k2
                out[i] = y

        self._xp = xp
        self._y = y
        self._yd = yd
        return out


class PerlinNoise1D:
    """可复现随机种子的 C² 连续多倍频 1D 梯度 Perlin 噪声。

    采用 Ken Perlin 改进五次缓和曲线 ``6t^5 - 15t^4 + 10t^3``，
    一阶与二阶导数在晶格点连续为零，彻底避免折线感与机械周期感。
    """

    def __init__(self, seed: int = 42) -> None:
        self._seed = int(seed)
        rng = np.random.default_rng(self._seed)
        p = rng.permutation(256).astype(np.int32)
        self._perm = np.concatenate([p, p])
        # 连续梯度分布在 [-1, 1] 并避开过小斜率，提供丰富且非重复的波形起伏
        raw_grads = rng.uniform(0.35, 1.0, size=256)
        signs = rng.choice(np.array([-1.0, 1.0]), size=256)
        self._grads = (raw_grads * signs).astype(np.float64)

    @property
    def seed(self) -> int:
        return self._seed

    def _eval_octave(self, xs: FloatArray) -> FloatArray:
        """向量化计算单倍频 1D 梯度噪声，值域严格位于 [-1, 1]。"""
        xi0 = np.floor(xs).astype(np.int64)
        xf = xs - xi0
        i0 = xi0 & 255
        i1 = (i0 + 1) & 255

        g0 = self._grads[self._perm[i0]]
        g1 = self._grads[self._perm[i1]]

        # 五次缓和曲线 u(t) = 6t^5 - 15t^4 + 10t^3
        u = xf * xf * xf * (xf * (xf * 6.0 - 15.0) + 10.0)
        d0 = g0 * xf
        d1 = g1 * (xf - 1.0)
        # 单倍频极值上界为 0.5，乘以 2.0 归一化到 [-1, 1]
        return 2.0 * (d0 + u * (d1 - d0))

    def noise(self, x: float) -> float:
        """计算单点单倍频噪声值（范围 [-1, 1]）。"""
        return float(self._eval_octave(np.array([float(x)], dtype=np.float64))[0])

    def sample(
        self,
        xs: NDArray[np.floating] | list[float],
        octaves: int = 3,
        persistence: float = 0.5,
        lacunarity: float = 2.0,
    ) -> FloatArray:
        """向量化采样多倍频分形布朗运动（fBm）噪声，归一化至 [-1, 1]。"""
        coords = np.asarray(xs, dtype=np.float64)
        if coords.size == 0:
            return np.empty(0, dtype=np.float64)
        if octaves < 1:
            raise ValueError(f"octaves 必须 >= 1，收到: {octaves}")

        total = np.zeros_like(coords, dtype=np.float64)
        amp = 1.0
        freq = 1.0
        norm = 0.0
        for oct_idx in range(octaves):
            # 为每个倍频施加确定性相位错位，消除原点对称相关性
            total += amp * self._eval_octave(coords * freq + oct_idx * 31.73)
            norm += amp
            amp *= persistence
            freq *= lacunarity

        return np.clip(total / norm, -1.0, 1.0)

    def fbm(
        self,
        times: NDArray[np.floating],
        base_freq: float = 0.15,
        octaves: int = 3,
        persistence: float = 0.5,
        lacunarity: float = 2.0,
        phase_offset: float = 0.0,
    ) -> FloatArray:
        """按时间轴（秒）和基频（Hz）生成平滑有机漂移曲线。"""
        t = np.asarray(times, dtype=np.float64)
        return self.sample(
            t * base_freq + phase_offset,
            octaves=octaves,
            persistence=persistence,
            lacunarity=lacunarity,
        )


@dataclass(frozen=True)
class BreathOutput:
    """呼吸振荡器输出结构。"""

    breath: FloatArray
    """归一化胸腔呼吸深度 [0, 1]，用于 SimBreath 与身体微起伏。"""

    inhale_pulse: FloatArray
    """识别到人声换气段时产生的自然吸气上抬脉冲 [0, 1]，用于头部/肩膀微抬。"""


class BreathOscillator:
    """非等周期生理呼吸振荡器。

    特性：
    - 0.22–0.30 Hz 生理基底频率（约 3.3–4.5 秒/周期），附带 Perlin 频率与幅值慢漂移，杜绝机械节拍器感。
    - 非对称吸呼相位：吸气约占 42%（柔和主动上抬），呼气约占 58%（舒缓回落带呼末短暂停顿）。
    - 响应 ``is_breath`` 换气段：自动触发自然吸气上抬脉冲并平滑拉升胸腔深度。
    """

    def __init__(
        self,
        base_freq_hz: float = 0.26,
        freq_drift_ratio: float = 0.14,
        inhale_ratio: float = 0.42,
        seed: int = 101,
    ) -> None:
        self.base_freq_hz = float(np.clip(base_freq_hz, 0.22, 0.30))
        self.freq_drift_ratio = float(np.clip(freq_drift_ratio, 0.0, 0.35))
        self.inhale_ratio = float(np.clip(inhale_ratio, 0.25, 0.60))
        self.seed = int(seed)

    def generate(
        self,
        num_frames: int,
        fps: float = 60.0,
        is_breath: NDArray[np.bool_] | NDArray[np.floating] | None = None,
        energy: NDArray[np.floating] | None = None,
    ) -> BreathOutput:
        """生成 ``num_frames`` 帧自然呼吸曲线与换气脉冲。"""
        if num_frames <= 0:
            empty = np.empty(0, dtype=np.float64)
            return BreathOutput(breath=empty, inhale_pulse=empty.copy())

        dt = 1.0 / fps
        times = np.arange(num_frames, dtype=np.float64) * dt

        freq_noise = PerlinNoise1D(self.seed)
        amp_noise = PerlinNoise1D(self.seed + 17)

        # 瞬时频率随低频噪声自然漂移，高能量段呼吸略微加快（+15% 以内）
        drift = freq_noise.fbm(times, base_freq=0.07, octaves=2, phase_offset=3.1)
        inst_freq = self.base_freq_hz * (1.0 + self.freq_drift_ratio * drift)
        if energy is not None and len(energy) == num_frames:
            e = np.clip(np.asarray(energy, dtype=np.float64), 0.0, 1.0)
            inst_freq = inst_freq * (1.0 + 0.15 * e)
        inst_freq = np.clip(inst_freq, 0.18, 0.42)

        # 初始随机相位（由种子确定）
        rng = np.random.default_rng(self.seed + 31)
        init_phase = float(rng.uniform(0.0, 1.0))

        # 积分得到非等周期相位 u ∈ [0, 1)
        phase = (init_phase + np.cumsum(inst_freq) * dt) % 1.0

        # 非对称吸/呼波形映射
        r = self.inhale_ratio
        inhale_mask = phase < r
        base_wave = np.empty(num_frames, dtype=np.float64)
        base_wave[inhale_mask] = 0.5 - 0.5 * np.cos(math.pi * (phase[inhale_mask] / r))
        exhale_u = (phase[~inhale_mask] - r) / (1.0 - r)
        # 呼气末端略微平缓停顿（指数 1.3）
        base_wave[~inhale_mask] = (0.5 + 0.5 * np.cos(math.pi * exhale_u)) ** 1.3

        # 轻微深度起伏（0.65 ~ 0.90 区间），为换气深吸留出头部余量
        depth_mod = 0.72 + 0.14 * amp_noise.fbm(times, base_freq=0.09, octaves=2, phase_offset=11.4)
        breath = base_wave * depth_mod

        # 处理音频检测到的换气吸气段
        inhale_pulse = np.zeros(num_frames, dtype=np.float64)
        if is_breath is not None and len(is_breath) == num_frames:
            raw_breath = np.asarray(is_breath, dtype=np.float64)
            raw_breath = np.clip(raw_breath, 0.0, 1.0)
            # 快吸（~55ms）自然吐气过渡（~240ms）
            inhale_pulse = asymmetric_smooth(raw_breath, dt=dt, attack_s=0.055, release_s=0.24)
            # 换气段将胸腔深度柔和上拉至接近满吸状态
            breath = np.maximum(breath, 0.25 + 0.75 * inhale_pulse)
            breath = breath + 0.18 * inhale_pulse * (1.0 - breath)

        # 轻微二阶平滑消除任何拼接硬拐点
        smoother = SecondOrderFilter(f=2.8, zeta=0.95, r=0.0, x0=float(breath[0]))
        breath = smoother.process_array(breath, dt=dt, reset_to_first=True)
        breath = np.clip(breath, 0.0, 1.0)
        inhale_pulse = np.clip(inhale_pulse, 0.0, 1.0)

        return BreathOutput(breath=breath, inhale_pulse=inhale_pulse)


def asymmetric_smooth(
    signal: NDArray[np.floating],
    dt: float,
    attack_s: float,
    release_s: float,
) -> FloatArray:
    """非对称一阶 Attack / Release 平滑包络（如快开自然合口型与吸气脉冲）。"""
    arr = np.asarray(signal, dtype=np.float64)
    n = arr.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)

    alpha_a = 1.0 - math.exp(-dt / max(attack_s, 1e-4))
    alpha_r = 1.0 - math.exp(-dt / max(release_s, 1e-4))

    out = np.empty(n, dtype=np.float64)
    cur = float(arr[0])
    out[0] = cur
    for i in range(1, n):
        target = float(arr[i])
        alpha = alpha_a if target >= cur else alpha_r
        cur += alpha * (target - cur)
        out[i] = cur
    return out


def fractional_delay(
    signal: NDArray[np.floating],
    delay_frames: float,
    fill_value: float | None = None,
) -> FloatArray:
    """对一维信号施加精确分数帧延迟（线性插值），用于头身 80–130ms 相位滞后链。"""
    arr = np.asarray(signal, dtype=np.float64)
    n = arr.shape[0]
    if n == 0 or delay_frames <= 0.0:
        return arr.copy()

    fv = float(arr[0]) if fill_value is None else float(fill_value)
    idx = np.arange(n, dtype=np.float64) - float(delay_frames)
    idx_low = np.floor(idx).astype(np.int64)
    frac = idx - idx_low

    padded = np.empty(n + 1, dtype=np.float64)
    padded[0] = fv
    padded[1:] = arr

    lo_p = np.clip(idx_low + 1, 0, n)
    hi_p = np.clip(idx_low + 2, 0, n)
    return padded[lo_p] * (1.0 - frac) + padded[hi_p] * frac


def smoothstep(edge0: float, edge1: float, x: FloatArray) -> FloatArray:
    """标准三次 Hermite smoothstep 过渡函数。"""
    denom = max(edge1 - edge0, 1e-9)
    t = np.clip((x - edge0) / denom, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def derive_child_seeds(master_seed: int, count: int) -> list[int]:
    """从主随机种子确定性派生多个相互统计独立的子种子（支持单 seed 完整复现与换 seed 新 Take）。"""
    seq = np.random.SeedSequence(int(master_seed))
    children = seq.spawn(max(1, int(count)))
    return [int(child.generate_state(1, dtype=np.uint32)[0]) for child in children]


class OrnsteinUhlenbeckProcess:
    """Ornstein-Uhlenbeck（OU）均值回归随机漂移过程。

    求解随机微分方程::

        dx_t = theta * (mu - x_t) dt + sigma dW_t

    用于模拟真人头/肩中轴姿势在数十秒内缓慢偏离几度再无意识回归中轴的自然漂移，
    并在末尾叠加轻度低通平滑确保输出 C¹ 连续无锯齿。
    """

    def __init__(
        self,
        tau_s: float = 18.0,
        sigma: float = 1.0,
        mu: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.tau_s = max(1.0, float(tau_s))
        self.sigma = max(0.0, float(sigma))
        self.mu = float(mu)
        self.seed = int(seed)

    def generate(self, num_frames: int, fps: float = 60.0) -> FloatArray:
        """生成 ``num_frames`` 帧零均值附近慢速回归漂移曲线（典型稳态标准差约 ``sigma``）。"""
        if num_frames <= 0:
            return np.empty(0, dtype=np.float64)
        if self.sigma <= 0.0:
            return np.full(num_frames, self.mu, dtype=np.float64)

        dt = 1.0 / float(fps)
        theta = 1.0 / self.tau_s
        decay = math.exp(-theta * dt)
        # 令稳态方差 Var(x) = sigma^2，则单步创新标准差为 sigma * sqrt(1 - exp(-2*theta*dt))
        step_std = self.sigma * math.sqrt(max(0.0, 1.0 - decay * decay))

        rng = np.random.default_rng(self.seed)
        eps = rng.normal(0.0, step_std, size=num_frames)

        out = np.empty(num_frames, dtype=np.float64)
        # 初始偏移带有温和随机起点，避免每次录制起手都精确锁死在 0.000
        x = self.mu + float(rng.normal(0.0, self.sigma * 0.45))
        out[0] = x
        for i in range(1, num_frames):
            x = self.mu + (x - self.mu) * decay + float(eps[i])
            out[i] = x

        # 低通滤除布朗运动的高频粗糙度，仅保留丝滑的慢速姿势重心漫游
        return SecondOrderFilter(f=0.55, zeta=0.98, r=0.0, x0=float(out[0])).process_array(
            out, dt=dt, reset_to_first=True
        )


class PinkNoise1F:
    """带限低通 1/f 生理微震颤生成器（严格限制在 < 3Hz，杜绝 > 4Hz 高频毛刺抽搐）。

    在频域构造 1/f 粉红谱并通过余弦滚降窗在 [2.0Hz, 2.8Hz] 平滑截断至零，
    确保输出标准差稳定、完全光滑、无任何高频抖动。
    """

    def __init__(
        self,
        cutoff_hz: float = 2.6,
        min_freq_hz: float = 0.15,
        seed: int = 42,
    ) -> None:
        self.cutoff_hz = float(np.clip(cutoff_hz, 0.5, 2.9))
        self.min_freq_hz = max(0.02, float(min_freq_hz))
        self.seed = int(seed)

    def generate(self, num_frames: int, fps: float = 60.0) -> FloatArray:
        """生成 ``num_frames`` 帧单位标准差（约 [-2.5, 2.5] 裁剪至 [-1, 1]）的 <3Hz 1/f 微动序列。"""
        if num_frames <= 0:
            return np.empty(0, dtype=np.float64)
        if num_frames < 8:
            return np.zeros(num_frames, dtype=np.float64)

        rng = np.random.default_rng(self.seed)
        # 为短片段提供最小频域长度以保证低频分辨率，末尾截回 num_frames
        fft_len = max(num_frames, int(fps * 4))
        if fft_len % 2 == 1:
            fft_len += 1

        white = rng.standard_normal(fft_len)
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(fft_len, d=1.0 / float(fps))

        # 构造 1/f 幅度谱（功率谱 1/f -> 幅度谱 1/sqrt(f)，在极低频设平滑拐点）
        amp = np.zeros_like(freqs)
        valid = (freqs >= self.min_freq_hz) & (freqs <= self.cutoff_hz)
        if np.any(valid):
            f_v = freqs[valid]
            # 1/f^(0.65) 偏向柔和平滑的生理微震颤
            base_shape = 1.0 / np.power(f_v, 0.65)
            # 在 [0.75 * cutoff, cutoff] 执行平滑余弦滚降至 0，严格消灭 >3Hz 能量
            roll_start = self.cutoff_hz * 0.72
            roll = np.ones_like(f_v)
            in_roll = f_v > roll_start
            if np.any(in_roll):
                u = (f_v[in_roll] - roll_start) / max(self.cutoff_hz - roll_start, 1e-6)
                roll[in_roll] = 0.5 * (1.0 + np.cos(math.pi * np.clip(u, 0.0, 1.0)))
            amp[valid] = base_shape * roll

        filtered = np.fft.irfft(spec * amp, n=fft_len)[:num_frames]
        filtered = filtered - float(np.mean(filtered))
        std = float(np.std(filtered))
        peak = float(np.max(np.abs(filtered)))
        denom = max(std * 2.4, peak, 1e-9)
        return filtered / denom


class MarkovDirectionChain:
    """带惯性偏置的二态马尔可夫方向转移器（杜绝机械的“左-右-左-右”严格交替）。

    - ``randomness = 0.0`` 时严格左右交替（完全稳健基线）；
    - ``randomness > 0.0`` 时按概率偶发同侧连偏（模拟真人思考/习惯侧倾惯性），同时防止长期卡死在单侧。
    """

    def __init__(self, randomness: float = 0.5, seed: int = 42) -> None:
        self.randomness = float(np.clip(randomness, 0.0, 1.0))
        self._rng = np.random.default_rng(int(seed))
        self._state: float = 1.0 if (self.randomness <= 0.0 or self._rng.random() < 0.5) else -1.0
        self._streak: int = 0

    def next_direction(self, preferred: float = 0.0) -> float:
        """采样下一次动作方向（返回带微幅偏置的浮点值，符号为左右方向）。"""
        if abs(preferred) >= 0.05:
            sign = 1.0 if preferred > 0.0 else -1.0
            self._state = sign
            self._streak = 1
            jitter = 1.0 + float(self._rng.uniform(-0.12, 0.12)) * self.randomness
            return float(np.clip(preferred * jitter, -1.0, 1.0))

        if self.randomness <= 0.0:
            self._state = -self._state
            return self._state

        # 允许偶发同侧延续（streak=1 时延续概率最高 ~0.34*randomness，连偏 2 次后强制回切防单边锁死）
        p_stay = 0.34 * self.randomness if self._streak < 2 else 0.0
        if self._rng.random() >= p_stay:
            self._state = -self._state
            self._streak = 1
        else:
            self._streak += 1

        # 叠加轻微非对称方向强度浮动
        mag = 1.0 + float(self._rng.uniform(-0.18, 0.18)) * self.randomness
        return float(np.clip(self._state * mag, -1.0, 1.0))

