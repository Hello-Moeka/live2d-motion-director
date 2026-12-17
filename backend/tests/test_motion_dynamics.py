"""测试生物力学动力学基元：SecondOrderFilter、PerlinNoise1D、BreathOscillator 与辅助函数。"""

from __future__ import annotations

import numpy as np
import pytest

from live2d_director.motion.dynamics import (
    BreathOscillator,
    MarkovDirectionChain,
    OrnsteinUhlenbeckProcess,
    PerlinNoise1D,
    PinkNoise1F,
    SecondOrderFilter,
    asymmetric_smooth,
    fractional_delay,
)


class TestSecondOrderFilter:
    def test_underdamped_step_overshoot_and_settle(self) -> None:
        """欠阻尼二阶系统（zeta < 1）阶跃响应应呈现自然过冲并精确收敛至目标值。"""
        flt = SecondOrderFilter(f=2.2, zeta=0.45, r=0.0, x0=0.0)
        xs = np.ones(240, dtype=np.float64)
        ys = flt.process_array(xs, dt=1.0 / 60.0, reset_to_first=False)

        assert np.all(np.isfinite(ys))
        # 欠阻尼必有明显自然过冲（zeta=0.45 理论峰值约 1.20）
        assert float(np.max(ys)) > 1.10
        assert float(np.max(ys)) < 1.35
        # 4 秒后应收敛到 1.0
        assert abs(float(ys[-1]) - 1.0) < 0.01

    def test_overdamped_step_no_overshoot(self) -> None:
        """过阻尼二阶系统（zeta >= 1, r = 0）阶跃响应应平滑无过冲。"""
        flt = SecondOrderFilter(f=2.0, zeta=1.25, r=0.0, x0=0.0)
        xs = np.ones(240, dtype=np.float64)
        ys = flt.process_array(xs, dt=1.0 / 60.0, reset_to_first=False)

        assert float(np.max(ys)) <= 1.002
        assert abs(float(ys[-1]) - 1.0) < 0.01

    def test_negative_r_produces_anticipation_dip(self) -> None:
        """负初始响应系数（r < 0）在向上阶跃瞬间应先产生短暂反向蓄力（anticipation）。"""
        flt = SecondOrderFilter(f=2.0, zeta=0.8, r=-1.2, x0=0.0)
        xs = np.ones(120, dtype=np.float64)
        ys = flt.process_array(xs, dt=1.0 / 60.0, reset_to_first=False)

        assert float(np.min(ys[:15])) < -0.02
        assert abs(float(ys[-1]) - 1.0) < 0.02

    @pytest.mark.parametrize(
        ("f", "zeta", "r"),
        [
            (12.0, 0.25, 0.5),
            (25.0, 0.08, 1.0),
            (50.0, 0.15, 0.0),
            (100.0, 0.01, -0.5),
        ],
    )
    def test_high_frequency_stability_at_60fps(self, f: float, zeta: float, r: float) -> None:
        """极端高频低阻尼参数下，子步迭代与极点保护必须保证 60fps 永不发散。"""
        flt = SecondOrderFilter(f=f, zeta=zeta, r=r, x0=0.0)
        rng = np.random.default_rng(7)
        xs = rng.uniform(-1.0, 1.0, size=600)
        ys = flt.process_array(xs, dt=1.0 / 60.0, reset_to_first=False)

        assert np.all(np.isfinite(ys))
        assert float(np.max(np.abs(ys))) < 25.0

    def test_dynamic_configure_and_validation(self) -> None:
        flt = SecondOrderFilter(f=2.0, zeta=0.7, r=0.1, x0=0.0)
        for _ in range(20):
            flt.update(1.0, dt=1.0 / 60.0)
        val_before = flt.value
        flt.configure(f=4.0, zeta=0.9, r=0.0)
        assert flt.value == val_before
        val_after = flt.update(1.0, dt=1.0 / 60.0)
        assert np.isfinite(val_after)

        with pytest.raises(ValueError):
            flt.configure(f=0.0, zeta=0.7, r=0.0)
        with pytest.raises(ValueError):
            flt.configure(f=2.0, zeta=-0.1, r=0.0)


class TestPerlinNoise1D:
    def test_deterministic_reproducibility_and_bounds(self) -> None:
        t = np.linspace(0.0, 30.0, 1800, dtype=np.float64)
        n1 = PerlinNoise1D(seed=123).fbm(t, base_freq=0.25, octaves=3)
        n2 = PerlinNoise1D(seed=123).fbm(t, base_freq=0.25, octaves=3)
        n3 = PerlinNoise1D(seed=456).fbm(t, base_freq=0.25, octaves=3)

        np.testing.assert_array_equal(n1, n2)
        assert not np.allclose(n1, n3)
        assert float(np.min(n1)) >= -1.0
        assert float(np.max(n1)) <= 1.0
        # 平滑性验证：60fps 帧间最大变化量应远小于突变跳变
        assert float(np.max(np.abs(np.diff(n1)))) < 0.08
        # 非静止验证
        assert float(np.std(n1)) > 0.15


class TestBreathOscillator:
    def test_non_uniform_physiological_periods(self) -> None:
        """呼吸振荡器应具备 0.22–0.30Hz 生理节律且周期自然波动（非机械等周期正弦波）。"""
        osc = BreathOscillator(base_freq_hz=0.26, freq_drift_ratio=0.16, seed=77)
        out = osc.generate(num_frames=60 * 60, fps=60.0)

        assert out.breath.shape == (3600,)
        assert float(np.min(out.breath)) >= 0.0
        assert float(np.max(out.breath)) <= 1.0

        # 检测呼吸波峰
        b = out.breath
        peaks = [i for i in range(1, len(b) - 1) if b[i] > b[i - 1] and b[i] >= b[i + 1] and b[i] > 0.55]
        assert len(peaks) >= 10
        intervals_s = np.diff(peaks) / 60.0
        mean_period = float(np.mean(intervals_s))
        # 0.26Hz 对应约 3.85s 周期
        assert 2.8 <= mean_period <= 5.0
        # 非机械等周期：周期标准差 > 0.08s
        assert float(np.std(intervals_s)) > 0.08

    def test_is_breath_triggers_inhale_lift(self) -> None:
        """识别到 is_breath 换气段时应触发吸气上抬脉冲并抬高胸腔深度。"""
        n = 360  # 6s
        is_breath = np.zeros(n, dtype=np.bool_)
        is_breath[150:180] = True  # 2.5s - 3.0s 换气段

        base_out = BreathOscillator(base_freq_hz=0.25, seed=11).generate(n, fps=60.0, is_breath=None)
        cue_out = BreathOscillator(base_freq_hz=0.25, seed=11).generate(n, fps=60.0, is_breath=is_breath)

        assert float(np.max(cue_out.inhale_pulse[150:190])) > 0.65
        assert float(np.max(base_out.inhale_pulse)) == 0.0
        assert float(np.mean(cue_out.breath[160:185])) > float(np.mean(base_out.breath[160:185]))


class TestSignalHelpers:
    def test_fractional_delay_accuracy(self) -> None:
        sig = np.arange(20, dtype=np.float64)
        delayed = fractional_delay(sig, delay_frames=2.5, fill_value=0.0)
        assert delayed[5] == pytest.approx(2.5)
        assert delayed[10] == pytest.approx(7.5)

    def test_asymmetric_smooth_fast_attack_slow_release(self) -> None:
        sig = np.zeros(120, dtype=np.float64)
        sig[20:50] = 1.0
        env = asymmetric_smooth(sig, dt=1.0 / 60.0, attack_s=0.02, release_s=0.15)
        # 上升 3 帧（50ms）即接近 1，下降 3 帧（idx 50..52 = 50ms）仍保留较高余量（~0.72）
        assert env[22] > 0.85
        assert env[52] > 0.68


class TestStochasticPrimitives:
    def test_ornstein_uhlenbeck_mean_reverting_smooth_drift(self) -> None:
        ou = OrnsteinUhlenbeckProcess(tau_s=15.0, sigma=0.14, mu=0.0, seed=42)
        x = ou.generate(num_frames=60 * 60, fps=60.0)
        assert x.shape == (3600,)
        assert np.all(np.isfinite(x))
        # 存在真实的缓慢中轴游走（非死锁 0）且均值回归在 0 附近
        assert float(np.std(x)) > 0.04
        assert abs(float(np.mean(x))) < 0.15
        # 丝滑无锯齿
        assert float(np.max(np.abs(np.diff(x)))) < 0.01

    def test_pink_noise_1f_strictly_band_limited_under_3hz(self) -> None:
        """1/f 生理微震颤必须严格限制在 <3Hz，绝不含 >4Hz 高频抽搐毛刺。"""
        pink = PinkNoise1F(cutoff_hz=2.6, seed=108).generate(num_frames=1800, fps=60.0)
        assert float(np.std(pink)) > 0.20
        freqs = np.fft.rfftfreq(len(pink), d=1.0 / 60.0)
        power = np.abs(np.fft.rfft(pink)) ** 2
        total_power = float(np.sum(power[1:]))
        hf_power = float(np.sum(power[freqs > 4.0]))
        assert hf_power / max(total_power, 1e-12) < 1e-4

    def test_markov_direction_chain_non_mechanical(self) -> None:
        """randomness=0 严格交替；randomness=0.8 允许偶发同侧连偏但不会单边锁死。"""
        det = MarkovDirectionChain(randomness=0.0, seed=7)
        det_seq = [det.next_direction() for _ in range(10)]
        assert det_seq == [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]

        sto = MarkovDirectionChain(randomness=0.85, seed=7)
        signs = [1 if sto.next_direction() > 0 else -1 for _ in range(40)]
        # 至少出现一次连续同侧（打破机械交替）
        same_adj = sum(1 for a, b in zip(signs, signs[1:], strict=False) if a == b)
        assert same_adj >= 2
        # 不应出现连续 4 次及以上同侧锁死
        for i in range(len(signs) - 3):
            assert not (signs[i] == signs[i + 1] == signs[i + 2] == signs[i + 3])
