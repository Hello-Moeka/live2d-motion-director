"""开箱即用的仿生表演风格预设与物理调优参数解析。

内置 8 套面向真实 VTube Studio 录屏手感精调的预设（6 套唱歌 + 2 套演说）：

唱歌版本（6 套）：
- ``user_tuned_singing``：精调自然演唱 · 推荐版（实机精调默认滑块组合，九轴舒展、口型清晰、切招从容）
- ``natural_cover_singing``：日常翻唱 · 真人面捕版（最克制自然、留白多、幅值柔和、轻歪头与自然眼神）
- ``idol_fresh_singing``：元气偶像 · 灵动自然版（轻盈俏皮、多乐句语汇切换、小幅弹性点拍与笑眼）
- ``energetic_singing``：元气偶像 · 舞台活力版（保留旧 key 兼容，幅值收敛至舒适区并带完整多语汇切换）
- ``ballad_singing``：抒情慢歌 · 柔缓沉浸版（低频丝滑、高音温柔半闭眼、柔和呼吸起伏）
- ``cool_stage_singing``：酷飒御姐 · 慵懒律动版（略带慵懒酷感眼神上限 0.75、沉稳微晃、克制少笑与侧颜张力）

演说版本（2 套）：
- ``natural_speech``：自然杂谈演说（强 VOR 镜头眼神交流、自然点头与轻松微晃）
- ``passionate_speech``：激情演讲（干脆利落的重音点头、鲜明眉眼情绪张力）
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

# 唱歌多模态乐句动作语汇顺序：
# (gentle_sway, phrase_lean_tilt, accent_micro_nod, stillness_pocket, stage_glance)
SINGING_MOTIF_NAMES: tuple[str, ...] = (
    "gentle_sway",
    "phrase_lean_tilt",
    "accent_micro_nod",
    "stillness_pocket",
    "stage_glance",
)


@dataclass(frozen=True)
class MotionPreset:
    """仿生动作合成引擎的完整物理与风格参数集。"""

    name: str
    display_name: str
    description: str
    recommended_mode: str  # "singing" | "speech"

    # 二阶弹簧阻尼参数 (f_hz, zeta, r)
    head_dynamics: tuple[float, float, float]
    body_dynamics: tuple[float, float, float]
    pos_dynamics: tuple[float, float, float]
    brow_dynamics: tuple[float, float, float]
    mouth_dynamics: tuple[float, float, float]

    # 九轴运动链与头身耦合
    head_body_delay_ms: float
    body_follow_ratio: float
    counter_balance_ratio: float
    head_amplitude: float
    body_amplitude: float
    pos_amplitude: float
    groove_strength: float
    nod_strength: float
    tilt_strength: float
    high_note_lift: float
    vibrato_resonance: float
    idle_drift_strength: float

    # 呼吸参数
    breath_base_freq_hz: float
    breath_depth: float

    # 眨眼与 VOR 眼神参数
    blink_mean_interval_s: float
    double_blink_prob: float
    vor_gain: float
    gaze_activity: float
    smile_eye_squint: float
    singing_eye_close_tendency: float

    # 口型与微表情参数
    lipsync_gain: float
    mouth_smile_base: float
    brow_expressiveness: float
    cheek_puff_gain: float

    # 自然放松睁眼上限基准（0.74–0.84，杜绝 VTS 实机瞪大眼珠子）
    eye_open_ceiling: float = 0.81

    # 唱歌乐句多模态语汇采样权重：
    # (gentle_sway, phrase_lean_tilt, accent_micro_nod, stillness_pocket, stage_glance)
    motif_weights: tuple[float, float, float, float, float] = (0.28, 0.24, 0.18, 0.16, 0.14)

    # 真人面捕随机性与不确定性强度 [0, 1]（由 StyleControls.randomness 注入）
    randomness: float = 0.5

    # 可选的 UI 推荐默认滑块值（如 user_tuned_singing 实机精调组合，供前端点击预设时同步滑块）
    default_controls: dict[str, float] | None = None


PRESETS: dict[str, MotionPreset] = {
    "user_tuned_singing": MotionPreset(
        name="user_tuned_singing",
        display_name="精调自然演唱 · 推荐版",
        description="基于实机录屏手感精调的黄金参数组合，九轴舒展从容、口型咬字清晰、眨眼灵动自然且切招不死板。",
        recommended_mode="singing",
        head_dynamics=(2.25, 0.80, 0.18),
        body_dynamics=(1.22, 0.90, 0.06),
        pos_dynamics=(1.28, 0.92, 0.04),
        brow_dynamics=(3.65, 0.84, 0.14),
        mouth_dynamics=(10.20, 0.84, 0.22),
        head_body_delay_ms=108.0,
        body_follow_ratio=0.46,
        counter_balance_ratio=0.23,
        head_amplitude=0.56,
        body_amplitude=0.54,
        pos_amplitude=0.45,
        groove_strength=0.50,
        nod_strength=0.40,
        tilt_strength=0.66,
        high_note_lift=0.66,
        vibrato_resonance=0.52,
        idle_drift_strength=0.48,
        breath_base_freq_hz=0.26,
        breath_depth=0.75,
        blink_mean_interval_s=3.95,
        double_blink_prob=0.08,
        vor_gain=0.64,
        gaze_activity=0.40,
        smile_eye_squint=0.25,
        singing_eye_close_tendency=0.44,
        lipsync_gain=0.92,
        mouth_smile_base=0.58,
        brow_expressiveness=0.78,
        cheek_puff_gain=0.22,
        eye_open_ceiling=0.82,
        motif_weights=(0.28, 0.24, 0.16, 0.16, 0.16),
        randomness=0.72,
        default_controls={
            "amplitude": 1.00,
            "energy": 0.85,
            "groove": 0.80,
            "blink_rate": 1.20,
            "gaze_activity": 1.05,
            "lipsync_gain": 1.35,
            "smoothing": 0.50,
            "randomness": 0.72,
        },
    ),
    "natural_cover_singing": MotionPreset(
        name="natural_cover_singing",
        display_name="日常翻唱 · 真人面捕版",
        description="最克制真实的真人坐唱面捕感，动静留白充分、幅度柔和、轻歪头倾诉与自然镜头眼神。",
        recommended_mode="singing",
        head_dynamics=(2.05, 0.84, 0.12),
        body_dynamics=(1.12, 0.92, 0.04),
        pos_dynamics=(1.18, 0.94, 0.02),
        brow_dynamics=(3.40, 0.86, 0.10),
        mouth_dynamics=(9.80, 0.86, 0.18),
        head_body_delay_ms=112.0,
        body_follow_ratio=0.44,
        counter_balance_ratio=0.22,
        head_amplitude=0.48,
        body_amplitude=0.46,
        pos_amplitude=0.40,
        groove_strength=0.46,
        nod_strength=0.34,
        tilt_strength=0.62,
        high_note_lift=0.58,
        vibrato_resonance=0.48,
        idle_drift_strength=0.46,
        breath_base_freq_hz=0.25,
        breath_depth=0.72,
        blink_mean_interval_s=3.55,
        double_blink_prob=0.08,
        vor_gain=0.66,
        gaze_activity=0.45,
        smile_eye_squint=0.24,
        singing_eye_close_tendency=0.45,
        lipsync_gain=1.00,
        mouth_smile_base=0.56,
        brow_expressiveness=0.72,
        cheek_puff_gain=0.18,
        eye_open_ceiling=0.81,
        motif_weights=(0.24, 0.28, 0.14, 0.22, 0.12),
    ),
    "idol_fresh_singing": MotionPreset(
        name="idol_fresh_singing",
        display_name="元气偶像 · 灵动自然版",
        description="轻盈俏皮的多乐句语汇切换，小幅弹性点拍、灵动轻歪头与甜美笑眼，告别机械甩头。",
        recommended_mode="singing",
        head_dynamics=(2.75, 0.72, 0.28),
        body_dynamics=(1.42, 0.86, 0.10),
        pos_dynamics=(1.48, 0.90, 0.06),
        brow_dynamics=(4.10, 0.80, 0.18),
        mouth_dynamics=(10.40, 0.84, 0.22),
        head_body_delay_ms=96.0,
        body_follow_ratio=0.48,
        counter_balance_ratio=0.24,
        head_amplitude=0.58,
        body_amplitude=0.55,
        pos_amplitude=0.46,
        groove_strength=0.60,
        nod_strength=0.48,
        tilt_strength=0.72,
        high_note_lift=0.68,
        vibrato_resonance=0.54,
        idle_drift_strength=0.48,
        breath_base_freq_hz=0.27,
        breath_depth=0.74,
        blink_mean_interval_s=3.35,
        double_blink_prob=0.09,
        vor_gain=0.58,
        gaze_activity=0.52,
        smile_eye_squint=0.28,
        singing_eye_close_tendency=0.35,
        lipsync_gain=1.05,
        mouth_smile_base=0.62,
        brow_expressiveness=0.82,
        cheek_puff_gain=0.26,
        eye_open_ceiling=0.83,
        motif_weights=(0.25, 0.22, 0.25, 0.12, 0.16),
    ),
    "energetic_singing": MotionPreset(
        name="energetic_singing",
        display_name="元气偶像 · 舞台活力版",
        description="舞台感染力与真实面捕舒适区兼得，副歌弹性舒展、多乐句语汇自然流转且不生硬甩头。",
        recommended_mode="singing",
        head_dynamics=(2.85, 0.70, 0.30),
        body_dynamics=(1.48, 0.85, 0.10),
        pos_dynamics=(1.55, 0.88, 0.08),
        brow_dynamics=(4.20, 0.78, 0.18),
        mouth_dynamics=(10.50, 0.84, 0.24),
        head_body_delay_ms=92.0,
        body_follow_ratio=0.50,
        counter_balance_ratio=0.25,
        head_amplitude=0.62,
        body_amplitude=0.60,
        pos_amplitude=0.50,
        groove_strength=0.68,
        nod_strength=0.50,
        tilt_strength=0.72,
        high_note_lift=0.72,
        vibrato_resonance=0.58,
        idle_drift_strength=0.50,
        breath_base_freq_hz=0.28,
        breath_depth=0.76,
        blink_mean_interval_s=3.30,
        double_blink_prob=0.09,
        vor_gain=0.54,
        gaze_activity=0.54,
        smile_eye_squint=0.30,
        singing_eye_close_tendency=0.38,
        lipsync_gain=1.06,
        mouth_smile_base=0.63,
        brow_expressiveness=0.84,
        cheek_puff_gain=0.28,
        eye_open_ceiling=0.84,
        motif_weights=(0.28, 0.18, 0.24, 0.12, 0.18),
    ),
    "ballad_singing": MotionPreset(
        name="ballad_singing",
        display_name="抒情慢歌 · 柔缓沉浸版",
        description="低频高阻尼丝滑流动、舒缓微摇与倾诉留白、高音温柔半闭眼与细腻呼吸起伏。",
        recommended_mode="singing",
        head_dynamics=(1.55, 0.88, 0.05),
        body_dynamics=(0.95, 0.96, 0.00),
        pos_dynamics=(1.00, 0.98, 0.00),
        brow_dynamics=(2.80, 0.90, 0.05),
        mouth_dynamics=(8.80, 0.90, 0.15),
        head_body_delay_ms=124.0,
        body_follow_ratio=0.46,
        counter_balance_ratio=0.20,
        head_amplitude=0.52,
        body_amplitude=0.52,
        pos_amplitude=0.44,
        groove_strength=0.52,
        nod_strength=0.24,
        tilt_strength=0.60,
        high_note_lift=0.74,
        vibrato_resonance=0.74,
        idle_drift_strength=0.56,
        breath_base_freq_hz=0.23,
        breath_depth=0.84,
        blink_mean_interval_s=3.85,
        double_blink_prob=0.07,
        vor_gain=0.44,
        gaze_activity=0.38,
        smile_eye_squint=0.22,
        singing_eye_close_tendency=0.82,
        lipsync_gain=0.98,
        mouth_smile_base=0.54,
        brow_expressiveness=0.76,
        cheek_puff_gain=0.14,
        eye_open_ceiling=0.79,
        motif_weights=(0.26, 0.28, 0.08, 0.24, 0.14),
    ),
    "cool_stage_singing": MotionPreset(
        name="cool_stage_singing",
        display_name="酷飒御姐 · 慵懒律动版",
        description="慵懒酷感半垂眼神上限、沉稳低频微晃、克制少笑与侧颜回眸张力，极具冷艳舞台感。",
        recommended_mode="singing",
        head_dynamics=(1.80, 0.90, 0.08),
        body_dynamics=(1.08, 0.94, 0.04),
        pos_dynamics=(1.12, 0.95, 0.02),
        brow_dynamics=(3.10, 0.88, 0.08),
        mouth_dynamics=(9.60, 0.88, 0.16),
        head_body_delay_ms=116.0,
        body_follow_ratio=0.44,
        counter_balance_ratio=0.22,
        head_amplitude=0.50,
        body_amplitude=0.48,
        pos_amplitude=0.40,
        groove_strength=0.50,
        nod_strength=0.36,
        tilt_strength=0.54,
        high_note_lift=0.60,
        vibrato_resonance=0.45,
        idle_drift_strength=0.44,
        breath_base_freq_hz=0.24,
        breath_depth=0.70,
        blink_mean_interval_s=3.75,
        double_blink_prob=0.07,
        vor_gain=0.62,
        gaze_activity=0.42,
        smile_eye_squint=0.16,
        singing_eye_close_tendency=0.48,
        lipsync_gain=0.98,
        mouth_smile_base=0.48,
        brow_expressiveness=0.70,
        cheek_puff_gain=0.10,
        eye_open_ceiling=0.75,
        motif_weights=(0.22, 0.16, 0.16, 0.24, 0.22),
    ),
    "natural_speech": MotionPreset(
        name="natural_speech",
        display_name="自然杂谈演说",
        description="强 VOR 面向镜头眼神交流、自然放松睁眼、重音轻点头、疑问微歪头与真实对话停顿呼吸。",
        recommended_mode="speech",
        head_dynamics=(2.40, 0.78, 0.16),
        body_dynamics=(1.18, 0.92, 0.00),
        pos_dynamics=(1.25, 0.94, 0.00),
        brow_dynamics=(3.80, 0.84, 0.12),
        mouth_dynamics=(11.00, 0.82, 0.22),
        head_body_delay_ms=106.0,
        body_follow_ratio=0.42,
        counter_balance_ratio=0.24,
        head_amplitude=0.64,
        body_amplitude=0.50,
        pos_amplitude=0.44,
        groove_strength=0.16,
        nod_strength=0.78,
        tilt_strength=0.70,
        high_note_lift=0.25,
        vibrato_resonance=0.15,
        idle_drift_strength=0.58,
        breath_base_freq_hz=0.25,
        breath_depth=0.68,
        blink_mean_interval_s=3.50,
        double_blink_prob=0.08,
        vor_gain=0.76,
        gaze_activity=0.50,
        smile_eye_squint=0.26,
        singing_eye_close_tendency=0.10,
        lipsync_gain=1.02,
        mouth_smile_base=0.58,
        brow_expressiveness=0.72,
        cheek_puff_gain=0.22,
        eye_open_ceiling=0.82,
    ),
    "passionate_speech": MotionPreset(
        name="passionate_speech",
        display_name="激情演讲",
        description="利落干脆的强调点头、更强身体前倾与情绪张力、高频精准口型与坚定眼神。",
        recommended_mode="speech",
        head_dynamics=(3.15, 0.64, 0.42),
        body_dynamics=(1.58, 0.82, 0.14),
        pos_dynamics=(1.65, 0.86, 0.10),
        brow_dynamics=(4.60, 0.74, 0.24),
        mouth_dynamics=(11.50, 0.80, 0.28),
        head_body_delay_ms=88.0,
        body_follow_ratio=0.50,
        counter_balance_ratio=0.28,
        head_amplitude=0.80,
        body_amplitude=0.66,
        pos_amplitude=0.60,
        groove_strength=0.22,
        nod_strength=1.00,
        tilt_strength=0.76,
        high_note_lift=0.40,
        vibrato_resonance=0.20,
        idle_drift_strength=0.50,
        breath_base_freq_hz=0.29,
        breath_depth=0.76,
        blink_mean_interval_s=3.20,
        double_blink_prob=0.09,
        vor_gain=0.80,
        gaze_activity=0.54,
        smile_eye_squint=0.24,
        singing_eye_close_tendency=0.06,
        lipsync_gain=1.12,
        mouth_smile_base=0.52,
        brow_expressiveness=0.95,
        cheek_puff_gain=0.28,
        eye_open_ceiling=0.83,
    ),
}

DEFAULT_PRESET_NAME = "natural_speech"


def get_preset(name: str) -> MotionPreset:
    """按名称获取风格预设，未知名称抛出 KeyError（供上层回退处理）。"""
    key = (name or "").strip().lower()
    if key in PRESETS:
        return PRESETS[key]
    raise KeyError(f"未知风格预设: {name!r}，可用预设: {list(PRESETS.keys())}")


def list_presets() -> list[MotionPreset]:
    """返回全部内置风格预设列表（6 套唱歌 + 2 套演说）。"""
    return list(PRESETS.values())


def _scale_dynamics(
    dyn: tuple[float, float, float],
    smoothing_factor: float,
    energy_factor: float,
) -> tuple[float, float, float]:
    """根据归一化后的平滑度倍率（1.0 中性）与活力倍率（1.0 中性）微调二阶系统参数。"""
    f, zeta, r = dyn
    smooth_clamped = max(0.50, min(1.85, float(smoothing_factor)))
    energy_clamped = max(0.45, min(2.15, float(energy_factor)))

    f_eff = f * (energy_clamped**0.28) / (smooth_clamped**0.45)
    zeta_eff = zeta * (smooth_clamped**0.24) / (energy_clamped**0.10)
    r_eff = r * (energy_clamped**0.20) / (smooth_clamped**0.28)

    return (
        max(0.55, min(16.0, f_eff)),
        max(0.40, min(1.60, zeta_eff)),
        max(-0.50, min(1.20, r_eff)),
    )


def apply_style_controls(
    preset: MotionPreset,
    controls: Any | None = None,
) -> MotionPreset:
    """将 ``StyleControls`` 风格滑块叠加到基础预设，输出最终生效的配置。

    严格对齐 ``schemas.script.StyleControls`` 值域：
    - ``amplitude``: [0.0, 2.0]（默认 1.0）
    - ``energy``: [0.0, 1.5]（默认 0.7 -> 相对倍率 1.0）
    - ``groove``: [0.0, 2.0]（默认 0.7 -> 相对倍率 1.0）
    - ``blink_rate``: [0.2, 2.5]（默认 1.0）
    - ``gaze_activity``: [0.0, 2.0]（默认 0.7 -> 相对倍率 1.0）
    - ``lipsync_gain``: [0.0, 2.0]（默认 1.0）
    - ``smoothing``: [0.0, 1.0]（默认 0.5 -> 中性平滑，0 更干脆、1 更丝滑）
    - ``randomness``: [0.0, 1.0]（默认 0.5 -> 真人面捕随机性与自然不确定性强度）
    """
    if controls is None:
        return preset

    def _get(field: str, default: float) -> float:
        if isinstance(controls, dict):
            val = controls.get(field, default)
        else:
            val = getattr(controls, field, default)
        return float(default if val is None else val)

    amplitude = max(0.0, min(2.0, _get("amplitude", 1.0)))
    energy_raw = max(0.0, min(1.5, _get("energy", 0.7)))
    groove_raw = max(0.0, min(2.0, _get("groove", 0.7)))
    blink_rate = max(0.2, min(2.5, _get("blink_rate", 1.0)))
    gaze_raw = max(0.0, min(2.0, _get("gaze_activity", 0.7)))
    lipsync_gain = max(0.0, min(2.0, _get("lipsync_gain", 1.0)))
    smoothing_raw = max(0.0, min(1.0, _get("smoothing", 0.5)))
    randomness = max(0.0, min(1.0, _get("randomness", preset.randomness)))

    energy_scale = max(0.30, energy_raw / 0.7)
    groove_scale = groove_raw / 0.7
    gaze_scale = gaze_raw / 0.7
    # smoothing 0.0 -> 0.60（灵敏干脆）, 0.5 -> 1.00（预设原味）, 1.0 -> 1.60（丝滑柔和）
    smoothing_scale = 0.60 + 0.80 * smoothing_raw + 0.20 * (smoothing_raw**2)

    return replace(
        preset,
        head_dynamics=_scale_dynamics(preset.head_dynamics, smoothing_scale, energy_scale),
        body_dynamics=_scale_dynamics(preset.body_dynamics, smoothing_scale, energy_scale),
        pos_dynamics=_scale_dynamics(preset.pos_dynamics, smoothing_scale, energy_scale),
        brow_dynamics=_scale_dynamics(preset.brow_dynamics, smoothing_scale, energy_scale),
        mouth_dynamics=_scale_dynamics(
            preset.mouth_dynamics, 0.70 + 0.60 * smoothing_raw, energy_scale
        ),
        head_amplitude=min(1.35, preset.head_amplitude * amplitude),
        body_amplitude=min(1.35, preset.body_amplitude * amplitude),
        pos_amplitude=min(1.25, preset.pos_amplitude * amplitude),
        groove_strength=min(1.50, preset.groove_strength * groove_scale * (0.65 + 0.35 * energy_scale)),
        nod_strength=min(1.50, preset.nod_strength * (0.60 + 0.40 * energy_scale)),
        tilt_strength=min(1.35, preset.tilt_strength * (0.65 + 0.35 * amplitude)),
        blink_mean_interval_s=max(1.2, min(8.5, preset.blink_mean_interval_s / blink_rate)),
        gaze_activity=min(1.80, preset.gaze_activity * gaze_scale),
        lipsync_gain=min(2.00, preset.lipsync_gain * lipsync_gain),
        brow_expressiveness=min(1.50, preset.brow_expressiveness * (0.65 + 0.35 * energy_scale)),
        randomness=randomness,
    )
