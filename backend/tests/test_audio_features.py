"""Unit tests for 60fps acoustic features, vibrato, breath VAD, formants, and music beat grid."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal

from live2d_director.audio.features import (
    analyze_music_structure,
    apply_asymmetric_envelope,
    compute_num_frames,
    extract_vocal_features,
)
from live2d_director.schemas.audio import MusicSectionType

SR = 44100


def _harmonic_tone(
    duration: float,
    f0: float | np.ndarray,
    *,
    amplitude: float = 0.5,
    sr: int = SR,
) -> np.ndarray:
    n = int(round(duration * sr))
    if np.ndim(f0) == 0:
        phase = 2.0 * np.pi * float(f0) * (np.arange(n, dtype=np.float64) / sr)
    else:
        f0_arr = np.asarray(f0, dtype=np.float64)
        phase = 2.0 * np.pi * np.cumsum(f0_arr) / sr
    wave = (
        0.65 * np.sin(phase)
        + 0.25 * np.sin(2.0 * phase)
        + 0.10 * np.sin(3.0 * phase)
    )
    return (amplitude * wave).astype(np.float32)


@pytest.mark.parametrize("duration", [1.0, 2.35, 3.7])
def test_60fps_exact_frame_alignment(duration: float) -> None:
    y = _harmonic_tone(duration, 260.0)
    frames = extract_vocal_features(y, SR, duration=duration, fps=60)
    expected = compute_num_frames(duration, fps=60)
    assert expected == int(round(duration * 60))
    assert frames.num_frames == expected
    assert len(frames.rms) == expected
    assert len(frames.rms_norm) == expected
    assert len(frames.is_speech) == expected
    assert len(frames.is_breath) == expected
    assert len(frames.f0_hz) == expected
    assert len(frames.f0_norm) == expected
    assert len(frames.vibrato) == expected
    assert len(frames.vowel_open) == expected
    assert len(frames.vowel_spread) == expected
    assert len(frames.vowel_round) == expected


def test_asymmetric_attack_faster_than_release() -> None:
    # Step signal: 20 frames 0.0 -> 30 frames 1.0 -> 40 frames 0.0
    step = np.concatenate([np.zeros(20), np.ones(30), np.zeros(40)])
    env = apply_asymmetric_envelope(step, fps=60, attack_s=0.025, release_s=0.090)

    # Frames to reach 63% on attack vs frames to drop to 37% on release
    attack_slice = env[20:50]
    release_slice = env[50:]
    attack_frames = int(np.argmax(attack_slice >= 0.63))
    release_frames = int(np.argmax(release_slice <= 0.37))

    assert attack_frames <= 3  # ~25ms at 60fps
    assert release_frames >= 5  # ~90ms at 60fps
    assert release_frames > attack_frames * 2


def test_vad_and_pre_speech_breath_detection() -> None:
    rng = np.random.default_rng(1234)
    # 0.6s silence + 0.28s high-freq breathy inhalation + 0.04s tiny gap + 1.1s voiced speech + 0.5s silence
    sil1 = np.zeros(int(0.60 * SR), dtype=np.float32)

    breath_len = int(0.28 * SR)
    white = rng.standard_normal(breath_len).astype(np.float64)
    sos = signal.butter(4, [2200.0 / (0.5 * SR), 6500.0 / (0.5 * SR)], btype="band", output="sos")
    breath = signal.sosfilt(sos, white)
    breath = (breath / (np.max(np.abs(breath)) + 1e-9) * 0.09 * np.hanning(breath_len)).astype(
        np.float32
    )

    gap = np.zeros(int(0.04 * SR), dtype=np.float32)
    voiced = _harmonic_tone(1.10, 240.0, amplitude=0.55)
    sil2 = np.zeros(int(0.50 * SR), dtype=np.float32)

    audio = np.concatenate([sil1, breath, gap, voiced, sil2])
    duration = len(audio) / SR
    frames = extract_vocal_features(audio, SR, duration=duration, fps=60)

    # Speech must be active in voiced middle [1.05s..1.85s] and inactive in initial silence [0.0..0.4s]
    assert sum(frames.is_speech[65:110]) >= 40
    assert sum(frames.is_speech[0:24]) == 0

    # Breath must be detected in the inhalation window [0.55s..0.95s] (frames 33..57)
    assert any(frames.is_breath[33:58]), "Expected pre-speech inhalation breath to be detected"
    # Breath and speech must be mutually exclusive
    assert not any(sp and br for sp, br in zip(frames.is_speech, frames.is_breath, strict=True))


def test_f0_pitch_sweep_tracking_and_normalization() -> None:
    duration = 2.5
    n = int(round(duration * SR))
    # 0.3s silence + 1.9s sweep from 180 Hz -> 540 Hz + 0.3s silence
    sil = np.zeros(int(0.3 * SR), dtype=np.float32)
    n_sweep = n - 2 * len(sil)
    f0_curve = np.linspace(180.0, 540.0, n_sweep)
    sweep = _harmonic_tone(n_sweep / SR, f0_curve, amplitude=0.5)
    audio = np.concatenate([sil, sweep, sil])

    frames = extract_vocal_features(audio, SR, duration=len(audio) / SR, fps=60)
    # Silence margins have f0 == 0
    assert all(f == 0.0 for f in frames.f0_hz[:12])
    assert all(f == 0.0 for f in frames.f0_hz[-12:])

    # Mid-low (~0.6s -> frame 36) should be near ~235 Hz; mid-high (~1.9s -> frame 114) near ~480 Hz
    low_f0 = frames.f0_hz[36]
    high_f0 = frames.f0_hz[114]
    assert 190.0 < low_f0 < 280.0
    assert 430.0 < high_f0 < 530.0
    assert frames.f0_norm[114] > frames.f0_norm[36] + 0.4


def test_vibrato_detection_distinguishes_vibrato_from_flat_and_sweep() -> None:
    duration = 2.0
    n = int(round(duration * SR))
    t = np.arange(n, dtype=np.float64) / SR

    # 1. Strong vocal vibrato: 6.0 Hz modulation with +/- 55 cents around 440 Hz
    vib_cents = 55.0 * np.sin(2.0 * np.pi * 6.0 * t)
    f0_vib = 440.0 * (2.0 ** (vib_cents / 1200.0))
    y_vib = _harmonic_tone(duration, f0_vib, amplitude=0.55)

    # 2. Flat pitch 440 Hz
    y_flat = _harmonic_tone(duration, 440.0, amplitude=0.55)

    # 3. Smooth linear sweep 220 -> 520 Hz (not vibrato)
    y_sweep = _harmonic_tone(duration, np.linspace(220.0, 520.0, n), amplitude=0.55)

    f_vib = extract_vocal_features(y_vib, SR, duration=duration, fps=60)
    f_flat = extract_vocal_features(y_flat, SR, duration=duration, fps=60)
    f_sweep = extract_vocal_features(y_sweep, SR, duration=duration, fps=60)

    mid_vib = float(np.mean(f_vib.vibrato[25:95]))
    mid_flat = float(np.mean(f_flat.vibrato[25:95]))
    mid_sweep = float(np.mean(f_sweep.vibrato[25:95]))

    assert mid_vib > 0.50, f"Expected strong vibrato score, got {mid_vib}"
    assert mid_flat < 0.10, f"Expected near-zero vibrato on flat pitch, got {mid_flat}"
    assert mid_sweep < 0.15, f"Expected low vibrato on linear sweep, got {mid_sweep}"


def test_vowel_formant_proxies_separate_a_i_u() -> None:
    duration = 0.8
    t = np.arange(int(duration * SR), dtype=np.float64) / SR

    # Synthetic formant-like tones:
    # /a/: strong F1 around 800 Hz
    y_a = (0.3 * np.sin(2 * np.pi * 220 * t) + 0.65 * np.sin(2 * np.pi * 800 * t)).astype(np.float32)
    # /i/: low F1 (300 Hz) + strong high F2 (2400 Hz)
    y_i = (0.35 * np.sin(2 * np.pi * 300 * t) + 0.65 * np.sin(2 * np.pi * 2400 * t)).astype(np.float32)
    # /u/: low F1 (320 Hz) + low F2 (650 Hz), minimal high F2
    y_u = (0.55 * np.sin(2 * np.pi * 320 * t) + 0.45 * np.sin(2 * np.pi * 650 * t)).astype(np.float32)

    fa = extract_vocal_features(y_a, SR, duration=duration, fps=60)
    fi = extract_vocal_features(y_i, SR, duration=duration, fps=60)
    fu = extract_vocal_features(y_u, SR, duration=duration, fps=60)

    assert np.mean(fa.vowel_open[10:38]) > np.mean(fi.vowel_open[10:38])
    assert np.mean(fi.vowel_spread[10:38]) > np.mean(fa.vowel_spread[10:38])
    assert np.mean(fi.vowel_spread[10:38]) > np.mean(fu.vowel_spread[10:38])
    assert np.mean(fu.vowel_round[10:38]) > np.mean(fi.vowel_round[10:38])


def test_music_structure_bpm_beats_downbeats_and_sections() -> None:
    # Synthesize 16-second 120 BPM drum/bass accompaniment:
    # 0-4s: intro (no vocals, quiet), 4-8s: verse (vocals, medium), 8-16s: chorus (vocals, loud)
    duration = 16.0
    n = int(round(duration * SR))
    y = np.zeros(n, dtype=np.float32)
    beat_interval = 0.5  # 120 BPM
    pulse_len = int(0.08 * SR)
    pt = np.arange(pulse_len, dtype=np.float64) / SR
    kick = (np.sin(2.0 * np.pi * np.linspace(130.0, 55.0, pulse_len) * pt) * np.exp(-pt * 35.0)).astype(
        np.float32
    )
    click = (np.sin(2.0 * np.pi * 1200.0 * pt) * np.exp(-pt * 60.0)).astype(np.float32)

    beat_idx = 0
    t_beat = 0.0
    while t_beat < duration - 0.1:
        start = int(round(t_beat * SR))
        end = min(n, start + pulse_len)
        seg_len = end - start

        # Section energy profile
        if t_beat < 4.0:
            gain = 0.25
        elif t_beat < 8.0:
            gain = 0.45
        else:
            gain = 1.0

        # Accent downbeat every 4 beats
        is_downbeat = (beat_idx % 4) == 0
        accent = 1.35 if is_downbeat else 0.75
        pulse = (kick * accent + click * 0.4) * gain
        y[start:end] += pulse[:seg_len]
        beat_idx += 1
        t_beat += beat_interval

    y = np.clip(y, -1.0, 1.0)

    # Vocal activity: silent in 0-4s intro, active in 4-16s
    num_frames = compute_num_frames(duration, fps=60)
    vocal_vad = [i >= int(4.0 * 60) for i in range(num_frames)]

    beat_grid, sections = analyze_music_structure(
        y, SR, duration=duration, vocal_is_speech=vocal_vad, fps=60
    )

    assert len(beat_grid.onset_strength) == num_frames
    # BPM should be close to 120 (allow octave equivalence 60 or 120 or 240 just in case, prefer ~120)
    assert 108.0 <= beat_grid.bpm <= 132.0, f"Unexpected BPM: {beat_grid.bpm}"
    assert len(beat_grid.beats) >= 20
    assert len(beat_grid.downbeats) >= 4
    assert all(db in beat_grid.beats for db in beat_grid.downbeats)

    # Sections must tile [0, duration] continuously and identify intro + chorus
    assert sections
    assert sections[0].start == 0.0
    assert abs(sections[-1].end - duration) < 0.05
    section_types = {s.section_type for s in sections}
    assert MusicSectionType.INTRO in section_types
    assert MusicSectionType.CHORUS in section_types
