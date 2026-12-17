"""60fps dry-vocal acoustic feature extraction and singing-mode music analysis."""

from __future__ import annotations

import logging
import math

import librosa
import numpy as np
from scipy import ndimage, signal

from live2d_director.schemas.audio import (
    AcousticFrames,
    BeatGrid,
    MusicSection,
    MusicSectionType,
)

logger = logging.getLogger(__name__)

DEFAULT_FPS = 60
ATTACK_TIME_S = 0.025
RELEASE_TIME_S = 0.090
F0_MIN_HZ = 75.0
F0_MAX_HZ = 1100.0


def compute_num_frames(duration: float, fps: int = DEFAULT_FPS) -> int:
    """Return exact frame count aligned to `int(round(duration * fps))` (at least 1)."""
    return max(1, int(round(max(0.0, float(duration)) * fps)))


def apply_asymmetric_envelope(
    raw_rms: np.ndarray,
    *,
    fps: int = DEFAULT_FPS,
    attack_s: float = ATTACK_TIME_S,
    release_s: float = RELEASE_TIME_S,
) -> np.ndarray:
    """Apply fast-attack (~25ms), slow-release (~90ms) one-pole smoothing."""
    arr = np.asarray(raw_rms, dtype=np.float64)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float64)

    dt = 1.0 / float(fps)
    alpha_attack = 1.0 - math.exp(-dt / max(attack_s, 1e-4))
    alpha_release = 1.0 - math.exp(-dt / max(release_s, 1e-4))

    out = np.empty_like(arr)
    cur = float(arr[0])
    out[0] = cur
    for i in range(1, len(arr)):
        val = float(arr[i])
        alpha = alpha_attack if val > cur else alpha_release
        cur = cur + alpha * (val - cur)
        out[i] = cur
    return out


def _compute_frame_rms(
    samples: np.ndarray,
    sample_rate: int,
    frame_times: np.ndarray,
    window_s: float = 0.025,
) -> np.ndarray:
    """Compute centered sliding-window RMS at exact target timestamps in O(N)."""
    n_samples = len(samples)
    if n_samples == 0:
        return np.zeros(len(frame_times), dtype=np.float64)

    sq = np.square(samples.astype(np.float64))
    csum = np.empty(n_samples + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(sq, out=csum[1:])

    half_win = max(1, int(round(0.5 * window_s * sample_rate)))
    centers = np.clip(np.round(frame_times * sample_rate).astype(np.int64), 0, n_samples - 1)
    starts = np.clip(centers - half_win, 0, n_samples - 1)
    ends = np.clip(centers + half_win + 1, 1, n_samples)
    counts = np.maximum(ends - starts, 1)
    mean_sq = np.maximum(0.0, (csum[ends] - csum[starts]) / counts)
    return np.sqrt(mean_sq)


def _compute_frame_zcr(
    samples: np.ndarray,
    sample_rate: int,
    frame_times: np.ndarray,
    window_s: float = 0.025,
) -> np.ndarray:
    """Compute zero-crossing rate at exact target timestamps."""
    n_samples = len(samples)
    if n_samples < 2:
        return np.zeros(len(frame_times), dtype=np.float64)

    crossings = np.abs(np.diff(np.signbit(samples).astype(np.int8))).astype(np.float64)
    csum = np.empty(n_samples, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(crossings, out=csum[1:])

    half_win = max(1, int(round(0.5 * window_s * sample_rate)))
    centers = np.clip(np.round(frame_times * sample_rate).astype(np.int64), 0, n_samples - 1)
    starts = np.clip(centers - half_win, 0, n_samples - 2)
    ends = np.clip(centers + half_win, 1, n_samples - 1)
    counts = np.maximum(ends - starts, 1)
    return (csum[ends] - csum[starts]) / counts


def _compute_voicing_periodicity(
    samples: np.ndarray,
    sample_rate: int,
    frame_times: np.ndarray,
    f0_candidates: np.ndarray,
) -> np.ndarray:
    """Evaluate normalized autocorrelation at lag sr/f0 to separate tonal/voiced from noise."""
    n_samples = len(samples)
    n_frames = len(frame_times)
    scores = np.zeros(n_frames, dtype=np.float64)
    if n_samples < 512:
        return scores

    half_win = max(256, int(round(0.022 * sample_rate)))
    for i in range(n_frames):
        f0 = float(f0_candidates[i])
        if not (F0_MIN_HZ <= f0 <= F0_MAX_HZ):
            continue
        lag = int(round(sample_rate / f0))
        if lag < 2:
            continue

        center = int(round(frame_times[i] * sample_rate))
        start = max(0, center - half_win)
        end = min(n_samples, center + half_win)
        if end - start <= lag + 16:
            continue

        seg = samples[start:end].astype(np.float64)
        seg = seg - np.mean(seg)
        a = seg[:-lag]
        b = seg[lag:]
        denom = math.sqrt(float(np.dot(a, a) * np.dot(b, b))) + 1e-12
        scores[i] = max(0.0, float(np.dot(a, b)) / denom)
    return scores


def _detect_vibrato(
    f0_hz: np.ndarray,
    fps: int = DEFAULT_FPS,
    min_rate_hz: float = 4.5,
    max_rate_hz: float = 7.5,
) -> np.ndarray:
    """Detect vocal vibrato strength in [0, 1] via 4.5-7.5 Hz F0 modulation analysis."""
    n_frames = len(f0_hz)
    vibrato = np.zeros(n_frames, dtype=np.float64)
    voiced = f0_hz > 0.0
    if int(np.sum(voiced)) < 18:
        return vibrato

    win_len = int(round(0.60 * fps))  # ~36 frames (0.6s)
    if win_len % 2 == 1:
        win_len += 1
    half_win = win_len // 2
    n_fft = 128
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(fps))
    vib_mask = (freqs >= min_rate_hz) & (freqs <= max_rate_hz)
    total_mask = (freqs >= 1.5) & (freqs <= 15.0)
    window = np.hanning(win_len)
    win_sum = float(np.sum(window))

    # Process each contiguous voiced segment independently so unvoiced gaps don't distort FFT
    idx = 0
    while idx < n_frames:
        if not voiced[idx]:
            idx += 1
            continue
        seg_start = idx
        while idx < n_frames and voiced[idx]:
            idx += 1
        seg_end = idx
        seg_len = seg_end - seg_start
        if seg_len < 20:
            continue

        seg_f0 = f0_hz[seg_start:seg_end]
        cents = 1200.0 * np.log2(np.maximum(seg_f0, 1e-3) / 440.0)

        # Remove slow pitch trajectory (~0.35s moving average) to isolate periodic modulation
        trend_win = min(seg_len, max(9, int(round(0.35 * fps)) | 1))
        trend = ndimage.uniform_filter1d(cents, size=trend_win, mode="nearest")
        delta_cents = cents - trend

        if seg_len < win_len:
            # Pad short voiced spans gently for evaluation
            sub_win = np.hanning(seg_len)
            spec = np.abs(np.fft.rfft(delta_cents * sub_win, n=n_fft))
            amp_cents = 2.0 * spec / (float(np.sum(sub_win)) + 1e-9)
            score = _vibrato_score_from_spectrum(amp_cents, vib_mask, total_mask)
            vibrato[seg_start:seg_end] = score
        else:
            for local_i in range(seg_len):
                w_start = max(0, min(seg_len - win_len, local_i - half_win))
                chunk = delta_cents[w_start : w_start + win_len]
                # Additional linear detrend per window suppresses linear pitch sweeps
                chunk = signal.detrend(chunk, type="linear")
                spec = np.abs(np.fft.rfft(chunk * window, n=n_fft))
                amp_cents = 2.0 * spec / (win_sum + 1e-9)
                vibrato[seg_start + local_i] = _vibrato_score_from_spectrum(
                    amp_cents, vib_mask, total_mask
                )

    # Smooth gently across time
    if n_frames >= 5:
        vibrato = ndimage.uniform_filter1d(vibrato, size=5, mode="nearest")
    vibrato[~voiced] = 0.0
    return np.clip(vibrato, 0.0, 1.0)


def _vibrato_score_from_spectrum(
    amp_cents: np.ndarray,
    vib_mask: np.ndarray,
    total_mask: np.ndarray,
) -> float:
    vib_amps = amp_cents[vib_mask]
    if vib_amps.size == 0:
        return 0.0

    peak_amp = float(np.max(vib_amps))
    if peak_amp < 10.0:
        return 0.0

    vib_power = float(np.sum(vib_amps**2))
    total_power = float(np.sum(amp_cents[total_mask] ** 2)) + 1e-9
    concentration = vib_power / total_power
    if concentration < 0.30:
        return 0.0

    amp_score = min(1.0, max(0.0, (peak_amp - 10.0) / 55.0))
    conc_score = min(1.0, max(0.0, (concentration - 0.30) / 0.45))
    return float(amp_score * conc_score)


def _detect_speech_and_breath(
    raw_rms: np.ndarray,
    rms_norm: np.ndarray,
    hf_ratio: np.ndarray,
    flatness: np.ndarray,
    zcr: np.ndarray,
    periodicity: np.ndarray,
    fps: int = DEFAULT_FPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect speech activity (`is_speech`) and pre-phrase inhalation breaths (`is_breath`)."""
    n_frames = len(rms_norm)
    if n_frames == 0 or float(np.max(raw_rms)) < 1e-4:
        empty = np.zeros(n_frames, dtype=bool)
        return empty, empty.copy()

    # Candidate breathy/air-flow signature: low-mid RMS, unvoiced, high-frequency air noise
    breath_acoustic = (
        (rms_norm >= 0.015)
        & (rms_norm <= 0.42)
        & (raw_rms >= 0.0012)
        & (periodicity < 0.38)
        & ((hf_ratio >= 0.24) | (zcr >= 0.08) | (flatness >= 0.10))
    )

    # Core speech: clearly voiced OR strong energy above speech threshold
    voiced_speech = (rms_norm >= 0.08) & (raw_rms >= 0.003) & (periodicity >= 0.38)
    loud_speech = (rms_norm >= 0.16) & (raw_rms >= 0.005) & (~breath_acoustic | (rms_norm >= 0.32))
    speech_seed = voiced_speech | loud_speech

    # Hysteresis expansion into softer neighboring syllables
    soft_speech = (rms_norm >= 0.06) & (raw_rms >= 0.0025) & (~breath_acoustic)
    if np.any(speech_seed):
        is_speech = ndimage.binary_propagation(speech_seed, mask=(speech_seed | soft_speech))
    else:
        is_speech = speech_seed.copy()

    # Bridge brief intra-word consonant pauses (<= 80ms) and prune tiny < 50ms clicks
    bridge_frames = max(1, int(round(0.08 * fps)))
    is_speech = ndimage.binary_closing(is_speech, structure=np.ones(bridge_frames, dtype=bool))
    is_speech = _remove_short_runs(is_speech, min_len=max(2, int(round(0.045 * fps))))

    # Breath detection: look for 0.15s-0.45s breathy air segments immediately before speech onsets
    is_breath = np.zeros(n_frames, dtype=bool)
    min_breath_frames = max(3, int(round(0.12 * fps)))
    max_breath_frames = max(min_breath_frames + 1, int(round(0.50 * fps)))
    lookback_frames = max(max_breath_frames, int(round(0.55 * fps)))
    min_pause_frames = max(3, int(round(0.12 * fps)))

    # Identify speech phrase starts
    padded = np.concatenate(([False], is_speech))
    onset_indices = np.flatnonzero(~padded[:-1] & padded[1:])

    for onset in onset_indices:
        # Check if there was a non-speech gap before this onset
        gap_start = max(0, onset - lookback_frames)
        # Do not cross into a previous speech phrase
        prev_speech = np.flatnonzero(is_speech[gap_start:onset])
        if prev_speech.size > 0:
            gap_start = gap_start + int(prev_speech[-1]) + 1

        avail = onset - gap_start
        if avail < min_pause_frames:
            continue

        window_mask = breath_acoustic[gap_start:onset]
        # Bridge tiny 1-2 frame dips inside an inhalation
        if window_mask.size >= 3:
            window_mask = ndimage.binary_closing(window_mask, structure=np.ones(3, dtype=bool))

        # Find contiguous True runs inside the pre-onset window
        runs = _find_true_runs(window_mask)
        for r_start, r_end in runs:
            r_len = r_end - r_start
            dist_to_onset = avail - r_end
            # Breath ends within ~0.18s of speech onset and lasts ~0.12s-0.50s
            if min_breath_frames <= r_len <= max_breath_frames and dist_to_onset <= int(
                round(0.18 * fps)
            ):
                is_breath[gap_start + r_start : gap_start + r_end] = True

    # Ensure mutual exclusivity: breath frames are not speech frames
    is_speech[is_breath] = False
    return is_speech, is_breath


def _find_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        start = i
        while i < n and mask[i]:
            i += 1
        runs.append((start, i))
    return runs


def _remove_short_runs(mask: np.ndarray, min_len: int) -> np.ndarray:
    out = mask.copy()
    for start, end in _find_true_runs(mask):
        if (end - start) < min_len:
            out[start:end] = False
    return out


def extract_vocal_features(
    samples: np.ndarray,
    sample_rate: int,
    *,
    duration: float | None = None,
    fps: int = DEFAULT_FPS,
) -> AcousticFrames:
    """Extract 60fps acoustic features from a mono dry-vocal waveform."""
    mono = np.asarray(samples, dtype=np.float32)
    if mono.ndim > 1:
        mono = np.mean(mono, axis=1, dtype=np.float32)

    actual_duration = (
        float(duration)
        if duration is not None
        else (float(len(mono) / sample_rate) if sample_rate > 0 else 0.0)
    )
    num_frames = compute_num_frames(actual_duration, fps=fps)

    if len(mono) == 0 or actual_duration <= 0.0:
        zeros = [0.0] * num_frames
        falses = [False] * num_frames
        return AcousticFrames(
            fps=fps,
            num_frames=num_frames,
            rms=list(zeros),
            rms_norm=list(zeros),
            is_speech=list(falses),
            is_breath=list(falses),
            f0_hz=list(zeros),
            f0_norm=list(zeros),
            vibrato=list(zeros),
            vowel_open=list(zeros),
            vowel_spread=list(zeros),
            vowel_round=list(zeros),
        )

    frame_times = (np.arange(num_frames, dtype=np.float64) + 0.5) / float(fps)
    frame_times = np.clip(frame_times, 0.0, max(0.0, actual_duration - 1e-6))

    # 1. RMS & Asymmetric Attack (~25ms) / Release (~90ms) Envelope
    raw_rms = _compute_frame_rms(mono, sample_rate, frame_times, window_s=0.025)
    smooth_rms = apply_asymmetric_envelope(raw_rms, fps=fps)
    active_rms = smooth_rms[smooth_rms > 1e-5]
    if active_rms.size > 0 and float(np.max(smooth_rms)) >= 1e-4:
        rms_ref = max(float(np.percentile(active_rms, 98)), 1e-5)
        rms_norm = np.clip(smooth_rms / rms_ref, 0.0, 1.0)
    else:
        rms_norm = np.zeros(num_frames, dtype=np.float64)

    # 2. STFT-based spectral & formant band features interpolated to exact 60fps grid
    n_fft = min(2048, max(256, 1 << int(math.floor(math.log2(max(256, len(mono)))))))
    hop_length = max(128, min(512, n_fft // 4))
    stft_mag = np.abs(
        librosa.stft(mono, n_fft=n_fft, hop_length=hop_length, center=True)
    ).astype(np.float64)
    stft_power = stft_mag**2
    stft_times = librosa.frames_to_time(
        np.arange(stft_mag.shape[1]), sr=sample_rate, hop_length=hop_length
    )
    freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=n_fft)

    def _band_power(lo: float, hi: float) -> np.ndarray:
        mask = (freqs >= lo) & (freqs <= hi)
        if not np.any(mask):
            return np.zeros(stft_power.shape[1], dtype=np.float64)
        return np.sum(stft_power[mask, :], axis=0)

    p_low = _band_power(120.0, 420.0)
    p_f1_open = _band_power(550.0, 1150.0)
    p_mid_round = _band_power(260.0, 950.0)
    p_f2_spread = _band_power(1700.0, 3400.0)
    p_hf = _band_power(1800.0, 8000.0)
    p_voice_all = _band_power(80.0, 8000.0) + 1e-12
    p_vowel_all = _band_power(120.0, 4500.0) + 1e-12

    hf_ratio_stft = np.clip(p_hf / p_voice_all, 0.0, 1.0)
    flatness_stft = librosa.feature.spectral_flatness(S=stft_mag + 1e-10)[0].astype(np.float64)

    # Raw formant-band proxies on STFT grid
    open_stft = np.clip(
        0.55 * (p_f1_open / p_vowel_all) + 0.45 * (p_f1_open / (p_low + p_f1_open + 1e-12)),
        0.0,
        1.0,
    )
    spread_stft = np.clip(p_f2_spread / (p_mid_round + p_f2_spread + 1e-12), 0.0, 1.0)
    round_stft = np.clip(
        (p_mid_round / (p_mid_round + p_f2_spread + 1e-12)) * (1.0 - 0.45 * open_stft),
        0.0,
        1.0,
    )

    if len(stft_times) >= 2:
        hf_ratio = np.interp(frame_times, stft_times, hf_ratio_stft)
        flatness = np.interp(frame_times, stft_times, flatness_stft)
        vowel_open_raw = np.interp(frame_times, stft_times, open_stft)
        vowel_spread_raw = np.interp(frame_times, stft_times, spread_stft)
        vowel_round_raw = np.interp(frame_times, stft_times, round_stft)
    else:
        hf_ratio = np.full(num_frames, float(hf_ratio_stft[0]))
        flatness = np.full(num_frames, float(flatness_stft[0]))
        vowel_open_raw = np.full(num_frames, float(open_stft[0]))
        vowel_spread_raw = np.full(num_frames, float(spread_stft[0]))
        vowel_round_raw = np.full(num_frames, float(round_stft[0]))

    # 3. F0 Pitch Estimation via librosa.yin + periodicity voicing gate
    yin_frame_len = min(2048, max(512, n_fft))
    yin_hop = 512 if sample_rate >= 32000 else 256
    if len(mono) >= yin_frame_len and float(np.max(np.abs(mono))) >= 1e-4:
        f0_raw = librosa.yin(
            mono,
            fmin=F0_MIN_HZ,
            fmax=F0_MAX_HZ,
            sr=sample_rate,
            frame_length=yin_frame_len,
            hop_length=yin_hop,
            center=True,
        )
        yin_times = librosa.frames_to_time(np.arange(len(f0_raw)), sr=sample_rate, hop_length=yin_hop)
        if len(yin_times) >= 2:
            f0_interp = np.interp(frame_times, yin_times, f0_raw)
        else:
            f0_interp = np.full(num_frames, float(f0_raw[0]))
    else:
        f0_interp = np.zeros(num_frames, dtype=np.float64)

    periodicity = _compute_voicing_periodicity(mono, sample_rate, frame_times, f0_interp)
    zcr = _compute_frame_zcr(mono, sample_rate, frame_times, window_s=0.025)

    # 4. VAD (`is_speech`) and Inhalation (`is_breath`)
    is_speech, is_breath = _detect_speech_and_breath(
        raw_rms=raw_rms,
        rms_norm=rms_norm,
        hf_ratio=hf_ratio,
        flatness=flatness,
        zcr=zcr,
        periodicity=periodicity,
        fps=fps,
    )

    # Final voiced F0 masking
    voiced_mask = (
        is_speech
        & (raw_rms >= 0.0025)
        & (periodicity >= 0.38)
        & (flatness < 0.35)
        & (f0_interp >= F0_MIN_HZ + 1.0)
        & (f0_interp <= F0_MAX_HZ - 10.0)
    )
    f0_hz = np.where(voiced_mask, f0_interp, 0.0)

    # Speaker/singer self-range normalized F0 in semitone space
    f0_norm = np.zeros(num_frames, dtype=np.float64)
    if np.any(voiced_mask):
        semitones = 12.0 * np.log2(f0_hz[voiced_mask] / 440.0)
        lo = float(np.percentile(semitones, 5))
        hi = float(np.percentile(semitones, 95))
        if hi - lo < 4.0:
            med = float(np.median(semitones))
            lo = med - 3.0
            hi = med + 3.0
        norm_voiced = np.clip((semitones - lo) / (hi - lo), 0.0, 1.0)
        f0_norm[voiced_mask] = norm_voiced

    # 5. Vibrato (4.5 - 7.5 Hz pitch modulation)
    vibrato = _detect_vibrato(f0_hz, fps=fps)

    # 6. Vowel Formant Features gated by energy & lightly smoothed
    energy_gate = np.clip(rms_norm * 1.35, 0.0, 1.0)
    speech_gate = np.where(is_speech, 1.0, 0.25) * energy_gate
    vowel_open = np.clip(vowel_open_raw * (0.35 + 0.65 * rms_norm) * np.where(is_speech, 1.0, 0.2), 0.0, 1.0)
    vowel_spread = np.clip(vowel_spread_raw * speech_gate, 0.0, 1.0)
    vowel_round = np.clip(vowel_round_raw * speech_gate, 0.0, 1.0)

    if num_frames >= 3:
        vowel_open = ndimage.uniform_filter1d(vowel_open, size=3, mode="nearest")
        vowel_spread = ndimage.uniform_filter1d(vowel_spread, size=3, mode="nearest")
        vowel_round = ndimage.uniform_filter1d(vowel_round, size=3, mode="nearest")

    # Zero out completely silent frames cleanly
    silent_mask = rms_norm < 0.01
    vowel_open[silent_mask] = 0.0
    vowel_spread[silent_mask] = 0.0
    vowel_round[silent_mask] = 0.0

    return AcousticFrames(
        fps=fps,
        num_frames=num_frames,
        rms=[round(float(v), 6) for v in smooth_rms],
        rms_norm=[round(float(v), 5) for v in rms_norm],
        is_speech=[bool(v) for v in is_speech],
        is_breath=[bool(v) for v in is_breath],
        f0_hz=[round(float(v), 3) for v in f0_hz],
        f0_norm=[round(float(v), 5) for v in f0_norm],
        vibrato=[round(float(v), 5) for v in vibrato],
        vowel_open=[round(float(v), 5) for v in np.clip(vowel_open, 0.0, 1.0)],
        vowel_spread=[round(float(v), 5) for v in np.clip(vowel_spread, 0.0, 1.0)],
        vowel_round=[round(float(v), 5) for v in np.clip(vowel_round, 0.0, 1.0)],
    )


def analyze_music_structure(
    accompaniment_samples: np.ndarray,
    sample_rate: int,
    *,
    duration: float | None = None,
    vocal_is_speech: list[bool] | None = None,
    fps: int = DEFAULT_FPS,
) -> tuple[BeatGrid, list[MusicSection]]:
    """Extract BPM, beat/downbeat grid, 60fps onset strength, and music sections."""
    mono = np.asarray(accompaniment_samples, dtype=np.float32)
    if mono.ndim > 1:
        mono = np.mean(mono, axis=1, dtype=np.float32)

    actual_duration = (
        float(duration)
        if duration is not None
        else (float(len(mono) / sample_rate) if sample_rate > 0 else 0.0)
    )
    num_frames = compute_num_frames(actual_duration, fps=fps)
    frame_times = (np.arange(num_frames, dtype=np.float64) + 0.5) / float(fps)

    if len(mono) < 512 or actual_duration <= 0.0 or float(np.max(np.abs(mono))) < 1e-4:
        beat_grid = BeatGrid(
            bpm=120.0,
            beats=[],
            downbeats=[],
            onset_strength=[0.0] * num_frames,
        )
        sections = (
            [
                MusicSection(
                    section_type=MusicSectionType.INSTRUMENTAL,
                    start=0.0,
                    end=actual_duration,
                    energy_mean=0.0,
                    label="instrumental_1",
                )
            ]
            if actual_duration > 0.0
            else []
        )
        return beat_grid, sections

    hop_length = 512
    onset_env_raw = librosa.onset.onset_strength(y=mono, sr=sample_rate, hop_length=hop_length)
    onset_times = librosa.frames_to_time(
        np.arange(len(onset_env_raw)), sr=sample_rate, hop_length=hop_length
    )

    if len(onset_times) >= 2:
        onset_60 = np.interp(frame_times, onset_times, onset_env_raw)
    else:
        onset_60 = np.zeros(num_frames, dtype=np.float64)

    max_onset = float(np.max(onset_60))
    if max_onset > 1e-6:
        onset_ref = max(float(np.percentile(onset_60[onset_60 > 0], 98)), 1e-6)
        onset_norm = np.clip(onset_60 / onset_ref, 0.0, 1.0)
    else:
        onset_norm = np.zeros(num_frames, dtype=np.float64)

    # Beat tracking via librosa
    try:
        tempo_raw, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_env_raw,
            sr=sample_rate,
            hop_length=hop_length,
            units="frames",
            trim=False,
        )
        tempo_arr = np.asarray(tempo_raw, dtype=np.float64).reshape(-1)
        bpm = float(tempo_arr[0]) if tempo_arr.size > 0 and np.isfinite(tempo_arr[0]) else 120.0
        beat_times_arr = librosa.frames_to_time(beat_frames, sr=sample_rate, hop_length=hop_length)
        beats = [
            round(float(t), 4)
            for t in beat_times_arr
            if 0.0 <= float(t) <= actual_duration
        ]
    except Exception as exc:
        logger.warning("librosa.beat.beat_track failed (%s); using fallback 120 BPM", exc)
        bpm = 120.0
        beats = []

    if bpm <= 1.0:
        bpm = 120.0
    else:
        bpm = float(np.clip(bpm, 40.0, 240.0))

    # Infer 4/4 downbeats by picking the phase (0..3) with strongest onset + bass energy
    downbeats = _estimate_downbeats(beats, onset_60, frame_times, mono, sample_rate)

    beat_grid = BeatGrid(
        bpm=round(bpm, 2),
        beats=beats,
        downbeats=downbeats,
        onset_strength=[round(float(v), 5) for v in onset_norm],
    )

    sections = _segment_music_sections(
        mono=mono,
        sample_rate=sample_rate,
        duration=actual_duration,
        downbeats=downbeats,
        vocal_is_speech=vocal_is_speech,
        fps=fps,
    )
    return beat_grid, sections


def _estimate_downbeats(
    beats: list[float],
    onset_60: np.ndarray,
    frame_times: np.ndarray,
    mono: np.ndarray,
    sample_rate: int,
) -> list[float]:
    if not beats:
        return []
    if len(beats) < 4:
        return [beats[0]]

    # Score each beat by local onset strength + low-frequency kick/bass punch
    beat_scores = np.zeros(len(beats), dtype=np.float64)
    win = max(1, int(round(0.05 * sample_rate)))
    n_samples = len(mono)

    # Simple low-pass for bass energy
    try:
        sos = signal.butter(2, 180.0 / (0.5 * sample_rate), btype="low", output="sos")
        bass = signal.sosfilt(sos, mono)
    except Exception:
        bass = mono

    for idx, t in enumerate(beats):
        f_idx = int(np.searchsorted(frame_times, t))
        f_idx = min(max(f_idx, 0), len(onset_60) - 1)
        onset_val = float(onset_60[f_idx])

        s_idx = int(round(t * sample_rate))
        s_lo = max(0, s_idx - win // 2)
        s_hi = min(n_samples, s_idx + win)
        bass_val = float(np.sqrt(np.mean(bass[s_lo:s_hi] ** 2))) if s_hi > s_lo else 0.0
        beat_scores[idx] = onset_val + 4.0 * bass_val

    phase_means = [float(np.mean(beat_scores[phase::4])) for phase in range(4)]
    best_phase = int(np.argmax(phase_means))
    return [beats[i] for i in range(best_phase, len(beats), 4)]


def _segment_music_sections(
    *,
    mono: np.ndarray,
    sample_rate: int,
    duration: float,
    downbeats: list[float],
    vocal_is_speech: list[bool] | None,
    fps: int,
) -> list[MusicSection]:
    if duration <= 0.0:
        return []

    # Build candidate boundaries on 2-bar or 4-bar downbeats, or ~4s chunks for short clips
    target_block = 4.0 if duration < 24.0 else 8.0
    boundaries = [0.0]
    if len(downbeats) >= 2:
        last_b = 0.0
        for db in downbeats:
            if db - last_b >= target_block * 0.75 and duration - db >= target_block * 0.5:
                boundaries.append(float(db))
                last_b = float(db)
    else:
        t = target_block
        while duration - t >= target_block * 0.5:
            boundaries.append(float(t))
            t += target_block
    boundaries.append(float(duration))

    # Compute per-block accompaniment RMS energy and vocal presence ratio
    block_energies: list[float] = []
    block_vocal_ratios: list[float] = []
    n_samples = len(mono)

    for b_start, b_end in zip(boundaries[:-1], boundaries[1:], strict=True):
        s0 = max(0, min(n_samples, int(round(b_start * sample_rate))))
        s1 = max(s0 + 1, min(n_samples, int(round(b_end * sample_rate))))
        seg = mono[s0:s1]
        rms = float(np.sqrt(np.mean(seg**2))) if seg.size > 0 else 0.0
        block_energies.append(rms)

        if vocal_is_speech:
            f0 = max(0, min(len(vocal_is_speech), int(round(b_start * fps))))
            f1 = max(f0 + 1, min(len(vocal_is_speech), int(round(b_end * fps))))
            v_slice = vocal_is_speech[f0:f1]
            v_ratio = float(sum(1 for v in v_slice if v) / max(1, len(v_slice)))
        else:
            v_ratio = 1.0  # If no vocal VAD supplied, classify purely by energy
        block_vocal_ratios.append(v_ratio)

    max_e = max(block_energies) if block_energies else 1.0
    norm_energies = [float(e / max_e) if max_e > 1e-6 else 0.0 for e in block_energies]

    # Quantiles over vocal-active blocks (or all blocks if none)
    vocal_energies = [
        e for e, vr in zip(norm_energies, block_vocal_ratios, strict=True) if vr >= 0.15
    ] or norm_energies
    q_high = float(np.percentile(vocal_energies, 70))
    q_mid = float(np.percentile(vocal_energies, 40))

    raw_labels: list[MusicSectionType] = []
    num_blocks = len(norm_energies)
    for idx in range(num_blocks):
        energy = norm_energies[idx]
        v_ratio = block_vocal_ratios[idx]

        if vocal_is_speech is not None and v_ratio < 0.15:
            if idx == 0:
                raw_labels.append(MusicSectionType.INTRO)
            elif idx == num_blocks - 1:
                raw_labels.append(MusicSectionType.OUTRO)
            else:
                raw_labels.append(MusicSectionType.INSTRUMENTAL)
        else:
            if energy >= max(q_high, 0.65):
                raw_labels.append(MusicSectionType.CHORUS)
            elif energy >= max(q_mid, 0.35):
                raw_labels.append(MusicSectionType.PRE_CHORUS)
            else:
                raw_labels.append(MusicSectionType.VERSE)

    # Refine pre_chorus: only keep pre_chorus when it builds into a chorus or has rising energy
    for idx, sec_type in enumerate(raw_labels):
        if sec_type == MusicSectionType.PRE_CHORUS:
            has_following_chorus = (idx + 1 < num_blocks) and (
                raw_labels[idx + 1] == MusicSectionType.CHORUS
            )
            if not has_following_chorus and norm_energies[idx] < 0.55:
                raw_labels[idx] = MusicSectionType.VERSE

    # Merge adjacent blocks with identical section_type
    merged_raw: list[tuple[MusicSectionType, float, float, float]] = []
    for idx in range(num_blocks):
        sec_type = raw_labels[idx]
        start_t = round(float(boundaries[idx]), 4)
        end_t = round(float(boundaries[idx + 1]), 4)
        energy = round(float(np.clip(norm_energies[idx], 0.0, 1.0)), 4)

        if merged_raw and merged_raw[-1][0] == sec_type:
            prev_type, prev_start, prev_end, prev_e = merged_raw[-1]
            prev_dur = max(1e-6, prev_end - prev_start)
            cur_dur = max(1e-6, end_t - start_t)
            weighted_e = (prev_e * prev_dur + energy * cur_dur) / (prev_dur + cur_dur)
            merged_raw[-1] = (
                prev_type,
                prev_start,
                end_t,
                round(float(np.clip(weighted_e, 0.0, 1.0)), 4),
            )
        else:
            merged_raw.append((sec_type, start_t, end_t, energy))

    counts: dict[MusicSectionType, int] = {}
    sections: list[MusicSection] = []
    for sec_type, start_t, end_t, energy in merged_raw:
        counts[sec_type] = counts.get(sec_type, 0) + 1
        sections.append(
            MusicSection(
                section_type=sec_type,
                start=start_t,
                end=end_t,
                energy_mean=energy,
                label=f"{sec_type.value}_{counts[sec_type]}",
            )
        )
    return sections
