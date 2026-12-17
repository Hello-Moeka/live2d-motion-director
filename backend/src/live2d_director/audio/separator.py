"""Vocal/accompaniment separation with CUDA ML backends and spectral fallback."""

from __future__ import annotations

import importlib.util
import logging
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf
from scipy import signal

from live2d_director.audio.loader import (
    ANALYSIS_SAMPLE_RATE,
    ASR_SAMPLE_RATE,
    LoadedAudio,
    load_wav_stereo_or_mono,
    run_ffmpeg_convert,
)

logger = logging.getLogger(__name__)

SeparatorBackend = Literal["auto", "demucs", "audio_separator", "spectral_center"]


@dataclass(slots=True)
class SeparationResult:
    """Result of vocal/accompaniment separation or dry vocal passthrough."""

    vocals_44k_path: Path
    vocals_16k_path: Path
    accompaniment_44k_path: Path | None
    backend: str
    separated: bool
    cached: bool
    warning: str | None = None


def detect_has_accompaniment(samples: np.ndarray, sample_rate: int) -> bool:
    """Heuristic check for whether an audio clip likely contains accompaniment.

    Checks stereo side energy and wide sub-bass/high-frequency instrumental presence.
    """
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return False

    # Stereo side-to-mid ratio: dry vocal recordings are usually mono or tightly panned center
    stereo_side_ratio = 0.0
    if arr.ndim == 2 and arr.shape[1] >= 2:
        left = arr[:, 0]
        right = arr[:, 1]
        mid = 0.5 * (left + right)
        side = 0.5 * (left - right)
        mid_rms = float(np.sqrt(np.mean(mid**2)) + 1e-9)
        side_rms = float(np.sqrt(np.mean(side**2)))
        stereo_side_ratio = side_rms / mid_rms
        mono = mid
    else:
        mono = arr.reshape(-1)

    if float(np.max(np.abs(mono))) < 1e-4:
        return False

    # Sub-bass (< 95 Hz) vs vocal core (180 - 3500 Hz) energy ratio
    nperseg = min(4096, len(mono))
    freqs, psd = signal.welch(mono, fs=sample_rate, nperseg=nperseg)
    sub_bass = float(np.sum(psd[(freqs >= 25.0) & (freqs < 95.0)]))
    vocal_core = float(np.sum(psd[(freqs >= 180.0) & (freqs <= 3500.0)]) + 1e-12)
    sub_bass_ratio = sub_bass / vocal_core

    return stereo_side_ratio > 0.16 or sub_bass_ratio > 0.35


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _is_cuda_available() -> bool:
    if not _has_module("torch"):
        return False
    try:
        import torch  # type: ignore[import-not-found]

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def separate_spectral_center(
    samples: np.ndarray,
    sample_rate: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure numpy/scipy fallback vocal/accompaniment separation.

    - For stereo signals: uses center-channel similarity masking weighted by vocal band.
    - For mono signals: uses vocal-band + smooth harmonic spectral masking.
    Returns (vocals_mono, accompaniment_mono) as float32 arrays matching input length.
    """
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty

    is_stereo = arr.ndim == 2 and arr.shape[1] >= 2
    if is_stereo:
        left = arr[:, 0]
        right = arr[:, 1]
        mid = 0.5 * (left + right)
        n_samples = len(mid)
    else:
        mid = arr.reshape(-1)
        left = mid
        right = mid
        n_samples = len(mid)

    nperseg = min(2048, max(256, n_samples))
    noverlap = nperseg * 3 // 4

    freqs, _, z_mid = signal.stft(mid, fs=sample_rate, nperseg=nperseg, noverlap=noverlap)

    # Smooth vocal frequency weight (emphasizes 110Hz - 5500Hz human vocal formant range)
    low_roll = 1.0 / (1.0 + np.exp(-(freqs - 110.0) / 25.0))
    high_roll = 1.0 / (1.0 + np.exp((freqs - 5800.0) / 600.0))
    vocal_band = (low_roll * high_roll).astype(np.float32)[:, None]

    if is_stereo:
        _, _, z_left = signal.stft(left, fs=sample_rate, nperseg=nperseg, noverlap=noverlap)
        _, _, z_right = signal.stft(right, fs=sample_rate, nperseg=nperseg, noverlap=noverlap)
        diff_mag = np.abs(z_left - z_right)
        sum_mag = np.abs(z_left) + np.abs(z_right) + 1e-8
        # High when L and R are similar (center-panned vocal), low when panned/wide stereo
        center_sim = np.clip(1.0 - (diff_mag / sum_mag), 0.0, 1.0)
        # Check if stereo channels actually differ; if identical, fall back to mono mask
        if float(np.mean(diff_mag / sum_mag)) > 0.03:
            vocal_mask = np.clip((center_sim**1.6) * vocal_band, 0.0, 1.0)
        else:
            vocal_mask = _mono_vocal_mask(z_mid, vocal_band)
    else:
        vocal_mask = _mono_vocal_mask(z_mid, vocal_band)

    z_vocals = z_mid * vocal_mask
    z_accomp = z_mid * (1.0 - vocal_mask)

    _, vocals = signal.istft(z_vocals, fs=sample_rate, nperseg=nperseg, noverlap=noverlap)
    _, accomp = signal.istft(z_accomp, fs=sample_rate, nperseg=nperseg, noverlap=noverlap)

    vocals = np.asarray(vocals[:n_samples], dtype=np.float32)
    accomp = np.asarray(accomp[:n_samples], dtype=np.float32)
    if len(vocals) < n_samples:
        vocals = np.pad(vocals, (0, n_samples - len(vocals)))
    if len(accomp) < n_samples:
        accomp = np.pad(accomp, (0, n_samples - len(accomp)))

    vocals = np.clip(vocals, -1.0, 1.0)
    accomp = np.clip(accomp, -1.0, 1.0)
    return vocals, accomp


def _mono_vocal_mask(z_mid: np.ndarray, vocal_band: np.ndarray) -> np.ndarray:
    """Compute a soft harmonic vocal mask for mono signals using median filtering."""
    mag = np.abs(z_mid)
    if mag.shape[1] >= 5 and mag.shape[0] >= 5:
        # Horizontal median emphasizes tonal/harmonic vocal tracks; vertical emphasizes percussive
        harm = signal.medfilt2d(mag, kernel_size=(1, 9))
        perc = signal.medfilt2d(mag, kernel_size=(9, 1))
        h_ratio = (harm**2) / (harm**2 + perc**2 + 1e-10)
    else:
        h_ratio = np.full_like(mag, 0.75)

    mask = np.clip(vocal_band * (0.25 + 0.75 * h_ratio), 0.0, 1.0)
    return mask.astype(np.float32)


class VocalSeparator:
    """Separates vocals and accompaniment with SHA256 caching and graceful fallback."""

    def __init__(
        self,
        *,
        preferred_backend: SeparatorBackend = "auto",
        demucs_model: str = "htdemucs",
        ffmpeg_bin: str = "ffmpeg",
    ) -> None:
        self.preferred_backend = preferred_backend
        self.demucs_model = demucs_model
        self.ffmpeg_bin = ffmpeg_bin

    def separate(
        self,
        loaded: LoadedAudio,
        *,
        separate_vocals: bool | None = False,
        backend: SeparatorBackend | None = None,
        force_recompute: bool = False,
    ) -> SeparationResult:
        """Return vocals & optional accompaniment paths.

        - If `separate_vocals=False`: zero-cost dry vocal passthrough.
        - If `separate_vocals=None`: auto-detects accompaniment using stereo/spectral heuristics.
        - If `separate_vocals=True`: runs vocal separation and caches results by audio SHA256.
        """
        should_separate = separate_vocals
        if should_separate is None:
            stereo_samples, sr = load_wav_stereo_or_mono(loaded.wav_stereo_44k_path)
            should_separate = detect_has_accompaniment(stereo_samples, sr)
            logger.info(
                "Auto accompaniment detection for %s: %s",
                loaded.source_path.name,
                should_separate,
            )

        if not should_separate:
            return SeparationResult(
                vocals_44k_path=loaded.wav_44k_path,
                vocals_16k_path=loaded.wav_16k_path,
                accompaniment_44k_path=None,
                backend="passthrough",
                separated=False,
                cached=False,
            )

        chosen = backend or self.preferred_backend
        resolved_backend, warning = self._resolve_backend(chosen)

        sep_dir = loaded.cache_dir / "separated" / resolved_backend
        sep_dir.mkdir(parents=True, exist_ok=True)
        vocals_44k = sep_dir / "vocals_44k.wav"
        vocals_16k = sep_dir / "vocals_16k.wav"
        accomp_44k = sep_dir / "accompaniment_44k.wav"

        if (
            not force_recompute
            and vocals_44k.is_file()
            and vocals_44k.stat().st_size > 44
            and vocals_16k.is_file()
            and vocals_16k.stat().st_size > 44
            and accomp_44k.is_file()
            and accomp_44k.stat().st_size > 44
        ):
            return SeparationResult(
                vocals_44k_path=vocals_44k,
                vocals_16k_path=vocals_16k,
                accompaniment_44k_path=accomp_44k,
                backend=resolved_backend,
                separated=True,
                cached=True,
                warning=warning,
            )

        if resolved_backend == "demucs":
            try:
                self._run_demucs(loaded.wav_stereo_44k_path, sep_dir, vocals_44k, vocals_16k, accomp_44k)
                return SeparationResult(
                    vocals_44k_path=vocals_44k,
                    vocals_16k_path=vocals_16k,
                    accompaniment_44k_path=accomp_44k,
                    backend="demucs",
                    separated=True,
                    cached=False,
                )
            except Exception as exc:
                warning = (
                    f"Demucs separation failed ({exc}); fell back to spectral_center filter."
                )
                logger.warning(warning)
                resolved_backend = "spectral_center"
                sep_dir = loaded.cache_dir / "separated" / resolved_backend
                sep_dir.mkdir(parents=True, exist_ok=True)
                vocals_44k = sep_dir / "vocals_44k.wav"
                vocals_16k = sep_dir / "vocals_16k.wav"
                accomp_44k = sep_dir / "accompaniment_44k.wav"

        elif resolved_backend == "audio_separator":
            try:
                self._run_audio_separator(
                    loaded.wav_stereo_44k_path, sep_dir, vocals_44k, vocals_16k, accomp_44k
                )
                return SeparationResult(
                    vocals_44k_path=vocals_44k,
                    vocals_16k_path=vocals_16k,
                    accompaniment_44k_path=accomp_44k,
                    backend="audio_separator",
                    separated=True,
                    cached=False,
                )
            except Exception as exc:
                warning = (
                    f"audio-separator failed ({exc}); fell back to spectral_center filter."
                )
                logger.warning(warning)
                resolved_backend = "spectral_center"
                sep_dir = loaded.cache_dir / "separated" / resolved_backend
                sep_dir.mkdir(parents=True, exist_ok=True)
                vocals_44k = sep_dir / "vocals_44k.wav"
                vocals_16k = sep_dir / "vocals_16k.wav"
                accomp_44k = sep_dir / "accompaniment_44k.wav"

        # Spectral center fallback
        self._run_spectral_center(loaded.wav_stereo_44k_path, vocals_44k, vocals_16k, accomp_44k)
        return SeparationResult(
            vocals_44k_path=vocals_44k,
            vocals_16k_path=vocals_16k,
            accompaniment_44k_path=accomp_44k,
            backend="spectral_center",
            separated=True,
            cached=False,
            warning=warning,
        )

    def _resolve_backend(self, requested: SeparatorBackend) -> tuple[str, str | None]:
        if requested == "spectral_center":
            return "spectral_center", None

        if requested == "demucs":
            if _has_module("demucs"):
                return "demucs", None
            msg = (
                "Demucs is not installed (install optional extra 'ml'). "
                "Falling back to spectral_center vocal enhancement filter."
            )
            logger.warning(msg)
            return "spectral_center", msg

        if requested == "audio_separator":
            if _has_module("audio_separator"):
                return "audio_separator", None
            msg = (
                "audio-separator is not installed (install optional extra 'ml'). "
                "Falling back to spectral_center vocal enhancement filter."
            )
            logger.warning(msg)
            return "spectral_center", msg

        # auto selection: prefer CUDA-accelerated demucs, then audio-separator, else spectral_center
        if _has_module("demucs"):
            return "demucs", None
        if _has_module("audio_separator"):
            return "audio_separator", None

        msg = (
            "Neither 'demucs' nor 'audio-separator' is installed. "
            "Install optional ML dependencies for GPU-accelerated separation; "
            "using lightweight spectral_center vocal filter fallback."
        )
        logger.warning(msg)
        return "spectral_center", msg

    def _run_demucs(
        self,
        stereo_wav: Path,
        sep_dir: Path,
        vocals_44k: Path,
        vocals_16k: Path,
        accomp_44k: Path,
    ) -> None:
        device = "cuda" if _is_cuda_available() else "cpu"
        raw_out = sep_dir / "demucs_raw"
        raw_out.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "demucs",
            "--two-stems=vocals",
            "-n",
            self.demucs_model,
            "-d",
            device,
            "-o",
            str(raw_out),
            str(stereo_wav),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"demucs exited with {proc.returncode}: {proc.stderr.strip()}")

        stem_dir = raw_out / self.demucs_model / stereo_wav.stem
        raw_vocals = stem_dir / "vocals.wav"
        raw_no_vocals = stem_dir / "no_vocals.wav"
        if not raw_vocals.is_file() or not raw_no_vocals.is_file():
            raise RuntimeError(f"Expected Demucs stems missing in {stem_dir}")

        run_ffmpeg_convert(
            raw_vocals,
            vocals_44k,
            sample_rate=ANALYSIS_SAMPLE_RATE,
            channels=1,
            ffmpeg_bin=self.ffmpeg_bin,
        )
        run_ffmpeg_convert(
            raw_vocals,
            vocals_16k,
            sample_rate=ASR_SAMPLE_RATE,
            channels=1,
            ffmpeg_bin=self.ffmpeg_bin,
        )
        run_ffmpeg_convert(
            raw_no_vocals,
            accomp_44k,
            sample_rate=ANALYSIS_SAMPLE_RATE,
            channels=1,
            ffmpeg_bin=self.ffmpeg_bin,
        )

    def _run_audio_separator(
        self,
        stereo_wav: Path,
        sep_dir: Path,
        vocals_44k: Path,
        vocals_16k: Path,
        accomp_44k: Path,
    ) -> None:
        from audio_separator.separator import Separator  # type: ignore[import-not-found]

        raw_out = sep_dir / "audio_separator_raw"
        raw_out.mkdir(parents=True, exist_ok=True)
        sep = Separator(output_dir=str(raw_out), output_format="WAV")
        sep.load_model()
        output_files = sep.separate(str(stereo_wav))

        raw_vocals: Path | None = None
        raw_inst: Path | None = None
        for file_name in output_files:
            candidate = Path(file_name)
            if not candidate.is_absolute():
                candidate = raw_out / candidate
            lower = candidate.name.lower()
            if "vocal" in lower and "no_vocal" not in lower:
                raw_vocals = candidate
            elif "inst" in lower or "no_vocal" in lower or "accomp" in lower:
                raw_inst = candidate

        if raw_vocals is None or raw_inst is None:
            raise RuntimeError(f"audio-separator did not yield vocal+inst stems: {output_files}")

        run_ffmpeg_convert(
            raw_vocals,
            vocals_44k,
            sample_rate=ANALYSIS_SAMPLE_RATE,
            channels=1,
            ffmpeg_bin=self.ffmpeg_bin,
        )
        run_ffmpeg_convert(
            raw_vocals,
            vocals_16k,
            sample_rate=ASR_SAMPLE_RATE,
            channels=1,
            ffmpeg_bin=self.ffmpeg_bin,
        )
        run_ffmpeg_convert(
            raw_inst,
            accomp_44k,
            sample_rate=ANALYSIS_SAMPLE_RATE,
            channels=1,
            ffmpeg_bin=self.ffmpeg_bin,
        )

    def _run_spectral_center(
        self,
        stereo_wav: Path,
        vocals_44k: Path,
        vocals_16k: Path,
        accomp_44k: Path,
    ) -> None:
        samples, sr = load_wav_stereo_or_mono(stereo_wav)
        vocals, accomp = separate_spectral_center(samples, sr)

        sf.write(str(vocals_44k), vocals, sr, subtype="PCM_16")
        sf.write(str(accomp_44k), accomp, sr, subtype="PCM_16")

        # Resample vocals to 16kHz mono for ASR without needing an extra ffmpeg call if possible
        if sr == ASR_SAMPLE_RATE:
            vocals_16 = vocals
        else:
            vocals_16 = signal.resample_poly(vocals, ASR_SAMPLE_RATE, sr).astype(np.float32)
            vocals_16 = np.clip(vocals_16, -1.0, 1.0)
        sf.write(str(vocals_16k), vocals_16, ASR_SAMPLE_RATE, subtype="PCM_16")
