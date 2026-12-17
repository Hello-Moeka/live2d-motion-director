"""FFmpeg-based audio normalization, SHA256 caching, and waveform peak extraction."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from live2d_director.schemas.audio import WaveformPeaks

logger = logging.getLogger(__name__)

ANALYSIS_SAMPLE_RATE = 44100
ASR_SAMPLE_RATE = 16000
DEFAULT_PEAK_BUCKETS = 2000

SUPPORTED_AUDIO_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".flac",
    ".m4a",
    ".aac",
    ".ogg",
    ".opus",
    ".wma",
    ".webm",
    ".mp4",
}


class AudioLoadError(RuntimeError):
    """Raised when an audio file cannot be read or decoded via FFmpeg."""


@dataclass(slots=True)
class LoadedAudio:
    """Normalized audio artifacts and metadata backed by SHA256 disk cache."""

    source_path: Path
    sha256: str
    cache_dir: Path
    wav_44k_path: Path
    wav_16k_path: Path
    wav_stereo_44k_path: Path
    duration: float
    sample_rate: int
    channels: int
    waveform_peaks: WaveformPeaks
    cached: bool = False


def compute_file_sha256(file_path: str | Path, chunk_size: int = 65536) -> str:
    """Compute SHA256 hex digest of a file in streaming chunks."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def ensure_ffmpeg_available(ffmpeg_bin: str = "ffmpeg") -> str:
    """Verify that ffmpeg is reachable on PATH or at the given path."""
    resolved = shutil.which(ffmpeg_bin)
    if resolved is None:
        candidate = Path(ffmpeg_bin)
        if candidate.is_file():
            return str(candidate)
        raise AudioLoadError(
            f"FFmpeg executable '{ffmpeg_bin}' was not found on PATH. "
            "Please install FFmpeg and ensure it is accessible."
        )
    return resolved


def run_ffmpeg_convert(
    source_path: Path,
    target_path: Path,
    *,
    sample_rate: int,
    channels: int,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Transcode any FFmpeg-supported audio file to standardized PCM WAV."""
    executable = ensure_ffmpeg_available(ffmpeg_bin)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(".tmp.wav")

    cmd = [
        executable,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        str(tmp_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise AudioLoadError(f"Failed to invoke FFmpeg: {exc}") from exc

    if proc.returncode != 0 or not tmp_path.is_file() or tmp_path.stat().st_size == 0:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        stderr = (proc.stderr or "").strip()
        raise AudioLoadError(
            f"FFmpeg failed to decode '{source_path}' (exit={proc.returncode}): {stderr}"
        )

    tmp_path.replace(target_path)
    return target_path


def extract_waveform_peaks(
    samples: np.ndarray,
    sample_rate: int,
    num_buckets: int = DEFAULT_PEAK_BUCKETS,
) -> WaveformPeaks:
    """Compute min/max waveform peaks across evenly spaced time buckets."""
    mono = np.asarray(samples, dtype=np.float32)
    if mono.ndim > 1:
        mono = np.mean(mono, axis=1, dtype=np.float32)

    total_samples = int(mono.shape[0])
    duration = float(total_samples / sample_rate) if sample_rate > 0 else 0.0
    buckets = max(1, int(num_buckets))

    if total_samples == 0:
        zeros = [0.0] * buckets
        return WaveformPeaks(
            sample_rate=sample_rate,
            duration=0.0,
            num_buckets=buckets,
            mins=zeros,
            maxs=list(zeros),
        )

    clipped = np.clip(mono, -1.0, 1.0)
    if total_samples >= buckets:
        edges = np.linspace(0, total_samples, buckets + 1, dtype=np.int64)
        starts = edges[:-1]
        ends = np.maximum(edges[1:], starts + 1)
        # Fast vectorized reduction via reduceat when bucket starts are strictly increasing
        if np.all(starts[1:] > starts[:-1]):
            mins_arr = np.minimum.reduceat(clipped, starts)
            maxs_arr = np.maximum.reduceat(clipped, starts)
        else:
            mins_arr = np.empty(buckets, dtype=np.float32)
            maxs_arr = np.empty(buckets, dtype=np.float32)
            for idx in range(buckets):
                seg = clipped[starts[idx] : ends[idx]]
                mins_arr[idx] = float(np.min(seg))
                maxs_arr[idx] = float(np.max(seg))
    else:
        indices = np.linspace(0, total_samples - 1, buckets, dtype=np.int64)
        sampled = clipped[indices]
        mins_arr = sampled
        maxs_arr = sampled

    mins = [round(float(v), 5) for v in mins_arr]
    maxs = [round(float(v), 5) for v in maxs_arr]
    return WaveformPeaks(
        sample_rate=sample_rate,
        duration=duration,
        num_buckets=buckets,
        mins=mins,
        maxs=maxs,
    )


def load_wav_mono(path: str | Path) -> tuple[np.ndarray, int]:
    """Load a WAV file as float32 mono array and its sample rate."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1, dtype=np.float32)
    return arr, int(sr)


def load_wav_stereo_or_mono(path: str | Path) -> tuple[np.ndarray, int]:
    """Load a WAV file preserving channels as float32."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return np.asarray(data, dtype=np.float32), int(sr)


class AudioLoader:
    """Standardizes incoming audio via FFmpeg and manages SHA256 disk caches."""

    def __init__(
        self,
        cache_root: str | Path,
        *,
        ffmpeg_bin: str = "ffmpeg",
        peak_buckets: int = DEFAULT_PEAK_BUCKETS,
    ) -> None:
        self.cache_root = Path(cache_root)
        self.ffmpeg_bin = ffmpeg_bin
        self.peak_buckets = max(1, int(peak_buckets))

    def load(
        self,
        audio_path: str | Path,
        *,
        peak_buckets: int | None = None,
        force_redecode: bool = False,
    ) -> LoadedAudio:
        """Normalize an audio file to 44.1kHz mono/stereo and 16kHz mono with caching."""
        source = Path(audio_path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Audio file not found: {source}")

        buckets = self.peak_buckets if peak_buckets is None else max(1, int(peak_buckets))
        sha256 = compute_file_sha256(source)
        entry_dir = self.cache_root / sha256
        entry_dir.mkdir(parents=True, exist_ok=True)

        wav_44k = entry_dir / "audio_44k.wav"
        wav_16k = entry_dir / "audio_16k.wav"
        wav_stereo_44k = entry_dir / "audio_44k_stereo.wav"
        meta_path = entry_dir / "metadata.json"
        peaks_path = entry_dir / f"waveform_peaks_{buckets}.json"

        cache_ready = (
            not force_redecode
            and wav_44k.is_file()
            and wav_44k.stat().st_size > 44
            and wav_16k.is_file()
            and wav_16k.stat().st_size > 44
            and wav_stereo_44k.is_file()
            and wav_stereo_44k.stat().st_size > 44
            and meta_path.is_file()
        )

        if cache_ready:
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                duration = float(meta["duration"])
                channels = int(meta.get("channels", 1))
                peaks = self._load_or_build_peaks(wav_44k, peaks_path, buckets)
                return LoadedAudio(
                    source_path=source,
                    sha256=sha256,
                    cache_dir=entry_dir,
                    wav_44k_path=wav_44k,
                    wav_16k_path=wav_16k,
                    wav_stereo_44k_path=wav_stereo_44k,
                    duration=duration,
                    sample_rate=ANALYSIS_SAMPLE_RATE,
                    channels=channels,
                    waveform_peaks=peaks,
                    cached=True,
                )
            except (KeyError, ValueError, OSError, json.JSONDecodeError) as exc:
                logger.warning("Corrupt audio cache for %s, re-decoding: %s", sha256[:12], exc)

        # Probe source channel count if soundfile understands it; otherwise default to 2
        orig_channels = self._probe_channels(source)

        run_ffmpeg_convert(
            source,
            wav_44k,
            sample_rate=ANALYSIS_SAMPLE_RATE,
            channels=1,
            ffmpeg_bin=self.ffmpeg_bin,
        )
        run_ffmpeg_convert(
            source,
            wav_16k,
            sample_rate=ASR_SAMPLE_RATE,
            channels=1,
            ffmpeg_bin=self.ffmpeg_bin,
        )
        run_ffmpeg_convert(
            source,
            wav_stereo_44k,
            sample_rate=ANALYSIS_SAMPLE_RATE,
            channels=2,
            ffmpeg_bin=self.ffmpeg_bin,
        )

        samples_44k, sr = load_wav_mono(wav_44k)
        duration = float(len(samples_44k) / sr) if sr > 0 else 0.0
        peaks = extract_waveform_peaks(samples_44k, sr, num_buckets=buckets)

        self._write_json_atomic(
            meta_path,
            {
                "sha256": sha256,
                "source_name": source.name,
                "duration": duration,
                "sample_rate": sr,
                "channels": orig_channels,
            },
        )
        self._write_json_atomic(
            peaks_path,
            {
                "sample_rate": peaks.sample_rate,
                "duration": peaks.duration,
                "num_buckets": peaks.num_buckets,
                "mins": peaks.mins,
                "maxs": peaks.maxs,
            },
        )

        return LoadedAudio(
            source_path=source,
            sha256=sha256,
            cache_dir=entry_dir,
            wav_44k_path=wav_44k,
            wav_16k_path=wav_16k,
            wav_stereo_44k_path=wav_stereo_44k,
            duration=duration,
            sample_rate=sr,
            channels=orig_channels,
            waveform_peaks=peaks,
            cached=False,
        )

    def _load_or_build_peaks(
        self,
        wav_44k: Path,
        peaks_path: Path,
        buckets: int,
    ) -> WaveformPeaks:
        if peaks_path.is_file():
            raw = json.loads(peaks_path.read_text(encoding="utf-8"))
            if int(raw.get("num_buckets", 0)) == buckets:
                return WaveformPeaks(
                    sample_rate=int(raw["sample_rate"]),
                    duration=float(raw["duration"]),
                    num_buckets=buckets,
                    mins=[float(v) for v in raw["mins"]],
                    maxs=[float(v) for v in raw["maxs"]],
                )

        samples_44k, sr = load_wav_mono(wav_44k)
        peaks = extract_waveform_peaks(samples_44k, sr, num_buckets=buckets)
        self._write_json_atomic(
            peaks_path,
            {
                "sample_rate": peaks.sample_rate,
                "duration": peaks.duration,
                "num_buckets": peaks.num_buckets,
                "mins": peaks.mins,
                "maxs": peaks.maxs,
            },
        )
        return peaks

    @staticmethod
    def _probe_channels(source: Path) -> int:
        try:
            info = sf.info(str(source))
            return max(1, int(info.channels))
        except Exception:
            return 2

    @staticmethod
    def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
        tmp = path.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
