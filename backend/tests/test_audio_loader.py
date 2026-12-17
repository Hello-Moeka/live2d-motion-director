"""Unit tests for FFmpeg audio loader, SHA256 cache, waveform peaks, and vocal separation."""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from live2d_director.audio import loader as loader_mod
from live2d_director.audio import separator as separator_mod
from live2d_director.audio.loader import (
    ANALYSIS_SAMPLE_RATE,
    ASR_SAMPLE_RATE,
    AudioLoader,
    AudioLoadError,
    compute_file_sha256,
    extract_waveform_peaks,
    load_wav_mono,
)
from live2d_director.audio.separator import (
    VocalSeparator,
    detect_has_accompaniment,
    separate_spectral_center,
)


def _write_sine_wav(
    path: Path,
    *,
    duration: float = 1.5,
    sr: int = 24000,
    freq: float = 440.0,
    stereo: bool = False,
) -> Path:
    t = np.arange(int(round(duration * sr)), dtype=np.float32) / sr
    wave = 0.5 * np.sin(2.0 * np.pi * freq * t)
    if stereo:
        right = 0.5 * np.sin(2.0 * np.pi * (freq * 1.25) * t)
        data = np.stack([wave, right], axis=1)
    else:
        data = wave
    sf.write(str(path), data, sr, subtype="PCM_16")
    return path


def test_audio_loader_standardizes_wav_and_reuses_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _write_sine_wav(tmp_path / "input_24k.wav", duration=1.5, sr=24000, stereo=True)
    cache_dir = tmp_path / "cache"
    audio_loader = AudioLoader(cache_root=cache_dir, peak_buckets=500)

    first = audio_loader.load(src)
    assert first.cached is False
    assert first.sha256 == compute_file_sha256(src)
    assert first.sample_rate == ANALYSIS_SAMPLE_RATE
    assert abs(first.duration - 1.5) < 0.015
    assert first.wav_44k_path.is_file()
    assert first.wav_16k_path.is_file()
    assert first.wav_stereo_44k_path.is_file()

    # Check standardized sample rates and channels
    info_44k = sf.info(str(first.wav_44k_path))
    info_16k = sf.info(str(first.wav_16k_path))
    info_st = sf.info(str(first.wav_stereo_44k_path))
    assert info_44k.samplerate == ANALYSIS_SAMPLE_RATE and info_44k.channels == 1
    assert info_16k.samplerate == ASR_SAMPLE_RATE and info_16k.channels == 1
    assert info_st.samplerate == ANALYSIS_SAMPLE_RATE and info_st.channels == 2

    # Check WaveformPeaks contract
    assert first.waveform_peaks.num_buckets == 500
    assert len(first.waveform_peaks.mins) == 500
    assert len(first.waveform_peaks.maxs) == 500
    assert all(
        -1.0 <= mn <= mx <= 1.0
        for mn, mx in zip(first.waveform_peaks.mins, first.waveform_peaks.maxs, strict=True)
    )
    assert max(first.waveform_peaks.maxs) > 0.3

    # Second load MUST reuse disk cache without calling FFmpeg
    def _forbid_ffmpeg(*_args: object, **_kwargs: object) -> Path:
        raise AssertionError("FFmpeg should not be invoked when SHA256 cache is warm")

    monkeypatch.setattr(loader_mod, "run_ffmpeg_convert", _forbid_ffmpeg)
    second = audio_loader.load(src)
    assert second.cached is True
    assert second.sha256 == first.sha256
    assert second.waveform_peaks.num_buckets == 500


def test_audio_loader_decodes_mp3_and_flac_via_ffmpeg(tmp_path: Path) -> None:
    wav_src = _write_sine_wav(tmp_path / "seed.wav", duration=1.0, sr=44100)
    mp3_src = tmp_path / "sample.mp3"
    flac_src = tmp_path / "sample.flac"

    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(wav_src), str(mp3_src)],
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(wav_src), str(flac_src)],
        check=True,
    )

    audio_loader = AudioLoader(cache_root=tmp_path / "cache", peak_buckets=200)
    loaded_mp3 = audio_loader.load(mp3_src)
    loaded_flac = audio_loader.load(flac_src)

    assert abs(loaded_mp3.duration - 1.0) < 0.08
    assert abs(loaded_flac.duration - 1.0) < 0.02
    assert loaded_mp3.sha256 != loaded_flac.sha256
    assert loaded_mp3.waveform_peaks.num_buckets == 200
    assert loaded_flac.waveform_peaks.num_buckets == 200


def test_waveform_peaks_handles_short_and_silent_audio() -> None:
    short = np.array([0.0, 0.5, -0.5, 0.25], dtype=np.float32)
    peaks = extract_waveform_peaks(short, sample_rate=44100, num_buckets=20)
    assert peaks.num_buckets == 20
    assert len(peaks.mins) == 20 and len(peaks.maxs) == 20

    empty_peaks = extract_waveform_peaks(np.zeros(0, dtype=np.float32), sample_rate=44100, num_buckets=10)
    assert empty_peaks.duration == 0.0
    assert all(v == 0.0 for v in empty_peaks.mins)


def test_audio_loader_missing_and_corrupt_files(tmp_path: Path) -> None:
    audio_loader = AudioLoader(cache_root=tmp_path / "cache")
    with pytest.raises(FileNotFoundError):
        audio_loader.load(tmp_path / "does_not_exist.wav")

    corrupt = tmp_path / "corrupt.mp3"
    corrupt.write_bytes(b"not valid audio data at all")
    with pytest.raises(AudioLoadError):
        audio_loader.load(corrupt)


def test_vocal_separator_passthrough_and_spectral_fallback_cache(tmp_path: Path) -> None:
    sr = 44100
    t = np.arange(int(1.5 * sr), dtype=np.float32) / sr
    # Center-panned vocal (600 Hz) + hard-panned stereo accompaniment (200 Hz left, 900 Hz right)
    vocal = 0.45 * np.sin(2.0 * np.pi * 600.0 * t)
    left_inst = 0.40 * np.sin(2.0 * np.pi * 200.0 * t)
    right_inst = 0.40 * np.sin(2.0 * np.pi * 1400.0 * t)
    stereo_mix = np.stack([vocal + left_inst, vocal + right_inst], axis=1)

    mix_path = tmp_path / "mix.wav"
    sf.write(str(mix_path), stereo_mix, sr, subtype="PCM_16")

    loader = AudioLoader(cache_root=tmp_path / "cache")
    loaded = loader.load(mix_path)
    separator = VocalSeparator(preferred_backend="spectral_center")

    # 1. Dry vocal passthrough: zero-cost, separated=False
    dry = separator.separate(loaded, separate_vocals=False)
    assert dry.separated is False
    assert dry.backend == "passthrough"
    assert dry.vocals_44k_path == loaded.wav_44k_path
    assert dry.accompaniment_44k_path is None

    # 2. Accompaniment auto-detection detects stereo mix vs dry mono
    assert detect_has_accompaniment(stereo_mix, sr) is True
    assert detect_has_accompaniment(vocal, sr) is False

    # 3. Spectral center separation & caching
    sep1 = separator.separate(loaded, separate_vocals=True)
    assert sep1.separated is True
    assert sep1.cached is False
    assert sep1.backend == "spectral_center"
    assert sep1.vocals_44k_path.is_file()
    assert sep1.vocals_16k_path.is_file()
    assert sep1.accompaniment_44k_path is not None and sep1.accompaniment_44k_path.is_file()

    # Verify center 600Hz energy is preserved in vocals and suppressed relative to panned side
    v_audio, v_sr = load_wav_mono(sep1.vocals_44k_path)
    a_audio, _ = load_wav_mono(sep1.accompaniment_44k_path)
    assert v_sr == ANALYSIS_SAMPLE_RATE
    assert len(v_audio) == len(a_audio)

    v_spec = np.abs(np.fft.rfft(v_audio))
    a_spec = np.abs(np.fft.rfft(a_audio))
    freqs = np.fft.rfftfreq(len(v_audio), d=1.0 / v_sr)
    idx_600 = int(np.argmin(np.abs(freqs - 600.0)))
    idx_1400 = int(np.argmin(np.abs(freqs - 1400.0)))
    assert v_spec[idx_600] > a_spec[idx_600] * 1.5
    assert a_spec[idx_1400] > v_spec[idx_1400] * 1.2

    # Second call hits SHA256 cache
    sep2 = separator.separate(loaded, separate_vocals=True)
    assert sep2.cached is True
    assert sep2.vocals_44k_path == sep1.vocals_44k_path


def test_spectral_center_handles_mono_gracefully() -> None:
    sr = 44100
    t = np.arange(sr, dtype=np.float32) / sr
    mono = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    vocals, accomp = separate_spectral_center(mono, sr)
    assert len(vocals) == len(mono)
    assert len(accomp) == len(mono)
    assert float(np.sqrt(np.mean(vocals**2))) > float(np.sqrt(np.mean(accomp**2)))


def test_vocal_separator_demucs_inprocess_soundfile_chinese_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chinese_dir = tmp_path / "中文测试路径"
    chinese_dir.mkdir(parents=True)
    src = _write_sine_wav(chinese_dir / "合唱样本.wav", duration=0.5, sr=44100, stereo=True)

    loader = AudioLoader(cache_root=chinese_dir / "缓存目录")
    loaded = loader.load(src)

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr, dtype=np.float32)

        def float(self) -> _FakeTensor:
            return self

        def mean(self, dim: int | None = None) -> _FakeTensor | float:
            if dim is None:
                return float(np.mean(self.arr))
            return _FakeTensor(np.mean(self.arr, axis=dim))

        def std(self) -> float:
            return float(np.std(self.arr))

        def unsqueeze(self, dim: int) -> _FakeTensor:
            return _FakeTensor(np.expand_dims(self.arr, axis=dim))

        def detach(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

        def __sub__(self, other: float) -> _FakeTensor:
            return _FakeTensor(self.arr - other)

        def __truediv__(self, other: float) -> _FakeTensor:
            return _FakeTensor(self.arr / other)

        def __mul__(self, other: float) -> _FakeTensor:
            return _FakeTensor(self.arr * other)

        def __add__(self, other: float) -> _FakeTensor:
            return _FakeTensor(self.arr + other)

        def __getitem__(self, idx: int) -> _FakeTensor:
            return _FakeTensor(self.arr[idx])

        def sum(self, dim: int = 0) -> _FakeTensor:
            return _FakeTensor(np.sum(self.arr, axis=dim))

    class _FakeModel:
        samplerate = 44100
        audio_channels = 2
        sources = ["drums", "bass", "other", "vocals"]

        def eval(self) -> None:
            pass

        def to(self, _device: str) -> _FakeModel:
            return self

    class _NoOpCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_args: object) -> None:
            return None

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    fake_torch.from_numpy = lambda arr: _FakeTensor(arr)  # type: ignore[attr-defined]
    fake_torch.inference_mode = lambda: _NoOpCtx()  # type: ignore[attr-defined]
    fake_torch.stack = lambda items, dim=0: _FakeTensor(np.stack([i.arr for i in items], axis=dim))  # type: ignore[attr-defined]
    fake_torch.zeros_like = lambda t: _FakeTensor(np.zeros_like(t.arr))  # type: ignore[attr-defined]

    fake_demucs = types.ModuleType("demucs")
    fake_pretrained = types.ModuleType("demucs.pretrained")
    fake_pretrained.get_model = lambda _name: _FakeModel()  # type: ignore[attr-defined]
    fake_apply = types.ModuleType("demucs.apply")

    def _fake_apply_model(_model: object, wav_batch: _FakeTensor, **_kwargs: object) -> _FakeTensor:
        # wav_batch shape: (1, C, T) -> return (1, 4, C, T)
        base = wav_batch.arr[0]
        stems = np.stack([base * 0.1, base * 0.1, base * 0.2, base * 0.6], axis=0)
        return _FakeTensor(stems[None, ...])

    fake_apply.apply_model = _fake_apply_model  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "demucs", fake_demucs)
    monkeypatch.setitem(sys.modules, "demucs.pretrained", fake_pretrained)
    monkeypatch.setitem(sys.modules, "demucs.apply", fake_apply)
    monkeypatch.setattr(separator_mod, "_DEMUCS_MODEL_CACHE", {})
    monkeypatch.setattr(separator_mod, "_has_module", lambda name: name == "demucs")

    sep = VocalSeparator(preferred_backend="demucs")
    res = sep.separate(loaded, separate_vocals=True)

    assert res.backend == "demucs"
    assert res.separated is True
    assert res.vocals_44k_path.is_file()
    assert res.vocals_16k_path.is_file()
    assert res.accompaniment_44k_path is not None and res.accompaniment_44k_path.is_file()
    assert sf.info(str(res.vocals_16k_path)).samplerate == ASR_SAMPLE_RATE

