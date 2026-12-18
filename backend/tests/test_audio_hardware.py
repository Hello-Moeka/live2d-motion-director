"""Unit tests for 4-tier hardware capability detection and multi-level runtime fallbacks."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from live2d_director.audio import aligner as aligner_mod
from live2d_director.audio import hardware as hardware_mod
from live2d_director.audio import separator as separator_mod
from live2d_director.audio.aligner import ScriptAligner
from live2d_director.audio.hardware import (
    HardwareTier,
    build_hardware_profile,
    clear_hardware_profile_cache,
    detect_hardware_profile,
)
from live2d_director.audio.loader import AudioLoader
from live2d_director.audio.pipeline import AudioPipeline
from live2d_director.audio.separator import VocalSeparator
from live2d_director.config import AppSettings
from live2d_director.schemas.audio import PhonemeType


def _write_stereo_wav(path: Path, duration: float = 0.6, sr: int = 44100) -> Path:
    t = np.arange(int(round(duration * sr)), dtype=np.float32) / sr
    left = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
    right = 0.4 * np.sin(2.0 * np.pi * 660.0 * t)
    sf.write(str(path), np.stack([left, right], axis=1), sr, subtype="PCM_16")
    return path


def test_hardware_four_tier_classification_matrix() -> None:
    # 1. gpu_high: CUDA + VRAM >= 8GB
    p_high = build_hardware_profile(
        has_cuda=True,
        gpu_name="NVIDIA GeForce RTX 3090",
        gpu_vram_gb=24.0,
        cpu_cores=16,
        ram_gb=64.0,
        asr_available=True,
        demucs_available=True,
        sounddevice_available=True,
    )
    assert p_high.tier == HardwareTier.GPU_HIGH
    assert p_high.recommended_whisper_model == "medium"
    assert p_high.recommended_whisper_device == "cuda"
    assert p_high.recommended_whisper_compute_type == "float16"
    assert p_high.recommended_separator_backend == "demucs"
    assert p_high.separator_device == "cuda"
    assert "CUDA" in p_high.fallback_chain_summary

    # 2. gpu_mid: CUDA + 4GB <= VRAM < 8GB
    p_mid = build_hardware_profile(
        has_cuda=True,
        gpu_name="NVIDIA GeForce RTX 3050 Laptop",
        gpu_vram_gb=6.0,
        cpu_cores=12,
        ram_gb=16.0,
        asr_available=True,
        demucs_available=True,
        sounddevice_available=True,
    )
    assert p_mid.tier == HardwareTier.GPU_MID
    assert p_mid.recommended_whisper_model == "small"
    assert p_mid.recommended_whisper_device == "cuda"
    assert p_mid.recommended_whisper_compute_type == "int8_float16"
    assert p_mid.recommended_separator_backend == "demucs"
    assert p_mid.separator_device == "cuda"

    # 3. cpu_strong: No CUDA, CPU >= 8 cores & RAM >= 12GB
    p_strong = build_hardware_profile(
        has_cuda=False,
        gpu_name=None,
        gpu_vram_gb=None,
        cpu_cores=12,
        ram_gb=32.0,
        asr_available=True,
        demucs_available=True,
        sounddevice_available=False,
    )
    assert p_strong.tier == HardwareTier.CPU_STRONG
    assert p_strong.recommended_whisper_model == "small"
    assert p_strong.recommended_whisper_device == "cpu"
    assert p_strong.recommended_whisper_compute_type == "int8"
    assert p_strong.recommended_separator_backend == "demucs"
    assert p_strong.separator_device == "cpu"

    # 4a. cpu_lite: Low-spec CPU (< 8 cores or < 12GB RAM)
    p_lite_lowspec = build_hardware_profile(
        has_cuda=False,
        gpu_name=None,
        gpu_vram_gb=None,
        cpu_cores=4,
        ram_gb=8.0,
        asr_available=True,
        demucs_available=True,
        sounddevice_available=False,
    )
    assert p_lite_lowspec.tier == HardwareTier.CPU_LITE
    assert p_lite_lowspec.recommended_whisper_model == "tiny"
    assert p_lite_lowspec.recommended_whisper_device == "cpu"
    assert p_lite_lowspec.recommended_whisper_compute_type == "int8"
    assert p_lite_lowspec.recommended_separator_backend == "spectral_center"
    assert p_lite_lowspec.separator_device == "cpu"

    # 4b. cpu_lite: No ML extras installed even on strong hardware
    p_lite_noml = build_hardware_profile(
        has_cuda=True,
        gpu_name="RTX 3090",
        gpu_vram_gb=24.0,
        cpu_cores=16,
        ram_gb=64.0,
        asr_available=False,
        demucs_available=False,
        sounddevice_available=False,
    )
    assert p_lite_noml.tier == HardwareTier.CPU_LITE
    assert p_lite_noml.recommended_separator_backend == "spectral_center"

    # Low VRAM GPU (< 4GB) falls back to CPU tier instead of crashing on GPU OOM
    p_low_vram = build_hardware_profile(
        has_cuda=True,
        gpu_name="GTX 1050 2GB",
        gpu_vram_gb=2.0,
        cpu_cores=8,
        ram_gb=16.0,
        asr_available=True,
        demucs_available=True,
        sounddevice_available=True,
    )
    assert p_low_vram.tier == HardwareTier.CPU_STRONG


def test_detect_hardware_profile_override_and_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_hardware_profile_cache()
    probe_count = 0

    def _fake_cuda() -> tuple[bool, str | None, float | None]:
        nonlocal probe_count
        probe_count += 1
        return True, "Mock RTX 3090", 24.0

    monkeypatch.setattr(hardware_mod, "_detect_cuda_info", _fake_cuda)
    monkeypatch.setattr(hardware_mod, "_detect_cpu_cores", lambda: 16)
    monkeypatch.setattr(hardware_mod, "_detect_ram_gb", lambda: 32.0)
    monkeypatch.setattr(hardware_mod, "_has_module", lambda _name: True)

    auto1 = detect_hardware_profile()
    auto2 = detect_hardware_profile()
    assert auto1.tier == HardwareTier.GPU_HIGH
    assert auto1 is auto2
    assert probe_count == 1  # Cached on second call

    forced_lite = detect_hardware_profile(override_tier="cpu_lite")
    assert forced_lite.tier == HardwareTier.CPU_LITE
    assert forced_lite.recommended_separator_backend == "spectral_center"
    assert forced_lite.recommended_whisper_model == "tiny"
    assert forced_lite.recommended_whisper_device == "cpu"

    forced_strong = detect_hardware_profile(override_tier="cpu_strong")
    assert forced_strong.tier == HardwareTier.CPU_STRONG
    assert forced_strong.separator_device == "cpu"
    assert forced_strong.recommended_whisper_model == "small"

    as_dict = forced_lite.to_dict()
    for required_key in (
        "tier",
        "tier_label",
        "has_cuda",
        "gpu_name",
        "gpu_vram_gb",
        "cpu_cores",
        "ram_gb",
        "asr_available",
        "demucs_available",
        "sounddevice_available",
        "recommended_whisper_model",
        "recommended_whisper_device",
        "recommended_whisper_compute_type",
        "recommended_separator_backend",
        "separator_device",
        "fallback_chain_summary",
    ):
        assert required_key in as_dict

    clear_hardware_profile_cache()


def test_audio_pipeline_respects_performance_profile_and_auto_whisper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_hardware_profile_cache()
    monkeypatch.setattr(hardware_mod, "_detect_cuda_info", lambda: (True, "Mock GPU", 24.0))
    monkeypatch.setattr(hardware_mod, "_detect_cpu_cores", lambda: 16)
    monkeypatch.setattr(hardware_mod, "_detect_ram_gb", lambda: 32.0)
    monkeypatch.setattr(hardware_mod, "_has_module", lambda _name: True)

    settings_lite = AppSettings(
        data_dir=tmp_path / "data_lite",
        performance_profile="cpu_lite",
        whisper_model_size="auto",
        whisper_device="auto",
    )
    pipe_lite = AudioPipeline(settings=settings_lite, use_asr=False)
    assert pipe_lite.hardware_profile.tier == HardwareTier.CPU_LITE
    assert pipe_lite.aligner.whisper_model_size == "tiny"
    assert pipe_lite.aligner.whisper_device == "cpu"
    assert pipe_lite.aligner.whisper_compute_type == "int8"

    settings_mid = AppSettings(
        data_dir=tmp_path / "data_mid",
        performance_profile="gpu_mid",
        whisper_model_size="auto",
        whisper_device="auto",
    )
    pipe_mid = AudioPipeline(settings=settings_mid, use_asr=False)
    assert pipe_mid.hardware_profile.tier == HardwareTier.GPU_MID
    assert pipe_mid.aligner.whisper_model_size == "small"
    assert pipe_mid.aligner.whisper_device == "cuda"
    assert pipe_mid.aligner.whisper_compute_type == "int8_float16"

    # Explicit whisper_model_size is preserved over tier default
    settings_explicit = AppSettings(
        data_dir=tmp_path / "data_exp",
        performance_profile="gpu_high",
        whisper_model_size="large-v3",
        whisper_device="auto",
    )
    pipe_exp = AudioPipeline(settings=settings_explicit, use_asr=False)
    assert pipe_exp.aligner.whisper_model_size == "large-v3"
    clear_hardware_profile_cache()


def _install_fake_demucs_modules(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_devices: set[str],
    device_log: list[str],
) -> None:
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
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        empty_cache=lambda: None,
    )
    fake_torch.from_numpy = lambda arr: _FakeTensor(arr)  # type: ignore[attr-defined]
    fake_torch.inference_mode = lambda: _NoOpCtx()  # type: ignore[attr-defined]
    fake_torch.stack = lambda items, dim=0: _FakeTensor(  # type: ignore[attr-defined]
        np.stack([i.arr for i in items], axis=dim)
    )
    fake_torch.zeros_like = lambda t: _FakeTensor(np.zeros_like(t.arr))  # type: ignore[attr-defined]

    fake_demucs = types.ModuleType("demucs")
    fake_pretrained = types.ModuleType("demucs.pretrained")
    fake_pretrained.get_model = lambda _name: _FakeModel()  # type: ignore[attr-defined]
    fake_apply = types.ModuleType("demucs.apply")

    def _fake_apply_model(_model: object, wav_batch: _FakeTensor, **kwargs: object) -> _FakeTensor:
        dev = str(kwargs.get("device", "cpu"))
        device_log.append(dev)
        if dev in fail_devices:
            raise RuntimeError(f"Simulated Demucs failure on {dev}")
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


def test_separator_multilevel_fallback_cuda_to_cpu_to_spectral_center(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _write_stereo_wav(tmp_path / "song.wav")
    loaded = AudioLoader(cache_root=tmp_path / "cache").load(src)

    # Case A: cpu_lite skips Demucs entirely and uses spectral_center immediately
    lite_profile = build_hardware_profile(
        has_cuda=False,
        gpu_name=None,
        gpu_vram_gb=None,
        cpu_cores=4,
        ram_gb=8.0,
        asr_available=True,
        demucs_available=True,
        sounddevice_available=False,
    )
    device_log: list[str] = []
    _install_fake_demucs_modules(monkeypatch, fail_devices=set(), device_log=device_log)
    res_lite = VocalSeparator(preferred_backend="auto", hardware_profile=lite_profile).separate(
        loaded, separate_vocals=True, force_recompute=True
    )
    assert res_lite.backend == "spectral_center"
    assert res_lite.device == "cpu"
    assert device_log == []

    # Case B: gpu_mid CUDA Demucs OOM -> falls back to CPU Demucs seamlessly
    mid_profile = build_hardware_profile(
        has_cuda=True,
        gpu_name="RTX 3050",
        gpu_vram_gb=6.0,
        cpu_cores=12,
        ram_gb=16.0,
        asr_available=True,
        demucs_available=True,
        sounddevice_available=True,
    )
    device_log_b: list[str] = []
    _install_fake_demucs_modules(monkeypatch, fail_devices={"cuda"}, device_log=device_log_b)
    res_cuda_to_cpu = VocalSeparator(
        preferred_backend="auto", hardware_profile=mid_profile
    ).separate(loaded, separate_vocals=True, force_recompute=True)
    assert device_log_b == ["cuda", "cpu"]
    assert res_cuda_to_cpu.backend == "demucs"
    assert res_cuda_to_cpu.device == "cpu"
    assert res_cuda_to_cpu.warning is not None and "CPU Demucs" in res_cuda_to_cpu.warning
    assert res_cuda_to_cpu.vocals_44k_path.is_file()

    # Case C: CUDA Demucs fails AND CPU Demucs fails -> falls back to spectral_center
    device_log_c: list[str] = []
    _install_fake_demucs_modules(
        monkeypatch, fail_devices={"cuda", "cpu"}, device_log=device_log_c
    )
    res_all_fail = VocalSeparator(
        preferred_backend="auto", hardware_profile=mid_profile
    ).separate(loaded, separate_vocals=True, force_recompute=True)
    assert device_log_c == ["cuda", "cpu"]
    assert res_all_fail.backend == "spectral_center"
    assert res_all_fail.device == "cpu"
    assert res_all_fail.warning is not None and "spectral_center" in res_all_fail.warning
    assert res_all_fail.vocals_44k_path.is_file()
    assert res_all_fail.accompaniment_44k_path is not None
    assert res_all_fail.accompaniment_44k_path.is_file()


def test_asr_multilevel_fallback_cuda_to_cpu_to_energy_aligner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wav_16k = tmp_path / "speech_16k.wav"
    sf.write(str(wav_16k), np.zeros(16000, dtype=np.float32), 16000)

    mid_profile = build_hardware_profile(
        has_cuda=True,
        gpu_name="RTX 3050",
        gpu_vram_gb=6.0,
        cpu_cores=12,
        ram_gb=16.0,
        asr_available=True,
        demucs_available=True,
        sounddevice_available=True,
    )

    # Case A: CUDA ASR fails -> falls back to CPU int8 ASR and succeeds
    attempts_a: list[tuple[str, str, str]] = []

    class _FakeWord:
        def __init__(self, word: str, start: float, end: float, probability: float) -> None:
            self.word = word
            self.start = start
            self.end = end
            self.probability = probability

    class _FakeSeg:
        def __init__(self) -> None:
            self.words = [_FakeWord("朋友", 0.1, 0.7, 0.96)]
            self.text = "朋友"
            self.start = 0.1
            self.end = 0.7

    class _CudaFailCpuOkWhisper:
        def __init__(self, model_size: str, device: str, compute_type: str) -> None:
            attempts_a.append((model_size, device, compute_type))
            if device == "cuda":
                raise RuntimeError("CUDA OOM")

        def transcribe(self, _audio: object, **_kwargs: object) -> tuple[list[_FakeSeg], object]:
            return [_FakeSeg()], object()

    fake_mod_a = types.ModuleType("faster_whisper")
    fake_mod_a.WhisperModel = _CudaFailCpuOkWhisper  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_mod_a)
    monkeypatch.setattr(aligner_mod, "_has_faster_whisper", lambda: True)

    aligner_a = ScriptAligner(
        use_asr=True,
        whisper_model_size="auto",
        whisper_device="auto",
        hardware_profile=mid_profile,
    )
    out_a = aligner_a.align(audio_16k_path=wav_16k, script_text="朋友", duration=1.0)
    assert attempts_a == [("small", "cuda", "int8_float16"), ("small", "cpu", "int8")]
    assert out_a.alignment_method == "faster-whisper-forced"
    assert [w.text for w in out_a.words] == ["朋", "友"]

    # Case B: Both CUDA and CPU ASR fail -> falls back to EnergyFallbackAligner cleanly
    attempts_b: list[tuple[str, str, str]] = []

    class _AllFailWhisper:
        def __init__(self, model_size: str, device: str, compute_type: str) -> None:
            attempts_b.append((model_size, device, compute_type))
            raise RuntimeError(f"Model unavailable on {device}")

    fake_mod_b = types.ModuleType("faster_whisper")
    fake_mod_b.WhisperModel = _AllFailWhisper  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_mod_b)

    aligner_b = ScriptAligner(
        use_asr=True,
        whisper_model_size="auto",
        whisper_device="auto",
        hardware_profile=mid_profile,
    )
    out_b = aligner_b.align(audio_16k_path=wav_16k, script_text="爸妈", duration=1.0)
    assert attempts_b == [("small", "cuda", "int8_float16"), ("small", "cpu", "int8")]
    assert out_b.alignment_method == "energy-fallback"
    assert [w.text for w in out_b.words] == ["爸", "妈"]
    assert any(p.phoneme == PhonemeType.BILABIAL for p in out_b.phonemes)


def test_real_host_hardware_detection_sanity() -> None:
    clear_hardware_profile_cache()
    profile = detect_hardware_profile(force_refresh=True)
    assert profile.cpu_cores >= 1
    assert profile.ram_gb > 0.0
    assert profile.tier in set(HardwareTier)
    assert profile.fallback_chain_summary
    clear_hardware_profile_cache()
