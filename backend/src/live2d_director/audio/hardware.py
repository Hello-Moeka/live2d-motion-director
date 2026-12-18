"""Hardware capability detection and multi-tier fallback policy for audio AI processing."""

from __future__ import annotations

import ctypes
import importlib.util
import logging
import os
import sys
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from live2d_director.audio.aligner import register_windows_cuda_dll_dirs

logger = logging.getLogger(__name__)


class HardwareTier(StrEnum):
    """Four-tier hardware performance profile for audio AI pipelines."""

    GPU_HIGH = "gpu_high"
    GPU_MID = "gpu_mid"
    CPU_STRONG = "cpu_strong"
    CPU_LITE = "cpu_lite"


_TIER_LABELS: dict[HardwareTier, str] = {
    HardwareTier.GPU_HIGH: "高性能 GPU",
    HardwareTier.GPU_MID: "中端 GPU",
    HardwareTier.CPU_STRONG: "纯 CPU 强算力",
    HardwareTier.CPU_LITE: "纯 CPU 轻量兜底",
}


class HardwareProfile(BaseModel):
    """Detected hardware capabilities and recommended audio AI execution/fallback policy."""

    tier: HardwareTier = Field(..., description="硬件性能档位")
    tier_label: str = Field(..., description="面向用户的档位中文标签")
    has_cuda: bool = Field(default=False, description="是否检测到可用 CUDA GPU")
    gpu_name: str | None = Field(default=None, description="GPU 设备名称")
    gpu_vram_gb: float | None = Field(default=None, ge=0.0, description="GPU 显存容量（GB）")
    cpu_cores: int = Field(default=1, ge=1, description="逻辑 CPU 核心数")
    ram_gb: float = Field(default=0.0, ge=0.0, description="物理内存容量（GB）")
    asr_available: bool = Field(default=False, description="是否安装 faster-whisper")
    demucs_available: bool = Field(default=False, description="是否安装 demucs")
    sounddevice_available: bool = Field(default=False, description="是否安装 sounddevice")
    recommended_whisper_model: str = Field(default="tiny", description="推荐 Whisper 模型尺寸")
    recommended_whisper_device: str = Field(default="cpu", description="推荐 Whisper 推理设备")
    recommended_whisper_compute_type: str = Field(default="int8", description="推荐 Whisper 推理精度")
    recommended_separator_backend: str = Field(
        default="spectral_center", description="推荐人声分离后端"
    )
    separator_device: str = Field(default="cpu", description="推荐人声分离推理设备")
    fallback_chain_summary: str = Field(default="", description="多级兜底链路摘要")

    def to_dict(self) -> dict[str, Any]:
        """Serialize profile to a plain JSON-compatible dictionary."""
        return self.model_dump(mode="json")


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _detect_cpu_cores() -> int:
    return max(1, int(os.cpu_count() or 1))


def _detect_ram_gb() -> float:
    """Detect total physical system RAM in GiB with zero external dependencies."""
    if sys.platform == "win32":
        try:
            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
                return round(float(status.ullTotalPhys) / (1024.0**3), 2)
        except Exception as exc:
            logger.debug("Windows GlobalMemoryStatusEx failed: %s", exc)

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        kb = float(parts[1])
                        return round(kb / (1024.0**2), 2)
        except Exception as exc:
            logger.debug("Reading /proc/meminfo failed: %s", exc)

    if hasattr(os, "sysconf"):
        try:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
            if page_size > 0 and phys_pages > 0:
                return round((page_size * phys_pages) / (1024.0**3), 2)
        except Exception:
            pass

    return 8.0


def _detect_cuda_info() -> tuple[bool, str | None, float | None]:
    """Safely probe CUDA availability, GPU model name, and total VRAM in GiB."""
    register_windows_cuda_dll_dirs()

    if _has_module("torch"):
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                props = torch.cuda.get_device_properties(0)
                name = str(getattr(props, "name", "CUDA GPU"))
                total_mem = getattr(props, "total_memory", 0)
                vram_gb = round(float(total_mem) / (1024.0**3), 2) if total_mem else None
                return True, name, vram_gb
        except Exception as exc:
            logger.debug("PyTorch CUDA probe failed: %s", exc)

    if _has_module("ctranslate2"):
        try:
            import ctranslate2  # type: ignore[import-not-found]

            if int(ctranslate2.get_cuda_device_count()) > 0:
                return True, "CUDA GPU", None
        except Exception as exc:
            logger.debug("CTranslate2 CUDA probe failed: %s", exc)

    return False, None, None


def classify_hardware_tier(
    *,
    has_cuda: bool,
    gpu_vram_gb: float | None,
    cpu_cores: int,
    ram_gb: float,
    asr_available: bool,
    demucs_available: bool,
    override_tier: str | HardwareTier = "auto",
) -> HardwareTier:
    """Determine effective hardware tier from raw probes and optional override."""
    if isinstance(override_tier, HardwareTier):
        return override_tier

    norm_override = str(override_tier or "auto").strip().lower()
    if norm_override != "auto":
        try:
            return HardwareTier(norm_override)
        except ValueError:
            logger.warning("Unknown performance_profile '%s'; falling back to 'auto'.", override_tier)

    if not asr_available and not demucs_available:
        return HardwareTier.CPU_LITE

    if has_cuda:
        if gpu_vram_gb is not None and gpu_vram_gb >= 8.0:
            return HardwareTier.GPU_HIGH
        if gpu_vram_gb is None or gpu_vram_gb >= 4.0:
            return HardwareTier.GPU_MID

    if cpu_cores >= 8 and ram_gb >= 12.0:
        return HardwareTier.CPU_STRONG

    return HardwareTier.CPU_LITE


def build_hardware_profile(
    *,
    has_cuda: bool,
    gpu_name: str | None,
    gpu_vram_gb: float | None,
    cpu_cores: int,
    ram_gb: float,
    asr_available: bool,
    demucs_available: bool,
    sounddevice_available: bool,
    override_tier: str | HardwareTier = "auto",
) -> HardwareProfile:
    """Build a complete HardwareProfile from raw hardware probe measurements."""
    tier = classify_hardware_tier(
        has_cuda=has_cuda,
        gpu_vram_gb=gpu_vram_gb,
        cpu_cores=cpu_cores,
        ram_gb=ram_gb,
        asr_available=asr_available,
        demucs_available=demucs_available,
        override_tier=override_tier,
    )

    if tier == HardwareTier.GPU_HIGH:
        whisper_model = "medium"
        whisper_device = "cuda" if has_cuda else "cpu"
        whisper_compute = "float16" if has_cuda else "int8"
        sep_backend = "demucs" if demucs_available else "spectral_center"
        sep_device = "cuda" if (has_cuda and sep_backend == "demucs") else "cpu"
        asr_chain = (
            f"Whisper {whisper_model} ({whisper_device.upper()} {whisper_compute}) → CPU int8 → 纯声学能量对齐"
            if asr_available
            else "纯声学能量对齐（未安装 faster-whisper）"
        )
        sep_chain = (
            "Demucs htdemucs (CUDA) → CPU Demucs → 频谱中心滤波"
            if (sep_backend == "demucs" and sep_device == "cuda")
            else (
                "Demucs htdemucs (CPU) → 频谱中心滤波"
                if sep_backend == "demucs"
                else "频谱中心滤波（未安装 Demucs）"
            )
        )
    elif tier == HardwareTier.GPU_MID:
        whisper_model = "small"
        whisper_device = "cuda" if has_cuda else "cpu"
        whisper_compute = "int8_float16" if has_cuda else "int8"
        sep_backend = "demucs" if demucs_available else "spectral_center"
        sep_device = "cuda" if (has_cuda and sep_backend == "demucs") else "cpu"
        asr_chain = (
            f"Whisper {whisper_model} ({whisper_device.upper()} {whisper_compute}) → CPU int8 → 纯声学能量对齐"
            if asr_available
            else "纯声学能量对齐（未安装 faster-whisper）"
        )
        sep_chain = (
            "Demucs htdemucs (CUDA，OOM 回退 CPU) → CPU Demucs → 频谱中心滤波"
            if (sep_backend == "demucs" and sep_device == "cuda")
            else (
                "Demucs htdemucs (CPU) → 频谱中心滤波"
                if sep_backend == "demucs"
                else "频谱中心滤波（未安装 Demucs）"
            )
        )
    elif tier == HardwareTier.CPU_STRONG:
        whisper_model = "small"
        whisper_device = "cpu"
        whisper_compute = "int8"
        sep_backend = "demucs" if demucs_available else "spectral_center"
        sep_device = "cpu"
        asr_chain = (
            "Whisper small (CPU int8) → 纯声学能量对齐"
            if asr_available
            else "纯声学能量对齐（未安装 faster-whisper）"
        )
        sep_chain = (
            "Demucs htdemucs (CPU 多线程) → 频谱中心滤波"
            if sep_backend == "demucs"
            else "频谱中心滤波（未安装 Demucs）"
        )
    else:  # HardwareTier.CPU_LITE
        whisper_model = "tiny"
        whisper_device = "cpu"
        whisper_compute = "int8"
        sep_backend = "spectral_center"
        sep_device = "cpu"
        asr_chain = (
            "Whisper tiny (CPU int8) → 纯声学能量对齐"
            if asr_available
            else "纯声学能量对齐（纯 CPU 零大模型）"
        )
        sep_chain = "频谱中心滤波（纯 NumPy/SciPy 零大模型秒级人声增强）"

    return HardwareProfile(
        tier=tier,
        tier_label=_TIER_LABELS[tier],
        has_cuda=has_cuda,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram_gb,
        cpu_cores=max(1, int(cpu_cores)),
        ram_gb=round(max(0.0, float(ram_gb)), 2),
        asr_available=asr_available,
        demucs_available=demucs_available,
        sounddevice_available=sounddevice_available,
        recommended_whisper_model=whisper_model,
        recommended_whisper_device=whisper_device,
        recommended_whisper_compute_type=whisper_compute,
        recommended_separator_backend=sep_backend,
        separator_device=sep_device,
        fallback_chain_summary=f"ASR: {asr_chain} | 分离: {sep_chain}",
    )


_PROFILE_CACHE: dict[str, HardwareProfile] = {}


def clear_hardware_profile_cache() -> None:
    """Clear cached hardware profiles (primarily for tests or dynamic reconfiguration)."""
    _PROFILE_CACHE.clear()


def detect_hardware_profile(
    *,
    force_refresh: bool = False,
    override_tier: str | HardwareTier = "auto",
) -> HardwareProfile:
    """Probe local GPU/CPU/RAM and optional ML modules, returning a cached HardwareProfile."""
    cache_key = (
        override_tier.value
        if isinstance(override_tier, HardwareTier)
        else str(override_tier or "auto").strip().lower()
    )
    if not force_refresh and cache_key in _PROFILE_CACHE:
        return _PROFILE_CACHE[cache_key]

    has_cuda, gpu_name, gpu_vram_gb = _detect_cuda_info()
    cpu_cores = _detect_cpu_cores()
    ram_gb = _detect_ram_gb()
    asr_available = _has_module("faster_whisper")
    demucs_available = _has_module("demucs")
    sounddevice_available = _has_module("sounddevice")

    profile = build_hardware_profile(
        has_cuda=has_cuda,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram_gb,
        cpu_cores=cpu_cores,
        ram_gb=ram_gb,
        asr_available=asr_available,
        demucs_available=demucs_available,
        sounddevice_available=sounddevice_available,
        override_tier=override_tier,
    )
    _PROFILE_CACHE[cache_key] = profile
    return profile
