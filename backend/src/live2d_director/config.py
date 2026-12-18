"""应用全局配置（基于 pydantic-settings，支持环境变量与 `.env` 覆写）。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from live2d_director.schemas.vts import VTSDriverMode


def _default_workspace_data_dir() -> Path:
    """默认将数据目录定位在仓库根目录下 `data/`（已被 `.gitignore` 忽略）。"""
    # config.py -> live2d_director -> src -> backend -> repo_root
    repo_root = Path(__file__).resolve().parents[3]
    return repo_root / "data"


class AppSettings(BaseSettings):
    """Live2D Motion Director 全局运行时配置。"""

    model_config = SettingsConfigDict(
        env_prefix="LIVE2D_DIRECTOR_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # VTube Studio Public API 连接配置
    vts_ws_url: str = Field(
        default="ws://127.0.0.1:8001", description="VTube Studio Public API WebSocket 地址"
    )
    vts_plugin_name: str = Field(
        default="Live2D Motion Director", description="向 VTS 鉴权展示的插件名"
    )
    vts_plugin_developer: str = Field(default="Moeka", description="向 VTS 鉴权展示的开发者名")
    vts_token_path: Path | None = Field(
        default=None, description="本地 VTS 鉴权 Token 持久化路径（留空则置于 data_dir/vts_token.json）"
    )
    vts_default_mode: VTSDriverMode = Field(
        default=VTSDriverMode.STANDARD, description="默认 VTS 驱动模式"
    )
    vts_reconnect_base_delay: float = Field(
        default=0.5, gt=0.0, description="VTS 断线重连初始退避时间（秒）"
    )
    vts_reconnect_max_delay: float = Field(
        default=10.0, gt=0.0, description="VTS 断线重连最大退避时间（秒）"
    )

    # 本地数据与缓存目录
    data_dir: Path = Field(
        default_factory=_default_workspace_data_dir, description="工程、缓存与运行数据根目录"
    )

    # 60fps 推流与音画同步配置
    fps: int = Field(default=60, ge=24, le=120, description="动作合成与推流目标帧率")
    audio_offset_ms: float = Field(
        default=0.0, ge=-2000.0, le=2000.0, description="默认音画延迟补偿偏移（毫秒，正值表示画面提前）"
    )
    countdown_seconds: float = Field(
        default=3.0, ge=0.0, le=10.0, description="录制模式默认预备拍倒计时（秒）"
    )
    reset_duration_sec: float = Field(
        default=0.45, ge=0.05, le=2.0, description="停止推流时平滑归位到中性姿态的过渡时长（秒）"
    )

    # OpenAI 兼容 LLM 导演配置（可选，未配置时自动使用纯本地基线）
    llm_enabled: bool = Field(default=False, description="是否启用 OpenAI 兼容 LLM 导演编排")
    llm_api_key: str | None = Field(default=None, description="OpenAI 兼容 API Key")
    llm_base_url: str = Field(
        default="https://api.openai.com/v1", description="OpenAI 兼容接口 Base URL"
    )
    llm_model: str = Field(default="gpt-4o-mini", description="LLM 导演模型名称")
    llm_timeout_sec: float = Field(
        default=120.0, gt=1.0, le=600.0, description="LLM 请求超时时间（秒）"
    )
    llm_temperature: float = Field(default=0.4, ge=0.0, le=2.0, description="LLM 采样温度")

    # 音频分析、硬件性能档位与语音对齐配置
    performance_profile: Literal["auto", "gpu_high", "gpu_mid", "cpu_strong", "cpu_lite"] = Field(
        default="auto",
        description="硬件性能档位策略（auto 为启动自动探测并启用多级兜底）",
    )
    whisper_model_size: str = Field(
        default="auto",
        description="faster-whisper 模型尺寸（auto 按硬件档位自动选择，或显式指定 tiny/small/medium/large-v3）",
    )
    whisper_device: str = Field(default="auto", description="ASR 推理设备 (auto/cuda/cpu)")
    whisper_compute_type: str = Field(default="float16", description="ASR 推理精度")

    # 本地 Web API 服务配置
    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8765, ge=1024, le=65535)

    @property
    def resolved_token_path(self) -> Path:
        """返回最终生效的 VTS Token 持久化文件路径。"""
        if self.vts_token_path is not None:
            return self.vts_token_path
        return self.data_dir / "vts_token.json"

    @property
    def projects_dir(self) -> Path:
        """工程数据目录。"""
        return self.data_dir / "projects"

    @property
    def cache_dir(self) -> Path:
        """音频标准化解码、人声分离与特征分析缓存目录。"""
        return self.data_dir / "cache"

    def ensure_directories(self) -> None:
        """确保数据、工程、缓存与 Token 父目录均存在。"""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.resolved_token_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """获取缓存的单例应用配置。"""
    return AppSettings()
