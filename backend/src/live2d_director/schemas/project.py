"""工程元数据、全生命周期状态与后台异步任务进度数据契约。"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from live2d_director.schemas.audio import AudioAnalysisResult, AudioMode
from live2d_director.schemas.script import PerformanceScript
from live2d_director.schemas.vts import VTSDriverMode


def _utcnow() -> datetime:
    return datetime.now(UTC)


class JobStatus(StrEnum):
    """后台异步处理任务状态。"""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobProgress(BaseModel):
    """前端实时进度条与 WebSocket 状态广播使用的任务进度快照。"""

    job_id: str = Field(default_factory=lambda: f"job_{uuid4().hex[:10]}")
    project_id: str | None = Field(default=None)
    stage: str = Field(default="init", description="当前执行阶段名称")
    status: JobStatus = Field(default=JobStatus.PENDING)
    progress: float = Field(default=0.0, ge=0.0, le=1.0, description="归一化完成度 [0.0, 1.0]")
    message: str = Field(default="", description="面向用户的中文进度说明")
    error: str | None = Field(default=None, description="失败时的错误详情")
    updated_at: datetime = Field(default_factory=_utcnow)


class ProjectMeta(BaseModel):
    """单个 Live2D 导演工程的持久化元信息。"""

    project_id: str = Field(default_factory=lambda: f"proj_{uuid4().hex[:10]}")
    name: str = Field(..., min_length=1, max_length=120)
    mode: AudioMode = Field(default=AudioMode.SPEECH)
    audio_filename: str | None = Field(default=None)
    audio_path: str | None = Field(default=None)
    script_text: str = Field(default="")
    director_instruction: str = Field(
        default="", description="用户附加 LLM 导演提示词/人设风格要求"
    )
    separate_vocals: bool = Field(default=False)
    driver_mode: VTSDriverMode = Field(default=VTSDriverMode.STANDARD)
    audio_offset_ms: float = Field(default=0.0, ge=-2000.0, le=2000.0)
    default_seed: int | None = Field(
        default=None, ge=0, description="项目创建时自动随机生成的初始种子"
    )
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)


class ProjectState(BaseModel):
    """工程聚合状态视图，供 API 查询与前端工作台加载。"""

    meta: ProjectMeta
    has_analysis: bool = Field(default=False)
    has_script: bool = Field(default=False)
    has_motion: bool = Field(default=False)
    analysis: AudioAnalysisResult | None = Field(default=None)
    script: PerformanceScript | None = Field(default=None)
    motion_summary: dict[str, Any] | None = Field(default=None)
    active_job: JobProgress | None = Field(default=None)
