"""统一导演编排门面服务（Local + LLM 混合编排 + 剧本增量编辑与快速轨迹重算）。"""

from __future__ import annotations

import logging
import time
from collections.abc import Collection
from typing import Any, Literal, Protocol

from live2d_director.config import AppSettings
from live2d_director.director.llm_director import (
    DirectorMetadata,
    DirectorResult,
    LLMDirector,
    LLMDirectorConfig,
)
from live2d_director.director.local_director import (
    LocalDirector,
    sanitize_performance_script,
)
from live2d_director.schemas.audio import AudioAnalysisResult
from live2d_director.schemas.motion import MotionFrame, MotionTrack
from live2d_director.schemas.script import (
    EmotionSpan,
    ExpressionEvent,
    GazeEvent,
    GestureEvent,
    HotkeyEvent,
    PerformanceScript,
    StyleControls,
)
from live2d_director.schemas.vts import VTSModelCapabilities

logger = logging.getLogger(__name__)

DirectorMode = Literal["local", "llm", "hybrid"]
ScriptTrackName = Literal["emotions", "gestures", "gaze", "expressions", "hotkeys"]
PatchAction = Literal["add", "update", "delete"]


class MotionSynthesizerProtocol(Protocol):
    """与 ``motion.engine.MotionSynthesizer`` 松耦合对接的合成器协议。"""

    def synthesize(
        self,
        analysis: AudioAnalysisResult,
        script: PerformanceScript,
    ) -> MotionTrack: ...


class _FallbackBasicSynthesizer:
    """仅当 ``motion.engine.MotionSynthesizer`` 尚未就绪时使用的轻量占位合成器。"""

    def synthesize(
        self,
        analysis: AudioAnalysisResult,
        script: PerformanceScript,
    ) -> MotionTrack:
        fps = analysis.fps or 60
        num_frames = max(1, int(round(analysis.duration * fps)))
        ac = analysis.acoustic
        frames: list[MotionFrame] = []
        for idx in range(num_frames):
            t = idx / fps
            rms = ac.rms_norm[idx] if idx < len(ac.rms_norm) else 0.0
            f0 = ac.f0_norm[idx] if idx < len(ac.f0_norm) else 0.5
            mouth = max(0.0, min(1.0, rms * script.style.lipsync_gain))
            frames.append(
                MotionFrame(
                    time=round(t, 6),
                    mouth_open=mouth,
                    jaw_open=mouth,
                    voice_volume=max(0.0, min(1.0, rms)),
                    voice_frequency=max(0.0, min(1.0, f0)),
                )
            )
        return MotionTrack(
            fps=fps,
            duration=analysis.duration,
            frames=frames,
            expression_events=list(script.expressions),
            hotkey_events=list(script.hotkeys),
            preset=script.style.preset,
            seed=script.style.seed,
        )


def _resolve_default_synthesizer() -> MotionSynthesizerProtocol:
    """延迟解析默认 ``MotionSynthesizer``，待 ``motion`` 模块就绪后自动无缝对接。"""
    try:
        from live2d_director.motion.engine import MotionSynthesizer

        return MotionSynthesizer()
    except ImportError:
        logger.debug("live2d_director.motion.engine 尚未就绪，使用轻量占位合成器。")
        return _FallbackBasicSynthesizer()


_TRACK_MODEL_MAP: dict[ScriptTrackName, type[Any]] = {
    "emotions": EmotionSpan,
    "gestures": GestureEvent,
    "gaze": GazeEvent,
    "expressions": ExpressionEvent,
    "hotkeys": HotkeyEvent,
}


class DirectorService:
    """统一混合导演编排与剧本快速重算门面。"""

    def __init__(
        self,
        *,
        settings: AppSettings | None = None,
        local_director: LocalDirector | None = None,
        llm_director: LLMDirector | None = None,
        synthesizer: MotionSynthesizerProtocol | None = None,
    ) -> None:
        self.settings = settings
        self.local_director = local_director or LocalDirector()
        self.llm_director = llm_director or LLMDirector(
            settings=settings,
            local_director=self.local_director,
        )
        self._synthesizer = synthesizer
        self._last_metadata: DirectorMetadata | None = None

    @property
    def last_metadata(self) -> DirectorMetadata | None:
        """最近一次 ``generate_script`` 调用产生的导演执行与降级元信息。"""
        return self._last_metadata

    def update_llm_config(self, config: LLMDirectorConfig) -> None:
        """热更新运行时的 OpenAI 兼容 LLM 导演配置。"""
        self.llm_director.config = config

    async def test_llm_connection(
        self,
        config_override: LLMDirectorConfig | None = None,
    ) -> dict[str, Any]:
        """测试当前或临时覆写的 OpenAI 兼容 LLM 后端连通性与响应延迟。"""
        return await self.llm_director.test_connection(config_override=config_override)

    async def generate_script_with_metadata(
        self,
        analysis: AudioAnalysisResult,
        *,
        mode: DirectorMode = "hybrid",
        capabilities: VTSModelCapabilities | None = None,
        style_override: StyleControls | None = None,
        user_instruction: str = "",
        llm_config: LLMDirectorConfig | None = None,
        protected_expressions: Collection[str] | None = None,
        protected_hotkeys: Collection[str] | None = None,
    ) -> DirectorResult:
        """按指定模式（``local`` | ``llm`` | ``hybrid``）编排表演剧本并返回详细元信息。"""
        if mode == "local":
            t0 = time.perf_counter()
            script = self.local_director.direct(
                analysis,
                capabilities=capabilities,
                style_override=style_override,
                protected_expressions=protected_expressions,
                protected_hotkeys=protected_hotkeys,
            )
            meta = DirectorMetadata(
                requested_mode="local",
                effective_source="local",
                fallback_used=False,
                fallback_reason=None,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
            self._last_metadata = meta
            return DirectorResult(script=script, metadata=meta)

        if mode == "llm":
            result = await self.llm_director.direct(
                analysis,
                capabilities=capabilities,
                style_override=style_override,
                user_instruction=user_instruction,
                config_override=llm_config,
                requested_mode="llm",
                protected_expressions=protected_expressions,
                protected_hotkeys=protected_hotkeys,
            )
            self._last_metadata = result.metadata
            return result

        if mode == "hybrid":
            # 先生成纯本地基线（零耗时、保底可用且忠实解析所有内联标签）
            baseline = self.local_director.direct(
                analysis,
                capabilities=capabilities,
                style_override=style_override,
                protected_expressions=protected_expressions,
                protected_hotkeys=protected_hotkeys,
            )
            result = await self.llm_director.direct(
                analysis,
                capabilities=capabilities,
                style_override=style_override,
                baseline_script=baseline,
                user_instruction=user_instruction,
                config_override=llm_config,
                requested_mode="hybrid",
                protected_expressions=protected_expressions,
                protected_hotkeys=protected_hotkeys,
            )
            self._last_metadata = result.metadata
            return result

        raise ValueError(f"不支持的导演模式: {mode!r}，可选值为 'local' | 'llm' | 'hybrid'")

    async def generate_script(
        self,
        analysis: AudioAnalysisResult,
        *,
        mode: DirectorMode = "hybrid",
        capabilities: VTSModelCapabilities | None = None,
        style_override: StyleControls | None = None,
        user_instruction: str = "",
        llm_config: LLMDirectorConfig | None = None,
        protected_expressions: Collection[str] | None = None,
        protected_hotkeys: Collection[str] | None = None,
    ) -> PerformanceScript:
        """编排并返回严格符合 ``PerformanceScript`` 契约的表演剧本。"""
        result = await self.generate_script_with_metadata(
            analysis,
            mode=mode,
            capabilities=capabilities,
            style_override=style_override,
            user_instruction=user_instruction,
            llm_config=llm_config,
            protected_expressions=protected_expressions,
            protected_hotkeys=protected_hotkeys,
        )
        return result.script

    def apply_event_patch(
        self,
        script: PerformanceScript,
        *,
        track: ScriptTrackName | None = None,
        action: PatchAction | None = None,
        event: dict[str, Any] | Any | None = None,
        event_id: str | None = None,
        style: StyleControls | dict[str, Any] | None = None,
        capabilities: VTSModelCapabilities | None = None,
    ) -> PerformanceScript:
        """对剧本执行单事件增删改或风格覆写，并重新裁剪边界与排序。"""
        updated_data: dict[str, Any] = {"source": "manual"}

        if style is not None:
            updated_data["style"] = (
                style if isinstance(style, StyleControls) else StyleControls.model_validate(style)
            )

        if track is not None and action is not None:
            if track not in _TRACK_MODEL_MAP:
                raise ValueError(f"未知剧本轨道: {track!r}")
            model_cls = _TRACK_MODEL_MAP[track]
            items = list(getattr(script, track))

            if action == "add":
                if event is None:
                    raise ValueError("action='add' 时必须提供 event")
                new_item = event if isinstance(event, model_cls) else model_cls.model_validate(event)
                if track in ("emotions", "gaze"):
                    items = self._carve_overlap_for_span(items, new_item)
                items.append(new_item)
            elif action == "update":
                if event is None:
                    raise ValueError("action='update' 时必须提供 event")
                target_id = event_id or (event.get("id") if isinstance(event, dict) else getattr(event, "id", None))
                if not target_id:
                    raise ValueError("action='update' 时必须提供 event_id 或 event.id")
                replaced = False
                updated_item: Any = None
                for idx, existing in enumerate(items):
                    if existing.id == target_id:
                        if isinstance(event, model_cls):
                            updated_item = event
                        elif isinstance(event, dict):
                            merged = existing.model_dump()
                            merged.update(event)
                            merged["id"] = target_id
                            updated_item = model_cls.model_validate(merged)
                        else:
                            raise TypeError(f"不支持的 event 类型: {type(event).__name__}")
                        items[idx] = updated_item
                        replaced = True
                        break
                if not replaced:
                    raise KeyError(f"在轨道 {track!r} 中未找到事件 id={target_id!r}")
                if track in ("emotions", "gaze") and updated_item is not None:
                    others = [it for it in items if it.id != target_id]
                    items = self._carve_overlap_for_span(others, updated_item) + [updated_item]
            elif action == "delete":
                target_id = event_id or (event.get("id") if isinstance(event, dict) else getattr(event, "id", None))
                if not target_id:
                    raise ValueError("action='delete' 时必须提供 event_id")
                before = len(items)
                items = [it for it in items if it.id != target_id]
                if len(items) == before:
                    raise KeyError(f"在轨道 {track!r} 中未找到事件 id={target_id!r}")
            else:
                raise ValueError(f"不支持的补丁操作: {action!r}")

            updated_data[track] = items

        patched = script.model_copy(update=updated_data)
        sanitized, _, _ = sanitize_performance_script(
            patched,
            duration=script.duration,
            capabilities=capabilities,
        )
        return sanitized

    @staticmethod
    def _carve_overlap_for_span(existing_items: list[Any], priority_span: Any) -> list[Any]:
        """当用户手动新增/修改情绪或视线区间时，裁剪被覆盖的旧区间以保证新编辑优先。"""
        result: list[Any] = []
        p_start = float(priority_span.start)
        p_end = float(priority_span.end)
        for sp in existing_items:
            if sp.end <= p_start or sp.start >= p_end:
                result.append(sp)
                continue
            if sp.start < p_start - 0.08:
                result.append(sp.model_copy(update={"end": round(p_start, 4)}))
            if sp.end > p_end + 0.08:
                result.append(sp.model_copy(update={"start": round(p_end, 4)}))
        return result

    def recompute_track(
        self,
        analysis: AudioAnalysisResult,
        script: PerformanceScript,
        *,
        synthesizer: MotionSynthesizerProtocol | None = None,
    ) -> MotionTrack:
        """在剧本事件或风格滑块/种子变更后快速重算 60fps ``MotionTrack``。"""
        engine = synthesizer or self._synthesizer or _resolve_default_synthesizer()
        return engine.synthesize(analysis, script)

    def patch_and_recompute(
        self,
        analysis: AudioAnalysisResult,
        script: PerformanceScript,
        *,
        track: ScriptTrackName | None = None,
        action: PatchAction | None = None,
        event: dict[str, Any] | Any | None = None,
        event_id: str | None = None,
        style: StyleControls | dict[str, Any] | None = None,
        capabilities: VTSModelCapabilities | None = None,
        synthesizer: MotionSynthesizerProtocol | None = None,
    ) -> tuple[PerformanceScript, MotionTrack]:
        """原子执行单事件增删改并立即重算 60fps 动作轨迹。"""
        updated_script = self.apply_event_patch(
            script,
            track=track,
            action=action,
            event=event,
            event_id=event_id,
            style=style,
            capabilities=capabilities,
        )
        new_track = self.recompute_track(analysis, updated_script, synthesizer=synthesizer)
        return updated_script, new_track
