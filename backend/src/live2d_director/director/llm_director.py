"""OpenAI 兼容异步 LLM 导演编排器（支持任意 OpenAI / DeepSeek / Ollama 兼容后端）。

核心保障：
- 自动构造精炼结构化导演 Prompt：注入分句对齐台本/歌词、音乐段落与能量/音高摘要、
  当前 VTS 模型真实可用的 `.exp3.json` 表情与 Hotkey 白名单，严禁 LLM 编造不存在的表情名，
  并对长音频设置紧凑输出预算以加速生成与避免截断。
- 默认采用流式接收（``stream=True``）持续保活聚合内容，显式禁用 SDK 内部静默重试
  （``max_retries=0``）并配置细粒度 ``openai.Timeout``，防止第三方中转站/网关在长音频编排时断连；
  同时兼容非流式响应与不兼容 ``response_format`` / ``temperature`` / ``stream`` 的服务端自动降级。
- 当 API Key 未配置、请求超时、网络/API 异常或输出校验失败时，自动优雅降级回退至
  ``LocalDirector``，并在 ``DirectorMetadata`` 中完整记录清晰诊断信息与耗时。
- 提供 ``LLMDirector.test_connection(...)`` 极简连通性探活接口，便于前端配置页一键测速排障。
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import time
from collections.abc import Collection
from typing import Any, Literal

from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AsyncOpenAI,
)
from openai import Timeout as OpenAITimeout
from pydantic import BaseModel, Field, ValidationError

from live2d_director.config import AppSettings
from live2d_director.director.local_director import (
    LocalDirector,
    filter_director_capabilities,
    sanitize_performance_script,
)
from live2d_director.schemas.audio import AudioAnalysisResult, AudioMode
from live2d_director.schemas.script import (
    EmotionLabel,
    GazeTarget,
    GestureIntent,
    PerformanceScript,
    StyleControls,
)
from live2d_director.schemas.vts import VTSModelCapabilities

logger = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_LOCAL_OLLAMA_HINTS = ("localhost", "127.0.0.1", "0.0.0.0", "ollama")


class DirectorMetadata(BaseModel):
    """单次导演编排调用的执行元信息（含模式、降级原因与白名单清洗统计）。"""

    requested_mode: Literal["local", "llm", "hybrid"] = Field(default="local")
    effective_source: Literal["local", "llm"] = Field(default="local")
    fallback_used: bool = Field(default=False)
    fallback_reason: str | None = Field(default=None)
    model: str | None = Field(default=None)
    base_url: str | None = Field(default=None)
    latency_ms: float = Field(default=0.0, ge=0.0)
    dropped_invalid_expressions: list[str] = Field(default_factory=list)
    dropped_invalid_hotkeys: list[str] = Field(default_factory=list)


class DirectorResult(BaseModel):
    """导演编排统一结果容器：包含严格校验的剧本与编排元信息。"""

    script: PerformanceScript
    metadata: DirectorMetadata


class LLMDirectorConfig(BaseModel):
    """单次请求或实例化使用的 OpenAI 兼容后端连接配置。"""

    enabled: bool = Field(default=True)
    api_key: str | None = Field(default=None)
    base_url: str = Field(default="https://api.openai.com/v1")
    model: str = Field(default="gpt-4o-mini")
    timeout_sec: float = Field(default=120.0, gt=0.5, le=600.0)
    temperature: float = Field(default=0.4, ge=0.0, le=2.0)

    @classmethod
    def from_settings(cls, settings: AppSettings) -> LLMDirectorConfig:
        return cls(
            enabled=settings.llm_enabled,
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            model=settings.llm_model,
            timeout_sec=settings.llm_timeout_sec,
            temperature=settings.llm_temperature,
        )


def _is_local_base_url(base_url: str) -> bool:
    low = (base_url or "").lower()
    return any(hint in low for hint in _LOCAL_OLLAMA_HINTS)


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    """从 LLM 输出中稳健提取 JSON 对象（兼容纯 JSON 与 ```json 代码块）。"""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("LLM 返回内容为空")

    match = _JSON_FENCE_RE.search(text)
    if match:
        text = match.group(1).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        # 兜底尝试截取最外层 {...}
        left = text.find("{")
        right = text.rfind("}")
        if left == -1 or right == -1 or right <= left:
            raise
        parsed = json.loads(text[left : right + 1])

    if not isinstance(parsed, dict):
        raise ValueError(f"LLM JSON 根节点必须为对象，实际得到 {type(parsed).__name__}")
    return parsed


def _content_to_text(content: Any) -> str:
    """将 OpenAI 字符串或分段 list[dict] 内容统一提取为纯文本。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                txt = item.get("text") or item.get("content")
                if isinstance(txt, str):
                    parts.append(txt)
            else:
                txt = getattr(item, "text", None)
                if isinstance(txt, str):
                    parts.append(txt)
        return "".join(parts)
    return ""


def _extract_stream_chunk_text(chunk: Any) -> str:
    """从流式 ChatCompletionChunk 中提取增量文本。"""
    choices = chunk.get("choices") if isinstance(chunk, dict) else getattr(chunk, "choices", None)
    if not choices:
        return ""
    first = choices[0]
    delta = first.get("delta") if isinstance(first, dict) else getattr(first, "delta", None)
    if delta is None:
        return ""
    content = delta.get("content") if isinstance(delta, dict) else getattr(delta, "content", None)
    if content is None:
        content = delta.get("text") if isinstance(delta, dict) else getattr(delta, "text", None)
    return _content_to_text(content)


def _extract_completion_text(response: Any) -> str:
    """从非流式 ChatCompletion 响应中提取完整文本。"""
    choices = response.get("choices") if isinstance(response, dict) else getattr(response, "choices", None)
    if not choices:
        raise ValueError("LLM 响应缺少 choices")
    first = choices[0]
    message = first.get("message") if isinstance(first, dict) else getattr(first, "message", None)
    content = message.get("content") if isinstance(message, dict) else getattr(message, "content", None)
    text = _content_to_text(content)
    if not text.strip():
        raise ValueError("LLM 响应 message.content 为空")
    return text


def _build_phrase_lines(analysis: AudioAnalysisResult, max_lines: int = 40) -> list[str]:
    """将词级对齐台本聚合成精炼的带时间戳分句摘要（超长歌曲按全曲均匀采样）。"""
    if not analysis.words:
        if analysis.cleaned_script.strip():
            return [f"[0.00s-{analysis.duration:.2f}s] {analysis.cleaned_script.strip()[:240]}"]
        return ["(无台本文本，请依据音乐段落与声学能量编排表演)"]

    lines: list[str] = []
    words_sorted = sorted(analysis.words, key=lambda w: (w.start, w.end))
    buf: list[str] = []
    seg_start = words_sorted[0].start
    seg_end = words_sorted[0].end

    for idx, word in enumerate(words_sorted):
        if idx > 0:
            gap = word.start - seg_end
            prev_text = words_sorted[idx - 1].text
            is_break = any(ch in prev_text for ch in "。！？!?；;\n") or gap >= 0.45 or (word.end - seg_start) >= 6.0
            if is_break:
                lines.append(f"[{seg_start:.2f}s-{seg_end:.2f}s] {''.join(buf).strip()}")
                buf = []
                seg_start = word.start
        buf.append(word.text)
        seg_end = max(seg_end, word.end)

    if buf:
        lines.append(f"[{seg_start:.2f}s-{seg_end:.2f}s] {''.join(buf).strip()}")

    if len(lines) > max_lines:
        total = len(lines)
        # 按全曲均匀抽样，保留首尾句，避免长歌后半段（副歌/尾奏）被截断
        indices = sorted({round(i * (total - 1) / (max_lines - 1)) for i in range(max_lines)})
        sampled = [lines[i] for i in indices]
        sampled.append(f"...(全曲共 {total} 句，已均匀抽样 {len(indices)} 句覆盖全时段)")
        return sampled
    return lines


def _build_acoustic_summary(analysis: AudioAnalysisResult) -> dict[str, Any]:
    """提炼供 LLM 导演参考的高能段、高音段、换气段与音乐段落摘要。"""
    ac = analysis.acoustic
    fps = ac.fps or analysis.fps or 60

    def _islands(flags: list[bool], min_dur: float = 0.25) -> list[str]:
        out: list[str] = []
        start_i: int | None = None
        for i, v in enumerate(flags):
            if v and start_i is None:
                start_i = i
            elif not v and start_i is not None:
                dur = (i - start_i) / fps
                if dur >= min_dur:
                    out.append(f"{start_i / fps:.2f}s-{i / fps:.2f}s")
                start_i = None
        if start_i is not None and (len(flags) - start_i) / fps >= min_dur:
            out.append(f"{start_i / fps:.2f}s-{len(flags) / fps:.2f}s")
        return out[:12]

    high_energy = _islands([v >= 0.72 for v in ac.rms_norm], min_dur=0.25)
    high_pitch = _islands(
        [bool(sp and f0 >= 0.72) for sp, f0 in zip(ac.is_speech, ac.f0_norm, strict=False)],
        min_dur=0.25,
    )
    vibrato = _islands(
        [bool(sp and vb >= 0.40) for sp, vb in zip(ac.is_speech, ac.vibrato, strict=False)],
        min_dur=0.40,
    )
    breaths = _islands(ac.is_breath, min_dur=0.10)

    mean_energy = round(sum(ac.rms_norm) / len(ac.rms_norm), 3) if ac.rms_norm else 0.0
    sections_summary = [
        f"[{s.start:.2f}s-{s.end:.2f}s] {s.section_type.value} (energy={s.energy_mean:.2f})"
        for s in sorted(analysis.sections, key=lambda x: x.start)
    ]

    tags_summary = [
        f"@{t.time:.2f}s [{t.tag}]" if t.time is not None else f"@char{t.char_offset} [{t.tag}]"
        for t in analysis.inline_tags
    ]

    return {
        "mode": analysis.mode.value,
        "duration_sec": round(analysis.duration, 3),
        "bpm": round(analysis.beat_grid.bpm, 1),
        "mean_energy": mean_energy,
        "sections": sections_summary,
        "inline_tags": tags_summary,
        "high_energy_windows": high_energy,
        "high_pitch_windows": high_pitch,
        "vibrato_windows": vibrato,
        "breath_windows": breaths,
    }


def build_director_messages(
    analysis: AudioAnalysisResult,
    *,
    capabilities: VTSModelCapabilities | None = None,
    baseline_script: PerformanceScript | None = None,
    style_override: StyleControls | None = None,
    user_instruction: str = "",
) -> list[dict[str, str]]:
    """构造精炼的 OpenAI Chat Completions 导演编排消息列表。"""
    valid_emotions = [e.value for e in EmotionLabel]
    valid_gestures = [g.value for g in GestureIntent if g != GestureIntent.NONE]
    valid_gaze = [g.value for g in GazeTarget]

    if capabilities is not None and capabilities.expressions:
        expr_whitelist = [{"file": e.file, "name": e.name} for e in capabilities.expressions]
    else:
        expr_whitelist = []

    if capabilities is not None and capabilities.hotkeys:
        hotkey_whitelist = [
            {"hotkey_id": h.hotkey_id, "name": h.name, "type": h.type}
            for h in capabilities.hotkeys
        ]
    else:
        hotkey_whitelist = []

    preset_choices = (
        "user_tuned_singing|natural_cover_singing|idol_fresh_singing|energetic_singing|"
        "ballad_singing|cool_stage_singing|natural_speech|passionate_speech"
    )
    user_note = user_instruction.strip()

    system_prompt = (
        "你是资深虚拟主播 Live2D 表演导演。你的职责是根据音频分析、对齐台本/歌词、音乐段落与模型能力，"
        "编排富有生理自然感、情绪层次与镜头交流感的 JSON 表演剧本（PerformanceScript）。\n"
        "严格约束：\n"
        "1. 仅输出合法紧凑 JSON 对象，不要包含额外解释文本或多余空白。\n"
        f"2. emotion 必须取自: {valid_emotions}\n"
        f"3. gesture intent 必须取自: {valid_gestures}\n"
        f"4. gaze target 必须取自: {valid_gaze}\n"
        "5. 所有时间戳 start/end/time 必须位于 [0, duration] 区间内且 start <= end；情绪与视线区间避免重叠。\n"
        "6. 【眼神交流原则】主体时间（建议 85%–92%）视线 gaze 应稳稳聚焦在 camera（注视观众镜头）保持自然交流感，"
        "仅在关键情绪转折、长间奏或换气停顿时安排短暂克制（0.8–1.6s、低强度 0.45–0.65）的偏移并迅速回望 camera，"
        "严禁高频来回切视线导致眼神乱飘。\n"
        "7. 【从容动作节奏原则】保持动作从容自然，相邻关键动作（gestures）间隔建议不少于 3.5–5 秒，"
        "避免高频切换显得忙乱，情绪区间也应保留自然呼吸感与留白。\n"
        "8. 【极其重要】expressions 只能使用白名单中真实存在的 file 字符串；严禁编造不在白名单中的 .exp3.json！"
        "若白名单为空，expressions 必须返回空数组 []。激活表情后请配对给出 active=false 的淡出关闭事件。\n"
        "9. 【极其重要】hotkeys 只能使用白名单中真实存在的 hotkey_id；若白名单为空则返回 []。\n"
        "10. 【紧凑输出预算】为加速长音频编排并防止 JSON 截断，请保持精炼："
        "情绪 emotions 8–24 段、关键动作 gestures 10–28 个、视线 gaze 6–20 段，"
        "每条 reason/note 简短不超过 12 字。\n"
        "11. style.preset 必须取自以下 8 套预设之一（唱歌 6 套 / 演说 2 套）："
        f"{preset_choices}。\n"
        "12. 输出 JSON 结构：\n"
        "{\n"
        '  "summary": "中文简短导演构思",\n'
        f'  "style": {{"preset": "{preset_choices}", '
        '"amplitude": 1.0, "energy": 0.7, "groove": 0.7, "blink_rate": 1.0, '
        '"gaze_activity": 0.7, "lipsync_gain": 1.0, "smoothing": 0.5, "randomness": 0.5, "seed": 42},\n'
        '  "emotions": [{"start": 0.0, "end": 2.0, "emotion": "happy", "intensity": 0.8, "reason": "开场问候"}],\n'
        '  "gestures": [{"start": 0.2, "end": 0.9, "intent": "nod_emphasis", '
        '"intensity": 0.8, "direction": 0.0, "note": "强调点头"}],\n'
        '  "gaze": [{"start": 0.0, "end": 2.0, "target": "camera", "strength": 0.85}],\n'
        '  "expressions": [{"time": 0.2, "expression": "smile.exp3.json", "active": true, "fade_time": 0.25}],\n'
        '  "hotkeys": [{"time": 0.5, "hotkey_id": "...", "label": "..."}]\n'
        "}"
    )
    if user_note:
        system_prompt += (
            "\n\n【高优先级用户导演要求（人设与表演风格）】\n"
            "用户明确指定了以下人设/表演风格要求，请在不违背上述 JSON 约束、时间边界与表情/热键白名单的前提下，"
            "优先贴合该要求来选择 style.preset、情绪基调、动作克制/活跃程度、闭眼与眼神偏好：\n"
            f">>> {user_note}"
        )

    payload: dict[str, Any] = {
        "audio_summary": _build_acoustic_summary(analysis),
        "aligned_phrases": _build_phrase_lines(analysis),
        "vts_expression_whitelist": expr_whitelist,
        "vts_hotkey_whitelist": hotkey_whitelist,
    }
    if style_override is not None:
        payload["preferred_style"] = style_override.model_dump()
    if baseline_script is not None:
        payload["local_baseline_reference"] = {
            "summary": baseline_script.summary,
            "emotions_count": len(baseline_script.emotions),
            "gestures_count": len(baseline_script.gestures),
            "expressions": [
                e.model_dump(include={"time", "expression", "active"})
                for e in baseline_script.expressions[:8]
            ],
        }
    if user_note:
        payload["user_director_note"] = user_note

    if user_note:
        user_prompt = (
            f"【高优先级导演附加要求】：{user_note}\n"
            "请优先遵循以上人设与风格要求（同时严格遵守 JSON 格式与表情/热键白名单），"
            "基于以下结构化素材生成完整 PerformanceScript JSON：\n"
            f"{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}"
        )
    else:
        user_prompt = (
            "请基于以下结构化素材生成完整 PerformanceScript JSON：\n"
            f"{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}"
        )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _format_timeout_detail(
    cfg: LLMDirectorConfig,
    elapsed_sec: float,
    received_chars: int,
) -> str:
    return (
        f"请求模型 {cfg.model} ({cfg.base_url}) 超时"
        f"（设定 {cfg.timeout_sec:.1f}s，已等待 {elapsed_sec:.1f}s，收到 {received_chars} 字符），"
        "建议增大超时或点击测试连通性"
    )


def _format_exception_detail(exc: Exception) -> str:
    raw = str(exc).strip()
    status_code = getattr(exc, "status_code", None)
    if raw and status_code is not None and str(status_code) not in raw:
        return f"HTTP {status_code}: {raw}"
    if raw:
        return raw
    if status_code is not None:
        return f"HTTP {status_code} ({type(exc).__name__})"
    return type(exc).__name__


class LLMDirector:
    """基于 OpenAI 兼容接口的异步智能导演，异常时自动回退至 ``LocalDirector``。"""

    def __init__(
        self,
        *,
        config: LLMDirectorConfig | None = None,
        settings: AppSettings | None = None,
        local_director: LocalDirector | None = None,
        client: Any | None = None,
    ) -> None:
        if config is not None:
            self.config = config
        elif settings is not None:
            self.config = LLMDirectorConfig.from_settings(settings)
        else:
            self.config = LLMDirectorConfig(enabled=False, api_key=None)

        self.local_director = local_director or LocalDirector()
        self._injected_client = client

    def is_configured(self, config_override: LLMDirectorConfig | None = None) -> tuple[bool, str | None]:
        """检查当前配置是否具备发起 LLM 请求的条件。"""
        cfg = config_override or self.config
        if self._injected_client is not None:
            if not cfg.enabled:
                return False, "llm_disabled"
            return True, None
        if not cfg.enabled:
            return False, "llm_disabled"
        has_key = bool(cfg.api_key and cfg.api_key.strip())
        if not has_key and not _is_local_base_url(cfg.base_url):
            return False, "api_key_missing"
        return True, None

    async def test_connection(
        self,
        config_override: LLMDirectorConfig | None = None,
    ) -> dict[str, Any]:
        """发送极简请求测试当前 OpenAI 兼容后端的真实连通性与响应延迟。"""
        cfg = config_override or self.config
        t0 = time.perf_counter()

        if self._injected_client is None:
            has_key = bool(cfg.api_key and cfg.api_key.strip())
            if not has_key and not _is_local_base_url(cfg.base_url):
                return {
                    "ok": False,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "model": cfg.model,
                    "base_url": cfg.base_url,
                    "reply_preview": "",
                    "error": "未配置 API Key（远程 OpenAI 兼容接口需要提供有效的 API Key）",
                }

        progress = {"chars": 0}
        messages = [{"role": "user", "content": "Reply with OK"}]
        try:
            raw_reply = await self._call_chat_completion(
                messages,
                cfg,
                json_mode=False,
                max_tokens=16,
                progress=progress,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            preview = raw_reply.strip()[:120]
            return {
                "ok": True,
                "latency_ms": elapsed_ms,
                "model": cfg.model,
                "base_url": cfg.base_url,
                "reply_preview": preview,
                "error": None,
            }
        except (TimeoutError, APITimeoutError):
            elapsed_sec = time.perf_counter() - t0
            detail = _format_timeout_detail(cfg, elapsed_sec, progress["chars"])
            logger.warning("LLM 连通性测试超时: %s", detail)
            return {
                "ok": False,
                "latency_ms": round(elapsed_sec * 1000.0, 2),
                "model": cfg.model,
                "base_url": cfg.base_url,
                "reply_preview": "",
                "error": detail,
            }
        except (APIConnectionError, APIError) as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            detail = f"调用 {cfg.model} ({cfg.base_url}) 失败: {_format_exception_detail(exc)}"
            logger.warning("LLM 连通性测试 API 异常: %s", detail)
            return {
                "ok": False,
                "latency_ms": elapsed_ms,
                "model": cfg.model,
                "base_url": cfg.base_url,
                "reply_preview": "",
                "error": detail,
            }
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            detail = f"连通性测试异常（{type(exc).__name__}）: {_format_exception_detail(exc)}"
            logger.warning("LLM 连通性测试未预期异常: %s", detail)
            return {
                "ok": False,
                "latency_ms": elapsed_ms,
                "model": cfg.model,
                "base_url": cfg.base_url,
                "reply_preview": "",
                "error": detail,
            }

    async def direct(
        self,
        analysis: AudioAnalysisResult,
        *,
        capabilities: VTSModelCapabilities | None = None,
        style_override: StyleControls | None = None,
        baseline_script: PerformanceScript | None = None,
        user_instruction: str = "",
        config_override: LLMDirectorConfig | None = None,
        requested_mode: Literal["llm", "hybrid"] = "llm",
        protected_expressions: Collection[str] | None = None,
        protected_hotkeys: Collection[str] | None = None,
    ) -> DirectorResult:
        """异步调用 LLM 生成导演剧本，任何配置缺失、超时、网络或校验错误均优雅回退至本地基线。"""
        cfg = config_override or self.config
        t0 = time.perf_counter()
        effective_caps = filter_director_capabilities(
            capabilities,
            protected_expressions=protected_expressions,
            protected_hotkeys=protected_hotkeys,
            exclude_outfit_accessories=True,
        )

        def _fallback(reason: str) -> DirectorResult:
            script = baseline_script or self.local_director.direct(
                analysis,
                capabilities=capabilities,
                style_override=style_override,
                protected_expressions=protected_expressions,
                protected_hotkeys=protected_hotkeys,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return DirectorResult(
                script=script,
                metadata=DirectorMetadata(
                    requested_mode=requested_mode,
                    effective_source="local",
                    fallback_used=True,
                    fallback_reason=reason,
                    model=cfg.model,
                    base_url=cfg.base_url,
                    latency_ms=round(elapsed_ms, 2),
                ),
            )

        if analysis.duration <= 0.0:
            return _fallback("empty_audio_duration")

        ready, reason = self.is_configured(cfg)
        if not ready:
            return _fallback(reason or "llm_not_configured")

        messages = build_director_messages(
            analysis,
            capabilities=effective_caps,
            baseline_script=baseline_script,
            style_override=style_override,
            user_instruction=user_instruction,
        )

        progress = {"chars": 0}
        try:
            raw_content = await self._call_chat_completion(
                messages,
                cfg,
                json_mode=True,
                progress=progress,
            )
        except (TimeoutError, APITimeoutError):
            elapsed_sec = time.perf_counter() - t0
            detail = _format_timeout_detail(cfg, elapsed_sec, progress["chars"])
            logger.warning("LLM 导演请求超时，已自动回退本地基线: %s", detail)
            return _fallback(f"timeout: {detail}")
        except (APIConnectionError, APIError) as exc:
            detail = f"调用 {cfg.model} ({cfg.base_url}) 失败: {_format_exception_detail(exc)}"
            logger.warning("LLM 导演 API/网络异常，已自动回退本地基线: %s", detail)
            return _fallback(f"api_error: {detail}")
        except Exception as exc:
            detail = _format_exception_detail(exc)
            logger.warning("LLM 导演调用发生未预期异常，已自动回退本地基线: %s: %s", type(exc).__name__, detail)
            return _fallback(f"unexpected_error: {type(exc).__name__}: {detail}")

        try:
            parsed_dict = _extract_json_payload(raw_content)
            validated = self._validate_llm_payload(
                parsed_dict,
                analysis=analysis,
                style_override=style_override,
            )
        except (json.JSONDecodeError, ValueError, ValidationError) as exc:
            detail = _format_exception_detail(exc)
            logger.warning("LLM 导演输出解析/Pydantic 校验失败，已自动回退本地基线: %s", detail)
            return _fallback(f"validation_error: {detail}")

        # 严格执行时间裁剪、重叠清理与过滤后的 VTS 表情/热键白名单过滤（自动拦截受保护与换装项）
        sanitized, dropped_exprs, dropped_hotkeys = sanitize_performance_script(
            validated,
            duration=analysis.duration,
            capabilities=effective_caps,
        )
        # 若未提供 VTS 模型能力，则拒绝 LLM 凭空编造 .exp3.json 文件名
        if effective_caps is None and sanitized.expressions:
            extra_dropped = [e.expression for e in sanitized.expressions]
            dropped_exprs.extend(extra_dropped)
            sanitized = sanitized.model_copy(update={"expressions": []})
        if effective_caps is None and sanitized.hotkeys:
            dropped_hotkeys.extend([h.hotkey_id for h in sanitized.hotkeys])
            sanitized = sanitized.model_copy(update={"hotkeys": []})

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return DirectorResult(
            script=sanitized,
            metadata=DirectorMetadata(
                requested_mode=requested_mode,
                effective_source="llm",
                fallback_used=False,
                fallback_reason=None,
                model=cfg.model,
                base_url=cfg.base_url,
                latency_ms=round(elapsed_ms, 2),
                dropped_invalid_expressions=dropped_exprs,
                dropped_invalid_hotkeys=dropped_hotkeys,
            ),
        )

    def _build_client(self, cfg: LLMDirectorConfig) -> AsyncOpenAI:
        http_timeout = OpenAITimeout(
            connect=15.0,
            read=cfg.timeout_sec,
            write=30.0,
            pool=15.0,
        )
        return AsyncOpenAI(
            api_key=(cfg.api_key or "ollama").strip(),
            base_url=cfg.base_url,
            timeout=http_timeout,
            max_retries=0,
        )

    async def _call_chat_completion(
        self,
        messages: list[dict[str, str]],
        cfg: LLMDirectorConfig,
        *,
        json_mode: bool = True,
        max_tokens: int | None = None,
        progress: dict[str, int] | None = None,
    ) -> str:
        owns_client = self._injected_client is None
        client = self._injected_client or self._build_client(cfg)
        progress_counter = progress if progress is not None else {"chars": 0}
        deadline = time.perf_counter() + float(cfg.timeout_sec)

        kwargs: dict[str, Any] = {
            "model": cfg.model,
            "messages": messages,
            "stream": True,
            "temperature": cfg.temperature,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens

        try:
            response = await self._create_with_compat_fallback(client, kwargs, deadline)

            # 兼容流式异步迭代器与普通 Completion 响应（含测试 Mock）
            if hasattr(response, "__aiter__"):
                return await self._consume_stream(response, deadline, progress_counter)

            text = _extract_completion_text(response)
            progress_counter["chars"] += len(text)
            return text
        finally:
            if owns_client and hasattr(client, "close"):
                close_res = client.close()
                if inspect.isawaitable(close_res):
                    await close_res

    async def _create_with_compat_fallback(
        self,
        client: Any,
        kwargs: dict[str, Any],
        deadline: float,
    ) -> Any:
        """在兼容中转站/推理模型拒绝某些可选参数时，按需降级参数并重试。"""
        for _ in range(4):
            remaining = deadline - time.perf_counter()
            if remaining <= 0.0:
                raise TimeoutError("发起请求前已超出总超时预算")
            try:
                return await asyncio.wait_for(
                    client.chat.completions.create(**kwargs),
                    timeout=remaining,
                )
            except APIError as exc:
                msg = str(exc).lower()
                if "response_format" in kwargs and ("response_format" in msg or "json_object" in msg):
                    logger.info("服务端不支持 response_format=json_object，移除后重试。")
                    kwargs.pop("response_format", None)
                    continue
                if "temperature" in kwargs and "temperature" in msg:
                    logger.info("服务端不支持自定义 temperature，移除后重试。")
                    kwargs.pop("temperature", None)
                    continue
                if kwargs.get("stream") is True and "stream" in msg:
                    logger.info("服务端不支持 stream=True，降级为非流式重试。")
                    kwargs["stream"] = False
                    continue
                if "max_tokens" in kwargs and "max_tokens" in msg:
                    logger.info("服务端不支持 max_tokens，移除后重试。")
                    kwargs.pop("max_tokens", None)
                    continue
                raise
        # 理论不可达，作为安全兜底
        remaining = max(0.1, deadline - time.perf_counter())
        return await asyncio.wait_for(client.chat.completions.create(**kwargs), timeout=remaining)

    async def _consume_stream(
        self,
        stream_response: Any,
        deadline: float,
        progress_counter: dict[str, int],
    ) -> str:
        """在总超时截止线内流式聚合并统计已接收字符数。"""
        chunks: list[str] = []
        aiter = stream_response.__aiter__()
        try:
            while True:
                remaining = deadline - time.perf_counter()
                if remaining <= 0.0:
                    raise TimeoutError("流式接收超过设定超时上限")
                try:
                    chunk = await asyncio.wait_for(aiter.__anext__(), timeout=remaining)
                except StopAsyncIteration:
                    break
                piece = _extract_stream_chunk_text(chunk)
                if piece:
                    chunks.append(piece)
                    progress_counter["chars"] += len(piece)
        finally:
            close_fn = getattr(stream_response, "close", None) or getattr(stream_response, "aclose", None)
            if callable(close_fn):
                try:
                    res = close_fn()
                    if inspect.isawaitable(res):
                        await res
                except Exception:
                    pass

        combined = "".join(chunks)
        if not combined.strip():
            raise ValueError("LLM 流式响应未返回有效文本内容")
        return combined

    @staticmethod
    def _validate_llm_payload(
        payload: dict[str, Any],
        *,
        analysis: AudioAnalysisResult,
        style_override: StyleControls | None,
    ) -> PerformanceScript:
        """兼容常见字段别名并通过 Pydantic v2 严格校验为 ``PerformanceScript``。"""
        data = dict(payload)

        # 兼容部分模型输出 gaze_events 字段名
        if "gaze" not in data and "gaze_events" in data:
            data["gaze"] = data.pop("gaze_events")

        # 强制使用真实音频模式、时长与来源标记
        data["mode"] = analysis.mode
        data["duration"] = max(0.0, float(analysis.duration))
        data["source"] = "llm"

        if style_override is not None:
            data["style"] = style_override.model_dump()
        elif "style" not in data or not isinstance(data.get("style"), dict):
            default_preset = (
                "energetic_singing" if analysis.mode == AudioMode.SINGING else "natural_speech"
            )
            data["style"] = StyleControls(preset=default_preset).model_dump()

        # 若 LLM 返回空列表键为 None，转为 []，并预先对时间字段做非负/上界裁剪
        dur = max(0.0, float(analysis.duration))
        for list_key in ("emotions", "gestures", "gaze", "expressions", "hotkeys"):
            if data.get(list_key) is None:
                data[list_key] = []
            elif isinstance(data.get(list_key), list):
                clamped_items: list[Any] = []
                for item in data[list_key]:
                    if not isinstance(item, dict):
                        clamped_items.append(item)
                        continue
                    row = dict(item)
                    if "start" in row and isinstance(row["start"], (int, float)):
                        row["start"] = max(0.0, min(dur, float(row["start"])))
                    if "end" in row and isinstance(row["end"], (int, float)):
                        row["end"] = max(0.0, min(dur, float(row["end"])))
                        if "start" in row and isinstance(row["start"], (int, float)) and row["end"] < row["start"]:
                            row["end"] = row["start"]
                    if "time" in row and isinstance(row["time"], (int, float)):
                        row["time"] = max(0.0, min(dur, float(row["time"])))
                    clamped_items.append(row)
                data[list_key] = clamped_items

        return PerformanceScript.model_validate(data)
