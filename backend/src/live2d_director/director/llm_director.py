"""OpenAI 兼容异步 LLM 导演编排器（支持任意 OpenAI / DeepSeek / Ollama 兼容后端）。

核心保障：
- 自动构造精炼结构化导演 Prompt：注入分句对齐台本/歌词、音乐段落与能量/音高摘要、
  当前 VTS 模型真实可用的 `.exp3.json` 表情与 Hotkey 白名单，严禁 LLM 编造不存在的表情名。
- 支持 JSON Mode / Structured Output 解析，经 Pydantic v2 严格校验后执行时间边界裁剪、
  重叠清理与能力白名单硬过滤。
- 当 API Key 未配置、请求超时、网络/API 异常或输出校验失败时，自动优雅降级回退至
  ``LocalDirector``，并在 ``DirectorMetadata`` 中完整记录降级原因与耗时。
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Any, Literal

from openai import APIConnectionError, APIError, APITimeoutError, AsyncOpenAI
from pydantic import BaseModel, Field, ValidationError

from live2d_director.config import AppSettings
from live2d_director.director.local_director import (
    LocalDirector,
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
    timeout_sec: float = Field(default=30.0, gt=0.5)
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


def _build_phrase_lines(analysis: AudioAnalysisResult, max_lines: int = 40) -> list[str]:
    """将词级对齐台本聚合成精炼的带时间戳分句摘要。"""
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
        lines = lines[:max_lines] + [f"...(共 {len(lines)} 句，已截断摘要)"]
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

    system_prompt = (
        "你是资深虚拟主播 Live2D 表演导演。你的职责是根据音频分析、对齐台本/歌词、音乐段落与模型能力，"
        "编排富有生理自然感、情绪层次与镜头交流感的 JSON 表演剧本（PerformanceScript）。\n"
        "严格约束：\n"
        "1. 仅输出合法 JSON 对象，不要包含额外解释文本。\n"
        f"2. emotion 必须取自: {valid_emotions}\n"
        f"3. gesture intent 必须取自: {valid_gestures}\n"
        f"4. gaze target 必须取自: {valid_gaze}\n"
        "5. 所有时间戳 start/end/time 必须位于 [0, duration] 区间内且 start <= end；情绪与视线区间避免重叠。\n"
        "6. 【极其重要】expressions 只能使用白名单中真实存在的 file 字符串；严禁编造不在白名单中的 .exp3.json！"
        "若白名单为空，expressions 必须返回空数组 []。激活表情后请配对给出 active=false 的淡出关闭事件。\n"
        "7. 【极其重要】hotkeys 只能使用白名单中真实存在的 hotkey_id；若白名单为空则返回 []。\n"
        "8. 输出 JSON 结构：\n"
        "{\n"
        '  "summary": "中文简短导演构思",\n'
        '  "style": {"preset": "natural_speech|passionate_speech|energetic_singing|ballad_singing", '
        '"amplitude": 1.0, "energy": 0.7, "groove": 0.7, "blink_rate": 1.0, '
        '"gaze_activity": 0.7, "lipsync_gain": 1.0, "smoothing": 0.5, "randomness": 0.5, "seed": 42},\n'
        '  "emotions": [{"start": 0.0, "end": 2.0, "emotion": "happy", "intensity": 0.8, "reason": "..."}],\n'
        '  "gestures": [{"start": 0.2, "end": 0.9, "intent": "nod_emphasis", '
        '"intensity": 0.8, "direction": 0.0, "note": "..."}],\n'
        '  "gaze": [{"start": 0.0, "end": 2.0, "target": "camera", "strength": 0.85}],\n'
        '  "expressions": [{"time": 0.2, "expression": "smile.exp3.json", "active": true, "fade_time": 0.25}],\n'
        '  "hotkeys": [{"time": 0.5, "hotkey_id": "...", "label": "..."}]\n'
        "}"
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
    if user_instruction.strip():
        payload["user_director_note"] = user_instruction.strip()

    user_prompt = (
        "请基于以下结构化素材生成完整 PerformanceScript JSON：\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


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
    ) -> DirectorResult:
        """异步调用 LLM 生成导演剧本，任何配置缺失、超时、网络或校验错误均优雅回退至本地基线。"""
        cfg = config_override or self.config
        t0 = time.perf_counter()

        def _fallback(reason: str) -> DirectorResult:
            script = baseline_script or self.local_director.direct(
                analysis,
                capabilities=capabilities,
                style_override=style_override,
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
            capabilities=capabilities,
            baseline_script=baseline_script,
            style_override=style_override,
            user_instruction=user_instruction,
        )

        try:
            raw_content = await self._call_chat_completion(messages, cfg)
        except (TimeoutError, APITimeoutError) as exc:
            logger.warning("LLM 导演请求超时，已自动回退本地基线: %s", exc)
            return _fallback(f"timeout: {exc}")
        except (APIConnectionError, APIError) as exc:
            logger.warning("LLM 导演 API/网络异常，已自动回退本地基线: %s", exc)
            return _fallback(f"api_error: {exc}")
        except Exception as exc:
            logger.warning("LLM 导演调用发生未预期异常，已自动回退本地基线: %s", exc)
            return _fallback(f"unexpected_error: {type(exc).__name__}: {exc}")

        try:
            parsed_dict = _extract_json_payload(raw_content)
            validated = self._validate_llm_payload(
                parsed_dict,
                analysis=analysis,
                style_override=style_override,
            )
        except (json.JSONDecodeError, ValueError, ValidationError) as exc:
            logger.warning("LLM 导演输出解析/Pydantic 校验失败，已自动回退本地基线: %s", exc)
            return _fallback(f"validation_error: {exc}")

        # 严格执行时间裁剪、重叠清理与当前模型 .exp3.json / Hotkey 白名单过滤
        sanitized, dropped_exprs, dropped_hotkeys = sanitize_performance_script(
            validated,
            duration=analysis.duration,
            capabilities=capabilities,
        )
        # 若未提供 VTS 模型能力，则拒绝 LLM 凭空编造 .exp3.json 文件名
        if capabilities is None and sanitized.expressions:
            extra_dropped = [e.expression for e in sanitized.expressions]
            dropped_exprs.extend(extra_dropped)
            sanitized = sanitized.model_copy(update={"expressions": []})
        if capabilities is None and sanitized.hotkeys:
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

    async def _call_chat_completion(
        self,
        messages: list[dict[str, str]],
        cfg: LLMDirectorConfig,
    ) -> str:
        owns_client = self._injected_client is None
        client = self._injected_client or AsyncOpenAI(
            api_key=(cfg.api_key or "ollama").strip(),
            base_url=cfg.base_url,
            timeout=cfg.timeout_sec,
        )
        try:
            kwargs: dict[str, Any] = {
                "model": cfg.model,
                "messages": messages,
                "temperature": cfg.temperature,
                "response_format": {"type": "json_object"},
            }
            try:
                response = await asyncio.wait_for(
                    client.chat.completions.create(**kwargs),
                    timeout=cfg.timeout_sec,
                )
            except APIError as exc:
                # 某些本地 OpenAI 兼容服务端不支持 response_format=json_object，尝试降级重试一次
                msg = str(exc).lower()
                if "response_format" in msg or "json_object" in msg:
                    kwargs.pop("response_format", None)
                    response = await asyncio.wait_for(
                        client.chat.completions.create(**kwargs),
                        timeout=cfg.timeout_sec,
                    )
                else:
                    raise

            choices = getattr(response, "choices", None) or []
            if not choices:
                raise ValueError("LLM 响应缺少 choices")
            message = getattr(choices[0], "message", None)
            content = getattr(message, "content", None)
            if not isinstance(content, str) or not content.strip():
                raise ValueError("LLM 响应 message.content 为空")
            return content
        finally:
            if owns_client and hasattr(client, "close"):
                await client.close()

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
