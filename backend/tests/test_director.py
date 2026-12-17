"""Phase 4 混合导演编排系统（LocalDirector / LLMDirector / DirectorService）单元测试。"""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from openai import APIConnectionError, APIError, APITimeoutError
from pydantic import ValidationError

from live2d_director.director import (
    DirectorService,
    LLMDirector,
    LLMDirectorConfig,
    LocalDirector,
    build_director_messages,
    filter_director_capabilities,
    is_likely_outfit_or_accessory,
    match_model_expression,
    parse_inline_tag_effect,
)
from live2d_director.schemas import (
    AcousticFrames,
    AlignedWord,
    AudioAnalysisResult,
    AudioMode,
    BeatGrid,
    EmotionLabel,
    EmotionSpan,
    GazeTarget,
    GestureIntent,
    InlineTag,
    MotionFrame,
    MotionTrack,
    MusicSection,
    MusicSectionType,
    PerformanceScript,
    StyleControls,
    VTSExpressionInfo,
    VTSHotkeyInfo,
    VTSModelCapabilities,
    VTSModelInfo,
)

# ---------------------------------------------------------------------------
# 测试夹具构造函数
# ---------------------------------------------------------------------------


def _make_capabilities() -> VTSModelCapabilities:
    return VTSModelCapabilities(
        model_info=VTSModelInfo(model_loaded=True, model_name="TestAvatar", model_id="m_01"),
        expressions=[
            VTSExpressionInfo(name="微笑", file="smile.exp3.json"),
            VTSExpressionInfo(name="开心", file="happy_bright.exp3.json"),
            VTSExpressionInfo(name="委屈", file="sad_cry.exp3.json"),
            VTSExpressionInfo(name="生气", file="angry.exp3.json"),
            VTSExpressionInfo(name="脸红害羞", file="shy_blush.exp3.json"),
            VTSExpressionInfo(name="星星眼", file="star_eyes.exp3.json"),
            VTSExpressionInfo(name="爱心眼", file="heart_eyes.exp3.json"),
            VTSExpressionInfo(name="眨眼Wink", file="wink_playful.exp3.json"),
            VTSExpressionInfo(name="惊讶", file="surprise.exp3.json"),
        ],
        hotkeys=[
            VTSHotkeyInfo(name="比心特效", type="TriggerAnimation", hotkey_id="hk_heart_fx"),
            VTSHotkeyInfo(name="切换猫耳", type="ToggleExpression", hotkey_id="hk_cat_ears"),
        ],
    )


def _make_speech_analysis() -> AudioAnalysisResult:
    fps = 60
    duration = 6.0
    n = int(duration * fps)

    rms = [0.15] * n
    rms_norm = [0.20] * n
    is_speech = [False] * n
    is_breath = [False] * n
    f0_hz = [0.0] * n
    f0_norm = [0.0] * n
    vibrato = [0.0] * n
    vowel_open = [0.1] * n
    vowel_spread = [0.1] * n
    vowel_round = [0.1] * n

    # 句1: 0.2s - 1.8s 高能开场问候
    for i in range(int(0.2 * fps), int(1.8 * fps)):
        is_speech[i] = True
        rms[i] = 0.5
        rms_norm[i] = 0.78
        f0_hz[i] = 240.0
        f0_norm[i] = 0.58

    # 换气段: 1.85s - 2.10s
    for i in range(int(1.85 * fps), int(2.10 * fps)):
        is_breath[i] = True
        rms_norm[i] = 0.18

    # 句2: 2.2s - 3.6s 疑问句
    for i in range(int(2.2 * fps), int(3.6 * fps)):
        is_speech[i] = True
        rms[i] = 0.35
        rms_norm[i] = 0.52
        f0_hz[i] = 280.0
        f0_norm[i] = 0.68

    # 3.6s - 4.7s 静默思考段 (1.1s)

    # 句3: 4.7s - 5.8s 开心收尾
    for i in range(int(4.7 * fps), int(5.8 * fps)):
        is_speech[i] = True
        rms[i] = 0.45
        rms_norm[i] = 0.66
        f0_hz[i] = 250.0
        f0_norm[i] = 0.55

    return AudioAnalysisResult(
        audio_sha256="a" * 64,
        mode=AudioMode.SPEECH,
        duration=duration,
        fps=fps,
        acoustic=AcousticFrames(
            fps=fps,
            rms=rms,
            rms_norm=rms_norm,
            is_speech=is_speech,
            is_breath=is_breath,
            f0_hz=f0_hz,
            f0_norm=f0_norm,
            vibrato=vibrato,
            vowel_open=vowel_open,
            vowel_spread=vowel_spread,
            vowel_round=vowel_round,
        ),
        words=[
            AlignedWord(text="大家", start=0.2, end=0.6, char_offset=0),
            AlignedWord(text="晚上好！", start=0.6, end=1.8, char_offset=2),
            AlignedWord(text="今天", start=2.2, end=2.7, char_offset=6),
            AlignedWord(text="猜猜看？", start=2.7, end=3.6, char_offset=8),
            AlignedWord(text="太开心了！", start=4.7, end=5.8, char_offset=12),
        ],
        inline_tags=[
            InlineTag(tag="微笑", char_offset=0, time=0.2),
            InlineTag(tag="歪头", char_offset=6, time=2.2),
            InlineTag(tag="wink", char_offset=12, time=4.7),
        ],
        cleaned_script="大家晚上好！今天猜猜看？太开心了！",
    )


def _make_singing_analysis() -> AudioAnalysisResult:
    fps = 60
    duration = 12.0
    n = int(duration * fps)

    rms = [0.2] * n
    rms_norm = [0.35] * n
    is_speech = [True] * n
    is_breath = [False] * n
    f0_hz = [260.0] * n
    f0_norm = [0.45] * n
    vibrato = [0.10] * n
    vowel_open = [0.4] * n
    vowel_spread = [0.3] * n
    vowel_round = [0.2] * n

    # 间奏 8.5s - 12.0s 无声
    for i in range(int(8.5 * fps), n):
        is_speech[i] = False
        rms_norm[i] = 0.28
        f0_hz[i] = 0.0
        f0_norm[i] = 0.0

    # 换气 3.75s - 3.95s
    for i in range(int(3.75 * fps), int(3.95 * fps)):
        is_speech[i] = False
        is_breath[i] = True

    # 副歌高音段 4.2s - 5.2s
    for i in range(int(4.2 * fps), int(5.2 * fps)):
        rms_norm[i] = 0.85
        f0_hz[i] = 520.0
        f0_norm[i] = 0.86

    # 副歌深情颤音段 6.0s - 7.4s
    for i in range(int(6.0 * fps), int(7.4 * fps)):
        rms_norm[i] = 0.72
        f0_hz[i] = 440.0
        f0_norm[i] = 0.65
        vibrato[i] = 0.68

    return AudioAnalysisResult(
        audio_sha256="b" * 64,
        mode=AudioMode.SINGING,
        duration=duration,
        fps=fps,
        acoustic=AcousticFrames(
            fps=fps,
            rms=rms,
            rms_norm=rms_norm,
            is_speech=is_speech,
            is_breath=is_breath,
            f0_hz=f0_hz,
            f0_norm=f0_norm,
            vibrato=vibrato,
            vowel_open=vowel_open,
            vowel_spread=vowel_spread,
            vowel_round=vowel_round,
        ),
        beat_grid=BeatGrid(
            bpm=128.0,
            beats=[i * 0.46875 for i in range(25)],
            downbeats=[i * 1.875 for i in range(6)],
            onset_strength=[0.5] * n,
        ),
        sections=[
            MusicSection(section_type=MusicSectionType.VERSE, start=0.0, end=4.0, energy_mean=0.42),
            MusicSection(section_type=MusicSectionType.CHORUS, start=4.0, end=8.5, energy_mean=0.82),
            MusicSection(section_type=MusicSectionType.INSTRUMENTAL, start=8.5, end=12.0, energy_mean=0.55),
        ],
        words=[
            AlignedWord(text="星光落在我肩上", start=0.3, end=3.6, char_offset=0),
            AlignedWord(text="一起奔向银河吧！", start=4.1, end=8.2, char_offset=7),
        ],
        inline_tags=[
            InlineTag(tag="深情", char_offset=0, time=0.3),
            InlineTag(tag="闭眼", char_offset=3, time=2.0),
            InlineTag(tag="星星眼", char_offset=7, time=4.1),
        ],
        cleaned_script="星光落在我肩上一起奔向银河吧！",
    )


class _MockOpenAIClient:
    """模拟 openai.AsyncOpenAI 的 chat.completions.create 接口。"""

    def __init__(self, handler: Any) -> None:
        self.calls: list[dict[str, Any]] = []
        self._handler = handler
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        result = self._handler(kwargs)
        if asyncio.iscoroutine(result):
            return await result
        return result


def _make_completion_response(content: str) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


# ---------------------------------------------------------------------------
# 1. 内联标签解析与 VTS 表情模糊匹配测试
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tag", "expected_emotion", "expected_gesture", "expected_hint"),
    [
        ("微笑", EmotionLabel.HAPPY, None, "smile"),
        ("开心", EmotionLabel.HAPPY, None, "happy"),
        ("深情", EmotionLabel.TENDER, None, "tender"),
        ("惊讶", EmotionLabel.SURPRISED, None, "surprise"),
        ("委屈", EmotionLabel.SAD, None, "sad"),
        ("生气", EmotionLabel.ANGRY, None, "angry"),
        ("害羞", EmotionLabel.SHY, None, "shy"),
        ("调皮", EmotionLabel.PLAYFUL, None, "playful"),
        ("闭眼", None, GestureIntent.EYES_CLOSED_SINGING, None),
        ("点头", None, GestureIntent.NOD_EMPHASIS, None),
        ("歪头", None, GestureIntent.HEAD_TILT_CURIOUS, None),
        ("wink", EmotionLabel.PLAYFUL, GestureIntent.HEAD_TILT_CURIOUS, "wink"),
        ("happy", EmotionLabel.HAPPY, None, "happy"),
        ("surprised", EmotionLabel.SURPRISED, None, "surprise"),
    ],
)
def test_parse_inline_tag_effect_zh_and_en(
    tag: str,
    expected_emotion: EmotionLabel | None,
    expected_gesture: GestureIntent | None,
    expected_hint: str | None,
) -> None:
    effect = parse_inline_tag_effect(tag)
    assert effect.emotion == expected_emotion
    assert effect.gesture == expected_gesture
    assert effect.expression_hint == expected_hint


def test_fuzzy_expression_matching_against_vts_capabilities() -> None:
    caps = _make_capabilities()
    assert match_model_expression("smile", caps).file == "smile.exp3.json"  # type: ignore[union-attr]
    assert match_model_expression("happy", caps).file == "happy_bright.exp3.json"  # type: ignore[union-attr]
    assert match_model_expression("sad", caps).file == "sad_cry.exp3.json"  # type: ignore[union-attr]
    assert match_model_expression("angry", caps).file == "angry.exp3.json"  # type: ignore[union-attr]
    assert match_model_expression("shy", caps).file == "shy_blush.exp3.json"  # type: ignore[union-attr]
    assert match_model_expression("star", caps).file == "star_eyes.exp3.json"  # type: ignore[union-attr]
    assert match_model_expression("heart", caps).file == "heart_eyes.exp3.json"  # type: ignore[union-attr]
    assert match_model_expression("wink", caps).file == "wink_playful.exp3.json"  # type: ignore[union-attr]
    # 不存在的荒诞名称不会误匹配
    assert match_model_expression("zxq_nonexistent_999", caps) is None


# ---------------------------------------------------------------------------
# 2. LocalDirector 离线演说 / 唱歌编排与随机 Take 可复现性测试
# ---------------------------------------------------------------------------


def test_local_director_speech_mode_with_tags_and_capabilities() -> None:
    analysis = _make_speech_analysis()
    caps = _make_capabilities()
    director = LocalDirector()

    script = director.direct(analysis, capabilities=caps)
    assert isinstance(script, PerformanceScript)
    assert script.source == "local"
    assert script.mode == AudioMode.SPEECH
    assert script.duration == pytest.approx(6.0)
    assert script.emotions
    assert script.gestures
    assert script.gaze

    # 内联标签 [微笑]、[wink] 与 [歪头] 被精准编排
    emotion_labels = {e.emotion for e in script.emotions}
    assert EmotionLabel.HAPPY in emotion_labels
    assert EmotionLabel.PLAYFUL in emotion_labels

    gesture_intents = {g.intent for g in script.gestures}
    assert GestureIntent.HEAD_TILT_CURIOUS in gesture_intents
    assert GestureIntent.BREATH_LIFT in gesture_intents

    # 所有生成的表情均严格来自模型真实存在的 .exp3.json 文件
    valid_files = {e.file for e in caps.expressions}
    assert script.expressions
    assert all(ev.expression in valid_files for ev in script.expressions)
    assert any(ev.expression == "smile.exp3.json" and ev.active for ev in script.expressions)
    assert any(ev.expression == "wink_playful.exp3.json" and ev.active for ev in script.expressions)

    # 时间边界与情绪/视线无重叠不变量
    for span in script.emotions:
        assert 0.0 <= span.start <= span.end <= analysis.duration
    for a, b in zip(script.emotions, script.emotions[1:], strict=False):
        assert a.end <= b.start + 1e-4
    for a, b in zip(script.gaze, script.gaze[1:], strict=False):
        assert a.end <= b.start + 1e-4


def test_local_director_singing_mode_sections_high_note_vibrato() -> None:
    analysis = _make_singing_analysis()
    caps = _make_capabilities()
    director = LocalDirector()

    script = director.direct(analysis, capabilities=caps)
    assert script.mode == AudioMode.SINGING
    assert script.style.preset == "energetic_singing"

    intents = {g.intent for g in script.gestures}
    assert GestureIntent.SWAY_GROOVE in intents
    assert GestureIntent.HIGH_NOTE_LIFT in intents
    assert GestureIntent.EYES_CLOSED_SINGING in intents
    assert GestureIntent.BREATH_LIFT in intents

    # 星星眼标签正确匹配到模型真实表情 star_eyes.exp3.json
    assert any(e.expression == "star_eyes.exp3.json" and e.active for e in script.expressions)


def test_local_director_seed_reproducibility_and_randomness_variation() -> None:
    analysis = _make_speech_analysis()
    caps = _make_capabilities()
    director = LocalDirector()

    # 1. 同 seed + 相同 randomness -> 100% 逐字段完全一致
    style_a1 = StyleControls(preset="natural_speech", seed=101, randomness=0.75)
    style_a2 = StyleControls(preset="natural_speech", seed=101, randomness=0.75)
    s_a1 = director.direct(analysis, capabilities=caps, style_override=style_a1)
    s_a2 = director.direct(analysis, capabilities=caps, style_override=style_a2)
    assert s_a1.model_dump() == s_a2.model_dump()

    # 2. 不同 seed + 较高 randomness -> 像真人多条 Take 一样呈现细腻差异
    style_b = StyleControls(preset="natural_speech", seed=999, randomness=0.85)
    s_b = director.direct(analysis, capabilities=caps, style_override=style_b)
    assert s_a1.model_dump(exclude={"summary", "style"}) != s_b.model_dump(exclude={"summary", "style"})

    # 3. randomness=0.0 时保持最稳健确定输出（即使换不同 seed，事件编排轨迹一致）
    det_1 = director.direct(
        analysis,
        capabilities=caps,
        style_override=StyleControls(preset="natural_speech", seed=11, randomness=0.0),
    )
    det_2 = director.direct(
        analysis,
        capabilities=caps,
        style_override=StyleControls(preset="natural_speech", seed=2222, randomness=0.0),
    )
    assert det_1.model_dump(exclude={"summary", "style"}) == det_2.model_dump(exclude={"summary", "style"})


# ---------------------------------------------------------------------------
# 3. LLMDirector Prompt 构造、Mock OpenAI 正常编排、白名单过滤与降级回退测试
# ---------------------------------------------------------------------------


def test_build_director_messages_injects_whitelist_and_summaries() -> None:
    analysis = _make_singing_analysis()
    caps = _make_capabilities()
    msgs = build_director_messages(analysis, capabilities=caps, user_instruction="副歌更燃一点")

    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert "严禁编造" in msgs[0]["content"]
    user_content = msgs[1]["content"]
    assert "smile.exp3.json" in user_content
    assert "hk_heart_fx" in user_content
    assert "chorus" in user_content
    assert "副歌更燃一点" in user_content


@pytest.mark.asyncio
async def test_llm_director_success_validates_clamps_and_strips_hallucinations() -> None:
    analysis = _make_speech_analysis()
    caps = _make_capabilities()

    llm_output = {
        "summary": "AI 精细演说编排",
        "style": {"preset": "natural_speech", "amplitude": 1.1, "randomness": 0.6, "seed": 7},
        "emotions": [
            {"start": -1.0, "end": 3.5, "emotion": "happy", "intensity": 0.85, "reason": "热情开场"},
            {"start": 2.5, "end": 9.9, "emotion": "playful", "intensity": 0.8, "reason": "重叠与越界测试"},
        ],
        "gestures": [
            {"start": 0.2, "end": 1.0, "intent": "nod_emphasis", "intensity": 0.9, "direction": 0.0},
        ],
        "gaze_events": [  # 测试 gaze_events 别名兼容
            {"start": 0.0, "end": 4.0, "target": "camera", "strength": 0.9},
            {"start": 3.5, "end": 7.0, "target": "up_right", "strength": 0.75},
        ],
        "expressions": [
            {"time": 0.2, "expression": "smile.exp3.json", "active": True, "fade_time": 0.25},
            {"time": 1.0, "expression": "hallucinated_fake.exp3.json", "active": True, "fade_time": 0.25},
            {"time": 2.0, "expression": "smile.exp3.json", "active": False, "fade_time": 0.25},
        ],
        "hotkeys": [
            {"time": 0.5, "hotkey_id": "hk_heart_fx", "label": "比心"},
            {"time": 1.5, "hotkey_id": "hk_nonexistent", "label": "编造热键"},
        ],
    }

    mock_client = _MockOpenAIClient(
        lambda _kwargs: _make_completion_response(f"```json\n{json.dumps(llm_output, ensure_ascii=False)}\n```")
    )
    director = LLMDirector(
        config=LLMDirectorConfig(enabled=True, api_key="sk-test", model="gpt-4o-mini"),
        client=mock_client,
    )

    result = await director.direct(analysis, capabilities=caps)
    assert result.metadata.effective_source == "llm"
    assert result.metadata.fallback_used is False
    assert result.script.source == "llm"
    assert result.script.duration == pytest.approx(6.0)

    # 时间裁剪与重叠清理生效
    assert result.script.emotions[0].start == 0.0
    assert result.script.emotions[0].end == pytest.approx(2.5)
    assert result.script.emotions[1].start == pytest.approx(2.5)
    assert result.script.emotions[1].end == pytest.approx(6.0)
    assert result.script.gaze[-1].end == pytest.approx(6.0)
    assert result.script.gaze[0].end <= result.script.gaze[1].start + 1e-4

    # 编造的表情与热键被硬拦截并记录在 metadata 中
    assert [e.expression for e in result.script.expressions] == ["smile.exp3.json", "smile.exp3.json"]
    assert result.metadata.dropped_invalid_expressions == ["hallucinated_fake.exp3.json"]
    assert [h.hotkey_id for h in result.script.hotkeys] == ["hk_heart_fx"]
    assert result.metadata.dropped_invalid_hotkeys == ["hk_nonexistent"]


@pytest.mark.asyncio
async def test_llm_director_fallbacks_gracefully_on_all_error_modes() -> None:
    analysis = _make_speech_analysis()
    caps = _make_capabilities()

    # 1. API Key 缺失 -> 自动回退本地基线
    d_no_key = LLMDirector(
        config=LLMDirectorConfig(enabled=True, api_key=None, base_url="https://api.openai.com/v1")
    )
    res_no_key = await d_no_key.direct(analysis, capabilities=caps)
    assert res_no_key.metadata.fallback_used is True
    assert res_no_key.metadata.effective_source == "local"
    assert res_no_key.metadata.fallback_reason == "api_key_missing"
    assert res_no_key.script.source == "local"
    assert res_no_key.script.emotions

    # 2. 请求超时 -> 自动回退
    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")

    def _raise_timeout(_kw: Any) -> Any:
        raise APITimeoutError(request=req)

    d_timeout = LLMDirector(
        config=LLMDirectorConfig(enabled=True, api_key="sk-test"),
        client=_MockOpenAIClient(_raise_timeout),
    )
    res_timeout = await d_timeout.direct(analysis, capabilities=caps)
    assert res_timeout.metadata.fallback_used is True
    assert res_timeout.metadata.fallback_reason is not None
    assert res_timeout.metadata.fallback_reason.startswith("timeout:")

    # 3. 网络连接异常 -> 自动回退
    def _raise_conn(_kw: Any) -> Any:
        raise APIConnectionError(request=req)

    d_conn = LLMDirector(
        config=LLMDirectorConfig(enabled=True, api_key="sk-test"),
        client=_MockOpenAIClient(_raise_conn),
    )
    res_conn = await d_conn.direct(analysis, capabilities=caps)
    assert res_conn.metadata.fallback_used is True
    assert res_conn.metadata.fallback_reason is not None
    assert res_conn.metadata.fallback_reason.startswith("api_error:")

    # 4. 非法输出（JSON 语法错误或 Pydantic 枚举非法） -> 自动回退
    bad_payload = json.dumps({"emotions": [{"start": 0.0, "end": 1.0, "emotion": "not_a_real_emotion"}]})
    d_bad = LLMDirector(
        config=LLMDirectorConfig(enabled=True, api_key="sk-test"),
        client=_MockOpenAIClient(lambda _kw: _make_completion_response(bad_payload)),
    )
    res_bad = await d_bad.direct(analysis, capabilities=caps)
    assert res_bad.metadata.fallback_used is True
    assert res_bad.metadata.fallback_reason is not None
    assert res_bad.metadata.fallback_reason.startswith("validation_error:")


# ---------------------------------------------------------------------------
# 4. DirectorService 门面、单事件增删改与快速轨迹重算测试
# ---------------------------------------------------------------------------


class _SpySynthesizer:
    def __init__(self) -> None:
        self.calls: int = 0

    def synthesize(self, analysis: AudioAnalysisResult, script: PerformanceScript) -> MotionTrack:
        self.calls += 1
        fps = analysis.fps or 60
        n = max(1, int(round(analysis.duration * fps)))
        # 让 head_y 反映首个情绪强度，方便验证增量重算结果
        first_int = script.emotions[0].intensity if script.emotions else 0.0
        frames = [MotionFrame(time=i / fps, head_y=first_int * 0.5) for i in range(n)]
        return MotionTrack(
            fps=fps,
            duration=analysis.duration,
            frames=frames,
            expression_events=list(script.expressions),
            hotkey_events=list(script.hotkeys),
            preset=script.style.preset,
            seed=script.style.seed,
        )


@pytest.mark.asyncio
async def test_director_service_modes_patch_and_fast_recompute() -> None:
    analysis = _make_speech_analysis()
    caps = _make_capabilities()
    spy_synth = _SpySynthesizer()

    service = DirectorService(
        llm_director=LLMDirector(
            config=LLMDirectorConfig(enabled=False, api_key=None),
        ),
        synthesizer=spy_synth,
    )

    # Local 模式
    script_local = await service.generate_script(analysis, mode="local", capabilities=caps)
    assert script_local.source == "local"
    assert service.last_metadata is not None
    assert service.last_metadata.fallback_used is False

    # Hybrid 模式在未配置 LLM 时自动返回本地基线且记录原因
    script_hybrid = await service.generate_script(analysis, mode="hybrid", capabilities=caps)
    assert script_hybrid.source == "local"
    assert service.last_metadata is not None
    assert service.last_metadata.requested_mode == "hybrid"
    assert service.last_metadata.fallback_used is True

    # 单事件增删改 + 快速重算 (< 0.5s)
    t0 = time.perf_counter()
    added_span = EmotionSpan(
        id="emo_custom_1",
        start=0.0,
        end=1.2,
        emotion=EmotionLabel.EXCITED,
        intensity=0.95,
        reason="手动强化开场",
    )
    script_after_add, track_1 = service.patch_and_recompute(
        analysis,
        script_local,
        track="emotions",
        action="add",
        event=added_span,
        capabilities=caps,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5
    assert spy_synth.calls == 1
    assert script_after_add.source == "manual"
    assert any(e.id == "emo_custom_1" for e in script_after_add.emotions)
    assert track_1.frames[0].head_y == pytest.approx(0.95 * 0.5)

    # 单事件更新
    script_after_upd, track_2 = service.patch_and_recompute(
        analysis,
        script_after_add,
        track="emotions",
        action="update",
        event_id="emo_custom_1",
        event={"intensity": 0.4},
        capabilities=caps,
    )
    assert track_2.frames[0].head_y == pytest.approx(0.4 * 0.5)

    # 单事件删除
    script_after_del = service.apply_event_patch(
        script_after_upd,
        track="emotions",
        action="delete",
        event_id="emo_custom_1",
        capabilities=caps,
    )
    assert all(e.id != "emo_custom_1" for e in script_after_del.emotions)

    # 独立 recompute_track 接口支持传入临时 synthesizer 覆盖
    track_override = service.recompute_track(analysis, script_after_del, synthesizer=spy_synth)
    assert track_override.num_frames == int(analysis.duration * analysis.fps)
    assert spy_synth.calls == 3


@pytest.mark.asyncio
async def test_director_service_integrates_real_motion_synthesizer() -> None:
    """端到端验证 DirectorService 默认自动对接真实 MotionSynthesizer 快速重算 60fps 轨迹。"""
    analysis = _make_singing_analysis()
    caps = _make_capabilities()
    service = DirectorService()

    script = await service.generate_script(analysis, mode="local", capabilities=caps)
    t0 = time.perf_counter()
    track = service.recompute_track(analysis, script)
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.5
    assert track.fps == 60
    assert track.num_frames == int(round(analysis.duration * analysis.fps))
    assert track.preset == script.style.preset
    assert track.seed == script.style.seed
    assert len(track.expression_events) == len(script.expressions)


# ---------------------------------------------------------------------------
# 5. 长音频中转站防超时、流式聚合、兼容降级重试与连通性测试 (#52)
# ---------------------------------------------------------------------------


class _MockAsyncStream:
    """模拟 OpenAI AsyncStream，支持逐 chunk 产出与中途超时。"""

    def __init__(self, pieces: list[str], *, delay_after_idx: int | None = None, delay_sec: float = 0.0) -> None:
        self._pieces = pieces
        self._delay_after_idx = delay_after_idx
        self._delay_sec = delay_sec
        self._idx = 0
        self.closed = False

    def __aiter__(self) -> _MockAsyncStream:
        return self

    async def __anext__(self) -> Any:
        if self._idx >= len(self._pieces):
            raise StopAsyncIteration
        if self._delay_after_idx is not None and self._idx == self._delay_after_idx:
            await asyncio.sleep(self._delay_sec)
        piece = self._pieces[self._idx]
        self._idx += 1
        return SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=piece))]
        )

    async def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_llm_config_timeout_bounds_and_client_http_timeout() -> None:
    default_cfg = LLMDirectorConfig()
    assert default_cfg.timeout_sec == pytest.approx(120.0)

    long_cfg = LLMDirectorConfig(timeout_sec=600.0, api_key="sk-test", base_url="https://relay.example/v1")
    assert long_cfg.timeout_sec == pytest.approx(600.0)

    with pytest.raises(ValidationError):
        LLMDirectorConfig(timeout_sec=601.0)

    director = LLMDirector(config=long_cfg)
    client = director._build_client(long_cfg)
    try:
        assert client.max_retries == 0
        assert client.timeout.connect == pytest.approx(15.0)  # type: ignore[union-attr]
        assert client.timeout.read == pytest.approx(600.0)  # type: ignore[union-attr]
        assert client.timeout.write == pytest.approx(30.0)  # type: ignore[union-attr]
        assert client.timeout.pool == pytest.approx(15.0)  # type: ignore[union-attr]
    finally:
        await client.close()


def test_build_director_messages_includes_compact_budget_and_long_song_sampling() -> None:
    analysis = _make_singing_analysis()
    # 模拟 254s 超长歌曲（60 句），确认均匀抽样覆盖末尾段落而非截断丢失
    long_words = [
        AlignedWord(text=f"第{i}句。", start=i * 4.0, end=i * 4.0 + 2.5, char_offset=i * 4)
        for i in range(60)
    ]
    long_analysis = analysis.model_copy(update={"duration": 254.0, "words": long_words})

    msgs = build_director_messages(long_analysis, capabilities=_make_capabilities())
    sys_text = msgs[0]["content"]
    user_text = msgs[1]["content"]

    assert "8–24" in sys_text
    assert "10–28" in sys_text
    assert "6–20" in sys_text
    assert "12 字" in sys_text
    assert "第0句。" in user_text
    assert "第59句。" in user_text


@pytest.mark.asyncio
async def test_llm_director_stream_aggregation_and_param_compat_fallback() -> None:
    analysis = _make_speech_analysis()
    caps = _make_capabilities()

    payload_json = json.dumps(
        {
            "summary": "流式编排完成",
            "style": {"preset": "natural_speech", "seed": 42},
            "emotions": [{"start": 0.0, "end": 6.0, "emotion": "happy", "intensity": 0.8, "reason": "轻松"}],
            "gestures": [{"start": 0.2, "end": 1.0, "intent": "nod_emphasis", "intensity": 0.8, "note": "点头"}],
            "gaze": [{"start": 0.0, "end": 6.0, "target": "camera", "strength": 0.9}],
            "expressions": [{"time": 0.2, "expression": "smile.exp3.json", "active": True, "fade_time": 0.2}],
            "hotkeys": [],
        },
        ensure_ascii=False,
    )
    pieces = [payload_json[i : i + 24] for i in range(0, len(payload_json), 24)]
    req = httpx.Request("POST", "https://relay.example/v1/chat/completions")

    def _compat_handler(kwargs: dict[str, Any]) -> Any:
        # 模拟中转站/推理模型先拒绝 response_format，再拒绝 temperature，最后正常返回流式响应
        if "response_format" in kwargs:
            raise APIError("unsupported parameter: response_format json_object", request=req, body=None)
        if "temperature" in kwargs:
            raise APIError("temperature is not supported for this model", request=req, body=None)
        assert kwargs.get("stream") is True
        return _MockAsyncStream(pieces)

    mock_client = _MockOpenAIClient(_compat_handler)
    director = LLMDirector(
        config=LLMDirectorConfig(
            enabled=True,
            api_key="sk-test",
            base_url="https://relay.example/v1",
            model="gpt-6.3-astra",
            timeout_sec=10.0,
        ),
        client=mock_client,
    )

    result = await director.direct(analysis, capabilities=caps)
    assert result.metadata.effective_source == "llm"
    assert result.metadata.fallback_used is False
    assert result.script.summary == "流式编排完成"
    assert len(mock_client.calls) == 3
    assert "response_format" not in mock_client.calls[-1]
    assert "temperature" not in mock_client.calls[-1]


@pytest.mark.asyncio
async def test_llm_director_stream_timeout_reports_rich_non_empty_diagnostics() -> None:
    analysis = _make_speech_analysis()
    caps = _make_capabilities()

    # 收到前两个 chunk（共 11 字符）后阻塞超时
    slow_stream = _MockAsyncStream(["{\"summary\":", "\"partial"], delay_after_idx=1, delay_sec=2.0)
    mock_client = _MockOpenAIClient(lambda _kw: slow_stream)

    director = LLMDirector(
        config=LLMDirectorConfig(
            enabled=True,
            api_key="sk-test",
            base_url="https://relay.example/v1",
            model="gpt-6.3-astra",
            timeout_sec=0.6,
        ),
        client=mock_client,
    )

    result = await director.direct(analysis, capabilities=caps)
    assert result.metadata.fallback_used is True
    assert result.metadata.effective_source == "local"
    reason = result.metadata.fallback_reason or ""
    assert reason.startswith("timeout:")
    assert "gpt-6.3-astra" in reason
    assert "https://relay.example/v1" in reason
    assert "收到 11 字符" in reason
    assert "测试连通性" in reason
    assert slow_stream.closed is True


@pytest.mark.asyncio
async def test_llm_director_test_connection_success_and_error_cases() -> None:
    # 1. 成功（流式响应）
    ok_client = _MockOpenAIClient(lambda _kw: _MockAsyncStream(["O", "K"]))
    director = LLMDirector(
        config=LLMDirectorConfig(
            enabled=True,
            api_key="sk-test",
            base_url="https://relay.example/v1",
            model="gpt-6.3-astra",
            timeout_sec=15.0,
        ),
        client=ok_client,
    )
    res_ok = await director.test_connection()
    assert res_ok["ok"] is True
    assert res_ok["reply_preview"] == "OK"
    assert res_ok["model"] == "gpt-6.3-astra"
    assert res_ok["base_url"] == "https://relay.example/v1"
    assert res_ok["latency_ms"] >= 0.0
    assert res_ok["error"] is None

    # 2. 通过 DirectorService 透传调用
    service = DirectorService(llm_director=director)
    res_via_service = await service.test_llm_connection()
    assert res_via_service["ok"] is True

    # 3. 未配置 API Key（远程地址）
    no_key_director = LLMDirector(
        config=LLMDirectorConfig(enabled=True, api_key=None, base_url="https://api.openai.com/v1")
    )
    res_no_key = await no_key_director.test_connection()
    assert res_no_key["ok"] is False
    assert res_no_key["error"]
    assert "API Key" in res_no_key["error"]

    # 4. 超时返回清晰非空错误
    async def _hang(_kw: dict[str, Any]) -> Any:
        await asyncio.sleep(2.0)

    slow_director = LLMDirector(
        config=LLMDirectorConfig(
            enabled=True,
            api_key="sk-test",
            base_url="https://relay.example/v1",
            model="gpt-6.3-astra",
            timeout_sec=0.6,
        ),
        client=_MockOpenAIClient(_hang),
    )
    res_timeout = await slow_director.test_connection()
    assert res_timeout["ok"] is False
    assert res_timeout["error"]
    assert "gpt-6.3-astra" in res_timeout["error"]
    assert "收到 0 字符" in res_timeout["error"]


def test_build_director_messages_supports_seven_presets_and_high_priority_instruction() -> None:
    analysis = _make_singing_analysis()
    caps = _make_capabilities()

    expected_presets = (
        "user_tuned_singing",
        "natural_cover_singing",
        "idol_fresh_singing",
        "energetic_singing",
        "ballad_singing",
        "cool_stage_singing",
        "natural_speech",
        "passionate_speech",
    )

    msgs_plain = build_director_messages(analysis, capabilities=caps, user_instruction="")
    sys_plain = msgs_plain[0]["content"]
    for preset_name in expected_presets:
        assert preset_name in sys_plain
    assert "3.5–5 秒" in sys_plain
    assert "高优先级用户导演要求" not in sys_plain

    instruction = "高冷御姐人设，克制少笑，副歌多侧颜与慵懒律动"
    msgs_with_note = build_director_messages(analysis, capabilities=caps, user_instruction=instruction)
    sys_note = msgs_with_note[0]["content"]
    user_note = msgs_with_note[1]["content"]
    assert "高优先级用户导演要求" in sys_note
    assert instruction in sys_note
    assert "高优先级导演附加要求" in user_note
    assert instruction in user_note


def test_local_and_llm_director_camera_focused_gaze_discipline() -> None:
    """验证 #82：LocalDirector 85%–92%+ 稳稳聚焦 CAMERA、克制短促偏移，且 LLM Prompt 显式约束镜头交流。"""
    fps = 60
    duration = 60.0
    n = int(duration * fps)
    is_speech = [True] * n
    is_breath = [False] * n
    rms_norm = [0.5] * n

    # 间奏 28s - 34s 无声，穿插若干换气点
    for i in range(int(28.0 * fps), int(34.0 * fps)):
        is_speech[i] = False
        rms_norm[i] = 0.25
    for bt in (10.0, 22.0, 42.0, 52.0):
        for i in range(int(bt * fps), int((bt + 0.25) * fps)):
            is_breath[i] = True

    long_song = AudioAnalysisResult(
        audio_sha256="c" * 64,
        mode=AudioMode.SINGING,
        duration=duration,
        fps=fps,
        acoustic=AcousticFrames(
            fps=fps,
            rms=[0.3] * n,
            rms_norm=rms_norm,
            is_speech=is_speech,
            is_breath=is_breath,
            f0_hz=[260.0] * n,
            f0_norm=[0.5] * n,
            vibrato=[0.1] * n,
            vowel_open=[0.4] * n,
            vowel_spread=[0.3] * n,
            vowel_round=[0.2] * n,
        ),
        sections=[
            MusicSection(section_type=MusicSectionType.VERSE, start=0.0, end=14.0, energy_mean=0.42),
            MusicSection(section_type=MusicSectionType.CHORUS, start=14.0, end=28.0, energy_mean=0.82),
            MusicSection(section_type=MusicSectionType.INSTRUMENTAL, start=28.0, end=34.0, energy_mean=0.45),
            MusicSection(section_type=MusicSectionType.VERSE, start=34.0, end=46.0, energy_mean=0.44),
            MusicSection(section_type=MusicSectionType.CHORUS, start=46.0, end=60.0, energy_mean=0.84),
        ],
    )

    director = LocalDirector()
    for seed in (7, 42, 2026):
        script = director.direct(
            long_song,
            style_override=StyleControls(preset="natural_cover_singing", seed=seed, randomness=0.6),
        )
        assert script.gaze
        cam_time = sum(g.end - g.start for g in script.gaze if g.target == GazeTarget.CAMERA)
        away_events = [g for g in script.gaze if g.target != GazeTarget.CAMERA]
        cam_ratio = cam_time / duration

        # 主体 85%–92%+ 稳稳注视镜头
        assert cam_ratio >= 0.85
        assert away_events  # 长歌曲间奏/转折仍保留少量克制氛围偏移

        for ev in away_events:
            span_dur = ev.end - ev.start
            assert 0.78 <= span_dur <= 1.62
            assert 0.45 <= ev.strength <= 0.65

        # 绝不连续两次偏移视线（每次偏移后必须明确切回 CAMERA）
        for prev_g, curr_g in zip(script.gaze, script.gaze[1:], strict=False):
            assert not (prev_g.target != GazeTarget.CAMERA and curr_g.target != GazeTarget.CAMERA)

    # 演说模式同样稳稳保持 >= 85% 镜头注视
    speech_script = director.direct(_make_speech_analysis())
    speech_cam_time = sum(g.end - g.start for g in speech_script.gaze if g.target == GazeTarget.CAMERA)
    assert speech_cam_time / speech_script.duration >= 0.85

    # LLM Prompt 明确注入镜头交流原则
    msgs = build_director_messages(long_song)
    sys_prompt = msgs[0]["content"]
    assert "眼神交流原则" in sys_prompt
    assert "85%–92%" in sys_prompt
    assert "camera" in sys_prompt


# ---------------------------------------------------------------------------
# 6. 从容节奏（>=4.2s 动作冷却 / 合并 <3.5s 零碎情绪）与换装/保留表情保护 (#99)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("脱外套.exp3.json", True),
        ("换装_制服.exp3.json", True),
        ("眼镜开关", True),
        ("猫耳配饰", True),
        ("outfit_casual.exp3.json", True),
        ("coat_off.exp3.json", True),
        ("hair_twin.exp3.json", True),
        ("ToggleBG", True),
        ("acc_ribbon.exp3.json", True),
        ("fox_tail.exp3.json", True),
        ("angel_wing.exp3.json", True),
        ("weapon_staff.exp3.json", True),
        ("smile.exp3.json", False),
        ("happy_bright.exp3.json", False),
        ("sad_cry.exp3.json", False),
        ("shy_blush.exp3.json", False),
        ("wink_playful.exp3.json", False),
        ("star_eyes.exp3.json", False),
        ("chat_smile.exp3.json", False),
        ("detail_blush.exp3.json", False),
    ],
)
def test_is_likely_outfit_or_accessory_detection(name: str, expected: bool) -> None:
    assert is_likely_outfit_or_accessory(name) is expected


@pytest.mark.asyncio
async def test_protected_expressions_and_outfit_filtering_local_llm_and_service() -> None:
    caps = VTSModelCapabilities(
        model_info=VTSModelInfo(model_loaded=True, model_name="OutfitAvatar", model_id="m_outfit"),
        expressions=[
            VTSExpressionInfo(name="微笑", file="smile.exp3.json"),
            VTSExpressionInfo(name="星星眼", file="star_eyes.exp3.json"),
            VTSExpressionInfo(name="脱外套", file="coat_off.exp3.json"),
            VTSExpressionInfo(name="戴眼镜", file="glasses.exp3.json"),
            VTSExpressionInfo(name="常驻红晕", file="permanent_blush.exp3.json"),
        ],
        hotkeys=[
            VTSHotkeyInfo(name="比心特效", type="TriggerAnimation", hotkey_id="hk_heart_fx"),
            VTSHotkeyInfo(name="切换常服", type="ToggleExpression", hotkey_id="hk_outfit_switch"),
            VTSHotkeyInfo(name="常驻动作", type="TriggerAnimation", hotkey_id="hk_keep_locked"),
        ],
    )

    filtered = filter_director_capabilities(
        caps,
        protected_expressions={"smile.exp3.json", "permanent_blush"},
        protected_hotkeys={"hk_keep_locked"},
    )
    assert filtered is not None
    assert [e.file for e in filtered.expressions] == ["star_eyes.exp3.json"]
    assert [h.hotkey_id for h in filtered.hotkeys] == ["hk_heart_fx"]

    # 1. LocalDirector 绝不触发受保护或换装/配饰表情
    analysis = _make_speech_analysis()
    local = LocalDirector()
    local_script = local.direct(
        analysis,
        capabilities=caps,
        protected_expressions={"smile.exp3.json", "permanent_blush.exp3.json"},
        protected_hotkeys={"hk_keep_locked"},
    )
    emitted_exprs = {e.expression for e in local_script.expressions}
    assert "smile.exp3.json" not in emitted_exprs
    assert "coat_off.exp3.json" not in emitted_exprs
    assert "glasses.exp3.json" not in emitted_exprs
    assert "permanent_blush.exp3.json" not in emitted_exprs

    # 2. LLMDirector 白名单自动剔除受保护/换装项，且若模型仍尝试输出也会被硬拦截
    llm_payload = {
        "summary": "测试保护锁拦截",
        "style": {"preset": "user_tuned_singing", "seed": 42},
        "emotions": [{"start": 0.0, "end": 6.0, "emotion": "happy", "intensity": 0.8, "reason": "开心"}],
        "gestures": [{"start": 0.5, "end": 1.4, "intent": "nod_emphasis", "intensity": 0.7, "note": "点头"}],
        "gaze": [{"start": 0.0, "end": 6.0, "target": "camera", "strength": 0.9}],
        "expressions": [
            {"time": 0.3, "expression": "star_eyes.exp3.json", "active": True, "fade_time": 0.25},
            {"time": 0.5, "expression": "smile.exp3.json", "active": True, "fade_time": 0.25},
            {"time": 0.8, "expression": "coat_off.exp3.json", "active": False, "fade_time": 0.25},
        ],
        "hotkeys": [
            {"time": 0.4, "hotkey_id": "hk_heart_fx", "label": "比心"},
            {"time": 0.6, "hotkey_id": "hk_outfit_switch", "label": "换装"},
            {"time": 0.8, "hotkey_id": "hk_keep_locked", "label": "锁定热键"},
        ],
    }
    mock_client = _MockOpenAIClient(
        lambda _kw: _make_completion_response(json.dumps(llm_payload, ensure_ascii=False))
    )
    llm = LLMDirector(
        config=LLMDirectorConfig(enabled=True, api_key="sk-test"),
        client=mock_client,
    )
    service = DirectorService(local_director=local, llm_director=llm)
    res = await service.generate_script_with_metadata(
        analysis,
        mode="llm",
        capabilities=caps,
        protected_expressions={"smile.exp3.json"},
        protected_hotkeys={"hk_keep_locked"},
    )
    assert res.metadata.effective_source == "llm"
    # Prompt 中不包含受保护和换装项
    sent_user_prompt = mock_client.calls[0]["messages"][1]["content"]
    assert "coat_off.exp3.json" not in sent_user_prompt
    assert "glasses.exp3.json" not in sent_user_prompt
    assert "smile.exp3.json" not in sent_user_prompt
    assert "hk_outfit_switch" not in sent_user_prompt
    assert "hk_keep_locked" not in sent_user_prompt
    # 最终输出仅保留合法未保护项，其余被拦截记录
    assert [e.expression for e in res.script.expressions] == ["star_eyes.exp3.json"]
    assert set(res.metadata.dropped_invalid_expressions) == {"smile.exp3.json", "coat_off.exp3.json"}
    assert [h.hotkey_id for h in res.script.hotkeys] == ["hk_heart_fx"]
    assert set(res.metadata.dropped_invalid_hotkeys) == {"hk_outfit_switch", "hk_keep_locked"}


def test_local_director_slowed_gesture_cooldown_and_emotion_merging() -> None:
    """验证 #99：密集短句长音频下，相邻自动动作冷却 >= 4.2s 且零碎 < 3.5s 情绪被自动合并。"""
    fps = 60
    duration = 45.0
    n = int(duration * fps)
    rms_norm = [0.78] * n
    is_speech = [True] * n

    # 构造 22 个密集 1.5s 短句（交替疑问/感叹/开心/难过），测试不碎动、不频切
    words: list[AlignedWord] = []
    texts = ("太棒了！", "真的吗？", "好开心呀！", "有点难过。", "猜猜看？", "谢谢大家！")
    for i in range(22):
        st = i * 2.0
        ed = st + 1.4
        words.append(AlignedWord(text=texts[i % len(texts)], start=st, end=ed, char_offset=i * 4))

    dense_speech = AudioAnalysisResult(
        audio_sha256="d" * 64,
        mode=AudioMode.SPEECH,
        duration=duration,
        fps=fps,
        acoustic=AcousticFrames(
            fps=fps,
            rms=[0.4] * n,
            rms_norm=rms_norm,
            is_speech=is_speech,
            is_breath=[False] * n,
            f0_hz=[240.0] * n,
            f0_norm=[0.6] * n,
            vibrato=[0.0] * n,
            vowel_open=[0.5] * n,
            vowel_spread=[0.3] * n,
            vowel_round=[0.2] * n,
        ),
        words=words,
    )

    script = LocalDirector().direct(
        dense_speech,
        style_override=StyleControls(preset="natural_speech", seed=42, randomness=0.5),
    )

    # 所有情绪段均被平滑合并为 >= 3.5s（不再出现 1–2s 碎切）
    assert script.emotions
    for emo in script.emotions:
        assert (emo.end - emo.start) >= 3.49

    # 相邻自动姿态动作意图间距均 >= 4.2s
    postures = [g for g in script.gestures if g.intent != GestureIntent.BREATH_LIFT]
    assert len(postures) >= 2
    for prev_g, curr_g in zip(postures, postures[1:], strict=False):
        assert (curr_g.start - prev_g.start) >= 4.19





