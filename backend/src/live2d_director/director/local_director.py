"""纯本地离线规则与情感导演基线（零外网依赖）。

综合解析 ``AudioAnalysisResult`` 中的：
- 台本内联标签（``inline_tags``，支持中英文情绪、动作、表情、视线标签）
- 音乐结构段落（``sections``：intro / verse / pre_chorus / chorus / instrumental / outro）
- 60fps 干声声学特征（``acoustic``：高能段、高音段、颤音段、换气段、静默段）
- 词/字级对齐句边界（``words``）

同时结合 ``StyleControls.seed`` 派生的确定性 RNG 与 ``StyleControls.randomness``
引入受控的真人演艺随机性（不同 seed 如同真人重录多条 Take，同 seed 100% 可复现，
``randomness=0`` 时保持最稳健的确定性输出）。
"""

from __future__ import annotations

import difflib
import random
import re
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

from live2d_director.schemas.audio import (
    AudioAnalysisResult,
    AudioMode,
    InlineTag,
    MusicSection,
    MusicSectionType,
)
from live2d_director.schemas.script import (
    EmotionLabel,
    EmotionSpan,
    ExpressionEvent,
    GazeEvent,
    GazeTarget,
    GestureEvent,
    GestureIntent,
    HotkeyEvent,
    PerformanceScript,
    StyleControls,
)
from live2d_director.schemas.vts import (
    VTSExpressionInfo,
    VTSHotkeyInfo,
    VTSModelCapabilities,
)

# ---------------------------------------------------------------------------
# 内联标签词典与解析结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InlineTagEffect:
    """单个台本内联标签解析出的多维语义效果。"""

    raw_tag: str
    emotion: EmotionLabel | None = None
    emotion_intensity: float = 0.8
    gesture: GestureIntent | None = None
    gesture_intensity: float = 0.8
    gaze: GazeTarget | None = None
    expression_hint: str | None = None
    hotkey_hint: str | None = None
    default_duration: float = 2.4


# 规范化标签映射表（键均为小写去空白）
_EMOTION_TAG_MAP: dict[str, tuple[EmotionLabel, float, str | None]] = {
    # Happy / Smile
    "微笑": (EmotionLabel.HAPPY, 0.72, "smile"),
    "开心": (EmotionLabel.HAPPY, 0.85, "happy"),
    "高兴": (EmotionLabel.HAPPY, 0.85, "happy"),
    "愉快": (EmotionLabel.HAPPY, 0.78, "smile"),
    "笑": (EmotionLabel.HAPPY, 0.75, "smile"),
    "大笑": (EmotionLabel.HAPPY, 0.92, "happy"),
    "轻笑": (EmotionLabel.HAPPY, 0.68, "smile"),
    "smile": (EmotionLabel.HAPPY, 0.72, "smile"),
    "happy": (EmotionLabel.HAPPY, 0.85, "happy"),
    "joy": (EmotionLabel.HAPPY, 0.88, "happy"),
    "laugh": (EmotionLabel.HAPPY, 0.90, "happy"),
    # Tender / Warm
    "深情": (EmotionLabel.TENDER, 0.86, "tender"),
    "温柔": (EmotionLabel.TENDER, 0.78, "tender"),
    "抒情": (EmotionLabel.TENDER, 0.80, "tender"),
    "感动": (EmotionLabel.TENDER, 0.84, "tender"),
    "柔情": (EmotionLabel.TENDER, 0.80, "tender"),
    "tender": (EmotionLabel.TENDER, 0.84, "tender"),
    "warm": (EmotionLabel.TENDER, 0.76, "tender"),
    "soft": (EmotionLabel.TENDER, 0.72, "tender"),
    "gentle": (EmotionLabel.TENDER, 0.76, "tender"),
    # Excited / Energetic
    "兴奋": (EmotionLabel.EXCITED, 0.90, "star"),
    "激动": (EmotionLabel.EXCITED, 0.90, "star"),
    "热情": (EmotionLabel.EXCITED, 0.86, "happy"),
    "元气": (EmotionLabel.EXCITED, 0.88, "star"),
    "高燃": (EmotionLabel.EXCITED, 0.95, "star"),
    "excited": (EmotionLabel.EXCITED, 0.90, "star"),
    "energetic": (EmotionLabel.EXCITED, 0.88, "star"),
    "hype": (EmotionLabel.EXCITED, 0.92, "star"),
    # Sad / Grieved
    "委屈": (EmotionLabel.SAD, 0.82, "sad"),
    "难过": (EmotionLabel.SAD, 0.85, "sad"),
    "悲伤": (EmotionLabel.SAD, 0.88, "sad"),
    "伤心": (EmotionLabel.SAD, 0.86, "sad"),
    "失落": (EmotionLabel.SAD, 0.76, "sad"),
    "哭": (EmotionLabel.SAD, 0.92, "cry"),
    "泪目": (EmotionLabel.SAD, 0.84, "tear"),
    "sad": (EmotionLabel.SAD, 0.85, "sad"),
    "cry": (EmotionLabel.SAD, 0.92, "cry"),
    "tear": (EmotionLabel.SAD, 0.84, "tear"),
    "grieved": (EmotionLabel.SAD, 0.82, "sad"),
    # Surprised / Shocked
    "惊讶": (EmotionLabel.SURPRISED, 0.88, "surprise"),
    "震惊": (EmotionLabel.SURPRISED, 0.94, "shock"),
    "吃惊": (EmotionLabel.SURPRISED, 0.86, "surprise"),
    "惊叹": (EmotionLabel.SURPRISED, 0.82, "surprise"),
    "surprised": (EmotionLabel.SURPRISED, 0.88, "surprise"),
    "surprise": (EmotionLabel.SURPRISED, 0.88, "surprise"),
    "shock": (EmotionLabel.SURPRISED, 0.94, "shock"),
    "wow": (EmotionLabel.SURPRISED, 0.85, "surprise"),
    # Angry
    "生气": (EmotionLabel.ANGRY, 0.86, "angry"),
    "愤怒": (EmotionLabel.ANGRY, 0.94, "angry"),
    "怒": (EmotionLabel.ANGRY, 0.88, "angry"),
    "不满": (EmotionLabel.ANGRY, 0.74, "angry"),
    "气鼓鼓": (EmotionLabel.ANGRY, 0.78, "angry"),
    "angry": (EmotionLabel.ANGRY, 0.86, "angry"),
    "mad": (EmotionLabel.ANGRY, 0.88, "angry"),
    "furious": (EmotionLabel.ANGRY, 0.94, "angry"),
    # Shy / Blush
    "害羞": (EmotionLabel.SHY, 0.84, "shy"),
    "脸红": (EmotionLabel.SHY, 0.86, "blush"),
    "羞涩": (EmotionLabel.SHY, 0.80, "shy"),
    "娇羞": (EmotionLabel.SHY, 0.82, "shy"),
    "shy": (EmotionLabel.SHY, 0.84, "shy"),
    "blush": (EmotionLabel.SHY, 0.86, "blush"),
    # Playful / Teasing
    "调皮": (EmotionLabel.PLAYFUL, 0.84, "playful"),
    "俏皮": (EmotionLabel.PLAYFUL, 0.82, "playful"),
    "坏笑": (EmotionLabel.PLAYFUL, 0.85, "smug"),
    "傲娇": (EmotionLabel.PLAYFUL, 0.80, "playful"),
    "playful": (EmotionLabel.PLAYFUL, 0.84, "playful"),
    "tease": (EmotionLabel.PLAYFUL, 0.82, "playful"),
    "smug": (EmotionLabel.PLAYFUL, 0.84, "smug"),
    # Focused / Serious
    "专注": (EmotionLabel.FOCUSED, 0.78, None),
    "认真": (EmotionLabel.FOCUSED, 0.80, None),
    "严肃": (EmotionLabel.FOCUSED, 0.82, None),
    "思考": (EmotionLabel.FOCUSED, 0.74, None),
    "focused": (EmotionLabel.FOCUSED, 0.78, None),
    "serious": (EmotionLabel.FOCUSED, 0.80, None),
    # Neutral
    "平静": (EmotionLabel.NEUTRAL, 0.50, None),
    "中性": (EmotionLabel.NEUTRAL, 0.50, None),
    "恢复": (EmotionLabel.NEUTRAL, 0.50, None),
    "neutral": (EmotionLabel.NEUTRAL, 0.50, None),
    "calm": (EmotionLabel.NEUTRAL, 0.55, None),
}

_GESTURE_TAG_MAP: dict[str, tuple[GestureIntent, float, float]] = {
    # (intent, intensity, default_duration)
    "点头": (GestureIntent.NOD_EMPHASIS, 0.85, 0.75),
    "强调": (GestureIntent.NOD_EMPHASIS, 0.88, 0.80),
    "肯定": (GestureIntent.NOD_EMPHASIS, 0.82, 0.75),
    "nod": (GestureIntent.NOD_EMPHASIS, 0.85, 0.75),
    "emphasis": (GestureIntent.NOD_EMPHASIS, 0.88, 0.80),
    "歪头": (GestureIntent.HEAD_TILT_CURIOUS, 0.82, 1.30),
    "疑惑": (GestureIntent.HEAD_TILT_CURIOUS, 0.80, 1.40),
    "好奇": (GestureIntent.HEAD_TILT_CURIOUS, 0.80, 1.30),
    "tilt": (GestureIntent.HEAD_TILT_CURIOUS, 0.82, 1.30),
    "head_tilt": (GestureIntent.HEAD_TILT_CURIOUS, 0.82, 1.30),
    "curious": (GestureIntent.HEAD_TILT_CURIOUS, 0.80, 1.30),
    "前倾": (GestureIntent.LEAN_IN, 0.82, 1.50),
    "凑近": (GestureIntent.LEAN_IN, 0.85, 1.50),
    "靠近": (GestureIntent.LEAN_IN, 0.80, 1.50),
    "lean": (GestureIntent.LEAN_IN, 0.82, 1.50),
    "lean_in": (GestureIntent.LEAN_IN, 0.82, 1.50),
    "摇摆": (GestureIntent.SWAY_GROOVE, 0.82, 2.80),
    "律动": (GestureIntent.SWAY_GROOVE, 0.85, 3.00),
    "sway": (GestureIntent.SWAY_GROOVE, 0.82, 2.80),
    "groove": (GestureIntent.SWAY_GROOVE, 0.85, 3.00),
    "高音": (GestureIntent.HIGH_NOTE_LIFT, 0.90, 1.60),
    "仰头": (GestureIntent.HIGH_NOTE_LIFT, 0.84, 1.40),
    "high_note": (GestureIntent.HIGH_NOTE_LIFT, 0.90, 1.60),
    "闭眼": (GestureIntent.EYES_CLOSED_SINGING, 0.88, 2.20),
    "闭眼唱": (GestureIntent.EYES_CLOSED_SINGING, 0.92, 2.60),
    "沉醉": (GestureIntent.EYES_CLOSED_SINGING, 0.85, 2.40),
    "eyes_closed": (GestureIntent.EYES_CLOSED_SINGING, 0.88, 2.20),
    "close_eyes": (GestureIntent.EYES_CLOSED_SINGING, 0.88, 2.20),
    "换气": (GestureIntent.BREATH_LIFT, 0.72, 0.55),
    "吸气": (GestureIntent.BREATH_LIFT, 0.75, 0.55),
    "叹气": (GestureIntent.BREATH_LIFT, 0.78, 0.85),
    "breath": (GestureIntent.BREATH_LIFT, 0.72, 0.55),
    "sigh": (GestureIntent.BREATH_LIFT, 0.78, 0.85),
    "移开视线": (GestureIntent.LOOK_AWAY_THINK, 0.78, 1.40),
    "look_away": (GestureIntent.LOOK_AWAY_THINK, 0.78, 1.40),
    "think": (GestureIntent.LOOK_AWAY_THINK, 0.74, 1.40),
}

_SPECIAL_TAG_MAP: dict[str, InlineTagEffect] = {
    "wink": InlineTagEffect(
        raw_tag="wink",
        emotion=EmotionLabel.PLAYFUL,
        emotion_intensity=0.86,
        gesture=GestureIntent.HEAD_TILT_CURIOUS,
        gesture_intensity=0.72,
        expression_hint="wink",
        default_duration=1.2,
    ),
    "眨眼": InlineTagEffect(
        raw_tag="眨眼",
        emotion=EmotionLabel.PLAYFUL,
        emotion_intensity=0.82,
        gesture=GestureIntent.HEAD_TILT_CURIOUS,
        gesture_intensity=0.68,
        expression_hint="wink",
        default_duration=1.2,
    ),
    "抛媚眼": InlineTagEffect(
        raw_tag="抛媚眼",
        emotion=EmotionLabel.PLAYFUL,
        emotion_intensity=0.88,
        gesture=GestureIntent.HEAD_TILT_CURIOUS,
        gesture_intensity=0.75,
        expression_hint="wink",
        default_duration=1.3,
    ),
    "星星眼": InlineTagEffect(
        raw_tag="星星眼",
        emotion=EmotionLabel.EXCITED,
        emotion_intensity=0.92,
        gesture=GestureIntent.LEAN_IN,
        gesture_intensity=0.76,
        expression_hint="star",
        default_duration=2.4,
    ),
    "star": InlineTagEffect(
        raw_tag="star",
        emotion=EmotionLabel.EXCITED,
        emotion_intensity=0.90,
        expression_hint="star",
        default_duration=2.4,
    ),
    "爱心眼": InlineTagEffect(
        raw_tag="爱心眼",
        emotion=EmotionLabel.SHY,
        emotion_intensity=0.88,
        expression_hint="heart",
        default_duration=2.4,
    ),
    "心动": InlineTagEffect(
        raw_tag="心动",
        emotion=EmotionLabel.SHY,
        emotion_intensity=0.86,
        expression_hint="heart",
        default_duration=2.4,
    ),
    "heart": InlineTagEffect(
        raw_tag="heart",
        emotion=EmotionLabel.SHY,
        emotion_intensity=0.86,
        expression_hint="heart",
        default_duration=2.4,
    ),
    "看镜头": InlineTagEffect(
        raw_tag="看镜头",
        gaze=GazeTarget.CAMERA,
        default_duration=2.0,
    ),
    "camera": InlineTagEffect(
        raw_tag="camera",
        gaze=GazeTarget.CAMERA,
        default_duration=2.0,
    ),
    "看歌词": InlineTagEffect(
        raw_tag="看歌词",
        gaze=GazeTarget.DOWN_LYRICS,
        default_duration=1.8,
    ),
    "看左上": InlineTagEffect(raw_tag="看左上", gaze=GazeTarget.UP_LEFT, default_duration=1.5),
    "看右上": InlineTagEffect(raw_tag="看右上", gaze=GazeTarget.UP_RIGHT, default_duration=1.5),
    "看左": InlineTagEffect(raw_tag="看左", gaze=GazeTarget.LEFT, default_duration=1.4),
    "看右": InlineTagEffect(raw_tag="看右", gaze=GazeTarget.RIGHT, default_duration=1.4),
}

# 情绪 / 标签提示词 -> 常见 .exp3.json 中英文同义关键词组
_EXPRESSION_SYNONYMS: dict[str, tuple[str, ...]] = {
    "smile": ("smile", "happy", "joy", "laugh", "grin", "cheer", "微笑", "笑", "开心", "高兴", "笑颜"),
    "happy": ("happy", "smile", "joy", "cheer", "laugh", "开心", "高兴", "微笑", "笑", "元气"),
    "tender": ("tender", "soft", "gentle", "warm", "smile", "温柔", "深情", "柔", "暖"),
    "excited": ("star", "sparkle", "kirakira", "excited", "happy", "smile", "星星", "星眼", "兴奋", "开心"),
    "star": ("star", "sparkle", "kirakira", "shining", "星星", "星眼", "闪亮"),
    "heart": ("heart", "love", "aixin", "爱心", "心眼", "心动", "桃心"),
    "sad": ("sad", "cry", "tear", "gloom", "depress", "down", "委屈", "难过", "哭", "泪", "悲伤", "失落", "黑脸"),
    "cry": ("cry", "tear", "sob", "sad", "哭", "泪", "流泪", "委屈"),
    "tear": ("tear", "cry", "sad", "泪", "哭", "委屈"),
    "angry": ("angry", "mad", "anger", "furious", "pout", "生气", "怒", "愤怒", "气"),
    "shy": ("shy", "blush", "red", "cheek", "embarrass", "害羞", "脸红", "红晕", "羞"),
    "blush": ("blush", "shy", "red", "cheek", "脸红", "红晕", "害羞"),
    "surprise": ("surprise", "shock", "wow", "amaze", "惊讶", "震惊", "吃惊", "惊"),
    "shock": ("shock", "surprise", "pale", "震惊", "惊讶", "呆"),
    "wink": ("wink", "blink", "playful", "眨眼", "抛媚眼"),
    "playful": ("playful", "wink", "smug", "tease", "grin", "调皮", "坏笑", "得意", "俏皮"),
    "smug": ("smug", "grin", "playful", "坏笑", "得意", "傲娇"),
}

_EMOTION_TO_HINT: dict[EmotionLabel, str | None] = {
    EmotionLabel.NEUTRAL: None,
    EmotionLabel.HAPPY: "smile",
    EmotionLabel.TENDER: "tender",
    EmotionLabel.EXCITED: "star",
    EmotionLabel.SAD: "sad",
    EmotionLabel.SURPRISED: "surprise",
    EmotionLabel.ANGRY: "angry",
    EmotionLabel.SHY: "shy",
    EmotionLabel.PLAYFUL: "playful",
    EmotionLabel.FOCUSED: None,
}

# 简单文本情绪关键词启发式（用于纯本地无标签演说/歌词分句补充）
_TEXT_EMOTION_CUES: tuple[tuple[EmotionLabel, tuple[str, ...]], ...] = (
    (
        EmotionLabel.HAPPY,
        (
            "开心", "高兴", "快乐", "哈哈", "谢谢", "感谢", "喜欢", "幸福",
            "太棒", "加油", "happy", "love", "thanks", "great",
        ),
    ),
    (
        EmotionLabel.EXCITED,
        ("太厉害", "冲啊", "出发", "燃烧", "超级", "哇塞", "全场", "尖叫", "wow", "awesome", "let's go"),
    ),
    (
        EmotionLabel.TENDER,
        (
            "温柔", "回忆", "星光", "晚安", "月光", "思念", "守护", "陪伴",
            "梦里", "轻轻", "forever", "dream", "gentle",
        ),
    ),
    (
        EmotionLabel.SAD,
        (
            "难过", "伤心", "委屈", "抱歉", "对不起", "遗憾", "离开", "眼泪",
            "寂寞", "孤独", "sorry", "sad", "tears", "lonely",
        ),
    ),
    (
        EmotionLabel.SURPRISED,
        ("竟然", "居然", "天哪", "真的吗", "什么", "没想到", "惊讶", "不会吧", "really", "what", "unbelievable"),
    ),
    (EmotionLabel.ANGRY, ("生气", "讨厌", "可恶", "不行", "凭什么", "太过分", "愤怒", "angry", "hate", "stop")),
    (EmotionLabel.SHY, ("害羞", "脸红", "不好意思", "讨厌啦", "人家", "shy", "blush")),
    (EmotionLabel.PLAYFUL, ("嘿嘿", "哼哼", "猜猜", "秘密", "偷偷", "逗你", "开玩笑", "hehe", "secret")),
)

_SENTENCE_BREAK_RE = re.compile(r"[。！？!?；;…\n]+")

# 换装 / 配饰 / 常驻开关保护关键词（避免导演误触或误关用户衣服、发型、饰品、背景等）
_OUTFIT_ZH_KEYWORDS: tuple[str, ...] = (
    "换装",
    "外套",
    "眼镜",
    "配饰",
    "武器",
    "背景",
    "衣",
    "服",
    "装",
    "帽",
    "发",
    "饰",
    "耳",
    "尾",
    "翅",
    "脱",
)
_OUTFIT_EN_SUBSTRINGS: tuple[str, ...] = (
    "outfit",
    "cloth",
    "dress",
    "coat",
    "jacket",
    "hair",
    "glasses",
    "accessory",
    "weapon",
    "background",
)
_OUTFIT_EN_TOKEN_RE = re.compile(
    r"(?:^|[^a-z0-9])(hat|acc|wing|wings|tail|tails|bg)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)


def is_likely_outfit_or_accessory(name: str) -> bool:
    """判断表情/热键名称是否疑似换装、外套、配饰、发型、武器或背景开关。"""
    raw = (name or "").strip()
    if not raw:
        return False
    stem = re.sub(r"\.(exp3|motion3)\.json$", "", raw, flags=re.IGNORECASE)
    low = stem.lower()

    if any(kw in stem for kw in _OUTFIT_ZH_KEYWORDS):
        return True
    if any(kw in low for kw in _OUTFIT_EN_SUBSTRINGS):
        return True
    # 支持驼峰拆词后匹配短英文词元（如 ToggleBG / CatHat / FoxTail / AngelWing / Acc01）
    spaced = re.sub(r"([a-z])([A-Z])", r"\1_\2", stem).lower()
    if _OUTFIT_EN_TOKEN_RE.search(spaced):
        return True
    return False


def _normalize_protected_keys(items: Collection[str] | None) -> set[str]:
    keys: set[str] = set()
    if not items:
        return keys
    for raw in items:
        s = str(raw).strip().lower()
        if not s:
            continue
        keys.add(s)
        keys.add(s.removesuffix(".exp3.json"))
    return keys


def filter_director_capabilities(
    capabilities: VTSModelCapabilities | None,
    *,
    protected_expressions: Collection[str] | None = None,
    protected_hotkeys: Collection[str] | None = None,
    exclude_outfit_accessories: bool = True,
) -> VTSModelCapabilities | None:
    """从 VTS 模型能力白名单中剔除受保护或疑似换装/配饰的表情与热键。"""
    if capabilities is None:
        return None

    prot_exprs = _normalize_protected_keys(protected_expressions)
    prot_hotkeys = {str(h).strip().lower() for h in (protected_hotkeys or ()) if str(h).strip()}

    allowed_expressions: list[VTSExpressionInfo] = []
    for expr in capabilities.expressions:
        file_low = expr.file.strip().lower()
        stem_low = file_low.removesuffix(".exp3.json")
        name_low = expr.name.strip().lower()
        if file_low in prot_exprs or stem_low in prot_exprs or (name_low and name_low in prot_exprs):
            continue
        if exclude_outfit_accessories and (
            is_likely_outfit_or_accessory(expr.file) or is_likely_outfit_or_accessory(expr.name)
        ):
            continue
        allowed_expressions.append(expr)

    allowed_hotkeys: list[VTSHotkeyInfo] = []
    for hk in capabilities.hotkeys:
        hk_id_low = hk.hotkey_id.strip().lower()
        hk_name_low = hk.name.strip().lower()
        if hk_id_low in prot_hotkeys or (hk_name_low and hk_name_low in prot_hotkeys):
            continue
        if exclude_outfit_accessories and (
            is_likely_outfit_or_accessory(hk.name)
            or is_likely_outfit_or_accessory(hk.file)
            or is_likely_outfit_or_accessory(hk.description)
        ):
            continue
        allowed_hotkeys.append(hk)

    return capabilities.model_copy(
        update={
            "expressions": allowed_expressions,
            "hotkeys": allowed_hotkeys,
        }
    )


def _normalize_token(text: str) -> str:
    return re.sub(r"[\s_\-\.]+", "", text.strip().lower())


def parse_inline_tag_effect(tag_text: str) -> InlineTagEffect:
    """将单个内联标签文本解析为情绪/动作/视线/表情语义效果。"""
    raw = tag_text.strip()
    key = raw.lower()
    compact = _normalize_token(raw)

    if key in _SPECIAL_TAG_MAP:
        return _SPECIAL_TAG_MAP[key]
    if compact in _SPECIAL_TAG_MAP:
        return _SPECIAL_TAG_MAP[compact]

    emotion: EmotionLabel | None = None
    emotion_intensity = 0.8
    expression_hint: str | None = None
    gesture: GestureIntent | None = None
    gesture_intensity = 0.8
    default_duration = 2.4

    # 精确匹配情绪或动作词典
    if key in _EMOTION_TAG_MAP:
        emotion, emotion_intensity, expression_hint = _EMOTION_TAG_MAP[key]
    elif compact in _EMOTION_TAG_MAP:
        emotion, emotion_intensity, expression_hint = _EMOTION_TAG_MAP[compact]

    if key in _GESTURE_TAG_MAP:
        gesture, gesture_intensity, default_duration = _GESTURE_TAG_MAP[key]
    elif compact in _GESTURE_TAG_MAP:
        gesture, gesture_intensity, default_duration = _GESTURE_TAG_MAP[compact]

    # 复合标签（如 "开心点头"、"深情闭眼"）按子串补充
    if emotion is None:
        for k, (emo, inten, hint) in _EMOTION_TAG_MAP.items():
            if len(k) >= 2 and k in key:
                emotion = emo
                emotion_intensity = inten
                expression_hint = hint
                break
    if gesture is None:
        for k, (ges, inten, dur) in _GESTURE_TAG_MAP.items():
            if len(k) >= 2 and k in key:
                gesture = ges
                gesture_intensity = inten
                default_duration = dur
                break

    # 若未命中内置情绪/动作，保留原始标签作为自定义表情/热键模糊匹配提示（如 [cat_ear.exp3.json] 或 [星星]）
    if emotion is None and gesture is None and expression_hint is None and raw:
        expression_hint = raw

    return InlineTagEffect(
        raw_tag=raw,
        emotion=emotion,
        emotion_intensity=emotion_intensity,
        gesture=gesture,
        gesture_intensity=gesture_intensity,
        expression_hint=expression_hint,
        hotkey_hint=raw if raw else None,
        default_duration=default_duration,
    )


def match_model_expression(
    hint: str | EmotionLabel | None,
    capabilities: VTSModelCapabilities | None,
) -> VTSExpressionInfo | None:
    """在当前 VTS 模型真实存在的 `.exp3.json` 列表中智能模糊匹配最合适的表情。"""
    if hint is None or capabilities is None or not capabilities.expressions:
        return None

    if isinstance(hint, EmotionLabel):
        hint_str = _EMOTION_TO_HINT.get(hint)
        if not hint_str:
            return None
    else:
        hint_str = hint.strip()
        if not hint_str:
            return None

    hint_lower = hint_str.lower()
    hint_stem = hint_lower.removesuffix(".exp3.json")

    # 1. 精确文件名或显示名匹配
    for expr in capabilities.expressions:
        file_lower = expr.file.lower()
        stem_lower = file_lower.removesuffix(".exp3.json")
        name_lower = expr.name.lower().strip()
        if hint_lower in (file_lower, stem_lower, name_lower) or hint_stem in (stem_lower, name_lower):
            return expr

    # 2. 同义词关键词打分匹配
    keywords = list(_EXPRESSION_SYNONYMS.get(hint_stem, (hint_stem,)))
    if hint_stem not in keywords:
        keywords.insert(0, hint_stem)

    best_expr: VTSExpressionInfo | None = None
    best_score = 0.0

    for expr in capabilities.expressions:
        stem = expr.file.lower().removesuffix(".exp3.json")
        name = expr.name.lower().strip()
        haystack = f"{stem} {name}"
        stem_tokens = [tok for tok in re.split(r"[\s_\-\.]+", stem) if tok]
        score = 0.0
        for idx, kw in enumerate(keywords):
            kw_low = kw.lower()
            if not kw_low:
                continue
            weight = 1.0 if idx == 0 else max(0.45, 0.78 - (idx - 1) * 0.05)
            if kw_low == stem or kw_low == name:
                score = max(score, 1.0 * weight)
            elif kw_low in stem_tokens:
                score = max(score, 0.94 * weight)
            elif kw_low in haystack:
                score = max(score, 0.86 * weight)
            else:
                ratio_stem = difflib.SequenceMatcher(None, kw_low, stem).ratio()
                ratio_name = difflib.SequenceMatcher(None, kw_low, name).ratio() if name else 0.0
                ratio = max(ratio_stem, ratio_name)
                if ratio >= 0.72:
                    score = max(score, ratio * 0.75 * weight)

        if score > best_score:
            best_score = score
            best_expr = expr

    return best_expr if best_score >= 0.55 else None


def match_model_hotkey(
    hint: str | None,
    capabilities: VTSModelCapabilities | None,
) -> VTSHotkeyInfo | None:
    """按标签提示词在当前 VTS 模型真实热键列表中模糊匹配热键。"""
    if not hint or capabilities is None or not capabilities.hotkeys:
        return None
    hint_low = hint.strip().lower()
    if not hint_low:
        return None

    for hk in capabilities.hotkeys:
        if hint_low == hk.hotkey_id.lower() or hint_low == hk.name.lower().strip():
            return hk
    for hk in capabilities.hotkeys:
        if len(hint_low) >= 2 and (hint_low in hk.name.lower() or hint_low in hk.description.lower()):
            return hk
    return None


# ---------------------------------------------------------------------------
# 时间轴裁剪、重叠清理与能力白名单校验（供 LocalDirector & LLMDirector 共用）
# ---------------------------------------------------------------------------


def sanitize_performance_script(
    script: PerformanceScript,
    *,
    duration: float,
    capabilities: VTSModelCapabilities | None = None,
    min_span_duration: float = 0.08,
) -> tuple[PerformanceScript, list[str], list[str]]:
    """对表演剧本执行时间边界裁剪、重叠清理与 VTS 模型表情/热键白名单强约束。

    返回 ``(sanitized_script, dropped_expressions, dropped_hotkeys)``。
    """
    dur = max(0.0, float(duration))
    dropped_expressions: list[str] = []
    dropped_hotkeys: list[str] = []

    def _clamp(t: float) -> float:
        return max(0.0, min(dur, float(t)))

    # 1. 情绪区间：裁剪、排序、消除重叠
    cleaned_emotions: list[EmotionSpan] = []
    for span in sorted(script.emotions, key=lambda e: (e.start, e.end)):
        s = _clamp(span.start)
        e = _clamp(span.end)
        if dur > 0.0 and e - s < min_span_duration:
            e = min(dur, s + min_span_duration)
        if e < s:
            continue
        if cleaned_emotions:
            prev = cleaned_emotions[-1]
            if s < prev.end:
                # 若新区间被前区间吞没，略微截断前区间让位于后发显式情绪
                if s - prev.start >= min_span_duration:
                    cleaned_emotions[-1] = prev.model_copy(update={"end": round(s, 4)})
                else:
                    s = prev.end
            if e <= s and dur > 0.0:
                continue
        cleaned_emotions.append(
            span.model_copy(
                update={
                    "start": round(s, 4),
                    "end": round(e, 4),
                    "intensity": max(0.0, min(1.0, float(span.intensity))),
                }
            )
        )

    if not cleaned_emotions and dur > 0.0:
        cleaned_emotions.append(
            EmotionSpan(
                id="emo_0001",
                start=0.0,
                end=round(dur, 4),
                emotion=EmotionLabel.NEUTRAL,
                intensity=0.55,
                reason="默认基线情绪",
            )
        )

    # 2. 动作意图事件：裁剪、去重重叠（同类型或极近重叠保留较强/后者）
    cleaned_gestures: list[GestureEvent] = []
    for ges in sorted(script.gestures, key=lambda g: (g.start, g.end)):
        if ges.intent == GestureIntent.NONE:
            continue
        s = _clamp(ges.start)
        e = _clamp(ges.end)
        if dur > 0.0 and e - s < min_span_duration:
            e = min(dur, s + min_span_duration)
        if e <= s and dur > 0.0:
            continue
        if cleaned_gestures and s < cleaned_gestures[-1].end:
            prev = cleaned_gestures[-1]
            # 允许不同背景律动与瞬时动作略有衔接，但避免完全重叠加剧冲突
            if prev.intent == ges.intent:
                cleaned_gestures[-1] = prev.model_copy(
                    update={"end": round(max(prev.end, e), 4), "intensity": max(prev.intensity, ges.intensity)}
                )
                continue
            if prev.end - s > 0.15 and s - prev.start >= min_span_duration:
                cleaned_gestures[-1] = prev.model_copy(update={"end": round(s, 4)})
        cleaned_gestures.append(
            ges.model_copy(
                update={
                    "start": round(s, 4),
                    "end": round(e, 4),
                    "intensity": max(0.0, min(1.0, float(ges.intensity))),
                    "direction": max(-1.0, min(1.0, float(ges.direction))),
                }
            )
        )

    # 3. 视线事件：裁剪、排序、消除重叠
    cleaned_gaze: list[GazeEvent] = []
    for gz in sorted(script.gaze, key=lambda g: (g.start, g.end)):
        s = _clamp(gz.start)
        e = _clamp(gz.end)
        if dur > 0.0 and e - s < min_span_duration:
            e = min(dur, s + min_span_duration)
        if e <= s and dur > 0.0:
            continue
        if cleaned_gaze and s < cleaned_gaze[-1].end:
            prev = cleaned_gaze[-1]
            if s - prev.start >= min_span_duration:
                cleaned_gaze[-1] = prev.model_copy(update={"end": round(s, 4)})
            else:
                s = prev.end
            if e <= s and dur > 0.0:
                continue
        cleaned_gaze.append(
            gz.model_copy(
                update={
                    "start": round(s, 4),
                    "end": round(e, 4),
                    "strength": max(0.0, min(1.0, float(gz.strength))),
                }
            )
        )

    # 4. VTS 表情事件：时间裁剪 + 能力白名单强校验
    expr_lookup_exact: dict[str, str] = {}
    if capabilities is not None:
        for expr in capabilities.expressions:
            expr_lookup_exact[expr.file.lower()] = expr.file
            expr_lookup_exact[expr.file.lower().removesuffix(".exp3.json")] = expr.file
            if expr.name.strip():
                expr_lookup_exact[expr.name.strip().lower()] = expr.file

    cleaned_expressions: list[ExpressionEvent] = []
    for ev in sorted(script.expressions, key=lambda x: (x.time, not x.active)):
        t = _clamp(ev.time)
        expr_name = ev.expression.strip()
        if not expr_name:
            continue
        if capabilities is not None:
            resolved = expr_lookup_exact.get(expr_name.lower())
            if resolved is None:
                dropped_expressions.append(expr_name)
                continue
            expr_name = resolved
        # 避免同一时刻同一表情重复相同开关状态
        if (
            cleaned_expressions
            and cleaned_expressions[-1].expression == expr_name
            and cleaned_expressions[-1].active == ev.active
            and abs(cleaned_expressions[-1].time - t) < 0.05
        ):
            continue
        cleaned_expressions.append(
            ev.model_copy(
                update={
                    "time": round(t, 4),
                    "expression": expr_name,
                    "fade_time": max(0.0, min(2.0, float(ev.fade_time))),
                }
            )
        )

    # 5. VTS 热键事件：时间裁剪 + 能力白名单强校验
    hotkey_lookup: dict[str, VTSHotkeyInfo] = {}
    if capabilities is not None:
        for hk in capabilities.hotkeys:
            hotkey_lookup[hk.hotkey_id] = hk

    cleaned_hotkeys: list[HotkeyEvent] = []
    for hk in sorted(script.hotkeys, key=lambda x: x.time):
        t = _clamp(hk.time)
        hk_id = hk.hotkey_id.strip()
        if not hk_id:
            continue
        if capabilities is not None and hk_id not in hotkey_lookup:
            dropped_hotkeys.append(hk_id)
            continue
        cleaned_hotkeys.append(hk.model_copy(update={"time": round(t, 4), "hotkey_id": hk_id}))

    sanitized = script.model_copy(
        update={
            "duration": round(dur, 4),
            "emotions": cleaned_emotions,
            "gestures": cleaned_gestures,
            "gaze": cleaned_gaze,
            "expressions": cleaned_expressions,
            "hotkeys": cleaned_hotkeys,
        }
    )
    return sanitized, dropped_expressions, dropped_hotkeys


# ---------------------------------------------------------------------------
# 纯本地离线导演 LocalDirector
# ---------------------------------------------------------------------------


@dataclass
class _PhraseSpan:
    start: float
    end: float
    text: str
    section_type: MusicSectionType | None = None


class LocalDirector:
    """纯本地离线导演基线引擎（零外网依赖、支持随机 Take 演绎与模型表情模糊匹配）。"""

    def __init__(
        self,
        *,
        default_fade_time: float = 0.25,
        min_gesture_cooldown_sec: float = 4.2,
        min_emotion_span_sec: float = 3.5,
    ) -> None:
        self.default_fade_time = max(0.0, min(2.0, float(default_fade_time)))
        self.min_gesture_cooldown_sec = max(0.0, float(min_gesture_cooldown_sec))
        self.min_emotion_span_sec = max(0.0, float(min_emotion_span_sec))

    def direct(
        self,
        analysis: AudioAnalysisResult,
        *,
        capabilities: VTSModelCapabilities | None = None,
        style_override: StyleControls | None = None,
        protected_expressions: Collection[str] | None = None,
        protected_hotkeys: Collection[str] | None = None,
    ) -> PerformanceScript:
        """基于完整音频分析结果离线编排严格符合 ``PerformanceScript`` 的多轨剧本。"""
        duration = max(0.0, float(analysis.duration))
        style = self._resolve_style(analysis, style_override)
        randomness = max(0.0, min(1.0, float(style.randomness)))
        rng = random.Random(style.seed * 104729 + 17)
        effective_caps = filter_director_capabilities(
            capabilities,
            protected_expressions=protected_expressions,
            protected_hotkeys=protected_hotkeys,
            exclude_outfit_accessories=True,
        )
        prot_expr_keys = _normalize_protected_keys(protected_expressions)

        id_counters: dict[str, int] = {"emo": 0, "ges": 0, "gaz": 0, "exp": 0, "hk": 0}

        def _next_id(prefix: str) -> str:
            id_counters[prefix] += 1
            return f"{prefix}_{id_counters[prefix]:04d}"

        def _jitter_time(t: float, *, max_shift: float = 0.14) -> float:
            """在 randomness > 0 时叠加自然人类反应时间偏移（±0.08~0.18s 调制）。"""
            if randomness <= 0.0 or duration <= 0.0:
                return max(0.0, min(duration, t))
            shift = rng.uniform(-max_shift, max_shift) * randomness
            return max(0.0, min(duration, t + shift))

        def _jitter_intensity(base: float, *, spread: float = 0.14) -> float:
            if randomness <= 0.0:
                return max(0.0, min(1.0, base))
            delta = rng.uniform(-spread, spread) * randomness
            return max(0.1, min(1.0, base + delta))

        def _should_trigger(base_prob: float) -> bool:
            """由 randomness 调制的概率门控：randomness=0 时按 >=0.5 确定触发。"""
            if randomness <= 0.0:
                return base_prob >= 0.5
            # randomness 越小越趋近确定阈值，越大越服从真实伯努利采样
            effective_p = base_prob * randomness + (1.0 if base_prob >= 0.5 else 0.0) * (1.0 - randomness)
            return rng.random() < effective_p

        def _pick_direction(prev_dir: float) -> float:
            """自然非机械左右偏转方向（带惯性与随机微幅）。"""
            if randomness <= 0.0:
                return -0.5 if prev_dir >= 0.0 else 0.5
            # 约 30% 概率保持同侧轻偏（打破机械左右交替），70% 切换侧向
            if prev_dir != 0.0 and rng.random() < 0.30 * randomness:
                sign = 1.0 if prev_dir > 0 else -1.0
            else:
                sign = -1.0 if prev_dir > 0 else (1.0 if prev_dir < 0 else rng.choice((-1.0, 1.0)))
            mag = 0.35 + rng.uniform(0.0, 0.55) * (0.4 + 0.6 * randomness)
            return max(-1.0, min(1.0, sign * mag))

        if duration <= 0.0:
            return PerformanceScript(
                mode=analysis.mode,
                duration=0.0,
                source="local",
                summary="空音频默认剧本",
                style=style,
            )

        # 1. 构建分句与段落边界
        phrases = self._build_phrases(analysis)
        resolved_tags = self._resolve_inline_tags(analysis)

        emotions: list[EmotionSpan] = []
        gestures: list[GestureEvent] = []
        gaze_events: list[GazeEvent] = []
        expression_events: list[ExpressionEvent] = []
        hotkey_events: list[HotkeyEvent] = []

        # 2. 基于音乐段落与分句声学/文本特征生成基础情绪轨，并合并 < 3.5s 的零碎相邻情绪段
        base_emotions = self._build_base_emotions(
            analysis=analysis,
            phrases=phrases,
            next_id=_next_id,
            jitter_intensity=_jitter_intensity,
            jitter_time=_jitter_time,
        )
        emotions.extend(self._merge_short_emotions(base_emotions, min_span_sec=self.min_emotion_span_sec))

        # 3. 声学与音乐结构驱动的动作意图（高能、高音、颤音、换气、静默、副歌/间奏），并施加 >= 4.2s 冷却间隔
        last_dir = 0.0
        acoustic_gestures, last_dir = self._build_acoustic_and_section_gestures(
            analysis=analysis,
            phrases=phrases,
            next_id=_next_id,
            jitter_time=_jitter_time,
            jitter_intensity=_jitter_intensity,
            should_trigger=_should_trigger,
            pick_direction=_pick_direction,
            initial_dir=last_dir,
        )
        gestures.extend(
            self._apply_gesture_cooldown(
                acoustic_gestures,
                min_cooldown_sec=self.min_gesture_cooldown_sec,
            )
        )

        # 4. 视线轨迹（主体 85%–92% 稳稳聚焦镜头，仅在长间奏/换气/情绪转折处安排克制短促偏移）
        gaze_events.extend(
            self._build_gaze_events(
                analysis=analysis,
                phrases=phrases,
                emotions=emotions,
                rng=rng,
                randomness=randomness,
                next_id=_next_id,
                jitter_time=_jitter_time,
            )
        )

        # 5. 融合内联标签（最高优先级覆盖对应时段的情绪/动作/视线/表情/热键）
        tag_emotion_overrides: list[EmotionSpan] = []
        for tag_time, effect in resolved_tags:
            span_start = max(0.0, min(duration, tag_time))
            # 持续到下一句或默认时长
            next_boundary = self._find_phrase_end_after(phrases, span_start, duration, effect.default_duration)
            span_end = max(span_start + 0.25, min(duration, next_boundary))

            if effect.emotion is not None:
                tag_emotion_overrides.append(
                    EmotionSpan(
                        id=_next_id("emo"),
                        start=round(span_start, 4),
                        end=round(span_end, 4),
                        emotion=effect.emotion,
                        intensity=round(_jitter_intensity(effect.emotion_intensity, spread=0.06), 3),
                        reason=f"内联标签 [{effect.raw_tag}]",
                    )
                )

            if effect.gesture is not None:
                ges_dur = min(effect.default_duration, max(0.35, span_end - span_start))
                ges_start = _jitter_time(span_start, max_shift=0.08)
                ges_end = min(duration, ges_start + ges_dur)
                if ges_end > ges_start + 0.08:
                    last_dir = _pick_direction(last_dir)
                    gestures.append(
                        GestureEvent(
                            id=_next_id("ges"),
                            start=round(ges_start, 4),
                            end=round(ges_end, 4),
                            intent=effect.gesture,
                            intensity=round(_jitter_intensity(effect.gesture_intensity, spread=0.08), 3),
                            direction=round(last_dir, 3),
                            note=f"内联标签 [{effect.raw_tag}]",
                        )
                    )

            if effect.gaze is not None:
                gz_end = min(duration, span_start + effect.default_duration)
                if gz_end > span_start + 0.1:
                    gaze_events.append(
                        GazeEvent(
                            id=_next_id("gaz"),
                            start=round(span_start, 4),
                            end=round(gz_end, 4),
                            target=effect.gaze,
                            strength=0.9,
                        )
                    )

            # 表情匹配（若提供模型能力则严格匹配过滤后的真实 .exp3.json，绝不误触受保护/换装表情）
            if effect.expression_hint is not None:
                matched_expr = match_model_expression(effect.expression_hint, effective_caps)
                if matched_expr is not None:
                    self._append_expression_pair(
                        expression_events,
                        next_id=_next_id,
                        expression=matched_expr.file,
                        start=span_start,
                        end=span_end,
                        duration=duration,
                    )
                elif effective_caps is None:
                    hint_key = effect.expression_hint.strip().lower()
                    hint_stem = hint_key.removesuffix(".exp3.json")
                    if (
                        hint_key not in prot_expr_keys
                        and hint_stem not in prot_expr_keys
                        and not is_likely_outfit_or_accessory(effect.expression_hint)
                    ):
                        # 离线无模型探测时，对非保护显式标签保留逻辑表情名，方便后续映射或编辑
                        self._append_expression_pair(
                            expression_events,
                            next_id=_next_id,
                            expression=effect.expression_hint,
                            start=span_start,
                            end=span_end,
                            duration=duration,
                        )

            # 热键匹配（仅当模型过滤后的安全热键存在匹配时触发）
            if effect.hotkey_hint is not None and effective_caps is not None:
                matched_hk = match_model_hotkey(effect.hotkey_hint, effective_caps)
                if matched_hk is not None:
                    hotkey_events.append(
                        HotkeyEvent(
                            id=_next_id("hk"),
                            time=round(span_start, 4),
                            hotkey_id=matched_hk.hotkey_id,
                            label=matched_hk.name or effect.raw_tag,
                        )
                    )

        # 将内联标签情绪切入基础情绪轨（保留标签语义优先权）
        if tag_emotion_overrides:
            emotions = self._merge_emotion_overrides(emotions, tag_emotion_overrides, next_id=_next_id)

        # 6. 若提供了过滤后的 VTS 模型能力，为未由标签触发的高置信情绪段落自动匹配真实 .exp3.json 表情
        if effective_caps is not None and effective_caps.expressions:
            self._auto_bind_emotion_expressions(
                emotions=emotions,
                existing_events=expression_events,
                capabilities=effective_caps,
                duration=duration,
                next_id=_next_id,
            )

        summary = self._build_summary(analysis, style, len(resolved_tags), len(emotions), len(gestures))

        raw_script = PerformanceScript(
            mode=analysis.mode,
            duration=round(duration, 4),
            source="local",
            summary=summary,
            style=style,
            emotions=emotions,
            gestures=gestures,
            gaze=gaze_events,
            expressions=expression_events,
            hotkeys=hotkey_events,
        )
        sanitized, _, _ = sanitize_performance_script(
            raw_script,
            duration=duration,
            capabilities=effective_caps,
        )
        return sanitized

    # ------------------------------------------------------------------
    # 内部构造辅助方法
    # ------------------------------------------------------------------

    def _resolve_style(
        self,
        analysis: AudioAnalysisResult,
        style_override: StyleControls | None,
    ) -> StyleControls:
        if style_override is not None:
            return style_override.model_copy()

        rms = analysis.acoustic.rms_norm
        mean_energy = (sum(rms) / len(rms)) if rms else 0.45
        bpm = analysis.beat_grid.bpm

        if analysis.mode == AudioMode.SINGING:
            if mean_energy >= 0.45 or bpm >= 105.0:
                return StyleControls(
                    preset="energetic_singing",
                    amplitude=1.05,
                    energy=0.85,
                    groove=0.95,
                )
            return StyleControls(
                preset="ballad_singing",
                amplitude=0.90,
                energy=0.62,
                groove=0.72,
                smoothing=0.68,
            )

        if mean_energy >= 0.55:
            return StyleControls(
                preset="passionate_speech",
                amplitude=1.08,
                energy=0.90,
                groove=0.45,
                smoothing=0.42,
            )
        return StyleControls(
            preset="natural_speech",
            amplitude=1.0,
            energy=0.70,
            groove=0.40,
            smoothing=0.52,
        )

    def _section_at(self, sections: list[MusicSection], t: float) -> MusicSection | None:
        for sec in sections:
            if sec.start <= t <= sec.end:
                return sec
        return None

    def _build_phrases(self, analysis: AudioAnalysisResult) -> list[_PhraseSpan]:
        duration = max(0.0, float(analysis.duration))
        phrases: list[_PhraseSpan] = []

        if analysis.words:
            words_sorted = sorted(analysis.words, key=lambda w: (w.start, w.end))
            buf_text: list[str] = []
            seg_start = words_sorted[0].start
            seg_end = words_sorted[0].end

            for idx, word in enumerate(words_sorted):
                if idx > 0:
                    gap = word.start - seg_end
                    prev_text = words_sorted[idx - 1].text
                    is_punct = bool(_SENTENCE_BREAK_RE.search(prev_text))
                    too_long = (word.end - seg_start) >= 5.5 and gap >= 0.18
                    if gap >= 0.45 or is_punct or too_long:
                        sec = self._section_at(analysis.sections, (seg_start + seg_end) * 0.5)
                        phrases.append(
                            _PhraseSpan(
                                start=max(0.0, seg_start),
                                end=min(duration, max(seg_start, seg_end)),
                                text="".join(buf_text).strip(),
                                section_type=sec.section_type if sec else None,
                            )
                        )
                        buf_text = []
                        seg_start = word.start
                buf_text.append(word.text)
                seg_end = max(seg_end, word.end)

            if buf_text:
                sec = self._section_at(analysis.sections, (seg_start + seg_end) * 0.5)
                phrases.append(
                    _PhraseSpan(
                        start=max(0.0, seg_start),
                        end=min(duration, max(seg_start, seg_end)),
                        text="".join(buf_text).strip(),
                        section_type=sec.section_type if sec else None,
                    )
                )
            return phrases

        if analysis.sections:
            for sec in sorted(analysis.sections, key=lambda s: s.start):
                phrases.append(
                    _PhraseSpan(
                        start=max(0.0, sec.start),
                        end=min(duration, sec.end),
                        text=sec.label or sec.section_type.value,
                        section_type=sec.section_type,
                    )
                )
            return phrases

        # 回退：从 VAD 语音岛切分，否则均匀切分
        speech_islands = self._extract_bool_islands(
            analysis.acoustic.is_speech,
            fps=analysis.acoustic.fps or analysis.fps,
            min_duration=0.25,
            merge_gap=0.35,
        )
        if speech_islands:
            for s, e in speech_islands:
                phrases.append(_PhraseSpan(start=s, end=min(duration, e), text=""))
            return phrases

        step = 3.0 if duration > 3.0 else max(duration, 0.5)
        cursor = 0.0
        while cursor < duration - 1e-6:
            nxt = min(duration, cursor + step)
            phrases.append(_PhraseSpan(start=cursor, end=nxt, text=""))
            cursor = nxt
        return phrases

    def _resolve_inline_tags(
        self,
        analysis: AudioAnalysisResult,
    ) -> list[tuple[float, InlineTagEffect]]:
        duration = max(0.0, float(analysis.duration))
        results: list[tuple[float, InlineTagEffect]] = []
        script_len = max(1, len(analysis.cleaned_script))
        words_with_offset = [w for w in analysis.words if w.char_offset is not None]
        words_with_offset.sort(key=lambda w: int(w.char_offset or 0))

        for tag in analysis.inline_tags:
            t = self._resolve_single_tag_time(tag, duration, script_len, words_with_offset)
            effect = parse_inline_tag_effect(tag.tag)
            results.append((t, effect))

        results.sort(key=lambda item: item[0])
        return results

    @staticmethod
    def _resolve_single_tag_time(
        tag: InlineTag,
        duration: float,
        script_len: int,
        words_with_offset: list[Any],
    ) -> float:
        if tag.time is not None:
            return max(0.0, min(duration, float(tag.time)))

        if words_with_offset:
            for word in words_with_offset:
                w_off = int(word.char_offset or 0)
                if w_off >= tag.char_offset:
                    return max(0.0, min(duration, float(word.start)))
            return max(0.0, min(duration, float(words_with_offset[-1].end)))

        ratio = max(0.0, min(1.0, tag.char_offset / script_len))
        return round(ratio * duration, 4)

    def _window_stats(
        self,
        analysis: AudioAnalysisResult,
        start: float,
        end: float,
    ) -> dict[str, float]:
        ac = analysis.acoustic
        n = len(ac.rms_norm)
        if n == 0:
            return {
                "rms_mean": 0.4,
                "rms_peak": 0.4,
                "f0_mean": 0.45,
                "f0_peak": 0.45,
                "vibrato_mean": 0.0,
                "speech_ratio": 0.5,
            }

        fps = ac.fps or analysis.fps or 60
        i0 = max(0, min(n - 1, int(start * fps)))
        i1 = max(i0 + 1, min(n, int(round(end * fps))))

        rms_slice = ac.rms_norm[i0:i1]
        f0_slice = [v for v, sp in zip(ac.f0_norm[i0:i1], ac.is_speech[i0:i1], strict=False) if sp and v > 0.0]
        vib_slice = ac.vibrato[i0:i1]
        sp_slice = ac.is_speech[i0:i1]

        return {
            "rms_mean": sum(rms_slice) / len(rms_slice),
            "rms_peak": max(rms_slice),
            "f0_mean": (sum(f0_slice) / len(f0_slice)) if f0_slice else 0.4,
            "f0_peak": max(f0_slice) if f0_slice else 0.4,
            "vibrato_mean": sum(vib_slice) / len(vib_slice),
            "speech_ratio": sum(1 for v in sp_slice if v) / len(sp_slice),
        }

    def _infer_text_emotion(self, text: str) -> EmotionLabel | None:
        if not text:
            return None
        low = text.lower()
        for emo, cues in _TEXT_EMOTION_CUES:
            for cue in cues:
                if cue in low:
                    return emo
        return None

    def _build_base_emotions(
        self,
        *,
        analysis: AudioAnalysisResult,
        phrases: list[_PhraseSpan],
        next_id: Any,
        jitter_intensity: Any,
        jitter_time: Any,
    ) -> list[EmotionSpan]:
        duration = float(analysis.duration)
        spans: list[EmotionSpan] = []

        # 唱歌模式下优先依据音乐结构段落，再结合台本文本微调
        if analysis.mode == AudioMode.SINGING and analysis.sections:
            for sec in sorted(analysis.sections, key=lambda s: s.start):
                stats = self._window_stats(analysis, sec.start, sec.end)
                energy = max(sec.energy_mean, stats["rms_mean"])
                if sec.section_type == MusicSectionType.CHORUS:
                    if energy >= 0.55 or analysis.beat_grid.bpm >= 110.0:
                        emo, base_int, reason = EmotionLabel.EXCITED, 0.84, "副歌高能段"
                    else:
                        emo, base_int, reason = EmotionLabel.TENDER, 0.80, "副歌深情段"
                elif sec.section_type == MusicSectionType.PRE_CHORUS:
                    emo, base_int, reason = EmotionLabel.FOCUSED, 0.72, "预副歌蓄势段"
                elif sec.section_type == MusicSectionType.INSTRUMENTAL:
                    emo, base_int, reason = EmotionLabel.TENDER, 0.62, "间奏沉浸律动"
                elif sec.section_type in (MusicSectionType.INTRO, MusicSectionType.OUTRO):
                    emo, base_int, reason = EmotionLabel.TENDER, 0.56, f"{sec.section_type.value} 过渡段"
                else:
                    if energy >= 0.55:
                        emo, base_int, reason = EmotionLabel.HAPPY, 0.72, "主歌明快段"
                    else:
                        emo, base_int, reason = EmotionLabel.TENDER, 0.65, "主歌柔和段"

                spans.append(
                    EmotionSpan(
                        id=next_id("emo"),
                        start=round(sec.start, 4),
                        end=round(sec.end, 4),
                        emotion=emo,
                        intensity=round(jitter_intensity(base_int, spread=0.10), 3),
                        reason=reason,
                    )
                )
            return spans

        # 演说模式或无段落的唱歌音频：按分句 + 声学能量 + 文本语义推导
        prev_end = 0.0
        for idx, ph in enumerate(phrases):
            stats = self._window_stats(analysis, ph.start, ph.end)
            text_emo = self._infer_text_emotion(ph.text)
            if text_emo is not None:
                emo = text_emo
                base_int = min(0.92, 0.65 + 0.30 * stats["rms_mean"])
                reason = f"分句语义特征：{ph.text[:16]}"
            elif "!" in ph.text or "！" in ph.text or stats["rms_peak"] >= 0.78:
                emo = EmotionLabel.EXCITED if analysis.mode == AudioMode.SINGING else EmotionLabel.HAPPY
                base_int = min(0.92, 0.68 + 0.25 * stats["rms_peak"])
                reason = "高能强调句"
            elif "?" in ph.text or "？" in ph.text:
                emo = EmotionLabel.PLAYFUL if stats["f0_peak"] > 0.65 else EmotionLabel.FOCUSED
                base_int = 0.68
                reason = "疑问互动句"
            elif stats["rms_mean"] < 0.25 and stats["speech_ratio"] < 0.3:
                emo = EmotionLabel.NEUTRAL
                base_int = 0.50
                reason = "静默缓冲"
            elif analysis.mode == AudioMode.SINGING:
                emo = EmotionLabel.TENDER if stats["rms_mean"] < 0.52 else EmotionLabel.HAPPY
                base_int = 0.66 + 0.20 * stats["rms_mean"]
                reason = "唱歌段落基线"
            else:
                emo = EmotionLabel.HAPPY if stats["rms_mean"] >= 0.42 else EmotionLabel.NEUTRAL
                base_int = 0.58 + 0.20 * stats["rms_mean"]
                reason = "自然演说基线"

            start_t = prev_end if idx == 0 else jitter_time(ph.start, max_shift=0.10)
            start_t = max(prev_end, min(duration, start_t))
            end_t = duration if idx == len(phrases) - 1 else min(duration, max(start_t + 0.15, ph.end))
            spans.append(
                EmotionSpan(
                    id=next_id("emo"),
                    start=round(start_t, 4),
                    end=round(end_t, 4),
                    emotion=emo,
                    intensity=round(jitter_intensity(base_int, spread=0.12), 3),
                    reason=reason,
                )
            )
            prev_end = end_t

        return spans

    def _build_acoustic_and_section_gestures(
        self,
        *,
        analysis: AudioAnalysisResult,
        phrases: list[_PhraseSpan],
        next_id: Any,
        jitter_time: Any,
        jitter_intensity: Any,
        should_trigger: Any,
        pick_direction: Any,
        initial_dir: float,
    ) -> tuple[list[GestureEvent], float]:
        duration = float(analysis.duration)
        fps = analysis.acoustic.fps or analysis.fps or 60
        gestures: list[GestureEvent] = []
        last_dir = initial_dir

        # 1. 换气吸气段 -> BREATH_LIFT
        breath_islands = self._extract_bool_islands(
            analysis.acoustic.is_breath,
            fps=fps,
            min_duration=0.10,
            merge_gap=0.15,
        )
        for s, e in breath_islands:
            if not should_trigger(0.85):
                continue
            gs = jitter_time(s, max_shift=0.06)
            ge = min(duration, max(gs + 0.20, e + 0.12))
            gestures.append(
                GestureEvent(
                    id=next_id("ges"),
                    start=round(gs, 4),
                    end=round(ge, 4),
                    intent=GestureIntent.BREATH_LIFT,
                    intensity=round(jitter_intensity(0.68, spread=0.12), 3),
                    direction=0.0,
                    note="换气吸气微抬",
                )
            )

        # 2. 唱歌模式：段落律动 + 高音仰头 + 深情颤音闭眼
        if analysis.mode == AudioMode.SINGING:
            for sec in analysis.sections:
                if sec.section_type in (
                    MusicSectionType.CHORUS,
                    MusicSectionType.INSTRUMENTAL,
                    MusicSectionType.VERSE,
                    MusicSectionType.PRE_CHORUS,
                ):
                    is_high_section = sec.section_type in (
                        MusicSectionType.CHORUS,
                        MusicSectionType.INSTRUMENTAL,
                    )
                    base_p = 0.95 if is_high_section else 0.72
                    if not should_trigger(base_p):
                        continue
                    inten = (
                        0.88
                        if sec.section_type == MusicSectionType.CHORUS
                        else (0.72 if sec.section_type == MusicSectionType.INSTRUMENTAL else 0.56)
                    )
                    last_dir = pick_direction(last_dir)
                    gestures.append(
                        GestureEvent(
                            id=next_id("ges"),
                            start=round(max(0.0, sec.start), 4),
                            end=round(min(duration, sec.end), 4),
                            intent=GestureIntent.SWAY_GROOVE,
                            intensity=round(jitter_intensity(inten, spread=0.10), 3),
                            direction=round(last_dir, 3),
                            note=f"{sec.section_type.value} 节拍律动",
                        )
                    )

            # 高音段 -> HIGH_NOTE_LIFT
            high_pitch_flags = [
                bool(sp and f0 >= 0.72 and rms >= 0.35)
                for sp, f0, rms in zip(
                    analysis.acoustic.is_speech,
                    analysis.acoustic.f0_norm,
                    analysis.acoustic.rms_norm,
                    strict=False,
                )
            ]
            for s, e in self._extract_bool_islands(high_pitch_flags, fps=fps, min_duration=0.25, merge_gap=0.20):
                if not should_trigger(0.88):
                    continue
                gs = jitter_time(s, max_shift=0.08)
                ge = min(duration, max(gs + 0.35, e + 0.10))
                last_dir = pick_direction(last_dir)
                gestures.append(
                    GestureEvent(
                        id=next_id("ges"),
                        start=round(gs, 4),
                        end=round(ge, 4),
                        intent=GestureIntent.HIGH_NOTE_LIFT,
                        intensity=round(jitter_intensity(0.86, spread=0.10), 3),
                        direction=round(last_dir * 0.5, 3),
                        note="高音区仰头挑眉",
                    )
                )

            # 强颤音深情长音 -> EYES_CLOSED_SINGING
            vibrato_flags = [
                bool(sp and vib >= 0.42)
                for sp, vib in zip(analysis.acoustic.is_speech, analysis.acoustic.vibrato, strict=False)
            ]
            for s, e in self._extract_bool_islands(vibrato_flags, fps=fps, min_duration=0.45, merge_gap=0.25):
                if not should_trigger(0.76):
                    continue
                gs = jitter_time(s, max_shift=0.10)
                ge = min(duration, max(gs + 0.60, e + 0.25))
                gestures.append(
                    GestureEvent(
                        id=next_id("ges"),
                        start=round(gs, 4),
                        end=round(ge, 4),
                        intent=GestureIntent.EYES_CLOSED_SINGING,
                        intensity=round(jitter_intensity(0.82, spread=0.10), 3),
                        direction=0.0,
                        note="颤音深情闭眼",
                    )
                )

        # 3. 演说模式（及唱歌分句细节）：重音点头、疑问歪头、高能前倾、静默思考
        else:
            for ph in phrases:
                stats = self._window_stats(analysis, ph.start, ph.end)
                span_len = ph.end - ph.start
                if span_len < 0.15:
                    continue

                if "?" in ph.text or "？" in ph.text:
                    if should_trigger(0.85):
                        gs = jitter_time(ph.start, max_shift=0.12)
                        ge = min(duration, max(gs + 0.45, min(ph.end, gs + 1.35)))
                        last_dir = pick_direction(last_dir)
                        gestures.append(
                            GestureEvent(
                                id=next_id("ges"),
                                start=round(gs, 4),
                                end=round(ge, 4),
                                intent=GestureIntent.HEAD_TILT_CURIOUS,
                                intensity=round(jitter_intensity(0.76, spread=0.12), 3),
                                direction=round(last_dir, 3),
                                note="疑问句自然歪头",
                            )
                        )
                elif stats["rms_peak"] >= 0.72 or "!" in ph.text or "！" in ph.text:
                    if should_trigger(0.88):
                        gs = jitter_time(ph.start, max_shift=0.10)
                        ge = min(duration, max(gs + 0.40, min(ph.end, gs + 0.85)))
                        gestures.append(
                            GestureEvent(
                                id=next_id("ges"),
                                start=round(gs, 4),
                                end=round(ge, 4),
                                intent=GestureIntent.NOD_EMPHASIS,
                                intensity=round(jitter_intensity(0.84, spread=0.12), 3),
                                direction=0.0,
                                note="高能重音强调点头",
                            )
                        )
                    if stats["rms_mean"] >= 0.65 and span_len >= 1.2 and should_trigger(0.60):
                        ls = jitter_time(ph.start + 0.25, max_shift=0.12)
                        le = min(duration, max(ls + 0.60, min(ph.end, ls + 1.50)))
                        gestures.append(
                            GestureEvent(
                                id=next_id("ges"),
                                start=round(ls, 4),
                                end=round(le, 4),
                                intent=GestureIntent.LEAN_IN,
                                intensity=round(jitter_intensity(0.72, spread=0.12), 3),
                                direction=0.0,
                                note="热情前倾互动",
                            )
                        )
                elif stats["rms_mean"] >= 0.35 and should_trigger(0.62):
                    # 普通语句自然轻点头或轻歪头
                    intent = (
                        GestureIntent.NOD_EMPHASIS
                        if should_trigger(0.65)
                        else GestureIntent.HEAD_TILT_CURIOUS
                    )
                    gs = jitter_time(ph.start, max_shift=0.14)
                    ge = min(duration, max(gs + 0.35, min(ph.end, gs + 0.90)))
                    last_dir = pick_direction(last_dir) if intent == GestureIntent.HEAD_TILT_CURIOUS else 0.0
                    gestures.append(
                        GestureEvent(
                            id=next_id("ges"),
                            start=round(gs, 4),
                            end=round(ge, 4),
                            intent=intent,
                            intensity=round(jitter_intensity(0.64, spread=0.14), 3),
                            direction=round(last_dir, 3),
                            note="语句自然韵律动作",
                        )
                    )

            # 较长静默段 -> LOOK_AWAY_THINK
            silence_flags = [not sp for sp in analysis.acoustic.is_speech]
            for s, e in self._extract_bool_islands(silence_flags, fps=fps, min_duration=0.85, merge_gap=0.10):
                if s <= 0.1 or e >= duration - 0.1:
                    continue
                if not should_trigger(0.68):
                    continue
                gs = jitter_time(s + 0.10, max_shift=0.10)
                ge = min(duration, max(gs + 0.45, e - 0.10))
                if ge > gs + 0.25:
                    last_dir = pick_direction(last_dir)
                    gestures.append(
                        GestureEvent(
                            id=next_id("ges"),
                            start=round(gs, 4),
                            end=round(ge, 4),
                            intent=GestureIntent.LOOK_AWAY_THINK,
                            intensity=round(jitter_intensity(0.62, spread=0.12), 3),
                            direction=round(last_dir, 3),
                            note="停顿思考移开视线",
                        )
                    )

        return gestures, last_dir

    def _build_gaze_events(
        self,
        *,
        analysis: AudioAnalysisResult,
        phrases: list[_PhraseSpan],
        emotions: list[EmotionSpan],
        rng: random.Random,
        randomness: float,
        next_id: Any,
        jitter_time: Any,
    ) -> list[GazeEvent]:
        """构建以镜头交流为核心的克制视线轨：主体 85%–92% 聚焦 ``CAMERA``，仅在关键转折/长间奏/换气处短暂偏移。"""
        duration = float(analysis.duration)
        if duration <= 0.0:
            return []

        cam_strength = 0.90 if analysis.mode == AudioMode.SPEECH else 0.86

        # 过短片段（< 4s）全程稳稳注视镜头，不制造无意义偏移
        if duration < 4.0:
            return [
                GazeEvent(
                    id=next_id("gaz"),
                    start=0.0,
                    end=round(duration, 4),
                    target=GazeTarget.CAMERA,
                    strength=cam_strength,
                )
            ]

        # 1. 收集高质量候选“短暂移开视线”锚点（(anchor_time, priority, preferred_pool)）
        away_targets_speech = (GazeTarget.UP_LEFT, GazeTarget.UP_RIGHT, GazeTarget.LEFT, GazeTarget.RIGHT)
        away_targets_singing = (GazeTarget.UP_LEFT, GazeTarget.UP_RIGHT, GazeTarget.DOWN_LYRICS)
        default_pool = away_targets_singing if analysis.mode == AudioMode.SINGING else away_targets_speech

        candidates: list[tuple[float, int, tuple[GazeTarget, ...]]] = []

        # (a) 较长间奏中段（>= 2.4s）：高优先级安排一次短促氛围偏移
        for sec in analysis.sections:
            if sec.section_type == MusicSectionType.INSTRUMENTAL and (sec.end - sec.start) >= 2.4:
                mid_t = sec.start + (sec.end - sec.start) * 0.42
                candidates.append((mid_t, 3, away_targets_singing))

        # (b) 明显情绪转折边界
        for prev_e, curr_e in zip(emotions, emotions[1:], strict=False):
            if prev_e.emotion != curr_e.emotion and 1.2 <= curr_e.start <= duration - 1.5:
                candidates.append((curr_e.start, 2, default_pool))

        # (c) 换气段与长句间停顿（>= 0.55s）
        fps = analysis.acoustic.fps or analysis.fps or 60
        for s, _e in self._extract_bool_islands(
            analysis.acoustic.is_breath,
            fps=fps,
            min_duration=0.14,
            merge_gap=0.25,
        ):
            if 1.5 <= s <= duration - 1.5:
                candidates.append((s, 1, default_pool))

        for prev_p, curr_p in zip(phrases, phrases[1:], strict=False):
            if (curr_p.start - prev_p.end) >= 0.55 and 1.5 <= prev_p.end <= duration - 1.5:
                candidates.append((prev_p.end + 0.08, 1, default_pool))

        # 若长音频（>= 14s）没有任何自然转折/间奏候选，则按 ~11s 稀疏步长补少量温和思考锚点
        if not candidates and duration >= 14.0:
            t_probe = 8.5
            while t_probe <= duration - 2.5:
                candidates.append((t_probe, 1, default_pool))
                t_probe += 11.5

        # 2. 按优先级与时间稀疏筛选，严格保证 CAMERA 占比 >= 85%–92%
        # 控制最大总偏移时间 <= 12.5%（即 CAMERA 稳稳占 >= 87.5%），最小两次偏移间距 >= 7.5s
        max_away_budget = min(duration * 0.125, max(0.0, duration - 4.0))
        min_gap_sec = 7.5 if duration >= 16.0 else max(4.2, duration * 0.52)

        # 高优先级优先，再按时间排序
        candidates.sort(key=lambda item: (-item[1], item[0]))
        chosen_aways: list[tuple[float, float, GazeTarget, float]] = []
        used_away_time = 0.0
        toggle_idx = 0

        for anchor_t, _prio, pool in candidates:
            if used_away_time >= max_away_budget - 0.75:
                break
            if any(abs(anchor_t - cs) < min_gap_sec for cs, _ce, _tg, _st in chosen_aways):
                continue

            # 克制短促：0.80–1.55s，受 randomness 轻微调制
            if randomness <= 0.0:
                dwell = 1.05
                strength = 0.55
                target = pool[toggle_idx % len(pool)]
                start_t = anchor_t
            else:
                dwell = 0.85 + rng.uniform(0.0, 0.70) * (0.45 + 0.55 * randomness)
                strength = 0.48 + rng.uniform(0.0, 0.16) * (0.5 + 0.5 * randomness)
                target = rng.choice(pool)
                start_t = jitter_time(anchor_t, max_shift=0.14)

            dwell = max(0.80, min(1.60, dwell, max_away_budget - used_away_time))
            if dwell < 0.80:
                continue

            start_t = max(0.6, min(duration - dwell - 0.4, start_t))
            end_t = start_t + dwell
            if end_t <= start_t + 0.75:
                continue
            # 防止与已选偏移重叠或紧贴（中间必须留出明确 CAMERA 回望段）
            if any(not (end_t + 1.2 <= cs or start_t >= ce + 1.2) for cs, ce, _tg, _st in chosen_aways):
                continue

            chosen_aways.append((start_t, end_t, target, max(0.45, min(0.65, strength))))
            used_away_time += end_t - start_t
            toggle_idx += 1

        chosen_aways.sort(key=lambda x: x[0])

        # 3. 拼装无缝时间轴：每次短暂偏移前后均明确切回 CAMERA
        events: list[GazeEvent] = []
        cursor = 0.0
        for away_start, away_end, target, strength in chosen_aways:
            if away_start > cursor + 0.05:
                events.append(
                    GazeEvent(
                        id=next_id("gaz"),
                        start=round(cursor, 4),
                        end=round(away_start, 4),
                        target=GazeTarget.CAMERA,
                        strength=cam_strength,
                    )
                )
            events.append(
                GazeEvent(
                    id=next_id("gaz"),
                    start=round(away_start, 4),
                    end=round(away_end, 4),
                    target=target,
                    strength=round(strength, 3),
                )
            )
            cursor = away_end

        if cursor < duration - 0.02 or not events:
            events.append(
                GazeEvent(
                    id=next_id("gaz"),
                    start=round(cursor, 4),
                    end=round(duration, 4),
                    target=GazeTarget.CAMERA,
                    strength=cam_strength,
                )
            )
        return events

    def _find_phrase_end_after(
        self,
        phrases: list[_PhraseSpan],
        start: float,
        duration: float,
        default_dur: float,
    ) -> float:
        for ph in phrases:
            if ph.start - 0.15 <= start <= ph.end + 0.05 and ph.end - start >= 0.45:
                return min(duration, max(ph.end, start + 0.6))
        return min(duration, start + default_dur)

    @staticmethod
    def _merge_short_emotions(
        spans: list[EmotionSpan],
        *,
        min_span_sec: float = 3.5,
    ) -> list[EmotionSpan]:
        """合并同情绪相邻区间及短于 ``min_span_sec``（默认 3.5s）的零碎情绪段，保持表演从容自然。"""
        if len(spans) <= 1 or min_span_sec <= 0.0:
            return list(spans)

        def _collapse_same(items: list[EmotionSpan]) -> list[EmotionSpan]:
            out: list[EmotionSpan] = []
            for sp in sorted(items, key=lambda x: (x.start, x.end)):
                if out and out[-1].emotion == sp.emotion:
                    prev = out[-1]
                    out[-1] = prev.model_copy(
                        update={
                            "end": round(max(prev.end, sp.end), 4),
                            "intensity": round(max(prev.intensity, sp.intensity), 3),
                        }
                    )
                else:
                    out.append(sp)
            return out

        merged = _collapse_same(spans)
        while len(merged) > 1:
            shortest_idx: int | None = None
            shortest_dur = min_span_sec
            for idx, sp in enumerate(merged):
                dur = sp.end - sp.start
                if dur < shortest_dur - 1e-6:
                    shortest_dur = dur
                    shortest_idx = idx
            if shortest_idx is None:
                break

            short_sp = merged[shortest_idx]
            if shortest_idx == 0:
                nxt = merged[1]
                merged[1] = nxt.model_copy(update={"start": short_sp.start})
                merged.pop(0)
            elif shortest_idx == len(merged) - 1:
                prev = merged[-2]
                merged[-2] = prev.model_copy(update={"end": short_sp.end})
                merged.pop()
            else:
                prev = merged[shortest_idx - 1]
                nxt = merged[shortest_idx + 1]
                if (prev.end - prev.start) >= (nxt.end - nxt.start):
                    merged[shortest_idx - 1] = prev.model_copy(update={"end": short_sp.end})
                else:
                    merged[shortest_idx + 1] = nxt.model_copy(update={"start": short_sp.start})
                merged.pop(shortest_idx)
            merged = _collapse_same(merged)

        return merged

    @staticmethod
    def _apply_gesture_cooldown(
        gestures: list[GestureEvent],
        *,
        min_cooldown_sec: float = 4.2,
    ) -> list[GestureEvent]:
        """对自动生成的动作意图施加最小冷却间隔（默认 >= 4.2s），避免高频碎动切换。"""
        if len(gestures) <= 1 or min_cooldown_sec <= 0.0:
            return sorted(gestures, key=lambda g: (g.start, g.end))

        priority_rank: dict[GestureIntent, int] = {
            GestureIntent.HIGH_NOTE_LIFT: 3,
            GestureIntent.EYES_CLOSED_SINGING: 3,
            GestureIntent.SWAY_GROOVE: 2,
            GestureIntent.NOD_EMPHASIS: 2,
            GestureIntent.HEAD_TILT_CURIOUS: 2,
            GestureIntent.LEAN_IN: 1,
            GestureIntent.LOOK_AWAY_THINK: 1,
            GestureIntent.BREATH_LIFT: 1,
        }

        breaths = sorted(
            [g for g in gestures if g.intent == GestureIntent.BREATH_LIFT],
            key=lambda g: (g.start, -g.intensity),
        )
        postures = sorted(
            [g for g in gestures if g.intent != GestureIntent.BREATH_LIFT],
            key=lambda g: (-priority_rank.get(g.intent, 1), -g.intensity, g.start),
        )

        kept_breaths: list[GestureEvent] = []
        last_breath_start = -1e9
        for b in breaths:
            if b.start - last_breath_start >= min_cooldown_sec - 1e-6:
                kept_breaths.append(b)
                last_breath_start = b.start

        kept_postures: list[GestureEvent] = []
        for g in postures:
            if all(abs(g.start - existing.start) >= min_cooldown_sec - 1e-6 for existing in kept_postures):
                kept_postures.append(g)

        return sorted(kept_breaths + kept_postures, key=lambda g: (g.start, g.end))

    def _merge_emotion_overrides(
        self,
        base_spans: list[EmotionSpan],
        overrides: list[EmotionSpan],
        *,
        next_id: Any,
    ) -> list[EmotionSpan]:
        """将高优先级的内联标签情绪区间切入基础情绪区间并保持无重叠。"""
        result = list(base_spans)
        for ov in sorted(overrides, key=lambda e: e.start):
            updated: list[EmotionSpan] = []
            for sp in result:
                if sp.end <= ov.start or sp.start >= ov.end:
                    updated.append(sp)
                    continue
                if sp.start < ov.start - 0.08:
                    updated.append(sp.model_copy(update={"end": round(ov.start, 4)}))
                if sp.end > ov.end + 0.08:
                    updated.append(
                        sp.model_copy(
                            update={
                                "id": next_id("emo"),
                                "start": round(ov.end, 4),
                            }
                        )
                    )
            updated.append(ov)
            result = sorted(updated, key=lambda e: e.start)
        return result

    def _append_expression_pair(
        self,
        events: list[ExpressionEvent],
        *,
        next_id: Any,
        expression: str,
        start: float,
        end: float,
        duration: float,
    ) -> None:
        s = max(0.0, min(duration, start))
        e = max(s + 0.20, min(duration, end))
        events.append(
            ExpressionEvent(
                id=next_id("exp"),
                time=round(s, 4),
                expression=expression,
                active=True,
                fade_time=self.default_fade_time,
            )
        )
        if e < duration - 0.02 or e > s + 0.15:
            events.append(
                ExpressionEvent(
                    id=next_id("exp"),
                    time=round(min(duration, e), 4),
                    expression=expression,
                    active=False,
                    fade_time=self.default_fade_time,
                )
            )

    def _auto_bind_emotion_expressions(
        self,
        *,
        emotions: list[EmotionSpan],
        existing_events: list[ExpressionEvent],
        capabilities: VTSModelCapabilities,
        duration: float,
        next_id: Any,
    ) -> None:
        """为高置信度情绪段自动模糊匹配当前模型真实 `.exp3.json`（不与已有标签事件冲突）。"""
        occupied_intervals: list[tuple[float, float]] = []
        active_starts: dict[str, float] = {}
        for ev in sorted(existing_events, key=lambda x: x.time):
            if ev.active:
                active_starts[ev.expression] = ev.time
            elif ev.expression in active_starts:
                occupied_intervals.append((active_starts.pop(ev.expression), ev.time))
        for st in active_starts.values():
            occupied_intervals.append((st, duration))

        def _overlaps_existing(s: float, e: float) -> bool:
            return any(not (e <= os or s >= oe) for os, oe in occupied_intervals)

        for sp in emotions:
            if sp.intensity < 0.72 or sp.emotion in (EmotionLabel.NEUTRAL, EmotionLabel.FOCUSED):
                continue
            if sp.end - sp.start < 0.45:
                continue
            if _overlaps_existing(sp.start, sp.end):
                continue
            matched = match_model_expression(sp.emotion, capabilities)
            if matched is None:
                continue
            self._append_expression_pair(
                existing_events,
                next_id=next_id,
                expression=matched.file,
                start=sp.start,
                end=sp.end,
                duration=duration,
            )
            occupied_intervals.append((sp.start, sp.end))

    @staticmethod
    def _extract_bool_islands(
        flags: list[bool],
        *,
        fps: int,
        min_duration: float,
        merge_gap: float,
    ) -> list[tuple[float, float]]:
        if not flags or fps <= 0:
            return []
        raw: list[tuple[float, float]] = []
        start_idx: int | None = None
        for idx, flag in enumerate(flags):
            if flag and start_idx is None:
                start_idx = idx
            elif not flag and start_idx is not None:
                raw.append((start_idx / fps, idx / fps))
                start_idx = None
        if start_idx is not None:
            raw.append((start_idx / fps, len(flags) / fps))

        merged: list[tuple[float, float]] = []
        for s, e in raw:
            if merged and s - merged[-1][1] <= merge_gap:
                merged[-1] = (merged[-1][0], e)
            else:
                merged.append((s, e))

        return [(s, e) for s, e in merged if (e - s) >= min_duration]

    @staticmethod
    def _build_summary(
        analysis: AudioAnalysisResult,
        style: StyleControls,
        num_tags: int,
        num_emotions: int,
        num_gestures: int,
    ) -> str:
        mode_zh = "唱歌" if analysis.mode == AudioMode.SINGING else "演说"
        return (
            f"本地导演基线（{mode_zh}模式 / 预设 {style.preset} / seed={style.seed} / "
            f"randomness={style.randomness:.2f}）：解析 {num_tags} 个内联标签，"
            f"编排 {num_emotions} 段情绪与 {num_gestures} 个动作意图。"
        )
