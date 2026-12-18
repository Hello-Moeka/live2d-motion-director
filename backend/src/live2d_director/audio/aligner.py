"""Forced script/lyric alignment, inline tag parsing, and multilingual phoneme mapping."""

from __future__ import annotations

import difflib
import importlib.util
import logging
import os
import re
import site
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from live2d_director.audio.hardware import HardwareProfile

import numpy as np
from pypinyin import Style, lazy_pinyin

from live2d_director.schemas.audio import (
    AcousticFrames,
    AlignedWord,
    InlineTag,
    PhonemeSegment,
    PhonemeType,
)

logger = logging.getLogger(__name__)

_TAG_PATTERN = re.compile(r"\[([^\[\]\r\n]+)\]")
_PUNCTUATION_CHARS = set("，。！？；：、,.!?;:…—–-\"'“”‘’（）()《》<>【】\n\r\t ")
_SMALL_KANA = set("ゃゅょぁぃぅぇぉャュョァィゥェォー")


@dataclass(slots=True)
class ASRWord:
    """Word-level timestamp emitted by an ASR backend."""

    text: str
    start: float
    end: float
    confidence: float = 1.0


class ASRProvider(Protocol):
    """Protocol for injectable ASR backends (faster-whisper or test mocks)."""

    name: str

    def transcribe(
        self,
        audio_16k_path: str | Path,
        *,
        language: str | None = None,
    ) -> list[ASRWord]:
        """Return word-level timestamps for a 16kHz mono WAV file."""
        ...


@dataclass(slots=True)
class ScriptToken:
    """Internal token extracted from cleaned script text."""

    text: str
    char_offset: int
    weight: float
    phrase_break_before: bool = False


@dataclass(slots=True)
class AlignmentOutput:
    """Combined output of inline tag parsing, forced word alignment, and phoneme mapping."""

    cleaned_script: str
    inline_tags: list[InlineTag]
    words: list[AlignedWord]
    phonemes: list[PhonemeSegment]
    alignment_method: str


# ---------------------------------------------------------------------------
# 1. Inline Tag Parsing
# ---------------------------------------------------------------------------


def parse_inline_tags(script_text: str) -> tuple[str, list[InlineTag]]:
    """Strip inline tags like `[微笑]` / `[深情]` / `[闭眼]` and record clean char offsets."""
    if not script_text:
        return "", []

    tags: list[InlineTag] = []
    out_parts: list[str] = []
    clean_len = 0
    cursor = 0

    for match in _TAG_PATTERN.finditer(script_text):
        seg = script_text[cursor : match.start()]
        if seg:
            out_parts.append(seg)
            clean_len += len(seg)

        tag_content = match.group(1).strip()
        if tag_content:
            tags.append(InlineTag(tag=tag_content, char_offset=clean_len, time=None))
        cursor = match.end()

    tail = script_text[cursor:]
    if tail:
        out_parts.append(tail)

    raw_clean = "".join(out_parts)
    # Trim outer whitespace while preserving relative char offsets
    leading_ws = len(raw_clean) - len(raw_clean.lstrip())
    cleaned = raw_clean.strip()
    max_offset = len(cleaned)
    adjusted_tags = [
        InlineTag(
            tag=t.tag,
            char_offset=min(max_offset, max(0, t.char_offset - leading_ws)),
            time=None,
        )
        for t in tags
    ]
    return cleaned, adjusted_tags


# ---------------------------------------------------------------------------
# 2. Multilingual Tokenization & Phoneme Mapping
# ---------------------------------------------------------------------------


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF


def _is_kana(ch: str) -> bool:
    code = ord(ch)
    return (0x3040 <= code <= 0x309F) or (0x30A0 <= code <= 0x30FF)


def _is_latin_word_char(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch == "'")


def _estimate_english_syllable_weight(word: str) -> float:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 1.0
    if len(w) <= 3:
        return 1.0
    if w.endswith("e") and not w.endswith("le"):
        w = w[:-1]
    groups = re.findall(r"[aeiouy]+", w)
    return float(max(1, len(groups)))


def tokenize_script(cleaned_script: str) -> list[ScriptToken]:
    """Tokenize mixed Chinese / Japanese / English script into alignable units."""
    tokens: list[ScriptToken] = []
    n = len(cleaned_script)
    i = 0
    pending_break = False

    while i < n:
        ch = cleaned_script[i]
        if ch in _PUNCTUATION_CHARS:
            if ch in {"，", "。", "！", "？", "；", ",", ".", "!", "?", ";", "\n"}:
                pending_break = True
            i += 1
            continue

        if _is_cjk(ch):
            tokens.append(
                ScriptToken(
                    text=ch,
                    char_offset=i,
                    weight=1.0,
                    phrase_break_before=pending_break,
                )
            )
            pending_break = False
            i += 1
            continue

        if _is_kana(ch):
            start = i
            text = ch
            weight = 1.0
            i += 1
            while i < n and cleaned_script[i] in _SMALL_KANA:
                ext = cleaned_script[i]
                text += ext
                if ext == "ー":
                    weight += 0.6
                i += 1
            tokens.append(
                ScriptToken(
                    text=text,
                    char_offset=start,
                    weight=weight,
                    phrase_break_before=pending_break,
                )
            )
            pending_break = False
            continue

        if _is_latin_word_char(ch):
            start = i
            while i < n and _is_latin_word_char(cleaned_script[i]):
                i += 1
            word_text = cleaned_script[start:i]
            tokens.append(
                ScriptToken(
                    text=word_text,
                    char_offset=start,
                    weight=_estimate_english_syllable_weight(word_text),
                    phrase_break_before=pending_break,
                )
            )
            pending_break = False
            continue

        # Fallback for any other non-punctuation symbol
        tokens.append(
            ScriptToken(
                text=ch,
                char_offset=i,
                weight=0.8,
                phrase_break_before=pending_break,
            )
        )
        pending_break = False
        i += 1

    return tokens


# Mandarin pinyin initial/final -> PhonemeType mappings
_PINYIN_BILABIAL_INITIALS = {"b", "p", "m"}
_PINYIN_FRICATIVE_INITIALS = {"f", "s", "sh", "x", "h", "z", "c", "zh", "ch", "q", "r"}

_PINYIN_FINAL_MAP: dict[str, list[PhonemeType]] = {
    "a": [PhonemeType.A],
    "o": [PhonemeType.O],
    "e": [PhonemeType.E],
    "i": [PhonemeType.I],
    "u": [PhonemeType.U],
    "v": [PhonemeType.U],
    "ü": [PhonemeType.U],
    "ai": [PhonemeType.A, PhonemeType.I],
    "ei": [PhonemeType.E, PhonemeType.I],
    "ui": [PhonemeType.U, PhonemeType.I],
    "uei": [PhonemeType.U, PhonemeType.I],
    "ao": [PhonemeType.A, PhonemeType.O],
    "ou": [PhonemeType.O, PhonemeType.U],
    "iu": [PhonemeType.I, PhonemeType.U],
    "iou": [PhonemeType.I, PhonemeType.U],
    "ie": [PhonemeType.I, PhonemeType.E],
    "ve": [PhonemeType.U, PhonemeType.E],
    "üe": [PhonemeType.U, PhonemeType.E],
    "ue": [PhonemeType.U, PhonemeType.E],
    "er": [PhonemeType.E],
    "an": [PhonemeType.A],
    "en": [PhonemeType.E],
    "in": [PhonemeType.I],
    "un": [PhonemeType.U],
    "uen": [PhonemeType.U, PhonemeType.E],
    "vn": [PhonemeType.U],
    "ün": [PhonemeType.U],
    "ang": [PhonemeType.A],
    "eng": [PhonemeType.E],
    "ing": [PhonemeType.I],
    "ong": [PhonemeType.O],
    "ia": [PhonemeType.I, PhonemeType.A],
    "iao": [PhonemeType.I, PhonemeType.A, PhonemeType.O],
    "ian": [PhonemeType.I, PhonemeType.A],
    "iang": [PhonemeType.I, PhonemeType.A],
    "iong": [PhonemeType.I, PhonemeType.O],
    "ua": [PhonemeType.U, PhonemeType.A],
    "uo": [PhonemeType.U, PhonemeType.O],
    "uai": [PhonemeType.U, PhonemeType.A, PhonemeType.I],
    "uan": [PhonemeType.U, PhonemeType.A],
    "uang": [PhonemeType.U, PhonemeType.A],
    "van": [PhonemeType.U, PhonemeType.A],
    "üan": [PhonemeType.U, PhonemeType.A],
}

# Japanese Hiragana/Katakana row mappings
_KANA_VOWEL_ROWS: dict[str, PhonemeType] = {}
for _chars, _vowel in (
    ("あかさたなはまやらわがざだばぱぁゃアカサタナハマヤラワガザダバパァャ", PhonemeType.A),
    ("いきしちにひみりぎじぢびぴぃイキシチニヒミリギジヂビピィ", PhonemeType.I),
    ("うくすつぬふむゆるぐずづぶぷぅゅウクスツヌフムユルグズヅブプゥュヴ", PhonemeType.U),
    ("えけせてねへめれげぜでべぺぇエケセテネヘメレゲゼデベペェ", PhonemeType.E),
    ("おこそとのほもよろをごぞどぼぽぉょオコソトノホモヨロヲゴゾドボポォョ", PhonemeType.O),
):
    for _c in _chars:
        _KANA_VOWEL_ROWS[_c] = _vowel

_KANA_BILABIAL = set("ばびぶべぼぱぴぷぺぽまみむめもバビブベボパピプペポマミムメモ")
_KANA_FRICATIVE = set("さしすせそざじずぜぞはひふへほサシスセソザジズゼゾハヒフヘホ")
_KANA_NASAL_CLOSE = set("んン")
_KANA_SOKUON = set("っッ")


def _chinese_char_to_phonemes(ch: str) -> list[PhonemeType]:
    initials = lazy_pinyin(ch, style=Style.INITIALS, strict=False, errors="ignore")
    finals = lazy_pinyin(ch, style=Style.FINALS, strict=False, errors="ignore")
    initial = initials[0].lower() if initials else ""
    final = finals[0].lower() if finals else ""

    seq: list[PhonemeType] = []
    if initial in _PINYIN_BILABIAL_INITIALS:
        seq.append(PhonemeType.BILABIAL)
    elif initial in _PINYIN_FRICATIVE_INITIALS:
        seq.append(PhonemeType.FRICATIVE)

    if final in _PINYIN_FINAL_MAP:
        seq.extend(_PINYIN_FINAL_MAP[final])
    else:
        # Fallback scan of vowel characters in final
        for ch_f in final:
            if ch_f == "a":
                seq.append(PhonemeType.A)
            elif ch_f == "o":
                seq.append(PhonemeType.O)
            elif ch_f == "e":
                seq.append(PhonemeType.E)
            elif ch_f == "i":
                seq.append(PhonemeType.I)
            elif ch_f in {"u", "v", "ü"}:
                seq.append(PhonemeType.U)

    if not seq:
        seq.append(PhonemeType.A)
    return _dedupe_adjacent_vowels(seq)


def _japanese_token_to_phonemes(token: str) -> list[PhonemeType]:
    if not token:
        return [PhonemeType.A]

    base = token[0]
    if base in _KANA_SOKUON:
        return [PhonemeType.SIL]
    if base in _KANA_NASAL_CLOSE:
        return [PhonemeType.BILABIAL]

    seq: list[PhonemeType] = []
    if base in _KANA_BILABIAL:
        seq.append(PhonemeType.BILABIAL)
    elif base in _KANA_FRICATIVE:
        seq.append(PhonemeType.FRICATIVE)

    # Yoon small kana (ゃ/ゅ/ょ) determines the final vowel of the mora
    vowel = _KANA_VOWEL_ROWS.get(base, PhonemeType.A)
    for ext in token[1:]:
        if ext in _KANA_VOWEL_ROWS:
            vowel = _KANA_VOWEL_ROWS[ext]
    seq.append(vowel)
    return seq


def _english_word_to_phonemes(word: str) -> list[PhonemeType]:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return [PhonemeType.A]

    # Strip silent trailing 'e' when preceded by a consonant and word has another vowel
    if len(w) >= 3 and w.endswith("e") and w[-2] not in "aeiouy" and any(c in "aeiouy" for c in w[:-1]):
        w = w[:-1]

    seq: list[PhonemeType] = []
    i = 0
    n = len(w)
    while i < n:
        digraph = w[i : i + 2]
        if digraph in {"sh", "ch", "th", "ph", "zh"}:
            seq.append(PhonemeType.FRICATIVE)
            i += 2
            continue
        if digraph == "oo":
            seq.append(PhonemeType.U)
            i += 2
            continue
        if digraph in {"ee", "ea"}:
            seq.append(PhonemeType.I)
            i += 2
            continue
        if digraph in {"ou", "ow"}:
            seq.extend([PhonemeType.O, PhonemeType.U])
            i += 2
            continue
        if digraph in {"ai", "ay"}:
            seq.extend([PhonemeType.E, PhonemeType.I])
            i += 2
            continue
        if digraph in {"oi", "oy"}:
            seq.extend([PhonemeType.O, PhonemeType.I])
            i += 2
            continue
        if digraph in {"au", "aw"}:
            seq.append(PhonemeType.O)
            i += 2
            continue

        ch = w[i]
        if ch in {"b", "p", "m"}:
            # Collapse double letters like "bb", "pp", "mm" into one crisp closure
            if not seq or seq[-1] != PhonemeType.BILABIAL:
                seq.append(PhonemeType.BILABIAL)
        elif ch in {"f", "v", "s", "z"}:
            if not seq or seq[-1] != PhonemeType.FRICATIVE:
                seq.append(PhonemeType.FRICATIVE)
        elif ch == "a":
            seq.append(PhonemeType.A)
        elif ch == "e":
            seq.append(PhonemeType.E)
        elif ch in {"i", "y"}:
            seq.append(PhonemeType.I)
        elif ch == "o":
            seq.append(PhonemeType.O)
        elif ch == "u":
            seq.append(PhonemeType.U)
        i += 1

    if not seq:
        seq.append(PhonemeType.A)
    return _dedupe_adjacent_vowels(seq)


def _dedupe_adjacent_vowels(seq: list[PhonemeType]) -> list[PhonemeType]:
    out: list[PhonemeType] = []
    for ph in seq:
        if out and out[-1] == ph:
            continue
        out.append(ph)
    return out


def word_to_phonemes(text: str) -> list[PhonemeType]:
    """Convert a Chinese, Japanese, English, or mixed word token to PhonemeType list."""
    stripped = text.strip()
    if not stripped:
        return [PhonemeType.SIL]

    if len(stripped) == 1 and _is_cjk(stripped):
        return _chinese_char_to_phonemes(stripped)

    if _is_kana(stripped[0]):
        return _japanese_token_to_phonemes(stripped)

    if any(_is_cjk(ch) for ch in stripped):
        seq: list[PhonemeType] = []
        for ch in stripped:
            if _is_cjk(ch):
                seq.extend(_chinese_char_to_phonemes(ch))
            elif _is_kana(ch):
                seq.extend(_japanese_token_to_phonemes(ch))
        return _dedupe_adjacent_vowels(seq) or [PhonemeType.A]

    if any(ch.isalpha() for ch in stripped):
        return _english_word_to_phonemes(stripped)

    return [PhonemeType.A]


def words_to_phoneme_segments(
    words: list[AlignedWord],
    *,
    duration: float,
    acoustic: AcousticFrames | None = None,
) -> list[PhonemeSegment]:
    """Convert aligned word timestamps into continuous PhonemeSegment list covering [0, duration].

    Guarantees a dedicated short leading closure for BILABIAL (b/p/m) phonemes.
    """
    segments: list[PhonemeSegment] = []
    cursor = 0.0
    sil_gap_thresh = 0.02

    for word in words:
        w_start = max(cursor, min(duration, float(word.start)))
        w_end = max(w_start, min(duration, float(word.end)))

        if w_start - cursor >= sil_gap_thresh:
            segments.append(
                PhonemeSegment(
                    phoneme=PhonemeType.SIL,
                    start=round(cursor, 4),
                    end=round(w_start, 4),
                    intensity=0.0,
                    word="",
                )
            )
            cursor = w_start
        else:
            w_start = cursor

        word_dur = w_end - w_start
        if word_dur <= 1e-4:
            continue

        ph_list = word_to_phonemes(word.text)
        durations = _allocate_phoneme_durations(ph_list, word_dur)

        t = w_start
        for idx, (ph, ph_dur) in enumerate(zip(ph_list, durations, strict=True)):
            seg_end = w_end if idx == len(ph_list) - 1 else min(w_end, t + ph_dur)
            if seg_end <= t:
                continue
            intensity = _segment_intensity(ph, t, seg_end, acoustic)
            segments.append(
                PhonemeSegment(
                    phoneme=ph,
                    start=round(t, 4),
                    end=round(seg_end, 4),
                    intensity=round(intensity, 4),
                    word=word.text,
                )
            )
            t = seg_end
        cursor = w_end

    if duration - cursor >= sil_gap_thresh or (not segments and duration > 0.0):
        segments.append(
            PhonemeSegment(
                phoneme=PhonemeType.SIL,
                start=round(cursor, 4),
                end=round(duration, 4),
                intensity=0.0,
                word="",
            )
        )

    return segments


def _allocate_phoneme_durations(phonemes: list[PhonemeType], total_dur: float) -> list[float]:
    """Allocate time across phonemes in a word, ensuring crisp BILABIAL closures."""
    n = len(phonemes)
    if n == 1:
        return [total_dur]

    has_vowel = any(
        ph in {PhonemeType.A, PhonemeType.I, PhonemeType.U, PhonemeType.E, PhonemeType.O}
        for ph in phonemes
    )
    if not has_vowel:
        unit = total_dur / n
        return [unit] * n

    # Assign short crisp targets for consonants; remaining time goes to vowels
    durs = [0.0] * n
    consonant_total = 0.0
    vowel_indices: list[int] = []

    for idx, ph in enumerate(phonemes):
        if ph == PhonemeType.BILABIAL:
            # Short crisp lip closure: ~35-55ms, capped so vowel still breathes
            target = min(0.055, max(0.025, total_dur * 0.24))
            durs[idx] = target
            consonant_total += target
        elif ph == PhonemeType.FRICATIVE:
            target = min(0.045, max(0.020, total_dur * 0.18))
            durs[idx] = target
            consonant_total += target
        elif ph == PhonemeType.SIL:
            target = min(0.04, total_dur * 0.15)
            durs[idx] = target
            consonant_total += target
        else:
            vowel_indices.append(idx)

    # Cap total consonant budget to 55% of word duration so vowels always have room
    max_cons = total_dur * 0.55
    if consonant_total > max_cons and consonant_total > 0.0:
        scale = max_cons / consonant_total
        for idx in range(n):
            if idx not in vowel_indices:
                durs[idx] *= scale
        consonant_total = max_cons

    remaining = max(0.0, total_dur - consonant_total)
    vowel_share = remaining / max(1, len(vowel_indices))
    for idx in vowel_indices:
        durs[idx] = vowel_share

    return durs


def _segment_intensity(
    phoneme: PhonemeType,
    start: float,
    end: float,
    acoustic: AcousticFrames | None,
) -> float:
    if phoneme == PhonemeType.SIL:
        return 0.0
    if phoneme == PhonemeType.BILABIAL:
        return 1.0  # Strong lip-closure constraint intensity
    if acoustic is None or not acoustic.rms_norm:
        return 1.0

    fps = acoustic.fps
    f0 = max(0, min(len(acoustic.rms_norm) - 1, int(round(start * fps))))
    f1 = max(f0 + 1, min(len(acoustic.rms_norm), int(round(end * fps))))
    mean_rms = float(np.mean(acoustic.rms_norm[f0:f1]))
    return float(np.clip(max(0.25, mean_rms), 0.0, 1.0))


# ---------------------------------------------------------------------------
# 3. Windows CUDA DLL Registration & Faster-Whisper Lazy Adapter
# ---------------------------------------------------------------------------

_REGISTERED_DLL_HANDLES: list[object] = []
_REGISTERED_DLL_DIRS: set[str] = set()


def _discover_cuda_dll_dirs(extra_roots: list[Path] | None = None) -> list[Path]:
    """Locate `nvidia/*/bin` and `torch/lib` directories in the active Python environment."""
    roots: list[Path] = []
    if extra_roots:
        roots.extend(extra_roots)

    try:
        for sp in site.getsitepackages():
            roots.append(Path(sp))
    except Exception:
        pass

    user_site = getattr(site, "getusersitepackages", lambda: None)()
    if user_site:
        roots.append(Path(user_site))

    prefix_site = Path(sys.prefix) / "Lib" / "site-packages"
    roots.append(prefix_site)

    for entry in sys.path:
        if entry and "site-packages" in entry.lower():
            roots.append(Path(entry))

    seen_roots: set[str] = set()
    dll_dirs: list[Path] = []
    seen_dirs: set[str] = set()

    for root in roots:
        try:
            resolved_root = str(root.resolve()).lower()
        except OSError:
            continue
        if resolved_root in seen_roots or not root.is_dir():
            continue
        seen_roots.add(resolved_root)

        nvidia_dir = root / "nvidia"
        if nvidia_dir.is_dir():
            for pkg_dir in sorted(nvidia_dir.iterdir()):
                bin_dir = pkg_dir / "bin"
                if bin_dir.is_dir():
                    key = str(bin_dir.resolve()).lower()
                    if key not in seen_dirs:
                        seen_dirs.add(key)
                        dll_dirs.append(bin_dir.resolve())

        torch_lib = root / "torch" / "lib"
        if torch_lib.is_dir():
            key = str(torch_lib.resolve()).lower()
            if key not in seen_dirs:
                seen_dirs.add(key)
                dll_dirs.append(torch_lib.resolve())

    return dll_dirs


def register_windows_cuda_dll_dirs(extra_roots: list[Path] | None = None) -> list[Path]:
    """Register Windows CUDA DLL directories (`nvidia/*/bin`, `torch/lib`) via add_dll_directory & PATH.

    Safe and idempotent on all platforms; prevents missing `cublas64_12.dll` / `cudnn_ops64_9.dll`
    errors when initializing `faster-whisper` (CTranslate2) or PyTorch CUDA on Windows.
    """
    candidates = _discover_cuda_dll_dirs(extra_roots=extra_roots)
    newly_added: list[Path] = []
    add_dll_dir = getattr(os, "add_dll_directory", None)

    current_path = os.environ.get("PATH", "")
    path_entries = [p for p in current_path.split(os.pathsep) if p]
    path_lower = {p.lower() for p in path_entries}
    path_prefix: list[str] = []

    for directory in candidates:
        dir_str = str(directory)
        key = dir_str.lower()
        if key not in _REGISTERED_DLL_DIRS:
            if add_dll_dir is not None:
                try:
                    handle = add_dll_dir(dir_str)
                    _REGISTERED_DLL_HANDLES.append(handle)
                except OSError as exc:
                    logger.debug("os.add_dll_directory failed for %s: %s", dir_str, exc)
            _REGISTERED_DLL_DIRS.add(key)
            newly_added.append(directory)

        if key not in path_lower:
            path_prefix.append(dir_str)
            path_lower.add(key)

    if path_prefix:
        os.environ["PATH"] = os.pathsep.join(path_prefix + path_entries)

    return newly_added


def _has_faster_whisper() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


def _select_whisper_device(requested_device: str, requested_compute: str) -> tuple[str, str]:
    register_windows_cuda_dll_dirs()

    if requested_device != "auto":
        return requested_device, requested_compute

    cuda_ok = False
    if importlib.util.find_spec("ctranslate2") is not None:
        try:
            import ctranslate2  # type: ignore[import-not-found]

            cuda_ok = int(ctranslate2.get_cuda_device_count()) > 0
        except Exception:
            cuda_ok = False
    if not cuda_ok and importlib.util.find_spec("torch") is not None:
        try:
            import torch  # type: ignore[import-not-found]

            cuda_ok = bool(torch.cuda.is_available())
        except Exception:
            cuda_ok = False

    if cuda_ok:
        return "cuda", requested_compute or "float16"
    return "cpu", "int8"


def _load_audio_for_whisper(audio_16k_path: str | Path) -> np.ndarray | str:
    """Read 16kHz mono float32 waveform via soundfile to avoid Windows non-ASCII PyAV issues."""
    path = Path(audio_16k_path)
    try:
        import soundfile as sf
        from scipy import signal

        data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1, dtype=np.float32)
        if int(sr) != 16000 and arr.size > 0:
            arr = signal.resample_poly(arr, 16000, int(sr)).astype(np.float32)
        return np.ascontiguousarray(arr, dtype=np.float32)
    except Exception:
        return str(path)


class FasterWhisperASR:
    """Lazy-loading faster-whisper adapter with multi-tier CUDA -> CPU int8 fallback."""

    name = "faster-whisper"

    def __init__(
        self,
        *,
        model_size: str = "auto",
        device: str = "auto",
        compute_type: str = "float16",
        hardware_profile: HardwareProfile | None = None,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.hardware_profile = hardware_profile
        self.resolved_model_size: str | None = None
        self.active_device: str | None = None
        self.active_compute_type: str | None = None
        self._model: object | None = None

    def _resolve_runtime_params(self) -> tuple[str, str, str]:
        profile = self.hardware_profile
        if profile is None and (self.model_size == "auto" or self.compute_type == "auto"):
            from live2d_director.audio.hardware import detect_hardware_profile

            profile = detect_hardware_profile()

        if self.model_size == "auto":
            model_name = profile.recommended_whisper_model if profile is not None else "small"
        else:
            model_name = self.model_size

        if self.device == "auto" and profile is not None:
            dev = profile.recommended_whisper_device
            ctype = (
                profile.recommended_whisper_compute_type
                if self.compute_type in ("auto", "float16", "int8_float16")
                else self.compute_type
            )
        else:
            dev, ctype = _select_whisper_device(self.device, self.compute_type)

        if dev == "cpu" and ctype in ("auto", "float16", "int8_float16"):
            ctype = "int8"
        elif ctype == "auto":
            ctype = "float16" if dev == "cuda" else "int8"

        return model_name, dev, ctype

    def _get_model(self) -> object:
        if self._model is not None:
            return self._model
        if not _has_faster_whisper():
            raise RuntimeError(
                "faster-whisper is not installed. Install optional extra 'ml' to enable ASR."
            )

        register_windows_cuda_dll_dirs()
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]

        model_name, dev, ctype = self._resolve_runtime_params()
        self.resolved_model_size = model_name
        logger.info(
            "Loading faster-whisper model=%s device=%s compute_type=%s",
            model_name,
            dev,
            ctype,
        )
        try:
            self._model = WhisperModel(model_name, device=dev, compute_type=ctype)
            self.active_device = dev
            self.active_compute_type = ctype
        except Exception as exc:
            if dev == "cuda":
                logger.warning(
                    "faster-whisper CUDA (%s) initialization failed (%s); falling back to CPU int8.",
                    ctype,
                    exc,
                )
                self._model = WhisperModel(model_name, device="cpu", compute_type="int8")
                self.active_device = "cpu"
                self.active_compute_type = "int8"
            else:
                raise
        return self._model

    def transcribe(
        self,
        audio_16k_path: str | Path,
        *,
        language: str | None = None,
    ) -> list[ASRWord]:
        model = self._get_model()
        model_name = self.resolved_model_size or self.model_size
        audio_input = _load_audio_for_whisper(audio_16k_path)
        try:
            segments, _info = model.transcribe(  # type: ignore[attr-defined]
                audio_input,
                word_timestamps=True,
                vad_filter=True,
                language=language,
            )
            segment_list = list(segments)
        except Exception as exc:
            if self.active_device == "cuda":
                logger.warning(
                    "faster-whisper CUDA inference failed (%s); retrying on CPU int8.",
                    exc,
                )
                from faster_whisper import WhisperModel  # type: ignore[import-not-found]

                self._model = WhisperModel(model_name, device="cpu", compute_type="int8")
                self.active_device = "cpu"
                self.active_compute_type = "int8"
                segments, _info = self._model.transcribe(  # type: ignore[attr-defined]
                    audio_input,
                    word_timestamps=True,
                    vad_filter=True,
                    language=language,
                )
                segment_list = list(segments)
            else:
                raise

        words: list[ASRWord] = []
        for seg in segment_list:
            seg_words = getattr(seg, "words", None) or []
            if seg_words:
                for w in seg_words:
                    text = str(getattr(w, "word", "")).strip()
                    if not text:
                        continue
                    start = max(0.0, float(getattr(w, "start", 0.0)))
                    end = max(start, float(getattr(w, "end", start)))
                    prob = float(getattr(w, "probability", 1.0))
                    words.append(
                        ASRWord(
                            text=text,
                            start=start,
                            end=end,
                            confidence=float(np.clip(prob, 0.0, 1.0)),
                        )
                    )
            else:
                text = str(getattr(seg, "text", "")).strip()
                if text:
                    start = max(0.0, float(getattr(seg, "start", 0.0)))
                    end = max(start, float(getattr(seg, "end", start)))
                    words.append(ASRWord(text=text, start=start, end=end, confidence=0.8))
        return words


# ---------------------------------------------------------------------------
# 4. Forced Script-to-ASR Alignment & Energy-Island Fallback Aligner
# ---------------------------------------------------------------------------


def _expand_asr_words_to_units(asr_words: list[ASRWord], duration: float) -> list[ASRWord]:
    """Expand multi-character CJK/Kana ASR tokens into per-character timed units."""
    expanded: list[ASRWord] = []
    for w in asr_words:
        start = max(0.0, min(duration, float(w.start)))
        end = max(start, min(duration, float(w.end)))
        sub_tokens = tokenize_script(w.text)
        if not sub_tokens:
            continue
        if len(sub_tokens) == 1:
            expanded.append(ASRWord(text=sub_tokens[0].text, start=start, end=end, confidence=w.confidence))
            continue

        total_w = sum(t.weight for t in sub_tokens) or float(len(sub_tokens))
        t_cur = start
        span = end - start
        for idx, st in enumerate(sub_tokens):
            t_next = end if idx == len(sub_tokens) - 1 else t_cur + span * (st.weight / total_w)
            expanded.append(ASRWord(text=st.text, start=t_cur, end=t_next, confidence=w.confidence))
            t_cur = t_next
    return expanded


def _normalize_match_key(text: str) -> str:
    stripped = text.strip().lower()
    if len(stripped) == 1 and _is_cjk(stripped):
        # Homophone-tolerant key via pinyin without tone so ASR homophones still lock cleanly
        py = lazy_pinyin(stripped, style=Style.NORMAL, errors="ignore")
        return py[0] if py else stripped
    return re.sub(r"[^a-z0-9\u3040-\u30ff\u4e00-\u9fff]", "", stripped)


def align_script_to_asr(
    tokens: list[ScriptToken],
    asr_words: list[ASRWord],
    *,
    duration: float,
) -> list[AlignedWord]:
    """Force-align exact user script tokens onto ASR word timestamps."""
    if not tokens:
        return []

    units = _expand_asr_words_to_units(asr_words, duration)
    if not units:
        return _distribute_tokens_in_interval(tokens, 0.0, duration, confidence=0.5)

    script_keys = [_normalize_match_key(t.text) for t in tokens]
    asr_keys = [_normalize_match_key(u.text) for u in units]

    matcher = difflib.SequenceMatcher(a=script_keys, b=asr_keys, autojunk=False)
    anchors: list[tuple[int, int]] = []
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            anchors.append((block.a + offset, block.b + offset))

    if not anchors:
        # No lexical anchor matched: distribute across the full ASR active span
        span_start = max(0.0, units[0].start)
        span_end = max(span_start, min(duration, units[-1].end))
        if span_end - span_start < 0.05:
            span_start, span_end = 0.0, duration
        return _distribute_tokens_in_interval(tokens, span_start, span_end, confidence=0.6)

    aligned: list[AlignedWord | None] = [None] * len(tokens)
    for s_idx, a_idx in anchors:
        u = units[a_idx]
        aligned[s_idx] = AlignedWord(
            text=tokens[s_idx].text,
            start=round(max(0.0, min(duration, u.start)), 4),
            end=round(max(0.0, min(duration, u.end)), 4),
            confidence=round(float(np.clip(u.confidence, 0.0, 1.0)), 4),
            char_offset=tokens[s_idx].char_offset,
        )

    # Interpolate any unmatched token gaps between anchored words
    anchor_indices = [s_idx for s_idx, _ in anchors]
    prev_anchor = -1
    prev_time = max(0.0, units[0].start)

    for a_pos in anchor_indices:
        a_word = aligned[a_pos]
        assert a_word is not None
        if a_pos > prev_anchor + 1:
            gap_tokens = tokens[prev_anchor + 1 : a_pos]
            if prev_anchor >= 0:
                gap_start = prev_time
            else:
                gap_start = max(0.0, min(prev_time, a_word.start - 0.1 * len(gap_tokens)))
            gap_end = max(gap_start, a_word.start)
            filled = _distribute_tokens_in_interval(gap_tokens, gap_start, gap_end, confidence=0.75)
            for k, fw in enumerate(filled):
                aligned[prev_anchor + 1 + k] = fw
        prev_anchor = a_pos
        prev_time = a_word.end

    if prev_anchor < len(tokens) - 1:
        tail_tokens = tokens[prev_anchor + 1 :]
        tail_end = max(prev_time, min(duration, units[-1].end))
        if tail_end - prev_time < 0.04 * len(tail_tokens):
            tail_end = min(duration, max(tail_end, prev_time + 0.2 * len(tail_tokens)))
        filled = _distribute_tokens_in_interval(tail_tokens, prev_time, tail_end, confidence=0.75)
        for k, fw in enumerate(filled):
            aligned[prev_anchor + 1 + k] = fw

    # Enforce strict monotonicity and bounds
    result: list[AlignedWord] = []
    cursor = 0.0
    for item in aligned:
        assert item is not None
        s = max(cursor, min(duration, item.start))
        e = max(s, min(duration, item.end))
        result.append(
            AlignedWord(
                text=item.text,
                start=round(s, 4),
                end=round(e, 4),
                confidence=item.confidence,
                char_offset=item.char_offset,
            )
        )
        cursor = e
    return result


class EnergyFallbackAligner:
    """Zero-model forced aligner using speech energy islands and proportional syllable weighting."""

    name = "energy-fallback"

    def align(
        self,
        tokens: list[ScriptToken],
        *,
        duration: float,
        acoustic: AcousticFrames | None = None,
    ) -> list[AlignedWord]:
        if not tokens or duration <= 0.0:
            return []

        islands = self._extract_speech_islands(acoustic, duration)
        if not islands:
            return _distribute_tokens_in_interval(tokens, 0.0, duration, confidence=0.7)

        # Allocate tokens across speech islands proportionally to island duration & energy
        island_weights = [max(1e-4, (end - start) * (0.5 + 0.5 * energy)) for start, end, energy in islands]
        total_island_w = sum(island_weights)
        total_token_w = sum(t.weight for t in tokens)

        # Partition tokens across islands using cumulative weight boundaries
        aligned: list[AlignedWord] = []
        tok_idx = 0
        cum_island_frac = 0.0
        cum_token_w = 0.0

        for idx, (isl_start, isl_end, _) in enumerate(islands):
            if tok_idx >= len(tokens):
                break
            cum_island_frac += island_weights[idx] / total_island_w
            target_token_w = cum_island_frac * total_token_w

            bucket: list[ScriptToken] = []
            if idx == len(islands) - 1:
                bucket = tokens[tok_idx:]
                tok_idx = len(tokens)
            else:
                # Guarantee at least 1 token if enough tokens remain for remaining islands
                remaining_islands = len(islands) - idx
                while tok_idx < len(tokens):
                    remaining_tokens = len(tokens) - tok_idx
                    if bucket and remaining_tokens < remaining_islands:
                        break
                    tok = tokens[tok_idx]
                    if bucket and (cum_token_w + tok.weight * 0.5 > target_token_w):
                        break
                    bucket.append(tok)
                    cum_token_w += tok.weight
                    tok_idx += 1

            if bucket:
                aligned.extend(
                    self._distribute_with_energy(bucket, isl_start, isl_end, acoustic, duration)
                )

        return aligned

    @staticmethod
    def _extract_speech_islands(
        acoustic: AcousticFrames | None,
        duration: float,
    ) -> list[tuple[float, float, float]]:
        if acoustic is None or not acoustic.is_speech:
            return []

        fps = float(acoustic.fps)
        n = len(acoustic.is_speech)
        speech = np.asarray(acoustic.is_speech, dtype=bool)
        rms = np.asarray(acoustic.rms_norm, dtype=np.float64)

        raw_islands: list[tuple[int, int]] = []
        i = 0
        while i < n:
            if not speech[i]:
                i += 1
                continue
            start = i
            while i < n and speech[i]:
                i += 1
            raw_islands.append((start, i))

        if not raw_islands:
            return []

        # Merge islands separated by tiny gaps (<= 140ms)
        max_gap_frames = max(1, int(round(0.14 * fps)))
        merged: list[tuple[int, int]] = [raw_islands[0]]
        for start, end in raw_islands[1:]:
            prev_s, prev_e = merged[-1]
            if start - prev_e <= max_gap_frames:
                merged[-1] = (prev_s, end)
            else:
                merged.append((start, end))

        islands: list[tuple[float, float, float]] = []
        for s_f, e_f in merged:
            t0 = max(0.0, min(duration, s_f / fps))
            t1 = max(t0, min(duration, e_f / fps))
            if t1 - t0 < 0.03:
                continue
            mean_e = float(np.mean(rms[s_f:e_f])) if e_f > s_f else 0.5
            islands.append((t0, t1, mean_e))
        return islands

    @staticmethod
    def _distribute_with_energy(
        tokens: list[ScriptToken],
        start: float,
        end: float,
        acoustic: AcousticFrames | None,
        duration: float,
    ) -> list[AlignedWord]:
        if not tokens:
            return []
        if acoustic is None or not acoustic.rms_norm or end <= start:
            return _distribute_tokens_in_interval(tokens, start, end, confidence=0.8)

        fps = float(acoustic.fps)
        f0 = max(0, min(len(acoustic.rms_norm) - 1, int(round(start * fps))))
        f1 = max(f0 + 1, min(len(acoustic.rms_norm), int(round(end * fps))))
        # Use gently flattened energy density so high-energy syllables hold slightly more time
        rms_slice = np.asarray(acoustic.rms_norm[f0:f1], dtype=np.float64)
        density = 0.45 + 0.55 * np.clip(rms_slice, 0.0, 1.0)
        cdf = np.concatenate(([0.0], np.cumsum(density)))
        cdf /= max(float(cdf[-1]), 1e-9)
        times = np.linspace(start, end, len(cdf))

        total_w = sum(t.weight for t in tokens) or float(len(tokens))
        words: list[AlignedWord] = []
        cum_w = 0.0
        for idx, tok in enumerate(tokens):
            frac0 = cum_w / total_w
            cum_w += tok.weight
            frac1 = 1.0 if idx == len(tokens) - 1 else (cum_w / total_w)

            t0 = float(np.interp(frac0, cdf, times))
            t1 = float(np.interp(frac1, cdf, times))
            t0 = max(0.0, min(duration, t0))
            t1 = max(t0, min(duration, t1))
            words.append(
                AlignedWord(
                    text=tok.text,
                    start=round(t0, 4),
                    end=round(t1, 4),
                    confidence=0.82,
                    char_offset=tok.char_offset,
                )
            )
        return words


def _distribute_tokens_in_interval(
    tokens: list[ScriptToken],
    start: float,
    end: float,
    *,
    confidence: float = 0.8,
) -> list[AlignedWord]:
    if not tokens:
        return []
    span = max(0.0, end - start)
    total_w = sum(t.weight for t in tokens) or float(len(tokens))
    words: list[AlignedWord] = []
    cursor = start
    for idx, tok in enumerate(tokens):
        t_next = end if idx == len(tokens) - 1 else cursor + span * (tok.weight / total_w)
        words.append(
            AlignedWord(
                text=tok.text,
                start=round(cursor, 4),
                end=round(max(cursor, t_next), 4),
                confidence=round(confidence, 4),
                char_offset=tok.char_offset,
            )
        )
        cursor = max(cursor, t_next)
    return words


def _attach_tag_timestamps(
    tags: list[InlineTag],
    words: list[AlignedWord],
    cleaned_script: str,
    duration: float,
) -> list[InlineTag]:
    """Attach exact audio timestamps to parsed inline tags based on char_offset."""
    if not tags:
        return []

    resolved: list[InlineTag] = []
    clean_len = max(1, len(cleaned_script))
    for tag in tags:
        mapped_time: float | None = None
        if words:
            for w in words:
                if w.char_offset is not None and w.char_offset >= tag.char_offset:
                    mapped_time = w.start
                    break
            if mapped_time is None:
                mapped_time = words[-1].end
        else:
            mapped_time = duration * (tag.char_offset / clean_len)

        resolved.append(
            InlineTag(
                tag=tag.tag,
                char_offset=tag.char_offset,
                time=round(max(0.0, min(duration, mapped_time)), 4),
            )
        )
    return resolved


# ---------------------------------------------------------------------------
# 5. Unified ScriptAligner Entry Point
# ---------------------------------------------------------------------------


class ScriptAligner:
    """High-level forced script/lyric aligner with faster-whisper and energy fallback."""

    def __init__(
        self,
        *,
        asr_provider: ASRProvider | None = None,
        use_asr: bool = True,
        whisper_model_size: str = "auto",
        whisper_device: str = "auto",
        whisper_compute_type: str = "float16",
        hardware_profile: HardwareProfile | None = None,
    ) -> None:
        self.asr_provider = asr_provider
        self.use_asr = use_asr
        self.whisper_model_size = whisper_model_size
        self.whisper_device = whisper_device
        self.whisper_compute_type = whisper_compute_type
        self.hardware_profile = hardware_profile
        self.fallback = EnergyFallbackAligner()

    def align(
        self,
        *,
        audio_16k_path: str | Path,
        script_text: str,
        duration: float,
        acoustic: AcousticFrames | None = None,
        language: str | None = None,
    ) -> AlignmentOutput:
        """Align script/lyrics to audio and generate PhonemeSegment timeline."""
        cleaned_script, raw_tags = parse_inline_tags(script_text)
        tokens = tokenize_script(cleaned_script)

        words: list[AlignedWord] = []
        method = self.fallback.name

        # 1. Try injected ASR provider or lazy faster-whisper if enabled
        provider = self._resolve_asr_provider()
        if provider is not None:
            try:
                asr_words = provider.transcribe(audio_16k_path, language=language)
                if tokens and asr_words:
                    words = align_script_to_asr(tokens, asr_words, duration=duration)
                    method = f"{provider.name}-forced"
                elif not tokens and asr_words:
                    # User supplied no script; adopt ASR words directly with natural spacing
                    expanded = _expand_asr_words_to_units(asr_words, duration)
                    offset = 0
                    rebuilt_parts: list[str] = []
                    prev_is_latin = False
                    for u in expanded:
                        cur_is_latin = bool(u.text) and u.text[0].isascii() and u.text[0].isalnum()
                        if rebuilt_parts and (prev_is_latin or cur_is_latin):
                            rebuilt_parts.append(" ")
                            offset += 1
                        words.append(
                            AlignedWord(
                                text=u.text,
                                start=round(u.start, 4),
                                end=round(u.end, 4),
                                confidence=round(u.confidence, 4),
                                char_offset=offset,
                            )
                        )
                        rebuilt_parts.append(u.text)
                        offset += len(u.text)
                        prev_is_latin = cur_is_latin
                    cleaned_script = "".join(rebuilt_parts)
                    method = provider.name
            except Exception as exc:
                logger.warning(
                    "ASR backend '%s' failed (%s); falling back to EnergyFallbackAligner.",
                    getattr(provider, "name", "unknown"),
                    exc,
                )

        # 2. Fallback to EnergyFallbackAligner if ASR did not produce words
        if not words and tokens:
            words = self.fallback.align(tokens, duration=duration, acoustic=acoustic)
            method = self.fallback.name

        inline_tags = _attach_tag_timestamps(raw_tags, words, cleaned_script, duration)
        phonemes = words_to_phoneme_segments(words, duration=duration, acoustic=acoustic)

        return AlignmentOutput(
            cleaned_script=cleaned_script,
            inline_tags=inline_tags,
            words=words,
            phonemes=phonemes,
            alignment_method=method,
        )

    def _resolve_asr_provider(self) -> ASRProvider | None:
        if not self.use_asr:
            return None
        if self.asr_provider is not None:
            return self.asr_provider
        if _has_faster_whisper():
            return FasterWhisperASR(
                model_size=self.whisper_model_size,
                device=self.whisper_device,
                compute_type=self.whisper_compute_type,
                hardware_profile=self.hardware_profile,
            )
        logger.info("faster-whisper not installed; using EnergyFallbackAligner.")
        return None
