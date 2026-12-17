"""Unit tests for inline tag parsing, multilingual phoneme mapping, forced alignment, and AudioPipeline."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from live2d_director.audio import aligner as aligner_mod
from live2d_director.audio.aligner import (
    ASRWord,
    EnergyFallbackAligner,
    FasterWhisperASR,
    ScriptAligner,
    parse_inline_tags,
    register_windows_cuda_dll_dirs,
    tokenize_script,
    word_to_phonemes,
    words_to_phoneme_segments,
)
from live2d_director.audio.features import extract_vocal_features
from live2d_director.audio.pipeline import AudioPipeline
from live2d_director.schemas.audio import (
    AlignedWord,
    AudioAnalysisResult,
    AudioMode,
    PhonemeType,
)

SR = 44100


class _MockASRProvider:
    name = "mock-whisper"

    def __init__(self, words: list[ASRWord]) -> None:
        self._words = words

    def transcribe(
        self,
        audio_16k_path: str | Path,
        *,
        language: str | None = None,
    ) -> list[ASRWord]:
        assert Path(audio_16k_path).is_file()
        return list(self._words)


def _tone(duration: float, f0: float = 260.0, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(round(duration * SR)), dtype=np.float64) / SR
    return (amp * (0.7 * np.sin(2 * np.pi * f0 * t) + 0.3 * np.sin(4 * np.pi * f0 * t))).astype(
        np.float32
    )


def test_parse_inline_tags_preserves_clean_text_and_offsets() -> None:
    raw = "[微笑]你好[深情]世界[闭眼]"
    cleaned, tags = parse_inline_tags(raw)
    assert cleaned == "你好世界"
    assert [(t.tag, t.char_offset) for t in tags] == [
        ("微笑", 0),
        ("深情", 2),
        ("闭眼", 4),
    ]


def test_multilingual_phoneme_mapping_and_bilabial_closure() -> None:
    # Chinese bilabial initials: b / p / m
    for ch in ("爸", "怕", "妈", "朋", "美", "波"):
        phs = word_to_phonemes(ch)
        assert phs[0] == PhonemeType.BILABIAL, f"Expected leading BILABIAL for '{ch}', got {phs}"
        assert len(phs) >= 2

    # Non-bilabial Chinese
    assert PhonemeType.I in word_to_phonemes("你")
    assert PhonemeType.A in word_to_phonemes("好")

    # English bilabials & fricatives
    ph_baby = word_to_phonemes("baby")
    assert ph_baby[0] == PhonemeType.BILABIAL
    assert ph_baby.count(PhonemeType.BILABIAL) == 2

    ph_pop = word_to_phonemes("pop")
    assert ph_pop[0] == PhonemeType.BILABIAL and ph_pop[-1] == PhonemeType.BILABIAL

    ph_sun = word_to_phonemes("sun")
    assert ph_sun[0] == PhonemeType.FRICATIVE

    # Japanese kana bilabials & vowel rows
    assert word_to_phonemes("ば") == [PhonemeType.BILABIAL, PhonemeType.A]
    assert word_to_phonemes("ぱ") == [PhonemeType.BILABIAL, PhonemeType.A]
    assert word_to_phonemes("み") == [PhonemeType.BILABIAL, PhonemeType.I]
    assert word_to_phonemes("あ") == [PhonemeType.A]
    assert word_to_phonemes("え") == [PhonemeType.E]
    assert word_to_phonemes("お") == [PhonemeType.O]

    # Bilabial leading closure duration check
    words = [AlignedWord(text="妈", start=0.2, end=0.5, confidence=1.0, char_offset=0)]
    segs = words_to_phoneme_segments(words, duration=1.0)
    assert segs[0].phoneme == PhonemeType.SIL
    assert segs[1].phoneme == PhonemeType.BILABIAL
    bilabial_dur = segs[1].end - segs[1].start
    assert 0.02 <= bilabial_dur <= 0.075
    assert segs[2].phoneme == PhonemeType.A
    assert segs[2].end - segs[2].start > bilabial_dur
    assert segs[-1].phoneme == PhonemeType.SIL


def test_forced_alignment_with_mock_asr_preserves_exact_user_script(tmp_path: Path) -> None:
    dummy_16k = tmp_path / "audio_16k.wav"
    sf.write(str(dummy_16k), np.zeros(16000, dtype=np.float32), 16000)

    # Simulate ASR returning slightly misheard homophone ("泥好" instead of "你好")
    mock_asr = _MockASRProvider(
        words=[
            ASRWord(text="泥好", start=0.30, end=0.90, confidence=0.92),
            ASRWord(text="朋友", start=1.10, end=1.80, confidence=0.95),
        ]
    )
    aligner = ScriptAligner(asr_provider=mock_asr, use_asr=True)
    out = aligner.align(
        audio_16k_path=dummy_16k,
        script_text="[微笑]你好[开心]朋友",
        duration=2.2,
    )

    assert out.alignment_method == "mock-whisper-forced"
    assert out.cleaned_script == "你好朋友"
    assert [w.text for w in out.words] == ["你", "好", "朋", "友"]
    # Locked onto ASR timestamps
    assert abs(out.words[0].start - 0.30) < 0.02
    assert abs(out.words[2].start - 1.10) < 0.02
    assert abs(out.words[3].end - 1.80) < 0.02

    # Inline tags received exact aligned timestamps
    assert len(out.inline_tags) == 2
    assert out.inline_tags[0].tag == "微笑" and abs((out.inline_tags[0].time or 0.0) - 0.30) < 0.02
    assert out.inline_tags[1].tag == "开心" and abs((out.inline_tags[1].time or 0.0) - 1.10) < 0.02

    # Phonemes contain BILABIAL for '朋'
    peng_phonemes = [p.phoneme for p in out.phonemes if p.word == "朋"]
    assert peng_phonemes[0] == PhonemeType.BILABIAL


def test_energy_fallback_aligner_maps_words_to_speech_islands() -> None:
    # Two clear vocal islands separated by 0.8s silence
    sil_a = np.zeros(int(0.25 * SR), dtype=np.float32)
    isl_1 = _tone(0.75, 250.0, amp=0.55)
    sil_mid = np.zeros(int(0.80 * SR), dtype=np.float32)
    isl_2 = _tone(0.75, 310.0, amp=0.55)
    sil_end = np.zeros(int(0.25 * SR), dtype=np.float32)
    audio = np.concatenate([sil_a, isl_1, sil_mid, isl_2, sil_end])
    duration = len(audio) / SR

    acoustic = extract_vocal_features(audio, SR, duration=duration, fps=60)
    tokens = tokenize_script("爸爸妈妈，你好")
    words = EnergyFallbackAligner().align(tokens, duration=duration, acoustic=acoustic)

    assert [w.text for w in words] == ["爸", "爸", "妈", "妈", "你", "好"]
    # Monotonic non-overlapping within [0, duration]
    for prev, nxt in zip(words[:-1], words[1:], strict=True):
        assert 0.0 <= prev.start <= prev.end <= nxt.start <= nxt.end <= duration

    # Words should bridge the 0.8s silence gap (first group ends before ~1.15s, second starts after ~1.65s)
    gaps = [words[i + 1].start - words[i].end for i in range(len(words) - 1)]
    assert max(gaps) > 0.55, f"Expected a silence gap between speech islands, got gaps={gaps}"

    # Phonemes should include SIL for the middle gap and BILABIALs for 爸/妈
    phonemes = words_to_phoneme_segments(words, duration=duration, acoustic=acoustic)
    assert any(p.phoneme == PhonemeType.BILABIAL for p in phonemes)
    assert any(p.phoneme == PhonemeType.SIL and (p.end - p.start) > 0.5 for p in phonemes)


def test_audio_pipeline_end_to_end_speech_and_singing(tmp_path: Path) -> None:
    # Create a 3.0s synthetic stereo audio file with vocal tone + rhythmic pulses
    duration = 3.0
    n = int(round(duration * SR))
    vocal = np.zeros(n, dtype=np.float32)
    vocal[int(0.3 * SR) : int(1.3 * SR)] = _tone(1.0, 280.0, amp=0.5)
    vocal[int(1.7 * SR) : int(2.7 * SR)] = _tone(1.0, 350.0, amp=0.55)

    # Stereo accompaniment pulse at 120 BPM
    accomp_l = np.zeros(n, dtype=np.float32)
    accomp_r = np.zeros(n, dtype=np.float32)
    pulse_n = int(0.06 * SR)
    pt = np.arange(pulse_n, dtype=np.float64) / SR
    kick = (0.35 * np.sin(2 * np.pi * 110 * pt) * np.exp(-pt * 40)).astype(np.float32)
    for beat_i in range(6):
        s = int(beat_i * 0.5 * SR)
        accomp_l[s : s + pulse_n] += kick
        accomp_r[s : s + pulse_n] += kick * 0.4

    stereo = np.stack([vocal + accomp_l, vocal + accomp_r], axis=1)
    wav_path = tmp_path / "song.wav"
    sf.write(str(wav_path), stereo, SR, subtype="PCM_16")

    progress_events: list[tuple[str, float]] = []

    def _on_progress(stage: str, pct: float, _msg: str) -> None:
        progress_events.append((stage, pct))

    pipeline = AudioPipeline(
        cache_dir=tmp_path / "cache",
        separator_backend="spectral_center",
        use_asr=False,
    )

    # Speech mode (dry passthrough)
    speech_res = pipeline.analyze(
        wav_path,
        script_text="[微笑]爸爸妈妈 hello [闭眼]ありがとう",
        mode=AudioMode.SPEECH,
        separate_vocals=False,
        progress_callback=_on_progress,
    )
    assert isinstance(speech_res, AudioAnalysisResult)
    assert speech_res.mode == AudioMode.SPEECH
    assert speech_res.vocals_separated is False
    assert speech_res.accompaniment_path is None
    assert speech_res.acoustic.num_frames == int(round(speech_res.duration * 60))
    assert speech_res.cleaned_script == "爸爸妈妈 hello ありがとう"
    assert len(speech_res.inline_tags) == 2
    assert any(p.phoneme == PhonemeType.BILABIAL for p in speech_res.phonemes)
    assert progress_events[0][0] == "loading"
    assert progress_events[-1] == ("completed", 1.0)

    # Singing mode (with vocal separation + beat grid + sections)
    singing_res = pipeline.analyze(
        wav_path,
        script_text="[深情]朋友 baby まもる",
        mode="singing",
        separate_vocals=True,
    )
    assert singing_res.mode == AudioMode.SINGING
    assert singing_res.vocals_separated is True
    assert singing_res.accompaniment_path is not None
    assert singing_res.beat_grid.bpm > 0.0
    assert len(singing_res.beat_grid.onset_strength) == singing_res.acoustic.num_frames
    assert len(singing_res.sections) >= 1
    assert singing_res.alignment_method == "energy-fallback"


def test_zero_script_asr_builds_cleaned_script_and_phonemes(tmp_path: Path) -> None:
    dummy_16k = tmp_path / "中文路径_16k.wav"
    sf.write(str(dummy_16k), np.zeros(16000, dtype=np.float32), 16000)

    mock_asr = _MockASRProvider(
        words=[
            ASRWord(text="你好", start=0.10, end=0.45, confidence=0.95),
            ASRWord(text="baby", start=0.50, end=0.80, confidence=0.92),
            ASRWord(text="pop", start=0.82, end=0.98, confidence=0.90),
        ]
    )
    aligner = ScriptAligner(asr_provider=mock_asr, use_asr=True)
    out = aligner.align(audio_16k_path=dummy_16k, script_text="", duration=1.0)

    assert out.alignment_method == "mock-whisper"
    assert out.cleaned_script == "你好 baby pop"
    assert [w.text for w in out.words] == ["你", "好", "baby", "pop"]
    assert any(p.phoneme == PhonemeType.BILABIAL for p in out.phonemes)


def test_register_windows_cuda_dll_dirs_discovers_nvidia_and_torch_lib(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cublas_bin = tmp_path / "nvidia" / "cublas" / "bin"
    cudnn_bin = tmp_path / "nvidia" / "cudnn" / "bin"
    torch_lib = tmp_path / "torch" / "lib"
    cublas_bin.mkdir(parents=True)
    cudnn_bin.mkdir(parents=True)
    torch_lib.mkdir(parents=True)

    monkeypatch.setattr(aligner_mod, "_REGISTERED_DLL_DIRS", set())
    monkeypatch.setenv("PATH", "")

    added = register_windows_cuda_dll_dirs(extra_roots=[tmp_path])
    added_resolved = {p.resolve() for p in added}
    assert cublas_bin.resolve() in added_resolved
    assert cudnn_bin.resolve() in added_resolved
    assert torch_lib.resolve() in added_resolved

    # Second invocation is idempotent
    assert register_windows_cuda_dll_dirs(extra_roots=[tmp_path]) == []


def test_faster_whisper_cuda_failure_falls_back_to_cpu_int8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, str, str]] = []

    class _FakeWord:
        def __init__(self, word: str, start: float, end: float, probability: float) -> None:
            self.word = word
            self.start = start
            self.end = end
            self.probability = probability

    class _FakeSeg:
        def __init__(self) -> None:
            self.words = [_FakeWord("妈", 0.1, 0.4, 0.95)]
            self.text = "妈"
            self.start = 0.1
            self.end = 0.4

    class _FakeWhisperModel:
        def __init__(self, model_size: str, device: str, compute_type: str) -> None:
            calls.append((model_size, device, compute_type))
            if device == "cuda":
                raise RuntimeError("Simulated CUDA float16 init failure")

        def transcribe(self, audio: object, **_kwargs: object) -> tuple[list[_FakeSeg], object]:
            assert isinstance(audio, np.ndarray)
            return [_FakeSeg()], object()

    fake_mod = types.ModuleType("faster_whisper")
    fake_mod.WhisperModel = _FakeWhisperModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_mod)
    monkeypatch.setattr(aligner_mod, "_has_faster_whisper", lambda: True)
    monkeypatch.setattr(aligner_mod, "_select_whisper_device", lambda _d, _c: ("cuda", "float16"))

    wav_16k = tmp_path / "中文测试_16k.wav"
    sf.write(str(wav_16k), np.zeros(8000, dtype=np.float32), 16000)

    asr = FasterWhisperASR(model_size="tiny", device="auto", compute_type="float16")
    words = asr.transcribe(wav_16k)

    assert calls == [("tiny", "cuda", "float16"), ("tiny", "cpu", "int8")]
    assert asr.active_device == "cpu"
    assert asr.active_compute_type == "int8"
    assert len(words) == 1 and words[0].text == "妈"

