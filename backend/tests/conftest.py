"""全局 pytest 测试夹具，为各子模块提供隔离数据目录与标准示例 Schema 对象。"""

from __future__ import annotations

from pathlib import Path

import pytest

from live2d_director.config import AppSettings
from live2d_director.schemas import (
    AcousticFrames,
    AlignedWord,
    AudioAnalysisResult,
    AudioMode,
    BeatGrid,
    EmotionLabel,
    EmotionSpan,
    ExpressionEvent,
    GazeEvent,
    GazeTarget,
    GestureEvent,
    GestureIntent,
    MotionFrame,
    MotionTrack,
    MusicSection,
    MusicSectionType,
    PerformanceScript,
    PhonemeSegment,
    PhonemeType,
    StyleControls,
    WaveformPeaks,
)


@pytest.fixture
def tmp_settings(tmp_path: Path) -> AppSettings:
    """返回指向临时目录的隔离 AppSettings，并预先创建所有子目录。"""
    settings = AppSettings(
        data_dir=tmp_path / "data",
        vts_token_path=tmp_path / "data" / "vts_token.json",
    )
    settings.ensure_directories()
    return settings


@pytest.fixture
def sample_acoustic_frames() -> AcousticFrames:
    """生成 1 秒（60 帧）合法且等长的示例声学特征序列。"""
    n = 60
    return AcousticFrames(
        fps=60,
        rms=[0.2] * n,
        rms_norm=[0.4] * n,
        is_speech=[True] * n,
        is_breath=[False] * n,
        f0_hz=[220.0] * n,
        f0_norm=[0.5] * n,
        vibrato=[0.1] * n,
        vowel_open=[0.5] * n,
        vowel_spread=[0.3] * n,
        vowel_round=[0.2] * n,
    )


@pytest.fixture
def sample_audio_analysis(sample_acoustic_frames: AcousticFrames) -> AudioAnalysisResult:
    """生成 1 秒完整示例 AudioAnalysisResult，便于下游 motion/director/api 复用。"""
    return AudioAnalysisResult(
        audio_sha256="0" * 64,
        mode=AudioMode.SPEECH,
        duration=1.0,
        fps=60,
        sample_rate=44100,
        waveform=WaveformPeaks(
            sample_rate=44100,
            duration=1.0,
            num_buckets=4,
            mins=[-0.2, -0.4, -0.3, -0.1],
            maxs=[0.2, 0.4, 0.3, 0.1],
        ),
        acoustic=sample_acoustic_frames,
        beat_grid=BeatGrid(bpm=120.0, beats=[0.0, 0.5], downbeats=[0.0], onset_strength=[0.2] * 60),
        sections=[
            MusicSection(
                section_type=MusicSectionType.VERSE,
                start=0.0,
                end=1.0,
                energy_mean=0.4,
                label="verse_1",
            )
        ],
        words=[AlignedWord(text="你好", start=0.1, end=0.8, confidence=0.98, char_offset=0)],
        phonemes=[
            PhonemeSegment(phoneme=PhonemeType.SIL, start=0.0, end=0.1, intensity=0.0),
            PhonemeSegment(phoneme=PhonemeType.I, start=0.1, end=0.45, intensity=0.8, word="你"),
            PhonemeSegment(phoneme=PhonemeType.A, start=0.45, end=0.8, intensity=0.9, word="好"),
            PhonemeSegment(phoneme=PhonemeType.SIL, start=0.8, end=1.0, intensity=0.0),
        ],
        cleaned_script="你好",
    )


@pytest.fixture
def sample_performance_script() -> PerformanceScript:
    """生成 1 秒示例 PerformanceScript。"""
    return PerformanceScript(
        mode=AudioMode.SPEECH,
        duration=1.0,
        source="local",
        summary="示例演说剧本",
        style=StyleControls(preset="natural_speech", seed=42),
        emotions=[
            EmotionSpan(start=0.0, end=1.0, emotion=EmotionLabel.HAPPY, intensity=0.75, reason="问候")
        ],
        gestures=[
            GestureEvent(
                start=0.1,
                end=0.5,
                intent=GestureIntent.NOD_EMPHASIS,
                intensity=0.8,
            )
        ],
        gaze=[GazeEvent(start=0.0, end=1.0, target=GazeTarget.CAMERA, strength=0.9)],
        expressions=[ExpressionEvent(time=0.1, expression="smile.exp3.json", active=True, fade_time=0.25)],
    )


@pytest.fixture
def sample_motion_track() -> MotionTrack:
    """生成 1 秒（60 帧）示例 MotionTrack。"""
    frames = [MotionFrame.neutral(time=i / 60.0) for i in range(60)]
    return MotionTrack(fps=60, duration=1.0, frames=frames, preset="natural_speech", seed=42)
