"""音频处理、60fps 声学特征、音乐节拍结构与台本音素对齐数据契约。"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field, model_validator


class AudioMode(StrEnum):
    """音频表演场景模式。"""

    SPEECH = "speech"
    SINGING = "singing"


class PhonemeType(StrEnum):
    """跨中英日口型驱动统一音素类别。"""

    SIL = "SIL"
    BILABIAL = "BILABIAL"
    A = "A"
    I = "I"  # noqa: E741
    U = "U"
    E = "E"
    O = "O"  # noqa: E741
    FRICATIVE = "FRICATIVE"


class MusicSectionType(StrEnum):
    """唱歌模式下的音乐结构段落类别。"""

    INTRO = "intro"
    VERSE = "verse"
    PRE_CHORUS = "pre_chorus"
    CHORUS = "chorus"
    INSTRUMENTAL = "instrumental"
    OUTRO = "outro"


class WaveformPeaks(BaseModel):
    """供前端时间轴高帧率渲染的多分辨率音频波形峰值。"""

    sample_rate: int = Field(default=44100, gt=0)
    duration: float = Field(default=0.0, ge=0.0)
    num_buckets: int = Field(default=0, ge=0)
    mins: list[float] = Field(default_factory=list)
    maxs: list[float] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_bucket_lengths(self) -> WaveformPeaks:
        if self.num_buckets == 0 and (self.mins or self.maxs):
            self.num_buckets = len(self.mins)
        if len(self.mins) != self.num_buckets or len(self.maxs) != self.num_buckets:
            raise ValueError(
                f"WaveformPeaks 长度不一致：num_buckets={self.num_buckets}, "
                f"len(mins)={len(self.mins)}, len(maxs)={len(self.maxs)}"
            )
        return self


class InlineTag(BaseModel):
    """从台本中解析出的内联情绪/动作标签及其字偏移与对齐时间。"""

    tag: str = Field(..., min_length=1, description="原始标签文本（不含方括号）")
    char_offset: int = Field(default=0, ge=0, description="剥离标签后在纯净台本中的字符偏移")
    time: float | None = Field(default=None, ge=0.0, description="映射后的音频时间戳（秒）")


class AlignedWord(BaseModel):
    """台本/歌词强约束对齐后的词/字级时间片段。"""

    text: str = Field(..., min_length=1)
    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    char_offset: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_interval(self) -> AlignedWord:
        if self.end < self.start:
            raise ValueError(f"AlignedWord end ({self.end}) 不能小于 start ({self.start})")
        return self


class PhonemeSegment(BaseModel):
    """音素/元音时间片，供口型引擎执行协同发音与闭唇强约束。"""

    phoneme: PhonemeType
    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)
    intensity: float = Field(default=1.0, ge=0.0, le=1.0)
    word: str = Field(default="")

    @model_validator(mode="after")
    def validate_interval(self) -> PhonemeSegment:
        if self.end < self.start:
            raise ValueError(f"PhonemeSegment end ({self.end}) 不能小于 start ({self.start})")
        return self


class MusicSection(BaseModel):
    """音乐能量与结构段落划分。"""

    section_type: MusicSectionType
    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)
    energy_mean: float = Field(default=0.0, ge=0.0, le=1.0)
    label: str = Field(default="")

    @model_validator(mode="after")
    def validate_interval(self) -> MusicSection:
        if self.end < self.start:
            raise ValueError(f"MusicSection end ({self.end}) 不能小于 start ({self.start})")
        return self


class AcousticFrames(BaseModel):
    """60fps 严格逐帧对齐的干声声学特征序列。"""

    fps: int = Field(default=60, gt=0)
    num_frames: int | None = Field(default=None, ge=0)
    rms: list[float] = Field(default_factory=list, description="原始非对称平滑 RMS 包络")
    rms_norm: list[float] = Field(default_factory=list, description="归一化能量 [0, 1]")
    is_speech: list[bool] = Field(default_factory=list, description="语音活动标志 (VAD)")
    is_breath: list[bool] = Field(default_factory=list, description="换气吸气段标志")
    f0_hz: list[float] = Field(default_factory=list, description="基频音高 Hz（无声段为 0）")
    f0_norm: list[float] = Field(default_factory=list, description="相对个人音域归一化音高 [0, 1]")
    vibrato: list[float] = Field(default_factory=list, description="4.5-7.5Hz 颤音强度 [0, 1]")
    vowel_open: list[float] = Field(default_factory=list, description="共振峰 F1 相关开口度 [0, 1]")
    vowel_spread: list[float] = Field(default_factory=list, description="共振峰 F2 相关展唇度 [0, 1]")
    vowel_round: list[float] = Field(default_factory=list, description="低频圆唇趋向 [0, 1]")

    @model_validator(mode="after")
    def validate_aligned_lengths(self) -> AcousticFrames:
        channel_names = (
            "rms",
            "rms_norm",
            "is_speech",
            "is_breath",
            "f0_hz",
            "f0_norm",
            "vibrato",
            "vowel_open",
            "vowel_spread",
            "vowel_round",
        )
        expected = self.num_frames if self.num_frames is not None else len(self.rms)
        mismatches: list[str] = []
        for field_name in channel_names:
            length = len(getattr(self, field_name))
            if length != expected:
                mismatches.append(f"{field_name}={length}")
        if mismatches:
            raise ValueError(
                f"AcousticFrames 全部特征数组长度必须一致且等于 num_frames ({expected})，"
                f"发现不匹配: {', '.join(mismatches)}"
            )
        self.num_frames = expected
        return self


class BeatGrid(BaseModel):
    """伴奏节拍、强拍与 60fps 打击点强度网格。"""

    bpm: float = Field(default=0.0, ge=0.0)
    beats: list[float] = Field(default_factory=list, description="节拍时间戳列表（秒）")
    downbeats: list[float] = Field(default_factory=list, description="强拍（小节第一拍）时间戳列表（秒）")
    onset_strength: list[float] = Field(default_factory=list, description="60fps 归一化打击点强度序列")


class AudioAnalysisResult(BaseModel):
    """音频预处理、声学特征提取、节拍分析与台本音素对齐的完整产物。"""

    audio_sha256: str = Field(default="")
    mode: AudioMode = Field(default=AudioMode.SPEECH)
    duration: float = Field(..., ge=0.0)
    fps: int = Field(default=60, gt=0)
    sample_rate: int = Field(default=44100, gt=0)
    vocals_separated: bool = Field(default=False)
    vocals_path: str | None = Field(default=None)
    accompaniment_path: str | None = Field(default=None)
    waveform: WaveformPeaks = Field(default_factory=WaveformPeaks)
    acoustic: AcousticFrames = Field(default_factory=AcousticFrames)
    beat_grid: BeatGrid = Field(default_factory=BeatGrid)
    sections: list[MusicSection] = Field(default_factory=list)
    words: list[AlignedWord] = Field(default_factory=list)
    phonemes: list[PhonemeSegment] = Field(default_factory=list)
    inline_tags: list[InlineTag] = Field(default_factory=list)
    cleaned_script: str = Field(default="")
    alignment_method: str = Field(default="energy-fallback")
