"""Phase 2 音频处理、人声分离、60fps 声学特征与台本强对齐模块。"""

from live2d_director.audio.aligner import (
    AlignmentOutput,
    ASRProvider,
    ASRWord,
    EnergyFallbackAligner,
    FasterWhisperASR,
    ScriptAligner,
    align_script_to_asr,
    parse_inline_tags,
    tokenize_script,
    word_to_phonemes,
    words_to_phoneme_segments,
)
from live2d_director.audio.features import (
    analyze_music_structure,
    apply_asymmetric_envelope,
    compute_num_frames,
    extract_vocal_features,
)
from live2d_director.audio.loader import (
    ANALYSIS_SAMPLE_RATE,
    ASR_SAMPLE_RATE,
    AudioLoader,
    AudioLoadError,
    LoadedAudio,
    compute_file_sha256,
    extract_waveform_peaks,
    load_wav_mono,
    load_wav_stereo_or_mono,
)
from live2d_director.audio.pipeline import AudioPipeline, ProgressCallback
from live2d_director.audio.separator import (
    SeparationResult,
    SeparatorBackend,
    VocalSeparator,
    detect_has_accompaniment,
    separate_spectral_center,
)

__all__ = [
    "ANALYSIS_SAMPLE_RATE",
    "ASR_SAMPLE_RATE",
    "ASRProvider",
    "ASRWord",
    "AlignmentOutput",
    "AudioLoadError",
    "AudioLoader",
    "AudioPipeline",
    "EnergyFallbackAligner",
    "FasterWhisperASR",
    "LoadedAudio",
    "ProgressCallback",
    "ScriptAligner",
    "SeparationResult",
    "SeparatorBackend",
    "VocalSeparator",
    "align_script_to_asr",
    "analyze_music_structure",
    "apply_asymmetric_envelope",
    "compute_file_sha256",
    "compute_num_frames",
    "detect_has_accompaniment",
    "extract_vocal_features",
    "extract_waveform_peaks",
    "load_wav_mono",
    "load_wav_stereo_or_mono",
    "parse_inline_tags",
    "separate_spectral_center",
    "tokenize_script",
    "word_to_phonemes",
    "words_to_phoneme_segments",
]
