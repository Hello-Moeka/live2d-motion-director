"""Unified audio analysis pipeline combining loading, separation, features, and alignment."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from live2d_director.audio.aligner import ASRProvider, ScriptAligner
from live2d_director.audio.features import (
    DEFAULT_FPS,
    analyze_music_structure,
    extract_vocal_features,
)
from live2d_director.audio.hardware import HardwareProfile, detect_hardware_profile
from live2d_director.audio.loader import DEFAULT_PEAK_BUCKETS, AudioLoader, load_wav_mono
from live2d_director.audio.separator import SeparatorBackend, VocalSeparator
from live2d_director.config import AppSettings, get_settings
from live2d_director.schemas.audio import (
    AudioAnalysisResult,
    AudioMode,
    BeatGrid,
    MusicSection,
)

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, float, str], None]


class AudioPipeline:
    """End-to-end Phase 2 audio preprocessing, feature extraction, and alignment pipeline."""

    def __init__(
        self,
        *,
        settings: AppSettings | None = None,
        cache_dir: str | Path | None = None,
        fps: int = DEFAULT_FPS,
        peak_buckets: int = DEFAULT_PEAK_BUCKETS,
        separator_backend: SeparatorBackend = "auto",
        asr_provider: ASRProvider | None = None,
        use_asr: bool = True,
        ffmpeg_bin: str = "ffmpeg",
        hardware_profile: HardwareProfile | None = None,
    ) -> None:
        cfg = settings or get_settings()
        resolved_cache = Path(cache_dir) if cache_dir is not None else cfg.cache_dir
        resolved_cache.mkdir(parents=True, exist_ok=True)

        override_tier = getattr(cfg, "performance_profile", "auto")
        self.hardware_profile = hardware_profile or detect_hardware_profile(
            override_tier=override_tier
        )

        whisper_model = (
            self.hardware_profile.recommended_whisper_model
            if cfg.whisper_model_size == "auto"
            else cfg.whisper_model_size
        )
        if cfg.whisper_device == "auto":
            whisper_device = self.hardware_profile.recommended_whisper_device
            whisper_compute = self.hardware_profile.recommended_whisper_compute_type
        else:
            whisper_device = cfg.whisper_device
            whisper_compute = (
                "int8"
                if (
                    whisper_device == "cpu"
                    and cfg.whisper_compute_type in ("auto", "float16", "int8_float16")
                )
                else cfg.whisper_compute_type
            )

        self.fps = fps
        self.loader = AudioLoader(
            cache_root=resolved_cache,
            ffmpeg_bin=ffmpeg_bin,
            peak_buckets=peak_buckets,
        )
        self.separator = VocalSeparator(
            preferred_backend=separator_backend,
            ffmpeg_bin=ffmpeg_bin,
            hardware_profile=self.hardware_profile,
        )
        self.aligner = ScriptAligner(
            asr_provider=asr_provider,
            use_asr=use_asr,
            whisper_model_size=whisper_model,
            whisper_device=whisper_device,
            whisper_compute_type=whisper_compute,
            hardware_profile=self.hardware_profile,
        )

    def analyze(
        self,
        audio_path: str | Path,
        script_text: str = "",
        mode: AudioMode | str = AudioMode.SPEECH,
        separate_vocals: bool | None = False,
        progress_callback: ProgressCallback | None = None,
        *,
        language: str | None = None,
    ) -> AudioAnalysisResult:
        """Run full audio analysis pipeline and return validated AudioAnalysisResult."""
        resolved_mode = mode if isinstance(mode, AudioMode) else AudioMode(mode)

        def _report(stage: str, progress: float, message: str) -> None:
            if progress_callback is not None:
                progress_callback(stage, progress, message)

        # Stage 1: FFmpeg decode, SHA256 cache & waveform peaks
        _report("loading", 0.05, "正在标准化解码音频并生成波形缓存")
        loaded = self.loader.load(audio_path)
        _report("loading", 0.20, "音频标准化与波形缓存完成")

        # Stage 2: Vocal / Accompaniment separation (or dry vocal passthrough)
        _report("separating", 0.25, "正在处理人声/伴奏轨道")
        sep = self.separator.separate(loaded, separate_vocals=separate_vocals)
        _report("separating", 0.45, f"轨道处理完成（backend={sep.backend}）")

        # Stage 3: 60fps dry vocal acoustic features
        _report("features", 0.50, "正在提取 60fps 声学包络、基频与元音特征")
        vocal_samples, vocal_sr = load_wav_mono(sep.vocals_44k_path)
        acoustic = extract_vocal_features(
            vocal_samples,
            vocal_sr,
            duration=loaded.duration,
            fps=self.fps,
        )
        num_frames = acoustic.num_frames or 0

        # Stage 3b: Singing mode accompaniment beat & section analysis
        sections: list[MusicSection] = []
        if resolved_mode == AudioMode.SINGING:
            _report("features", 0.65, "正在分析唱歌模式 BPM、节拍网格与音乐段落")
            music_source_path = sep.accompaniment_44k_path or loaded.wav_44k_path
            music_samples, music_sr = load_wav_mono(music_source_path)
            beat_grid, sections = analyze_music_structure(
                music_samples,
                music_sr,
                duration=loaded.duration,
                vocal_is_speech=acoustic.is_speech,
                fps=self.fps,
            )
        else:
            beat_grid = BeatGrid(
                bpm=0.0,
                beats=[],
                downbeats=[],
                onset_strength=[0.0] * num_frames,
            )

        # Stage 4: Forced script/lyric alignment & multilingual phoneme mapping
        _report("aligning", 0.78, "正在执行台本/歌词强约束对齐与音素映射")
        alignment = self.aligner.align(
            audio_16k_path=sep.vocals_16k_path,
            script_text=script_text,
            duration=loaded.duration,
            acoustic=acoustic,
            language=language,
        )

        result = AudioAnalysisResult(
            audio_sha256=loaded.sha256,
            mode=resolved_mode,
            duration=loaded.duration,
            fps=self.fps,
            sample_rate=loaded.sample_rate,
            vocals_separated=sep.separated,
            vocals_path=str(sep.vocals_44k_path),
            accompaniment_path=str(sep.accompaniment_44k_path)
            if sep.accompaniment_44k_path is not None
            else None,
            waveform=loaded.waveform_peaks,
            acoustic=acoustic,
            beat_grid=beat_grid,
            sections=sections,
            words=alignment.words,
            phonemes=alignment.phonemes,
            inline_tags=alignment.inline_tags,
            cleaned_script=alignment.cleaned_script,
            alignment_method=alignment.alignment_method,
        )
        _report("completed", 1.0, "音频深度分析与台本对齐完成")
        return result
