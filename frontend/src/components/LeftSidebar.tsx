import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  Bot,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  FileAudio,
  FileDown,
  Loader2,
  Mic,
  Music,
  Sparkles,
  Upload,
  Wand2,
} from 'lucide-react';
import { INLINE_QUICK_TAGS } from '../constants/labels';
import type {
  AudioMode,
  HardwareProfile,
  JobProgress,
  ProjectState,
  SystemCapabilities,
} from '../types/api';

const DIRECTOR_INSTRUCTION_CHIPS: Array<{ label: string; text: string }> = [
  {
    label: '真人克制自然',
    text: '整体动作克制自然、像真人坐着面捕翻唱，多留动静对比，少夸张甩头与机械摇摆。',
  },
  {
    label: '元气俏皮灵动',
    text: '元气少女感、活泼俏皮，副歌多轻快点拍与笑眼互动，间奏保持灵动眼神交流。',
  },
  {
    label: '高冷御姐少笑',
    text: '高冷酷飒御姐人设，表情克制少大笑，多沉稳侧颜凝视与低频微律动。',
  },
  {
    label: '抒情多闭眼沉浸',
    text: '温柔深情叙事感，高音与长音处多柔缓闭眼沉浸，呼吸与眼神细腻缓慢。',
  },
];

interface LeftSidebarProps {
  project: ProjectState | null;
  scriptText: string;
  onChangeScriptText: (val: string) => void;
  onImportRecognizedScript: (text: string) => void;
  directorInstruction: string;
  onChangeDirectorInstruction: (val: string) => void;
  mode: AudioMode;
  onChangeMode: (mode: AudioMode) => void;
  separateVocals: boolean;
  onChangeSeparateVocals: (val: boolean) => void;
  onUploadAudio: (file: File) => Promise<void>;
  uploading: boolean;
  onAnalyze: () => Promise<void>;
  activeJob: JobProgress | null;
  onDirect: (mode: 'local' | 'llm') => Promise<void>;
  directing: 'local' | 'llm' | null;
  llmReady: boolean;
  systemCapabilities: SystemCapabilities | null;
  hardwareProfile: HardwareProfile | null;
}

export const LeftSidebar: React.FC<LeftSidebarProps> = ({
  project,
  scriptText,
  onChangeScriptText,
  onImportRecognizedScript,
  directorInstruction,
  onChangeDirectorInstruction,
  mode,
  onChangeMode,
  separateVocals,
  onChangeSeparateVocals,
  onUploadAudio,
  uploading,
  onAnalyze,
  activeJob,
  onDirect,
  directing,
  llmReady,
  systemCapabilities,
  hardwareProfile,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [scriptExpanded, setScriptExpanded] = useState(false);

  // 切换工程时：无手写台本默认折叠（纯音频优先），有手写台本自动展开
  useEffect(() => {
    setScriptExpanded(Boolean(project?.meta.script_text?.trim()));
  }, [project?.meta.project_id]);

  const handleFiles = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    void onUploadAudio(files[0]);
  };

  const insertTag = (tag: string) => {
    setScriptExpanded(true);
    const el = textareaRef.current;
    if (!el) {
      onChangeScriptText(`${scriptText}${tag}`);
      return;
    }
    const start = el.selectionStart ?? scriptText.length;
    const end = el.selectionEnd ?? scriptText.length;
    const next = scriptText.slice(0, start) + tag + scriptText.slice(end);
    onChangeScriptText(next);
    window.requestAnimationFrame(() => {
      el.focus();
      const pos = start + tag.length;
      el.setSelectionRange(pos, pos);
    });
  };

  const isAnalyzing =
    activeJob?.status === 'pending' || activeJob?.status === 'running';
  const hasManualScript = scriptText.trim().length > 0;
  const recognizedWords = project?.analysis?.words ?? [];
  const recognizedText =
    project?.analysis?.cleaned_script?.trim() ||
    recognizedWords.map((w) => w.text).join('');
  const showAsrBanner =
    !hasManualScript &&
    Boolean(project?.has_analysis) &&
    (recognizedWords.length > 0 || recognizedText.length > 0);

  return (
    <aside className="flex w-[296px] shrink-0 flex-col border-r border-studio-border bg-studio-panel overflow-y-auto">
      {/* 标题栏 */}
      <div className="flex items-center justify-between border-b border-studio-border px-3.5 py-2.5">
        <span className="text-xs font-semibold tracking-wide text-slate-200">
          音频导入与导演工作流
        </span>
        {project?.analysis && (
          <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[10px] text-emerald-300 border border-emerald-500/30">
            {project.analysis.duration.toFixed(1)}s · 60fps
          </span>
        )}
      </div>

      {!project ? (
        <div className="flex flex-1 flex-col items-center justify-center p-6 text-center text-xs text-studio-muted">
          <FileAudio className="mb-2 h-8 w-8 opacity-40" />
          <p>请先在顶部栏新建或选择一个导演工程</p>
        </div>
      ) : (
        <div className="flex flex-1 flex-col gap-3.5 p-3.5">
          {/* 1. 音频拖拽上传区 */}
          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <span className="text-[11px] font-medium text-slate-300">
                1. 音频素材（WAV / MP3 / FLAC / M4A）
              </span>
            </div>
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragOver(false);
                handleFiles(e.dataTransfer.files);
              }}
              onClick={() => fileInputRef.current?.click()}
              className={`group cursor-pointer rounded-lg border border-dashed p-3 text-center transition ${
                dragOver
                  ? 'border-sky-400 bg-sky-500/15'
                  : project.meta.audio_filename
                    ? 'border-emerald-500/40 bg-emerald-500/5 hover:border-emerald-400/70'
                    : 'border-studio-border bg-[#0c1019] hover:border-sky-400/60'
              }`}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept=".wav,.mp3,.flac,.m4a,.ogg,.aac,audio/*"
                className="hidden"
                onChange={(e) => handleFiles(e.target.files)}
              />
              {uploading ? (
                <div className="flex items-center justify-center gap-2 py-2 text-xs text-sky-300">
                  <Loader2 className="h-4 w-4 animate-spin" />
                  <span>正在上传音频...</span>
                </div>
              ) : project.meta.audio_filename ? (
                <div className="flex items-center gap-2.5 text-left">
                  <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md bg-emerald-500/15 text-emerald-300">
                    <FileAudio className="h-4 w-4" />
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-xs font-medium text-slate-100">
                      {project.meta.audio_filename}
                    </div>
                    <div className="text-[10px] text-studio-muted">
                      点击或拖拽可替换音频 · 无需台本即可直接分析
                    </div>
                  </div>
                </div>
              ) : (
                <div className="py-2">
                  <Upload className="mx-auto mb-1.5 h-5 w-5 text-slate-400 group-hover:text-sky-300 transition" />
                  <div className="text-xs text-slate-300">拖拽音频到此处，或点击上传</div>
                  <div className="mt-0.5 text-[10px] text-studio-muted">
                    纯音频直驱 · 支持干声或带伴奏完整歌曲
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* 2. 演说/唱歌模式 + 人声分离开关 */}
          <div className="space-y-2.5 rounded-lg border border-studio-border bg-[#0d121c] p-2.5">
            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                onClick={() => onChangeMode('speech')}
                className={`flex items-center justify-center gap-1.5 rounded-md py-1.5 text-xs font-medium transition ${
                  mode === 'speech'
                    ? 'bg-sky-500/20 text-sky-200 border border-sky-400/50'
                    : 'bg-studio-elevated text-slate-400 border border-transparent hover:text-slate-200'
                }`}
              >
                <Mic className="h-3.5 w-3.5" />
                <span>演说 / 杂谈</span>
              </button>
              <button
                type="button"
                onClick={() => onChangeMode('singing')}
                className={`flex items-center justify-center gap-1.5 rounded-md py-1.5 text-xs font-medium transition ${
                  mode === 'singing'
                    ? 'bg-fuchsia-500/20 text-fuchsia-200 border border-fuchsia-400/50'
                    : 'bg-studio-elevated text-slate-400 border border-transparent hover:text-slate-200'
                }`}
              >
                <Music className="h-3.5 w-3.5" />
                <span>唱歌 / 翻唱</span>
              </button>
            </div>

            <label className="flex cursor-pointer items-center justify-between gap-2 pt-1 text-xs">
              <div>
                <div className="text-slate-200 font-medium">人声 / 伴奏自动分离</div>
                <div className="text-[10px] text-studio-muted">
                  输入纯干声可关闭以秒速直通分析
                </div>
              </div>
              <input
                type="checkbox"
                checked={separateVocals}
                onChange={(e) => onChangeSeparateVocals(e.target.checked)}
                className="h-4 w-4 accent-sky-500 rounded cursor-pointer"
              />
            </label>
          </div>

          {/* 本地硬件能力档位与多级兜底状态徽标 */}
          {(hardwareProfile || systemCapabilities) && (
            <div className="flex flex-wrap items-center gap-1.5">
              {hardwareProfile ? (
                <span
                  className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-medium max-w-full ${
                    hardwareProfile.tier === 'gpu_high'
                      ? 'border-emerald-500/45 bg-emerald-500/12 text-emerald-200'
                      : hardwareProfile.tier === 'gpu_mid'
                        ? 'border-cyan-500/45 bg-cyan-500/12 text-cyan-200'
                        : hardwareProfile.tier === 'cpu_strong'
                          ? 'border-sky-500/45 bg-sky-500/12 text-sky-200'
                          : 'border-amber-500/40 bg-amber-500/10 text-amber-200'
                  }`}
                  title={[
                    `硬件档位：${hardwareProfile.tier_label} (${hardwareProfile.tier})`,
                    hardwareProfile.has_cuda && hardwareProfile.gpu_name
                      ? `显卡：${hardwareProfile.gpu_name}${(hardwareProfile.gpu_vram_gb ?? 0) > 0 ? ` (${(hardwareProfile.gpu_vram_gb ?? 0).toFixed(1)} GB)` : ''}`
                      : '显卡：无 CUDA（纯 CPU 模式）',
                    `CPU / 内存：${hardwareProfile.cpu_cores} 核 / ${(hardwareProfile.ram_gb ?? 0).toFixed(1)} GB`,
                    `推荐 ASR：${hardwareProfile.recommended_whisper_model} (${hardwareProfile.recommended_whisper_device})`,
                    `推荐人声分离：${hardwareProfile.recommended_separator_backend}`,
                    `多级兜底链：${hardwareProfile.fallback_chain_summary}`,
                  ].join('\n')}
                >
                  <Cpu className="h-2.5 w-2.5 shrink-0" />
                  <span className="truncate">
                    {hardwareProfile.has_cuda && hardwareProfile.gpu_name
                      ? `${hardwareProfile.gpu_name.replace(/^NVIDIA\s+GeForce\s+/i, '')} · ${hardwareProfile.tier_label}`
                      : hardwareProfile.tier_label}
                  </span>
                </span>
              ) : systemCapabilities ? (
                <span
                  className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-medium ${
                    systemCapabilities.asr_available && systemCapabilities.cuda_available
                      ? 'border-emerald-500/40 bg-emerald-500/12 text-emerald-300'
                      : systemCapabilities.asr_available
                        ? 'border-sky-500/40 bg-sky-500/12 text-sky-300'
                        : 'border-studio-border bg-studio-elevated/60 text-slate-400'
                  }`}
                  title="本地 faster-whisper 自动听写与音素对齐能力"
                >
                  <Cpu className="h-2.5 w-2.5 shrink-0" />
                  <span>
                    {systemCapabilities.asr_available && systemCapabilities.cuda_available
                      ? 'GPU ASR 就绪'
                      : systemCapabilities.asr_available
                        ? 'CPU ASR 就绪'
                        : '纯声学回退'}
                  </span>
                </span>
              ) : null}

              {systemCapabilities && (
                <span
                  className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-medium ${
                    hardwareProfile?.recommended_separator_backend === 'demucs' ||
                    (!hardwareProfile && systemCapabilities.demucs_available)
                      ? 'border-fuchsia-500/40 bg-fuchsia-500/12 text-fuchsia-300'
                      : 'border-studio-border bg-studio-elevated/60 text-slate-300'
                  }`}
                  title={
                    hardwareProfile
                      ? `人声分离策略：${hardwareProfile.recommended_separator_backend}（${hardwareProfile.fallback_chain_summary}）`
                      : '本地 Demucs 人声/伴奏分离能力'
                  }
                >
                  <Music className="h-2.5 w-2.5 shrink-0" />
                  <span>
                    {hardwareProfile
                      ? hardwareProfile.recommended_separator_backend === 'demucs'
                        ? `Demucs (${hardwareProfile.separator_device?.toUpperCase() || 'AUTO'})`
                        : '轻量频谱分离'
                      : systemCapabilities.demucs_available
                        ? 'Demucs 就绪'
                        : '频谱分离'}
                  </span>
                </span>
              )}
            </div>
          )}

          {/* 3. 核心一键分析与导演编排按钮（纯音频优先置前） */}
          <div className="space-y-2">
            <button
              type="button"
              disabled={!project.meta.audio_filename || isAnalyzing}
              onClick={() => void onAnalyze()}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-gradient-to-r from-sky-500 to-cyan-400 py-2.5 text-xs font-semibold text-slate-950 shadow-md shadow-sky-500/20 hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-45 transition"
            >
              {isAnalyzing ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  <span>分析处理中 ({Math.round((activeJob?.progress ?? 0) * 100)}%)</span>
                </>
              ) : (
                <>
                  <Activity className="h-4 w-4" />
                  <span>{hasManualScript ? '分析音频与对齐台本' : '一键分析音频'}</span>
                </>
              )}
            </button>

            {/* 实时步骤进度条 */}
            {activeJob &&
              (isAnalyzing || activeJob.status === 'failed' || activeJob.status === 'completed') && (
                <div className="rounded-lg border border-studio-border bg-[#0c1019] p-2.5 text-[11px]">
                  <div className="flex items-center justify-between mb-1">
                    <span
                      className={`font-medium ${
                        activeJob.status === 'failed'
                          ? 'text-rose-300'
                          : activeJob.status === 'completed'
                            ? 'text-emerald-300'
                            : 'text-sky-300'
                      }`}
                    >
                      {activeJob.status === 'failed'
                        ? '分析失败'
                        : activeJob.status === 'completed'
                          ? '分析完成'
                          : `阶段：${activeJob.stage}`}
                    </span>
                    <span className="font-mono text-[10px] text-studio-muted">
                      {Math.round(activeJob.progress * 100)}%
                    </span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      className={`h-full rounded-full transition-all duration-200 ${
                        activeJob.status === 'failed'
                          ? 'bg-rose-500'
                          : activeJob.status === 'completed'
                            ? 'bg-emerald-400'
                            : 'bg-sky-400'
                      }`}
                      style={{ width: `${Math.max(4, Math.round(activeJob.progress * 100))}%` }}
                    />
                  </div>
                  <div className="mt-1 text-[10px] text-slate-400 leading-snug">
                    {activeJob.error || activeJob.message}
                  </div>
                </div>
              )}

            {/* 无手写台本但本地 ASR 自动识别到字词时的状态条与快捷导入 */}
            {showAsrBanner && (
              <div className="rounded-lg border border-emerald-500/35 bg-emerald-500/10 p-2.5 text-[11px] space-y-2">
                <div className="flex items-start gap-1.5 text-emerald-200 leading-snug">
                  <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-400" />
                  <span>
                    本地 ASR 已自动识别 {recognizedWords.length} 词（已自动注入时间轴，可直接用于
                    LLM 智能编排）
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    onImportRecognizedScript(recognizedText);
                    setScriptExpanded(true);
                  }}
                  className="flex w-full items-center justify-center gap-1.5 rounded-md border border-emerald-400/45 bg-emerald-500/15 py-1 text-[11px] font-medium text-emerald-100 hover:bg-emerald-500/25 transition"
                >
                  <FileDown className="h-3 w-3" />
                  <span>导入识别文本到台本</span>
                </button>
              </div>
            )}

            {/* 附加导演提示词（辅助 LLM 智能编排） */}
            <div className="rounded-lg border border-violet-500/30 bg-[#0d111e] p-2.5 space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-medium text-violet-200">
                  附加导演提示词（辅助 LLM 编排）
                </span>
                {directorInstruction.trim() && (
                  <button
                    type="button"
                    onClick={() => onChangeDirectorInstruction('')}
                    className="text-[10px] text-studio-muted hover:text-slate-200"
                  >
                    清空
                  </button>
                )}
              </div>
              <div className="flex flex-wrap gap-1">
                {DIRECTOR_INSTRUCTION_CHIPS.map((chip) => (
                  <button
                    key={chip.label}
                    type="button"
                    onClick={() => {
                      const trimmed = directorInstruction.trim();
                      if (trimmed.includes(chip.text)) return;
                      onChangeDirectorInstruction(trimmed ? `${trimmed} ${chip.text}` : chip.text);
                    }}
                    className="rounded border border-violet-400/35 bg-violet-500/12 px-1.5 py-0.5 text-[10px] text-violet-200 hover:border-violet-400/70 hover:bg-violet-500/20 transition"
                    title={chip.text}
                  >
                    {chip.label}
                  </button>
                ))}
              </div>
              <textarea
                rows={2}
                value={directorInstruction}
                onChange={(e) => onChangeDirectorInstruction(e.target.value)}
                placeholder="输入人设、动作克制度、表情偏好等要求（点击「LLM 智能编排」时自动生效）..."
                className="w-full resize-none rounded-md border border-studio-border bg-[#090d15] px-2 py-1.5 text-[11px] leading-snug text-slate-100 placeholder:text-slate-600 focus:border-violet-400 focus:outline-none"
              />
            </div>

            {/* 双模式导演编排 */}
            <div className="grid grid-cols-2 gap-2 pt-0.5">
              <button
                type="button"
                disabled={!project.has_analysis || directing !== null}
                onClick={() => void onDirect('local')}
                className="flex items-center justify-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/15 py-2 text-xs font-medium text-emerald-200 hover:bg-emerald-500/25 disabled:cursor-not-allowed disabled:opacity-40 transition"
                title="零外网依赖，融合声学结构与识别内容秒级编排剧本"
              >
                {directing === 'local' ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Wand2 className="h-3.5 w-3.5" />
                )}
                <span>本地导演编排</span>
              </button>

              <button
                type="button"
                disabled={!project.has_analysis || directing !== null}
                onClick={() => void onDirect('llm')}
                className="flex items-center justify-center gap-1.5 rounded-lg border border-violet-500/45 bg-violet-500/15 py-2 text-xs font-medium text-violet-200 hover:bg-violet-500/25 disabled:cursor-not-allowed disabled:opacity-40 transition"
                title={
                  llmReady
                    ? '调用 OpenAI 兼容 LLM 结合模型表情目录生成导演剧本'
                    : '未配置 LLM Key 时将自动安全回退至本地基线导演'
                }
              >
                {directing === 'llm' ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Bot className="h-3.5 w-3.5" />
                )}
                <span>LLM 智能编排</span>
              </button>
            </div>

            {project.script && (
              <div className="flex items-center gap-1.5 rounded-md bg-studio-elevated/70 px-2.5 py-1.5 text-[10px] text-slate-300">
                <Sparkles className="h-3 w-3 shrink-0 text-amber-300" />
                <span className="truncate">{project.script.summary || '已就绪 60fps 表演剧本'}</span>
              </div>
            )}
          </div>

          {/* 4. 可选折叠区：台本 / 歌词与表演标记（默认折叠，留空由本地 ASR 自动识别） */}
          <div className="rounded-lg border border-studio-border bg-[#0c1019] overflow-hidden">
            <button
              type="button"
              onClick={() => setScriptExpanded((v) => !v)}
              className="flex w-full items-center justify-between gap-2 px-3 py-2.5 text-left hover:bg-studio-elevated/50 transition"
            >
              <div className="flex items-center gap-1.5 min-w-0">
                {scriptExpanded ? (
                  <ChevronDown className="h-3.5 w-3.5 shrink-0 text-sky-300" />
                ) : (
                  <ChevronRight className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                )}
                <span className="text-[11px] font-medium text-slate-200 leading-tight">
                  台本 / 歌词（可选 · 留空由本地 ASR 自动识别）
                </span>
              </div>
              {hasManualScript && (
                <span className="shrink-0 rounded bg-sky-500/15 px-1.5 py-0.5 font-mono text-[10px] text-sky-300">
                  {scriptText.length}字
                </span>
              )}
            </button>

            {scriptExpanded && (
              <div className="border-t border-studio-border p-2.5 space-y-2">
                {/* 快捷标签按钮 */}
                <div className="flex flex-wrap gap-1">
                  {INLINE_QUICK_TAGS.map((item) => (
                    <button
                      key={item.tag}
                      type="button"
                      onClick={() => insertTag(item.tag)}
                      className="rounded border border-studio-border bg-studio-elevated px-1.5 py-0.5 text-[10px] text-sky-300 hover:border-sky-400/60 hover:bg-sky-500/15 transition"
                      title={`在光标处插入 ${item.tag}`}
                    >
                      {item.tag}
                    </button>
                  ))}
                </div>

                <textarea
                  ref={textareaRef}
                  value={scriptText}
                  onChange={(e) => onChangeScriptText(e.target.value)}
                  placeholder={
                    mode === 'singing'
                      ? '留空将由本地 ASR 自动识别歌词；如需手动精修可粘贴歌词并穿插 [深情]、[闭眼]、[微笑] 等标签...'
                      : '留空将由本地 ASR 自动听写；如需定向表演可输入台本并穿插 [微笑]、[点头] 等标签...'
                  }
                  className="min-h-[120px] w-full resize-y rounded-lg border border-studio-border bg-[#090d15] p-2.5 text-xs leading-relaxed text-slate-100 placeholder:text-slate-600 focus:border-sky-400 focus:outline-none"
                />
              </div>
            )}
          </div>
        </div>
      )}
    </aside>
  );
};
