import React, { useRef, useState } from 'react';
import {
  Activity,
  Bot,
  FileAudio,
  Loader2,
  Mic,
  Music,
  Sparkles,
  Upload,
  Wand2,
} from 'lucide-react';
import { INLINE_QUICK_TAGS } from '../constants/labels';
import type { AudioMode, JobProgress, ProjectState } from '../types/api';

interface LeftSidebarProps {
  project: ProjectState | null;
  scriptText: string;
  onChangeScriptText: (val: string) => void;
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
}

export const LeftSidebar: React.FC<LeftSidebarProps> = ({
  project,
  scriptText,
  onChangeScriptText,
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
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const [dragOver, setDragOver] = useState(false);

  const handleFiles = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    void onUploadAudio(files[0]);
  };

  const insertTag = (tag: string) => {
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

  return (
    <aside className="flex w-[296px] shrink-0 flex-col border-r border-studio-border bg-studio-panel overflow-y-auto">
      {/* 标题栏 */}
      <div className="flex items-center justify-between border-b border-studio-border px-3.5 py-2.5">
        <span className="text-xs font-semibold tracking-wide text-slate-200">
          素材导入与导演工作流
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
                      点击或拖拽可替换音频文件
                    </div>
                  </div>
                </div>
              ) : (
                <div className="py-2">
                  <Upload className="mx-auto mb-1.5 h-5 w-5 text-slate-400 group-hover:text-sky-300 transition" />
                  <div className="text-xs text-slate-300">拖拽音频到此处，或点击上传</div>
                  <div className="mt-0.5 text-[10px] text-studio-muted">
                    支持人声干声或带伴奏完整歌曲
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

          {/* 3. 台本 / 歌词编辑器 + 内联情绪标签快捷栏 */}
          <div className="flex flex-1 flex-col min-h-[190px]">
            <div className="mb-1.5 flex items-center justify-between">
              <span className="text-[11px] font-medium text-slate-300">
                2. 台本 / 歌词与表演标记
              </span>
              <span className="text-[10px] text-studio-muted">
                {scriptText.length} 字
              </span>
            </div>

            {/* 快捷标签按钮 */}
            <div className="mb-1.5 flex flex-wrap gap-1">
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
                  ? '输入歌词，可穿插 [深情]、[闭眼]、[微笑] 等标签引导情绪与表演...'
                  : '输入演讲/杂谈台本，例如：[微笑]大家好，[点头]今天来聊一个超有趣的话题！'
              }
              className="flex-1 min-h-[130px] w-full resize-none rounded-lg border border-studio-border bg-[#0b0f17] p-2.5 text-xs leading-relaxed text-slate-100 placeholder:text-slate-600 focus:border-sky-400 focus:outline-none"
            />
          </div>

          {/* 4. 分析与导演编排按钮 */}
          <div className="space-y-2 pt-1">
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
                  <span>分析音频与对齐台本</span>
                </>
              )}
            </button>

            {/* 实时步骤进度条 */}
            {activeJob && (isAnalyzing || activeJob.status === 'failed' || activeJob.status === 'completed') && (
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

            {/* 双模式导演编排 */}
            <div className="grid grid-cols-2 gap-2 pt-0.5">
              <button
                type="button"
                disabled={!project.has_analysis || directing !== null}
                onClick={() => void onDirect('local')}
                className="flex items-center justify-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/15 py-2 text-xs font-medium text-emerald-200 hover:bg-emerald-500/25 disabled:cursor-not-allowed disabled:opacity-40 transition"
                title="零外网依赖，融合台本标签与声学结构秒级编排剧本"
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
        </div>
      )}
    </aside>
  );
};
