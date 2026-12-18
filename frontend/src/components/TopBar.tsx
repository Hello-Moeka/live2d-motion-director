import React, { useRef, useState } from 'react';
import {
  AlertCircle,
  Check,
  Circle,
  Cpu,
  Download,
  FolderPlus,
  Loader2,
  Pause,
  Play,
  Radio,
  Repeat,
  SlidersHorizontal,
  Sparkles,
  Square,
  Trash2,
  Upload,
  Volume1,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { formatTimecode } from '../constants/labels';
import type {
  AudioMode,
  PlaybackState,
  ProjectMeta,
  PublicConfig,
  VTSConnectionStatus,
} from '../types/api';

interface TopBarProps {
  projects: ProjectMeta[];
  activeProjectId: string | null;
  onSelectProject: (projectId: string) => void;
  onCreateProject: (name: string, mode: AudioMode) => Promise<void>;
  onDeleteProject: (projectId: string) => Promise<void>;
  saveStatus: 'idle' | 'saving' | 'saved' | 'error';
  vtsStatus: VTSConnectionStatus;
  onOpenVtsDrawer: () => void;
  config: PublicConfig | null;
  onOpenLlmModal: () => void;
  playback: PlaybackState;
  canPlay: boolean;
  onPlay: () => void;
  onPause: () => void;
  onStop: () => void;
  onToggleLoop: () => void;
  onToggleRecordingMode: () => void;
  onChangeAvOffset: (offsetMs: number) => void;
  volume: number;
  muted: boolean;
  onChangeVolume: (volume: number) => void;
  onToggleMute: () => void;
  onExportBundle: () => Promise<void>;
  onImportBundle: (file: File) => Promise<void>;
}

export const TopBar: React.FC<TopBarProps> = ({
  projects,
  activeProjectId,
  onSelectProject,
  onCreateProject,
  onDeleteProject,
  saveStatus,
  vtsStatus,
  onOpenVtsDrawer,
  config,
  onOpenLlmModal,
  playback,
  canPlay,
  onPlay,
  onPause,
  onStop,
  onToggleLoop,
  onToggleRecordingMode,
  onChangeAvOffset,
  volume,
  muted,
  onChangeVolume,
  onToggleMute,
  onExportBundle,
  onImportBundle,
}) => {
  const [showNewModal, setShowNewModal] = useState(false);
  const [newName, setNewName] = useState('');
  const [newMode, setNewMode] = useState<AudioMode>('speech');
  const [creating, setCreating] = useState(false);
  const importInputRef = useRef<HTMLInputElement | null>(null);

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newName.trim()) return;
    setCreating(true);
    try {
      await onCreateProject(newName.trim(), newMode);
      setNewName('');
      setShowNewModal(false);
    } finally {
      setCreating(false);
    }
  };

  const isPlaying = playback.state === 'playing' || playback.state === 'countdown';

  return (
    <>
      <header className="flex h-14 shrink-0 items-center justify-between gap-2 border-b border-studio-border bg-[#0d111a] px-3 select-none min-w-0 overflow-x-auto no-scrollbar">
        {/* 左侧：品牌与工程管理 */}
        <div className="flex shrink-0 items-center gap-2">
          <div className="flex shrink-0 items-center gap-2 pr-2 border-r border-studio-border">
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-gradient-to-br from-sky-500/30 to-fuchsia-500/30 border border-sky-400/40 shadow-inner">
              <Sparkles className="h-4 w-4 text-sky-300" />
            </div>
            <div className="hidden 2xl:block leading-tight whitespace-nowrap shrink-0">
              <div className="text-xs font-semibold tracking-wide text-slate-100 whitespace-nowrap">
                Live2D Motion Director
              </div>
              <div className="text-[10px] text-studio-muted whitespace-nowrap">
                仿生面捕导演工作台
              </div>
            </div>
          </div>

          <div className="flex shrink-0 items-center gap-1.5">
            <select
              value={activeProjectId ?? ''}
              onChange={(e) => e.target.value && onSelectProject(e.target.value)}
              className="h-8 w-36 xl:w-44 shrink-0 truncate rounded-md border border-studio-border bg-studio-elevated px-2 text-xs text-slate-100 focus:border-sky-400 focus:outline-none"
              title="切换当前工程"
            >
              {projects.length === 0 ? (
                <option value="">暂无工程（请新建）</option>
              ) : (
                projects.map((p) => (
                  <option key={p.project_id} value={p.project_id}>
                    {p.name} ({p.mode === 'singing' ? '唱歌' : '演说'})
                  </option>
                ))
              )}
            </select>

            <button
              type="button"
              onClick={() => setShowNewModal(true)}
              className="flex h-8 shrink-0 items-center gap-1 rounded-md border border-sky-500/40 bg-sky-500/15 px-2 text-xs font-medium text-sky-200 hover:bg-sky-500/25 whitespace-nowrap transition"
              title="新建导演工程"
            >
              <FolderPlus className="h-3.5 w-3.5 shrink-0" />
              <span className="hidden sm:inline whitespace-nowrap">新建</span>
            </button>

            {activeProjectId && (
              <button
                type="button"
                onClick={() => {
                  if (window.confirm('确定删除当前工程及其全部缓存文件吗？')) {
                    void onDeleteProject(activeProjectId);
                  }
                }}
                className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md border border-studio-border bg-studio-elevated text-slate-400 hover:border-rose-500/50 hover:text-rose-300 transition"
                title="删除当前工程"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            )}

            {activeProjectId && saveStatus !== 'idle' && (
              <span
                className={`hidden xl:inline-flex shrink-0 items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-medium whitespace-nowrap transition ${
                  saveStatus === 'saving'
                    ? 'border-sky-400/40 bg-sky-500/15 text-sky-200'
                    : saveStatus === 'error'
                      ? 'border-rose-500/50 bg-rose-500/15 text-rose-200'
                      : 'border-emerald-500/35 bg-emerald-500/12 text-emerald-200'
                }`}
                title="所有表情、热键、情绪、动作与参数改动都会自动写入本地工程文件"
              >
                {saveStatus === 'saving' ? (
                  <>
                    <Loader2 className="h-2.5 w-2.5 shrink-0 animate-spin" />
                    <span className="whitespace-nowrap">保存中…</span>
                  </>
                ) : saveStatus === 'error' ? (
                  <>
                    <AlertCircle className="h-2.5 w-2.5 shrink-0" />
                    <span className="whitespace-nowrap">保存失败</span>
                  </>
                ) : (
                  <>
                    <Check className="h-2.5 w-2.5 shrink-0" />
                    <span className="whitespace-nowrap">已自动保存</span>
                  </>
                )}
              </span>
            )}
          </div>
        </div>

        {/* 中央：音画同步播放与录制核心工具栏 */}
        <div className="flex shrink-0 items-center gap-1.5 rounded-lg border border-studio-border bg-studio-panel px-2 py-1">
          <button
            type="button"
            disabled={!canPlay}
            onClick={(e) => {
              e.currentTarget.blur();
              if (isPlaying) onPause();
              else onPlay();
            }}
            className={`flex h-7 shrink-0 items-center gap-1.5 rounded-md px-2.5 text-xs font-semibold whitespace-nowrap transition ${
              !canPlay
                ? 'cursor-not-allowed bg-slate-800 text-slate-500'
                : playback.recording_mode
                  ? 'bg-rose-500 text-white hover:bg-rose-400 shadow-sm shadow-rose-500/30'
                  : 'bg-sky-500 text-slate-950 hover:bg-sky-400 shadow-sm shadow-sky-500/25'
            }`}
            title={
              isPlaying
                ? '暂停同步播放 (Space)'
                : playback.recording_mode
                  ? '3秒倒计时后录制推流 (Space)'
                  : '开始同步预览播放 (Space)'
            }
          >
            {isPlaying ? (
              <>
                <Pause className="h-3.5 w-3.5 shrink-0 fill-current" />
                <span className="whitespace-nowrap">暂停</span>
              </>
            ) : (
              <>
                <Play className="h-3.5 w-3.5 shrink-0 fill-current" />
                <span className="whitespace-nowrap">
                  {playback.recording_mode ? '倒计时录制' : '同步播放'}
                </span>
              </>
            )}
          </button>

          <button
            type="button"
            disabled={!canPlay}
            onClick={(e) => {
              e.currentTarget.blur();
              onStop();
            }}
            className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md border border-studio-border bg-studio-elevated text-slate-300 hover:bg-slate-700 disabled:opacity-40 transition"
            title="停止并平滑归位模型姿态"
          >
            <Square className="h-3 w-3 fill-current" />
          </button>

          <div className="mx-0.5 h-4 w-px shrink-0 bg-studio-border" />

          {/* 3s 倒计时录制模式开关 */}
          <button
            type="button"
            onClick={(e) => {
              e.currentTarget.blur();
              onToggleRecordingMode();
            }}
            className={`flex h-7 shrink-0 items-center gap-1 rounded-md border px-2 text-[11px] font-medium whitespace-nowrap transition ${
              playback.recording_mode
                ? 'border-rose-500/60 bg-rose-500/20 text-rose-200'
                : 'border-studio-border bg-studio-elevated text-slate-400 hover:text-slate-200'
            }`}
            title="开启后点击播放将执行 3 秒预备拍倒计时并平滑过渡至首帧，方便 OBS 录屏"
          >
            <Circle
              className={`h-2.5 w-2.5 shrink-0 ${playback.recording_mode ? 'fill-rose-400 text-rose-400 animate-pulse' : ''}`}
            />
            <span className="whitespace-nowrap">3s 录制</span>
          </button>

          {/* 区间循环开关 */}
          <button
            type="button"
            onClick={(e) => {
              e.currentTarget.blur();
              onToggleLoop();
            }}
            className={`flex h-7 shrink-0 items-center gap-1 rounded-md border px-2 text-[11px] font-medium whitespace-nowrap transition ${
              playback.is_looping
                ? 'border-amber-400/60 bg-amber-400/15 text-amber-200'
                : 'border-studio-border bg-studio-elevated text-slate-400 hover:text-slate-200'
            }`}
            title="区间循环试看"
          >
            <Repeat className="h-3 w-3 shrink-0" />
            <span className="whitespace-nowrap">循环</span>
          </button>

          <div className="mx-0.5 h-4 w-px shrink-0 bg-studio-border" />

          {/* 毫秒级 A/V 延迟微调 */}
          <div
            className="flex shrink-0 items-center gap-1 text-[11px] whitespace-nowrap"
            title="A/V 偏移（正值表示 Live2D 动作提前，负值表示动作延后，用于校准 VTS 渲染与 OBS 录屏延迟）"
          >
            <span className="text-studio-muted hidden xl:inline whitespace-nowrap">A/V</span>
            <button
              type="button"
              onClick={() => onChangeAvOffset(Math.max(-500, playback.av_offset_ms - 10))}
              className="h-6 w-5 shrink-0 rounded border border-studio-border bg-studio-elevated text-slate-300 hover:bg-slate-700"
            >
              -
            </button>
            <input
              type="number"
              step={5}
              min={-2000}
              max={2000}
              value={Math.round(playback.av_offset_ms)}
              onChange={(e) => onChangeAvOffset(Number(e.target.value) || 0)}
              className="h-6 w-11 shrink-0 rounded border border-studio-border bg-[#0b0f17] px-1 text-center font-mono text-[11px] text-sky-300 tabular-nums focus:border-sky-400 focus:outline-none"
            />
            <span className="text-[10px] text-studio-muted shrink-0 whitespace-nowrap">ms</span>
            <button
              type="button"
              onClick={() => onChangeAvOffset(Math.min(500, playback.av_offset_ms + 10))}
              className="h-6 w-5 shrink-0 rounded border border-studio-border bg-studio-elevated text-slate-300 hover:bg-slate-700"
            >
              +
            </button>
          </div>

          <div className="mx-0.5 h-4 w-px shrink-0 bg-studio-border" />

          {/* 音量调节与一键静音 */}
          <div
            className="flex shrink-0 items-center gap-1 whitespace-nowrap"
            title="调节播放音量（点击图标一键静音/恢复）"
          >
            <button
              type="button"
              onClick={onToggleMute}
              className={`flex h-6 w-6 shrink-0 items-center justify-center rounded border transition ${
                muted || volume <= 0.001
                  ? 'border-rose-500/40 bg-rose-500/15 text-rose-300'
                  : 'border-studio-border bg-studio-elevated text-slate-300 hover:text-sky-300'
              }`}
              title={muted || volume <= 0.001 ? '取消静音' : '一键静音'}
            >
              {muted || volume <= 0.001 ? (
                <VolumeX className="h-3.5 w-3.5" />
              ) : volume < 0.5 ? (
                <Volume1 className="h-3.5 w-3.5" />
              ) : (
                <Volume2 className="h-3.5 w-3.5" />
              )}
            </button>
            <input
              type="range"
              min={0}
              max={1}
              step={0.02}
              value={muted ? 0 : volume}
              onChange={(e) => onChangeVolume(Number(e.target.value))}
              className="studio-slider w-14 shrink-0"
              aria-label="播放音量"
            />
            <span className="hidden xl:inline w-8 shrink-0 font-mono text-[10px] tabular-nums whitespace-nowrap text-studio-muted text-right">
              {Math.round((muted ? 0 : volume) * 100)}%
            </span>
          </div>

          <div className="mx-0.5 h-4 w-px shrink-0 bg-studio-border" />

          {/* 实时时间码 */}
          <div className="font-mono text-xs tabular-nums whitespace-nowrap shrink-0 text-slate-200 min-w-[96px] text-right">
            <span className="text-sky-300">{formatTimecode(playback.current_time)}</span>
            <span className="text-studio-muted"> / {formatTimecode(playback.duration)}</span>
          </div>
        </div>

        {/* 右侧：配置包导入/导出、LLM 设置与 VTS 连接胶囊 */}
        <div className="flex shrink-0 items-center gap-1.5">
          <input
            ref={importInputRef}
            type="file"
            accept=".json,application/json"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) {
                void onImportBundle(file);
                e.target.value = '';
              }
            }}
          />
          <button
            type="button"
            onClick={() => void onExportBundle()}
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md border border-studio-border bg-studio-elevated text-slate-300 hover:border-sky-400/50 hover:text-sky-200 whitespace-nowrap transition"
            title="导出配置包 JSON（含系统参数、全部模型校准与自定义全局预设，不含 API 密钥）"
            aria-label="导出配置包"
          >
            <Download className="h-3.5 w-3.5 shrink-0" />
          </button>
          <button
            type="button"
            onClick={() => importInputRef.current?.click()}
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md border border-studio-border bg-studio-elevated text-slate-300 hover:border-emerald-400/50 hover:text-emerald-200 whitespace-nowrap transition"
            title="导入配置包 JSON 一键恢复校准档案与自定义全局预设"
            aria-label="导入配置包"
          >
            <Upload className="h-3.5 w-3.5 shrink-0" />
          </button>

          <button
            type="button"
            onClick={onOpenLlmModal}
            className={`flex h-8 shrink-0 items-center gap-1.5 rounded-full border px-2.5 text-xs whitespace-nowrap transition ${
              config?.llm_enabled && config?.llm_api_key_configured
                ? 'border-violet-400/50 bg-violet-500/15 text-violet-200 hover:bg-violet-500/25'
                : 'border-studio-border bg-studio-elevated text-slate-300 hover:border-slate-500'
            }`}
            title="配置 OpenAI 兼容 LLM 导演"
          >
            <Cpu className="h-3.5 w-3.5 shrink-0" />
            <span className="hidden lg:inline whitespace-nowrap">
              {config?.llm_enabled && config?.llm_api_key_configured ? 'LLM 已就绪' : 'LLM 设置'}
            </span>
          </button>

          <button
            type="button"
            onClick={onOpenVtsDrawer}
            className={`flex h-8 shrink-0 items-center gap-1.5 rounded-full border px-2.5 text-xs font-medium whitespace-nowrap transition ${
              vtsStatus.connected
                ? 'border-emerald-400/50 bg-emerald-500/15 text-emerald-200 hover:bg-emerald-500/25'
                : 'border-studio-border bg-studio-elevated text-slate-300 hover:border-sky-400/50'
            }`}
            title="打开 VTube Studio 双模式驱动与绑定向导"
          >
            <span
              className={`h-2 w-2 shrink-0 rounded-full ${
                vtsStatus.connected
                  ? 'bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.85)] animate-pulse'
                  : 'bg-slate-500'
              }`}
            />
            <Radio className="h-3.5 w-3.5 shrink-0" />
            <span className="max-w-[96px] truncate whitespace-nowrap">
              {vtsStatus.connected
                ? vtsStatus.model_info?.model_name || 'VTS 已连接'
                : '连接 VTS'}
            </span>
            <span
              className={`shrink-0 whitespace-nowrap rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                vtsStatus.driver_mode === 'enhanced'
                  ? 'bg-fuchsia-500/25 text-fuchsia-200 border border-fuchsia-400/30'
                  : 'bg-slate-700/80 text-slate-300'
              }`}
            >
              {vtsStatus.driver_mode === 'enhanced' ? '九轴增强' : '标准'}
            </span>
            <SlidersHorizontal className="h-3 w-3 shrink-0 opacity-60" />
          </button>
        </div>
      </header>

      {/* 新建工程弹窗 */}
      {showNewModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm">
          <form
            onSubmit={handleCreate}
            className="w-full max-w-md rounded-xl border border-studio-border bg-studio-panel p-5 shadow-2xl"
          >
            <h2 className="text-sm font-semibold text-slate-100">新建 Live2D 导演工程</h2>
            <p className="mt-1 text-xs text-studio-muted">
              为一段翻唱或演说音频创建独立工程，自动缓存声学特征、剧本与 60fps 仿生轨迹。
            </p>

            <div className="mt-4 space-y-3">
              <div>
                <label className="block text-xs text-slate-300 mb-1">工程名称</label>
                <input
                  type="text"
                  required
                  autoFocus
                  placeholder="例如：星街翻唱片段 / 新年杂谈开场白"
                  value={newName}
                  onChange={(e) => setNewName(e.target.value)}
                  className="w-full rounded-lg border border-studio-border bg-[#0b0f17] px-3 py-2 text-xs text-slate-100 focus:border-sky-400 focus:outline-none"
                />
              </div>

              <div>
                <label className="block text-xs text-slate-300 mb-1">表演场景模式</label>
                <div className="grid grid-cols-2 gap-2">
                  <button
                    type="button"
                    onClick={() => setNewMode('speech')}
                    className={`rounded-lg border px-3 py-2 text-left text-xs transition ${
                      newMode === 'speech'
                        ? 'border-sky-400 bg-sky-500/15 text-sky-100'
                        : 'border-studio-border bg-studio-elevated text-slate-400'
                    }`}
                  >
                    <div className="font-semibold">演说 / 杂谈</div>
                    <div className="text-[10px] opacity-75 mt-0.5">重音点头 · 镜头 VOR 交流</div>
                  </button>
                  <button
                    type="button"
                    onClick={() => setNewMode('singing')}
                    className={`rounded-lg border px-3 py-2 text-left text-xs transition ${
                      newMode === 'singing'
                        ? 'border-fuchsia-400 bg-fuchsia-500/15 text-fuchsia-100'
                        : 'border-studio-border bg-studio-elevated text-slate-400'
                    }`}
                  >
                    <div className="font-semibold">唱歌 / 翻唱</div>
                    <div className="text-[10px] opacity-75 mt-0.5">节拍律动 · 高音仰头闭眼</div>
                  </button>
                </div>
              </div>
            </div>

            <div className="mt-5 flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setShowNewModal(false)}
                className="rounded-lg border border-studio-border px-3.5 py-1.5 text-xs text-slate-300 hover:bg-studio-elevated"
              >
                取消
              </button>
              <button
                type="submit"
                disabled={creating || !newName.trim()}
                className="rounded-lg bg-sky-500 px-4 py-1.5 text-xs font-semibold text-slate-950 hover:bg-sky-400 disabled:opacity-50"
              >
                {creating ? '创建中...' : '创建工程'}
              </button>
            </div>
          </form>
        </div>
      )}
    </>
  );
};
