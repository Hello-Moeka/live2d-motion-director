import React, { useState } from 'react';
import {
  ArrowLeft,
  ArrowRight,
  BookmarkPlus,
  CheckSquare,
  Crosshair,
  Dices,
  Sliders,
  Sparkles,
  Star,
  Trash2,
  Wand2,
  X,
} from 'lucide-react';
import {
  ModelCalibrationPanel,
  type CalibrationBoundaryPreview,
} from './ModelCalibrationPanel';
import {
  EMOTION_META,
  GAZE_LABELS,
  GESTURE_LABELS,
} from '../constants/labels';
import type {
  AudioMode,
  CalibrationPresetListResponse,
  CalibrationStateResponse,
  EmotionLabel,
  GazeTarget,
  GestureIntent,
  ModelCalibration,
  PerformanceScript,
  SelectedTimelineItem,
  StyleControls,
  StylePresetInfo,
  VTSModelCapabilities,
} from '../types/api';

interface RightInspectorProps {
  script: PerformanceScript | null;
  presets: StylePresetInfo[];
  capabilities: VTSModelCapabilities | null;
  selectedItems: SelectedTimelineItem[];
  onClearSelection: () => void;
  onDeleteItems: (items: SelectedTimelineItem[]) => void;
  onShiftSelectedItems: (deltaSec: number) => void;
  onUpdateScript: (next: PerformanceScript, options?: { immediate?: boolean }) => void;
  onStyleChange: (nextStyle: StyleControls, options?: { immediate?: boolean }) => void;
  onApplyPreset: (preset: StylePresetInfo) => void;
  onSaveCustomPreset: (payload: {
    name: string;
    recommended_mode: AudioMode;
    base_preset: string;
    style: StyleControls;
  }) => Promise<void>;
  onDeleteCustomPreset: (presetId: string) => Promise<void>;
  recomputing: boolean;
  lastRecomputeMs: number | null;
  vtsConnected: boolean;
  calibrationState: CalibrationStateResponse | null;
  calibrationPresets: CalibrationPresetListResponse | null;
  onUpdateCalibration: (
    next: ModelCalibration,
    boundaryPreview?: CalibrationBoundaryPreview,
  ) => void;
  onPreviewCalibrationParam: (
    paramId: string,
    value: number,
    extraValues?: Record<string, number>,
  ) => void;
  onResetCalibration: () => Promise<void>;
  onSaveModelPreset: (payload: { name: string; model_name: string }) => Promise<void>;
  onApplyModelPreset: (presetId: string) => Promise<void>;
  onDeleteModelPreset: (presetId: string) => Promise<void>;
}

const STYLE_SLIDERS: Array<{
  key: keyof Pick<
    StyleControls,
    | 'amplitude'
    | 'energy'
    | 'groove'
    | 'blink_rate'
    | 'gaze_activity'
    | 'lipsync_gain'
    | 'smoothing'
    | 'randomness'
  >;
  label: string;
  hint: string;
  min: number;
  max: number;
  step: number;
  format: (v: number) => string;
  highlight?: boolean;
}> = [
  {
    key: 'amplitude',
    label: '九轴幅度',
    hint: '整体头身旋转与空间位移尺度',
    min: 0,
    max: 2,
    step: 0.05,
    format: (v) => `${Math.round(v * 100)}%`,
  },
  {
    key: 'energy',
    label: '活力能量',
    hint: '面部微笑张力与挑眉表现力',
    min: 0,
    max: 1.5,
    step: 0.05,
    format: (v) => `${Math.round(v * 100)}%`,
  },
  {
    key: 'groove',
    label: '节拍律动感',
    hint: '唱歌 8 字/钟摆律动与呼吸起伏',
    min: 0,
    max: 2,
    step: 0.05,
    format: (v) => `${Math.round(v * 100)}%`,
  },
  {
    key: 'blink_rate',
    label: '眨眼频率',
    hint: '对数正态自然眨眼与连眨密度',
    min: 0.2,
    max: 2.5,
    step: 0.05,
    format: (v) => `${v.toFixed(2)}x`,
  },
  {
    key: 'gaze_activity',
    label: '眼神活跃度',
    hint: '微扫视频率与视线转移幅度',
    min: 0,
    max: 2,
    step: 0.05,
    format: (v) => `${Math.round(v * 100)}%`,
  },
  {
    key: 'lipsync_gain',
    label: '口型灵敏度',
    hint: '音素共振峰开合与 VBridger 增益',
    min: 0,
    max: 2,
    step: 0.05,
    format: (v) => `${Math.round(v * 100)}%`,
  },
  {
    key: 'smoothing',
    label: '弹簧平滑度',
    hint: '二阶动力学阻尼柔和程度',
    min: 0,
    max: 1,
    step: 0.02,
    format: (v) => `${Math.round(v * 100)}%`,
  },
  {
    key: 'randomness',
    label: '真人随机感（不确定性）',
    hint: 'OU 基准漂移、微动作习惯、左右非对称与临场起伏',
    min: 0,
    max: 1,
    step: 0.02,
    format: (v) => `${Math.round(v * 100)}%`,
    highlight: true,
  },
];

export const RightInspector: React.FC<RightInspectorProps> = ({
  script,
  presets,
  capabilities,
  selectedItems,
  onClearSelection,
  onDeleteItems,
  onShiftSelectedItems,
  onUpdateScript,
  onStyleChange,
  onApplyPreset,
  onSaveCustomPreset,
  onDeleteCustomPreset,
  recomputing,
  lastRecomputeMs,
  vtsConnected,
  calibrationState,
  calibrationPresets,
  onUpdateCalibration,
  onPreviewCalibrationParam,
  onResetCalibration,
  onSaveModelPreset,
  onApplyModelPreset,
  onDeleteModelPreset,
}) => {
  const [activeTab, setActiveTab] = useState<'style' | 'calibration'>('style');
  const [showSavePreset, setShowSavePreset] = useState(false);
  const [customPresetName, setCustomPresetName] = useState('');
  const [customPresetMode, setCustomPresetMode] = useState<AudioMode>('singing');
  const [savingPreset, setSavingPreset] = useState(false);
  const style = script?.style ?? null;
  const builtinPresets = presets.filter((p) => !p.is_custom);
  const customPresets = presets.filter((p) => p.is_custom);
  const selectedItem = selectedItems.length === 1 ? selectedItems[0] : null;

  const renderMultiSelectBatchCard = () => {
    if (!script || selectedItems.length <= 1) return null;
    const counts = {
      emotion: selectedItems.filter((i) => i.kind === 'emotion').length,
      gesture: selectedItems.filter((i) => i.kind === 'gesture').length,
      gaze: selectedItems.filter((i) => i.kind === 'gaze').length,
      expression: selectedItems.filter((i) => i.kind === 'expression').length,
      hotkey: selectedItems.filter((i) => i.kind === 'hotkey').length,
    };
    const parts: string[] = [];
    if (counts.emotion) parts.push(`情绪 ${counts.emotion}`);
    if (counts.gesture) parts.push(`动作 ${counts.gesture}`);
    if (counts.gaze) parts.push(`视线 ${counts.gaze}`);
    if (counts.expression) parts.push(`表情 ${counts.expression}`);
    if (counts.hotkey) parts.push(`热键 ${counts.hotkey}`);

    return (
      <div className="rounded-xl border border-sky-400/55 bg-[#0c1628] p-3 space-y-2.5 shadow-lg">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 text-xs font-semibold text-sky-200">
            <CheckSquare className="h-3.5 w-3.5 text-sky-400" />
            <span>已多选 {selectedItems.length} 项事件</span>
          </div>
          <button
            type="button"
            onClick={onClearSelection}
            className="flex items-center gap-0.5 rounded px-1.5 py-0.5 text-[10px] text-slate-400 hover:bg-studio-elevated hover:text-slate-100"
            title="取消选择 (Esc)"
          >
            <X className="h-3 w-3" /> Esc
          </button>
        </div>

        <div className="text-[10px] text-sky-300/85">{parts.join(' · ')}</div>

        <div className="grid grid-cols-2 gap-1.5 text-[11px]">
          <button
            type="button"
            onClick={() => onShiftSelectedItems(-0.2)}
            className="flex items-center justify-center gap-1 rounded-md border border-studio-border bg-studio-elevated py-1 text-slate-200 hover:border-sky-400/60 hover:text-sky-200 transition"
          >
            <ArrowLeft className="h-3 w-3" /> 前移 0.2s
          </button>
          <button
            type="button"
            onClick={() => onShiftSelectedItems(0.2)}
            className="flex items-center justify-center gap-1 rounded-md border border-studio-border bg-studio-elevated py-1 text-slate-200 hover:border-sky-400/60 hover:text-sky-200 transition"
          >
            后移 0.2s <ArrowRight className="h-3 w-3" />
          </button>
        </div>

        <div className="grid grid-cols-2 gap-1.5 text-[11px]">
          <button
            type="button"
            onClick={() => onDeleteItems(selectedItems)}
            className="flex items-center justify-center gap-1 rounded-md border border-rose-500/55 bg-rose-500/18 py-1.5 font-semibold text-rose-200 hover:bg-rose-500/30 transition"
          >
            <Trash2 className="h-3.5 w-3.5" /> 批量删除 (Del)
          </button>
          <button
            type="button"
            onClick={onClearSelection}
            className="flex items-center justify-center gap-1 rounded-md border border-studio-border bg-studio-elevated py-1.5 text-slate-300 hover:bg-slate-700 transition"
          >
            取消选择 (Esc)
          </button>
        </div>
      </div>
    );
  };

  const renderEventEditor = () => {
    if (!script || !selectedItem) return null;

    if (selectedItem.kind === 'emotion') {
      const span = script.emotions.find((e) => e.id === selectedItem.id);
      if (!span) return null;
      const update = (patch: Partial<typeof span>, immediate = false) => {
        onUpdateScript(
          {
            ...script,
            source: 'manual',
            emotions: script.emotions.map((item) =>
              item.id === span.id ? { ...item, ...patch } : item,
            ),
          },
          { immediate },
        );
      };
      const remove = () => {
        onUpdateScript(
          {
            ...script,
            source: 'manual',
            emotions: script.emotions.filter((item) => item.id !== span.id),
          },
          { immediate: true },
        );
        onClearSelection();
      };

      return (
        <div className="rounded-xl border border-sky-400/40 bg-[#0d1422] p-3 space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-sky-200">编辑情绪区间</span>
            <button
              type="button"
              onClick={remove}
              className="flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-rose-300 hover:bg-rose-500/15"
            >
              <Trash2 className="h-3 w-3" /> 删除
            </button>
          </div>
          <div className="grid grid-cols-2 gap-2 text-[11px]">
            <label>
              <span className="text-studio-muted">开始 (s)</span>
              <input
                type="number"
                step={0.05}
                min={0}
                max={span.end}
                value={Number(span.start.toFixed(2))}
                onChange={(e) => update({ start: Math.max(0, Number(e.target.value) || 0) })}
                className="mt-0.5 w-full rounded border border-studio-border bg-[#090d15] px-2 py-1 font-mono text-slate-100"
              />
            </label>
            <label>
              <span className="text-studio-muted">结束 (s)</span>
              <input
                type="number"
                step={0.05}
                min={span.start}
                max={script.duration}
                value={Number(span.end.toFixed(2))}
                onChange={(e) =>
                  update({ end: Math.max(span.start + 0.05, Number(e.target.value) || span.end) })
                }
                className="mt-0.5 w-full rounded border border-studio-border bg-[#090d15] px-2 py-1 font-mono text-slate-100"
              />
            </label>
          </div>
          <label className="block text-[11px]">
            <span className="text-studio-muted">情绪类型</span>
            <select
              value={span.emotion}
              onChange={(e) => update({ emotion: e.target.value as EmotionLabel }, true)}
              className="mt-0.5 w-full rounded border border-studio-border bg-[#090d15] px-2 py-1.5 text-slate-100"
            >
              {(Object.keys(EMOTION_META) as EmotionLabel[]).map((key) => (
                <option key={key} value={key}>
                  {EMOTION_META[key].label} ({key})
                </option>
              ))}
            </select>
          </label>
          <label className="block text-[11px]">
            <div className="flex justify-between text-studio-muted">
              <span>情绪强度</span>
              <span className="font-mono text-sky-300">{Math.round(span.intensity * 100)}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={span.intensity}
              onChange={(e) => update({ intensity: Number(e.target.value) })}
              className="studio-slider mt-1 w-full"
            />
          </label>
          <label className="block text-[11px]">
            <span className="text-studio-muted">导演备注</span>
            <input
              type="text"
              value={span.reason}
              onChange={(e) => update({ reason: e.target.value })}
              className="mt-0.5 w-full rounded border border-studio-border bg-[#090d15] px-2 py-1 text-slate-100"
            />
          </label>
        </div>
      );
    }

    if (selectedItem.kind === 'gesture') {
      const ev = script.gestures.find((g) => g.id === selectedItem.id);
      if (!ev) return null;
      const update = (patch: Partial<typeof ev>, immediate = false) => {
        onUpdateScript(
          {
            ...script,
            source: 'manual',
            gestures: script.gestures.map((item) =>
              item.id === ev.id ? { ...item, ...patch } : item,
            ),
          },
          { immediate },
        );
      };
      const remove = () => {
        onUpdateScript(
          {
            ...script,
            source: 'manual',
            gestures: script.gestures.filter((item) => item.id !== ev.id),
          },
          { immediate: true },
        );
        onClearSelection();
      };

      return (
        <div className="rounded-xl border border-violet-400/40 bg-[#121024] p-3 space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-violet-200">编辑动作意图事件</span>
            <button
              type="button"
              onClick={remove}
              className="flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-rose-300 hover:bg-rose-500/15"
            >
              <Trash2 className="h-3 w-3" /> 删除
            </button>
          </div>
          <div className="grid grid-cols-2 gap-2 text-[11px]">
            <label>
              <span className="text-studio-muted">开始 (s)</span>
              <input
                type="number"
                step={0.05}
                min={0}
                value={Number(ev.start.toFixed(2))}
                onChange={(e) => update({ start: Math.max(0, Number(e.target.value) || 0) })}
                className="mt-0.5 w-full rounded border border-studio-border bg-[#090d15] px-2 py-1 font-mono text-slate-100"
              />
            </label>
            <label>
              <span className="text-studio-muted">结束 (s)</span>
              <input
                type="number"
                step={0.05}
                min={ev.start}
                value={Number(ev.end.toFixed(2))}
                onChange={(e) =>
                  update({ end: Math.max(ev.start + 0.05, Number(e.target.value) || ev.end) })
                }
                className="mt-0.5 w-full rounded border border-studio-border bg-[#090d15] px-2 py-1 font-mono text-slate-100"
              />
            </label>
          </div>
          <label className="block text-[11px]">
            <span className="text-studio-muted">动作语义意图</span>
            <select
              value={ev.intent}
              onChange={(e) => update({ intent: e.target.value as GestureIntent }, true)}
              className="mt-0.5 w-full rounded border border-studio-border bg-[#090d15] px-2 py-1.5 text-slate-100"
            >
              {(Object.keys(GESTURE_LABELS) as GestureIntent[]).map((key) => (
                <option key={key} value={key}>
                  {GESTURE_LABELS[key]}
                </option>
              ))}
            </select>
          </label>
          <label className="block text-[11px]">
            <div className="flex justify-between text-studio-muted">
              <span>动作幅度</span>
              <span className="font-mono text-violet-300">{Math.round(ev.intensity * 100)}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={ev.intensity}
              onChange={(e) => update({ intensity: Number(e.target.value) })}
              className="studio-slider mt-1 w-full"
            />
          </label>
          <label className="block text-[11px]">
            <div className="flex justify-between text-studio-muted">
              <span>方向偏好（左 -1 ~ +1 右）</span>
              <span className="font-mono text-violet-300">{ev.direction.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={-1}
              max={1}
              step={0.1}
              value={ev.direction}
              onChange={(e) => update({ direction: Number(e.target.value) })}
              className="studio-slider mt-1 w-full"
            />
          </label>
        </div>
      );
    }

    if (selectedItem.kind === 'gaze') {
      const ev = script.gaze.find((g) => g.id === selectedItem.id);
      if (!ev) return null;
      const update = (patch: Partial<typeof ev>, immediate = false) => {
        onUpdateScript(
          {
            ...script,
            source: 'manual',
            gaze: script.gaze.map((item) => (item.id === ev.id ? { ...item, ...patch } : item)),
          },
          { immediate },
        );
      };
      const remove = () => {
        onUpdateScript(
          {
            ...script,
            source: 'manual',
            gaze: script.gaze.filter((item) => item.id !== ev.id),
          },
          { immediate: true },
        );
        onClearSelection();
      };

      return (
        <div className="rounded-xl border border-cyan-400/40 bg-[#0b1822] p-3 space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-cyan-200">编辑视线焦点事件</span>
            <button
              type="button"
              onClick={remove}
              className="flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-rose-300 hover:bg-rose-500/15"
            >
              <Trash2 className="h-3 w-3" /> 删除
            </button>
          </div>
          <div className="grid grid-cols-2 gap-2 text-[11px]">
            <label>
              <span className="text-studio-muted">开始 (s)</span>
              <input
                type="number"
                step={0.05}
                min={0}
                value={Number(ev.start.toFixed(2))}
                onChange={(e) => update({ start: Math.max(0, Number(e.target.value) || 0) })}
                className="mt-0.5 w-full rounded border border-studio-border bg-[#090d15] px-2 py-1 font-mono text-slate-100"
              />
            </label>
            <label>
              <span className="text-studio-muted">结束 (s)</span>
              <input
                type="number"
                step={0.05}
                min={ev.start}
                value={Number(ev.end.toFixed(2))}
                onChange={(e) =>
                  update({ end: Math.max(ev.start + 0.05, Number(e.target.value) || ev.end) })
                }
                className="mt-0.5 w-full rounded border border-studio-border bg-[#090d15] px-2 py-1 font-mono text-slate-100"
              />
            </label>
          </div>
          <label className="block text-[11px]">
            <span className="text-studio-muted">视线目标方位</span>
            <select
              value={ev.target}
              onChange={(e) => update({ target: e.target.value as GazeTarget }, true)}
              className="mt-0.5 w-full rounded border border-studio-border bg-[#090d15] px-2 py-1.5 text-slate-100"
            >
              {(Object.keys(GAZE_LABELS) as GazeTarget[]).map((key) => (
                <option key={key} value={key}>
                  {GAZE_LABELS[key]}
                </option>
              ))}
            </select>
          </label>
          <label className="block text-[11px]">
            <div className="flex justify-between text-studio-muted">
              <span>凝视强度</span>
              <span className="font-mono text-cyan-300">{Math.round(ev.strength * 100)}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={ev.strength}
              onChange={(e) => update({ strength: Number(e.target.value) })}
              className="studio-slider mt-1 w-full"
            />
          </label>
        </div>
      );
    }

    if (selectedItem.kind === 'expression') {
      const ev = script.expressions.find((ex) => ex.id === selectedItem.id);
      if (!ev) return null;
      const availableExprs = capabilities?.expressions ?? [];
      const update = (patch: Partial<typeof ev>, immediate = true) => {
        onUpdateScript(
          {
            ...script,
            source: 'manual',
            expressions: script.expressions.map((item) =>
              item.id === ev.id ? { ...item, ...patch } : item,
            ),
          },
          { immediate },
        );
      };
      const remove = () => {
        onUpdateScript(
          {
            ...script,
            source: 'manual',
            expressions: script.expressions.filter((item) => item.id !== ev.id),
          },
          { immediate: true },
        );
        onClearSelection();
      };

      return (
        <div className="rounded-xl border border-amber-400/45 bg-[#1c160b] p-3 space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-amber-200">编辑 VTS 表情事件</span>
            <button
              type="button"
              onClick={remove}
              className="flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-rose-300 hover:bg-rose-500/15"
            >
              <Trash2 className="h-3 w-3" /> 删除
            </button>
          </div>
          <label className="block text-[11px]">
            <span className="text-studio-muted">触发时刻 (s)</span>
            <input
              type="number"
              step={0.05}
              min={0}
              max={script.duration}
              value={Number(ev.time.toFixed(2))}
              onChange={(e) => update({ time: Math.max(0, Number(e.target.value) || 0) })}
              className="mt-0.5 w-full rounded border border-studio-border bg-[#090d15] px-2 py-1 font-mono text-slate-100"
            />
          </label>
          <label className="block text-[11px]">
            <span className="text-studio-muted">模型 `.exp3.json` 表情</span>
            {availableExprs.length > 0 ? (
              <select
                value={ev.expression}
                onChange={(e) => update({ expression: e.target.value })}
                className="mt-0.5 w-full rounded border border-studio-border bg-[#090d15] px-2 py-1.5 text-slate-100"
              >
                {!availableExprs.some((x) => x.file === ev.expression) && (
                  <option value={ev.expression}>{ev.expression}</option>
                )}
                {availableExprs.map((x) => (
                  <option key={x.file} value={x.file}>
                    {x.name ? `${x.name} (${x.file})` : x.file}
                  </option>
                ))}
              </select>
            ) : (
              <input
                type="text"
                value={ev.expression}
                onChange={(e) => update({ expression: e.target.value })}
                placeholder="例如 smile.exp3.json"
                className="mt-0.5 w-full rounded border border-studio-border bg-[#090d15] px-2 py-1 font-mono text-slate-100"
              />
            )}
          </label>
          <div className="flex items-center justify-between text-[11px]">
            <label className="flex items-center gap-2 cursor-pointer text-slate-200">
              <input
                type="checkbox"
                checked={ev.active}
                onChange={(e) => update({ active: e.target.checked })}
                className="accent-amber-400"
              />
              <span>{ev.active ? '激活淡入表情' : '关闭淡出表情'}</span>
            </label>
            <div className="flex items-center gap-1">
              <span className="text-studio-muted">Fade</span>
              <input
                type="number"
                step={0.05}
                min={0}
                max={2}
                value={ev.fade_time}
                onChange={(e) => update({ fade_time: Math.max(0, Number(e.target.value) || 0) })}
                className="w-14 rounded border border-studio-border bg-[#090d15] px-1.5 py-0.5 font-mono text-right text-slate-100"
              />
              <span className="text-studio-muted">s</span>
            </div>
          </div>
        </div>
      );
    }

    if (selectedItem.kind === 'hotkey') {
      const ev = script.hotkeys.find((hk) => hk.id === selectedItem.id);
      if (!ev) return null;
      const availableHotkeys = capabilities?.hotkeys ?? [];
      const update = (patch: Partial<typeof ev>, immediate = true) => {
        onUpdateScript(
          {
            ...script,
            source: 'manual',
            hotkeys: script.hotkeys.map((item) =>
              item.id === ev.id ? { ...item, ...patch } : item,
            ),
          },
          { immediate },
        );
      };
      const remove = () => {
        onUpdateScript(
          {
            ...script,
            source: 'manual',
            hotkeys: script.hotkeys.filter((item) => item.id !== ev.id),
          },
          { immediate: true },
        );
        onClearSelection();
      };

      return (
        <div className="rounded-xl border border-fuchsia-400/45 bg-[#1b1024] p-3 space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-fuchsia-200">编辑 VTS 热键事件</span>
            <button
              type="button"
              onClick={remove}
              className="flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-rose-300 hover:bg-rose-500/15"
            >
              <Trash2 className="h-3 w-3" /> 删除
            </button>
          </div>
          <label className="block text-[11px]">
            <span className="text-studio-muted">触发时刻 (s)</span>
            <input
              type="number"
              step={0.05}
              min={0}
              max={script.duration}
              value={Number(ev.time.toFixed(2))}
              onChange={(e) => update({ time: Math.max(0, Number(e.target.value) || 0) })}
              className="mt-0.5 w-full rounded border border-studio-border bg-[#090d15] px-2 py-1 font-mono text-slate-100"
            />
          </label>
          <label className="block text-[11px]">
            <span className="text-studio-muted">VTS 热键</span>
            {availableHotkeys.length > 0 ? (
              <select
                value={ev.hotkey_id}
                onChange={(e) => {
                  const found = availableHotkeys.find((x) => x.hotkey_id === e.target.value);
                  update({ hotkey_id: e.target.value, label: found?.name || e.target.value });
                }}
                className="mt-0.5 w-full rounded border border-studio-border bg-[#090d15] px-2 py-1.5 text-slate-100"
              >
                {availableHotkeys.map((hk) => (
                  <option key={hk.hotkey_id} value={hk.hotkey_id}>
                    {hk.name || hk.hotkey_id}
                  </option>
                ))}
              </select>
            ) : (
              <input
                type="text"
                value={ev.hotkey_id}
                onChange={(e) => update({ hotkey_id: e.target.value })}
                className="mt-0.5 w-full rounded border border-studio-border bg-[#090d15] px-2 py-1 font-mono text-slate-100"
              />
            )}
          </label>
        </div>
      );
    }

    return null;
  };

  return (
    <aside className="flex w-[328px] shrink-0 flex-col border-l border-studio-border bg-studio-panel overflow-y-auto">
      {/* 顶部双 Tab 切换：风格与预设 | 模型适配 / 视觉中心 */}
      <div className="border-b border-studio-border bg-[#0d111a] p-2">
        <div className="grid grid-cols-2 gap-1 rounded-lg bg-[#090c12] p-1 border border-studio-border">
          <button
            type="button"
            onClick={() => setActiveTab('style')}
            className={`flex items-center justify-center gap-1.5 rounded-md py-1.5 text-[11px] font-semibold transition ${
              activeTab === 'style'
                ? 'bg-studio-elevated text-sky-200 shadow-sm border border-sky-400/40'
                : 'text-slate-400 hover:text-slate-200 border border-transparent'
            }`}
          >
            <Sliders className="h-3.5 w-3.5" />
            <span>风格与预设</span>
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('calibration')}
            className={`flex items-center justify-center gap-1.5 rounded-md py-1.5 text-[11px] font-semibold transition ${
              activeTab === 'calibration'
                ? 'bg-studio-elevated text-fuchsia-200 shadow-sm border border-fuchsia-400/40'
                : 'text-slate-400 hover:text-slate-200 border border-transparent'
            }`}
          >
            <Crosshair className="h-3.5 w-3.5" />
            <span>模型适配 / 视觉中心</span>
          </button>
        </div>

        {activeTab === 'style' && (recomputing || lastRecomputeMs !== null) && (
          <div className="mt-1.5 flex items-center justify-end px-1">
            {recomputing ? (
              <span className="rounded bg-sky-500/20 px-1.5 py-0.5 text-[10px] text-sky-300 animate-pulse">
                重算 60fps...
              </span>
            ) : (
              <span className="font-mono text-[10px] text-emerald-300">
                轨迹重算 {Math.round(lastRecomputeMs ?? 0)}ms
              </span>
            )}
          </div>
        )}
      </div>

      <div className="flex-1 space-y-4 p-3.5">
        {/* 跨标签页始终可见：多选批量操作卡片或单选事件属性编辑器 */}
        {renderMultiSelectBatchCard()}
        {renderEventEditor()}

        {activeTab === 'calibration' ? (
          <ModelCalibrationPanel
            calibrationState={calibrationState}
            calibrationPresets={calibrationPresets}
            capabilities={capabilities}
            vtsConnected={vtsConnected}
            onUpdateCalibration={onUpdateCalibration}
            onPreviewParam={onPreviewCalibrationParam}
            onResetCalibration={onResetCalibration}
            onSaveModelPreset={onSaveModelPreset}
            onApplyModelPreset={onApplyModelPreset}
            onDeleteModelPreset={onDeleteModelPreset}
          />
        ) : (
          <>

        {!style ? (
          <div className="rounded-xl border border-dashed border-studio-border p-6 text-center text-xs text-studio-muted">
            <Wand2 className="mx-auto mb-2 h-6 w-6 opacity-40" />
            完成音频分析后即可在此切换 4 套仿生风格预设并实时调优动力学滑块。
          </div>
        ) : (
          <>
            {/* 分组表演风格预设卡片（自定义全局预设 + 唱歌版本 + 演说版本） */}
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-semibold text-slate-300">表演风格预设</span>
                <span className="text-[10px] text-studio-muted">点击一键应用并秒级重算</span>
              </div>

              {/* 自定义全局预设区 */}
              {customPresets.length > 0 && (
                <div className="space-y-1.5">
                  <div className="flex items-center gap-1 text-[10px] font-semibold tracking-wide text-amber-300">
                    <Star className="h-3 w-3 fill-amber-300/60" />
                    <span>自定义全局预设（{customPresets.length} 套）</span>
                  </div>
                  <div className="grid grid-cols-1 gap-1.5">
                    {customPresets.map((preset) => (
                      <div
                        key={preset.id}
                        className="group relative flex items-center justify-between gap-2 overflow-hidden rounded-lg border border-amber-500/35 bg-[#16130b] p-2 hover:border-amber-400/70 transition"
                      >
                        <span
                          className="absolute inset-y-0 left-0 w-0.5"
                          style={{ backgroundColor: preset.accent_color }}
                        />
                        <button
                          type="button"
                          onClick={() => onApplyPreset(preset)}
                          title={preset.description}
                          className="min-w-0 flex-1 pl-1 text-left"
                        >
                          <div className="truncate text-[11px] font-semibold text-amber-100">
                            {preset.name}
                          </div>
                          <div className="truncate text-[9px] text-amber-300/70">
                            {preset.recommended_mode === 'singing' ? '唱歌' : '演说'} · 基于{' '}
                            {preset.base_preset || preset.style.preset}
                          </div>
                        </button>
                        <button
                          type="button"
                          onClick={() => void onDeleteCustomPreset(preset.id)}
                          className="rounded p-1 text-slate-500 hover:bg-rose-500/20 hover:text-rose-300 transition"
                          title="删除此自定义全局预设"
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {(
                [
                  {
                    mode: 'singing' as const,
                    items: builtinPresets.filter((p) => p.recommended_mode === 'singing'),
                    title: (n: number) => `唱歌版本（${n} 套可选）`,
                    badgeClass: 'text-fuchsia-300',
                  },
                  {
                    mode: 'speech' as const,
                    items: builtinPresets.filter((p) => p.recommended_mode === 'speech'),
                    title: (n: number) => `演说版本（${n} 套）`,
                    badgeClass: 'text-sky-300',
                  },
                ] as const
              )
                .filter((group) => group.items.length > 0)
                .map((group) => (
                  <div key={group.mode} className="space-y-1.5">
                    <div className={`text-[10px] font-semibold tracking-wide ${group.badgeClass}`}>
                      {group.title(group.items.length)}
                    </div>
                    <div className="grid grid-cols-2 gap-1.5">
                      {group.items.map((preset) => {
                        const active = style.preset === preset.id;
                        return (
                          <button
                            key={preset.id}
                            type="button"
                            title={preset.description}
                            onClick={() => onApplyPreset(preset)}
                            className={`group relative overflow-hidden rounded-lg border p-2 text-left transition ${
                              active
                                ? 'border-sky-400/80 bg-studio-elevated shadow-sm ring-1 ring-sky-400/30'
                                : 'border-studio-border bg-[#0c1019] hover:border-slate-500'
                            }`}
                          >
                            <span
                              className="absolute inset-x-0 top-0 h-0.5"
                              style={{ backgroundColor: preset.accent_color }}
                            />
                            <div className="text-[11px] font-semibold text-slate-100 leading-snug">
                              {preset.name}
                            </div>
                            <div className="mt-0.5 text-[10px] text-studio-muted leading-tight">
                              {preset.subtitle}
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                ))}
            </div>

            {/* 细粒度物理与仿生滑块 */}
            <div className="space-y-3 rounded-xl border border-studio-border bg-[#0c1019] p-3">
              <div className="flex items-center gap-1.5 text-[11px] font-semibold text-slate-200">
                <Sparkles className="h-3.5 w-3.5 text-amber-300" />
                <span>去人机感物理参数微调</span>
              </div>

              {STYLE_SLIDERS.map((s) => {
                const val = Number(style[s.key] ?? 0.5);
                return (
                  <div
                    key={s.key}
                    className={`space-y-1 ${
                      s.highlight
                        ? 'rounded-lg border border-fuchsia-500/35 bg-fuchsia-500/8 p-2 -mx-1'
                        : ''
                    }`}
                  >
                    <div className="flex items-center justify-between text-[11px]">
                      <span
                        className={s.highlight ? 'font-semibold text-fuchsia-200' : 'text-slate-200'}
                      >
                        {s.label}
                      </span>
                      <span className="font-mono text-[11px] tabular-nums text-sky-300">
                        {s.format(val)}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={s.min}
                      max={s.max}
                      step={s.step}
                      value={val}
                      onChange={(e) =>
                        onStyleChange({
                          ...style,
                          [s.key]: Number(e.target.value),
                        })
                      }
                      className="studio-slider w-full"
                    />
                    <div className="text-[10px] text-studio-muted leading-tight">{s.hint}</div>
                  </div>
                );
              })}

              {/* 随机种子与“换一条演绎（随机种子）”按钮 */}
              <div className="border-t border-studio-border pt-3 space-y-2">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="font-medium text-slate-200">演绎随机种子 (Take Seed)</span>
                  <span className="text-[10px] text-studio-muted">同种子 100% 可复现</span>
                </div>
                <div className="flex items-center gap-2">
                  <input
                    type="number"
                    min={0}
                    max={999999}
                    value={style.seed}
                    onChange={(e) =>
                      onStyleChange({
                        ...style,
                        seed: Math.max(0, Math.floor(Number(e.target.value) || 0)),
                      })
                    }
                    className="w-24 rounded-lg border border-studio-border bg-[#090d15] px-2.5 py-1.5 font-mono text-xs text-sky-300 tabular-nums focus:border-sky-400 focus:outline-none"
                  />
                  <button
                    type="button"
                    onClick={() => {
                      const nextSeed = Math.floor(Math.random() * 900000) + 100000;
                      onStyleChange(
                        {
                          ...style,
                          seed: nextSeed,
                        },
                        { immediate: true },
                      );
                    }}
                    className="flex flex-1 items-center justify-center gap-1.5 rounded-lg border border-fuchsia-400/50 bg-fuchsia-500/15 px-2.5 py-1.5 text-xs font-medium text-fuchsia-100 hover:bg-fuchsia-500/25 transition"
                    title="像真人重录多条 Take 一样切换随机种子，生成新的微动作与基准漂移变体"
                  >
                    <Dices className="h-3.5 w-3.5" />
                    <span>换一条演绎（随机种子）</span>
                  </button>
                </div>
              </div>

              {/* 存为自定义全局预设 */}
              <div className="border-t border-studio-border pt-3 space-y-2">
                {!showSavePreset ? (
                  <button
                    type="button"
                    onClick={() => {
                      setCustomPresetMode(script?.mode ?? 'singing');
                      setShowSavePreset(true);
                    }}
                    className="flex w-full items-center justify-center gap-1.5 rounded-lg border border-amber-400/45 bg-amber-500/12 py-1.5 text-xs font-medium text-amber-200 hover:bg-amber-500/20 transition"
                  >
                    <BookmarkPlus className="h-3.5 w-3.5" />
                    <span>存为自定义全局预设</span>
                  </button>
                ) : (
                  <div className="rounded-lg border border-amber-500/40 bg-[#151209] p-2.5 space-y-2 text-[11px]">
                    <div className="font-semibold text-amber-200">保存当前 8 项滑块与人设提示词为全局预设</div>
                    <input
                      type="text"
                      value={customPresetName}
                      onChange={(e) => setCustomPresetName(e.target.value)}
                      placeholder="输入预设名（如：我的高甜翻唱专属）"
                      className="w-full rounded border border-studio-border bg-[#090d15] px-2 py-1 text-xs text-slate-100 focus:border-amber-400 focus:outline-none"
                    />
                    <div className="flex items-center justify-between gap-2">
                      <select
                        value={customPresetMode}
                        onChange={(e) => setCustomPresetMode(e.target.value as AudioMode)}
                        className="rounded border border-studio-border bg-[#090d15] px-2 py-1 text-[11px] text-slate-200"
                      >
                        <option value="singing">唱歌分组</option>
                        <option value="speech">演说分组</option>
                      </select>
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => setShowSavePreset(false)}
                          className="rounded border border-studio-border px-2 py-1 text-[11px] text-slate-300 hover:bg-studio-elevated"
                        >
                          取消
                        </button>
                        <button
                          type="button"
                          disabled={savingPreset || !customPresetName.trim()}
                          onClick={() => {
                            if (!customPresetName.trim()) return;
                            setSavingPreset(true);
                            void onSaveCustomPreset({
                              name: customPresetName.trim(),
                              recommended_mode: customPresetMode,
                              base_preset: style.preset,
                              style,
                            })
                              .then(() => {
                                setCustomPresetName('');
                                setShowSavePreset(false);
                              })
                              .finally(() => setSavingPreset(false));
                          }}
                          className="rounded bg-amber-400 px-2.5 py-1 text-[11px] font-semibold text-slate-950 hover:bg-amber-300 disabled:opacity-45"
                        >
                          {savingPreset ? '保存中...' : '确认保存'}
                        </button>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            </div>
          </>
        )}
          </>
        )}
      </div>
    </aside>
  );
};
