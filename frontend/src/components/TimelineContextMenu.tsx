import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import {
  Copy,
  Crosshair,
  Maximize2,
  Repeat,
  Smile,
  Sparkles,
  Trash2,
  X,
  Zap,
} from 'lucide-react';
import { formatTimecode } from '../constants/labels';
import type { EmotionLabel, GestureIntent, SelectedTimelineItem } from '../types/api';

export type TimelineContextMenuTarget =
  | {
      kind: 'event';
      x: number;
      y: number;
      item: SelectedTimelineItem;
      itemTime: number;
      spanRange?: { start: number; end: number };
    }
  | {
      kind: 'track';
      x: number;
      y: number;
      track: 'emotion' | 'gesture_gaze' | 'expression_hotkey' | 'waveform';
      clickTime: number;
    }
  | {
      kind: 'ruler';
      x: number;
      y: number;
      clickTime: number;
    };

interface TimelineContextMenuProps {
  menu: TimelineContextMenuTarget | null;
  selectedItems: SelectedTimelineItem[];
  onClose: () => void;
  onSeek: (timeSec: number) => void;
  onDuplicateItemAtPlayhead: (item: SelectedTimelineItem) => void;
  onDeleteItems: (items: SelectedTimelineItem[]) => void;
  onClearSelection: () => void;
  onSetLoopIn: (timeSec: number) => void;
  onSetLoopOut: (timeSec: number) => void;
  onSetLoopRange: (start: number, end: number) => void;
  onClearLoop: () => void;
  onFitZoom: () => void;
  onAddEmotionAt: (timeSec: number, emotion: EmotionLabel) => void;
  onAddGestureAt: (timeSec: number, intent: GestureIntent) => void;
  onAddGazeAt: (timeSec: number) => void;
  onAddExpressionAt: (timeSec: number) => void;
  onAddHotkeyAt: (timeSec: number) => void;
  onClearTrack: (track: 'emotion' | 'gesture_gaze' | 'expression_hotkey') => void;
}

const QUICK_EMOTIONS: Array<{ emotion: EmotionLabel; label: string }> = [
  { emotion: 'happy', label: '开心' },
  { emotion: 'tender', label: '深情' },
  { emotion: 'surprised', label: '惊讶' },
  { emotion: 'playful', label: '调皮' },
  { emotion: 'sad', label: '委屈' },
];

const QUICK_GESTURES: Array<{ intent: GestureIntent; label: string }> = [
  { intent: 'nod_emphasis', label: '点头' },
  { intent: 'head_tilt_curious', label: '歪头' },
  { intent: 'lean_in', label: '前倾' },
  { intent: 'eyes_closed_singing', label: '闭眼演唱' },
];

export const TimelineContextMenu: React.FC<TimelineContextMenuProps> = ({
  menu,
  selectedItems,
  onClose,
  onSeek,
  onDuplicateItemAtPlayhead,
  onDeleteItems,
  onClearSelection,
  onSetLoopIn,
  onSetLoopOut,
  onSetLoopRange,
  onClearLoop,
  onFitZoom,
  onAddEmotionAt,
  onAddGestureAt,
  onAddGazeAt,
  onAddExpressionAt,
  onAddHotkeyAt,
  onClearTrack,
}) => {
  const menuRef = useRef<HTMLDivElement | null>(null);
  const [pos, setPos] = useState<{ left: number; top: number }>({ left: 0, top: 0 });

  useLayoutEffect(() => {
    if (!menu) return;
    const el = menuRef.current;
    const rect = el ? el.getBoundingClientRect() : { width: 236, height: 280 };
    const pad = 10;
    const left = Math.max(pad, Math.min(menu.x, window.innerWidth - rect.width - pad));
    const top = Math.max(pad, Math.min(menu.y, window.innerHeight - rect.height - pad));
    setPos({ left, top });
  }, [menu]);

  useEffect(() => {
    if (!menu) return;
    const handlePointerDown = (e: MouseEvent) => {
      if (menuRef.current && menuRef.current.contains(e.target as Node)) return;
      onClose();
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    const handleResize = () => onClose();
    window.addEventListener('mousedown', handlePointerDown);
    window.addEventListener('keydown', handleKeyDown);
    window.addEventListener('resize', handleResize);
    return () => {
      window.removeEventListener('mousedown', handlePointerDown);
      window.removeEventListener('keydown', handleKeyDown);
      window.removeEventListener('resize', handleResize);
    };
  }, [menu, onClose]);

  if (!menu) return null;

  const isSelected = (item: SelectedTimelineItem) =>
    selectedItems.some((s) => s.kind === item.kind && s.id === item.id);

  const run = (fn: () => void) => {
    fn();
    onClose();
  };

  const itemBtn =
    'flex w-full items-center justify-between gap-2 rounded-md px-2.5 py-1.5 text-left text-[11px] text-slate-200 hover:bg-sky-500/20 hover:text-white transition';
  const dangerBtn =
    'flex w-full items-center justify-between gap-2 rounded-md px-2.5 py-1.5 text-left text-[11px] text-rose-300 hover:bg-rose-500/20 hover:text-rose-100 transition';

  return (
    <div
      ref={menuRef}
      style={{ left: `${pos.left}px`, top: `${pos.top}px` }}
      onContextMenu={(e) => e.preventDefault()}
      className="fixed z-50 w-60 rounded-xl border border-slate-700/90 bg-[#0f1522]/96 p-1.5 shadow-2xl shadow-black/70 backdrop-blur-md select-none"
    >
      {/* 场景 1：右键单个事件块 / 胶囊 */}
      {menu.kind === 'event' && (
        <div className="space-y-0.5">
          {selectedItems.length > 1 && isSelected(menu.item) && (
            <>
              <button
                type="button"
                onClick={() => run(() => onDeleteItems(selectedItems))}
                className={dangerBtn}
              >
                <span className="flex items-center gap-1.5 font-semibold">
                  <Trash2 className="h-3.5 w-3.5" /> 批量删除已选 {selectedItems.length} 项
                </span>
                <kbd className="font-mono text-[10px] opacity-75">Del</kbd>
              </button>
              <div className="my-1 border-t border-studio-border" />
            </>
          )}

          <button
            type="button"
            onClick={() => run(() => onSeek(menu.itemTime))}
            className={itemBtn}
          >
            <span className="flex items-center gap-1.5">
              <Crosshair className="h-3.5 w-3.5 text-sky-300" /> 跳转至此事件时刻
            </span>
            <span className="font-mono text-[10px] text-studio-muted">
              {formatTimecode(menu.itemTime)}
            </span>
          </button>

          <button
            type="button"
            onClick={() => run(() => onDuplicateItemAtPlayhead(menu.item))}
            className={itemBtn}
          >
            <span className="flex items-center gap-1.5">
              <Copy className="h-3.5 w-3.5 text-violet-300" /> 复制到当前游标位置
            </span>
          </button>

          {menu.spanRange && (
            <button
              type="button"
              onClick={() =>
                run(() => onSetLoopRange(menu.spanRange!.start, menu.spanRange!.end))
              }
              className={itemBtn}
            >
              <span className="flex items-center gap-1.5">
                <Repeat className="h-3.5 w-3.5 text-amber-300" /> 将循环选区设为该事件范围
              </span>
            </button>
          )}

          <div className="my-1 border-t border-studio-border" />

          <button
            type="button"
            onClick={() => run(() => onDeleteItems([menu.item]))}
            className={dangerBtn}
          >
            <span className="flex items-center gap-1.5">
              <Trash2 className="h-3.5 w-3.5" /> 删除此事件
            </span>
            <kbd className="font-mono text-[10px] opacity-75">Del</kbd>
          </button>
        </div>
      )}

      {/* 场景 2：右键某条轨道空白处 */}
      {menu.kind === 'track' && (
        <div className="space-y-1">
          <div className="flex items-center justify-between px-2 py-0.5 text-[10px] text-studio-muted font-mono">
            <span>位置 {formatTimecode(menu.clickTime)}</span>
            <span>
              {menu.track === 'emotion'
                ? '情绪轨'
                : menu.track === 'gesture_gaze'
                  ? '动作 / 视线轨'
                  : menu.track === 'expression_hotkey'
                    ? 'VTS 表情 / 热键轨'
                    : '波形轨'}
            </span>
          </div>

          {selectedItems.length > 0 && (
            <div className="space-y-0.5 pb-1 border-b border-studio-border">
              <button
                type="button"
                onClick={() => run(() => onDeleteItems(selectedItems))}
                className={dangerBtn}
              >
                <span className="flex items-center gap-1.5 font-semibold">
                  <Trash2 className="h-3.5 w-3.5" /> 批量删除已选 {selectedItems.length} 项
                </span>
                <kbd className="font-mono text-[10px] opacity-75">Del</kbd>
              </button>
              <button
                type="button"
                onClick={() => run(onClearSelection)}
                className={itemBtn}
              >
                <span className="flex items-center gap-1.5">
                  <X className="h-3.5 w-3.5 text-slate-400" /> 取消选择
                </span>
                <kbd className="font-mono text-[10px] text-studio-muted">Esc</kbd>
              </button>
            </div>
          )}

          {/* 情绪轨专属项 */}
          {menu.track === 'emotion' && (
            <div className="space-y-1 pb-1 border-b border-studio-border">
              <div className="px-2 text-[10px] font-medium text-emerald-300">在此处添加情绪</div>
              <div className="flex flex-wrap gap-1 px-1.5 pb-1">
                {QUICK_EMOTIONS.map((q) => (
                  <button
                    key={q.emotion}
                    type="button"
                    onClick={() => run(() => onAddEmotionAt(menu.clickTime, q.emotion))}
                    className="rounded border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 text-[10px] text-emerald-100 hover:bg-emerald-500/30 transition"
                  >
                    + {q.label}
                  </button>
                ))}
              </div>
              <button
                type="button"
                onClick={() => run(() => onClearTrack('emotion'))}
                className={dangerBtn}
              >
                <span className="flex items-center gap-1.5">
                  <Trash2 className="h-3.5 w-3.5" /> 清空情绪轨
                </span>
              </button>
            </div>
          )}

          {/* 动作与视线轨专属项 */}
          {menu.track === 'gesture_gaze' && (
            <div className="space-y-1 pb-1 border-b border-studio-border">
              <div className="px-2 text-[10px] font-medium text-violet-300">在此处添加动作</div>
              <div className="flex flex-wrap gap-1 px-1.5 pb-0.5">
                {QUICK_GESTURES.map((g) => (
                  <button
                    key={g.intent}
                    type="button"
                    onClick={() => run(() => onAddGestureAt(menu.clickTime, g.intent))}
                    className="rounded border border-violet-500/40 bg-violet-500/15 px-2 py-0.5 text-[10px] text-violet-100 hover:bg-violet-500/30 transition"
                  >
                    + {g.label}
                  </button>
                ))}
              </div>
              <button
                type="button"
                onClick={() => run(() => onAddGazeAt(menu.clickTime))}
                className={itemBtn}
              >
                <span className="flex items-center gap-1.5">
                  <Sparkles className="h-3.5 w-3.5 text-cyan-300" /> 在此处添加视线焦点
                </span>
              </button>
              <button
                type="button"
                onClick={() => run(() => onClearTrack('gesture_gaze'))}
                className={dangerBtn}
              >
                <span className="flex items-center gap-1.5">
                  <Trash2 className="h-3.5 w-3.5" /> 清空动作与视线轨
                </span>
              </button>
            </div>
          )}

          {/* VTS 表情 / 热键轨专属项 */}
          {menu.track === 'expression_hotkey' && (
            <div className="space-y-0.5 pb-1 border-b border-studio-border">
              <button
                type="button"
                onClick={() => run(() => onAddExpressionAt(menu.clickTime))}
                className={itemBtn}
              >
                <span className="flex items-center gap-1.5">
                  <Smile className="h-3.5 w-3.5 text-amber-300" /> 在此处添加 VTS 表情
                </span>
              </button>
              <button
                type="button"
                onClick={() => run(() => onAddHotkeyAt(menu.clickTime))}
                className={itemBtn}
              >
                <span className="flex items-center gap-1.5">
                  <Zap className="h-3.5 w-3.5 text-fuchsia-300" /> 在此处添加 VTS 热键
                </span>
              </button>
              <button
                type="button"
                onClick={() => run(() => onClearTrack('expression_hotkey'))}
                className={dangerBtn}
              >
                <span className="flex items-center gap-1.5">
                  <Trash2 className="h-3.5 w-3.5" /> 清空表情与热键轨
                </span>
              </button>
            </div>
          )}

          {/* 通用轨道操作 */}
          <div className="space-y-0.5">
            <button
              type="button"
              onClick={() => run(() => onSeek(menu.clickTime))}
              className={itemBtn}
            >
              <span className="flex items-center gap-1.5">
                <Crosshair className="h-3.5 w-3.5 text-sky-300" /> 跳转游标至此
              </span>
            </button>
            <button
              type="button"
              onClick={() => run(() => onSetLoopIn(menu.clickTime))}
              className={itemBtn}
            >
              <span className="flex items-center gap-1.5">
                <Repeat className="h-3.5 w-3.5 text-amber-300" /> 在此处设为循环起点 (In)
              </span>
            </button>
            <button
              type="button"
              onClick={() => run(() => onSetLoopOut(menu.clickTime))}
              className={itemBtn}
            >
              <span className="flex items-center gap-1.5">
                <Repeat className="h-3.5 w-3.5 text-amber-300" /> 在此处设为循环终点 (Out)
              </span>
            </button>
          </div>
        </div>
      )}

      {/* 场景 3：右键顶部时间标尺栏 */}
      {menu.kind === 'ruler' && (
        <div className="space-y-0.5">
          <div className="px-2 py-0.5 font-mono text-[10px] text-studio-muted">
            标尺位置 {formatTimecode(menu.clickTime)}
          </div>
          <button
            type="button"
            onClick={() => run(() => onSetLoopIn(menu.clickTime))}
            className={itemBtn}
          >
            <span className="flex items-center gap-1.5">
              <Repeat className="h-3.5 w-3.5 text-amber-300" /> 在此处设为循环起点 (In)
            </span>
          </button>
          <button
            type="button"
            onClick={() => run(() => onSetLoopOut(menu.clickTime))}
            className={itemBtn}
          >
            <span className="flex items-center gap-1.5">
              <Repeat className="h-3.5 w-3.5 text-amber-300" /> 在此处设为循环终点 (Out)
            </span>
          </button>
          <button type="button" onClick={() => run(onClearLoop)} className={itemBtn}>
            <span className="flex items-center gap-1.5">
              <X className="h-3.5 w-3.5 text-slate-400" /> 清除循环选区
            </span>
          </button>
          <div className="my-1 border-t border-studio-border" />
          <button type="button" onClick={() => run(onFitZoom)} className={itemBtn}>
            <span className="flex items-center gap-1.5">
              <Maximize2 className="h-3.5 w-3.5 text-sky-300" /> 适应全曲缩放
            </span>
          </button>
        </div>
      )}
    </div>
  );
};
