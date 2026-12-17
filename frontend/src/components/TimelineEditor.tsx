import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Eye,
  Heart,
  Plus,
  Repeat,
  Smile,
  Sparkles,
  Type,
  Waves,
  Zap,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import {
  CURVE_CHANNEL_META,
  EMOTION_META,
  GAZE_LABELS,
  GESTURE_LABELS,
  SECTION_META,
  formatTimecode,
} from '../constants/labels';
import type {
  AudioAnalysisResult,
  PerformanceScript,
  PlaybackState,
  PreviewCurves,
  SelectedTimelineItem,
  VTSModelCapabilities,
} from '../types/api';

interface TimelineEditorProps {
  analysis: AudioAnalysisResult | null;
  script: PerformanceScript | null;
  curves: PreviewCurves | null;
  capabilities: VTSModelCapabilities | null;
  playback: PlaybackState;
  selectedItem: SelectedTimelineItem;
  onSelectItem: (item: SelectedTimelineItem) => void;
  onUpdateScript: (next: PerformanceScript) => void;
  onSeek: (timeSec: number) => void;
  onUpdateLoop: (loopStart: number, loopEnd: number, enableLoop?: boolean) => void;
}

type DragOperation =
  | { kind: 'scrub' }
  | {
      kind: 'emotion' | 'gesture' | 'gaze';
      id: string;
      edge: 'move' | 'start' | 'end';
      originX: number;
      origStart: number;
      origEnd: number;
    }
  | {
      kind: 'expression' | 'hotkey';
      id: string;
      originX: number;
      origTime: number;
    };

function uid(prefix: string): string {
  return `${prefix}_${Math.random().toString(36).slice(2, 10)}`;
}

interface LaneLayout {
  laneById: Map<string, number>;
  laneCount: number;
}

/** 贪心区间装箱排版：根据当前缩放下的视觉像素起止自动分配非重叠泳道。 */
function packLanes<T extends { id: string }>(
  items: T[],
  getRangePx: (item: T) => { left: number; right: number },
  gapPx = 6,
): LaneLayout {
  const laneById = new Map<string, number>();
  if (items.length === 0) {
    return { laneById, laneCount: 1 };
  }
  const decorated = items
    .map((item) => ({ item, ...getRangePx(item) }))
    .sort((a, b) => a.left - b.left || a.right - b.right);

  const laneEnds: number[] = [];
  for (const entry of decorated) {
    let assigned = -1;
    for (let lane = 0; lane < laneEnds.length; lane++) {
      if (entry.left >= laneEnds[lane] + gapPx) {
        assigned = lane;
        laneEnds[lane] = entry.right;
        break;
      }
    }
    if (assigned === -1) {
      assigned = laneEnds.length;
      laneEnds.push(entry.right);
    }
    laneById.set(entry.item.id, assigned);
  }
  return { laneById, laneCount: Math.max(1, laneEnds.length) };
}

function estimateTextWidthPx(text: string): number {
  let width = 0;
  for (const ch of text) {
    // 中日韩全角字符约 11px，ASCII 字符约 6.5px
    width += ch.charCodeAt(0) > 255 ? 11 : 6.5;
  }
  return width;
}

export const TimelineEditor: React.FC<TimelineEditorProps> = ({
  analysis,
  script,
  curves,
  capabilities,
  playback,
  selectedItem,
  onSelectItem,
  onUpdateScript,
  onSeek,
  onUpdateLoop,
}) => {
  const [pxPerSec, setPxPerSec] = useState(110);
  const [enabledChannels, setEnabledChannels] = useState<string[]>(() =>
    CURVE_CHANNEL_META.filter((c) => c.defaultEnabled).map((c) => c.key),
  );
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const rulerRef = useRef<HTMLDivElement | null>(null);
  const waveformCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const curvesCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const dragRef = useRef<DragOperation | null>(null);
  const scriptRef = useRef(script);
  scriptRef.current = script;
  const pxPerSecRef = useRef(pxPerSec);
  pxPerSecRef.current = pxPerSec;
  const pendingZoomAnchorRef = useRef<{ anchorTime: number; cursorOffsetX: number } | null>(null);

  const duration = Math.max(analysis?.duration ?? script?.duration ?? 0, 1);
  const timelineWidth = Math.max(820, Math.ceil(duration * pxPerSec) + 48);

  // 非被动滚轮监听：仅限顶部时间标尺栏（rulerRef）触发光标锚点缩放，下方轨道恢复正常上下滚动
  const hasAnalysis = Boolean(analysis);
  useEffect(() => {
    const ruler = rulerRef.current;
    const container = scrollRef.current;
    if (!ruler || !container || !hasAnalysis) return;

    const handleWheel = (e: WheelEvent) => {
      e.preventDefault();
      if (e.shiftKey) {
        const delta = Math.abs(e.deltaY) >= Math.abs(e.deltaX) ? e.deltaY : e.deltaX;
        container.scrollLeft += delta;
        return;
      }
      if (Math.abs(e.deltaY) < 0.01) return;
      const rect = container.getBoundingClientRect();
      const cursorOffsetX = Math.max(0, e.clientX - rect.left);
      const currentPx = pxPerSecRef.current;
      const anchorTime = (container.scrollLeft + cursorOffsetX) / currentPx;
      const zoomFactor = Math.exp(-e.deltaY * 0.0016);
      const nextPx = Math.max(30, Math.min(320, Math.round(currentPx * zoomFactor * 10) / 10));
      if (Math.abs(nextPx - currentPx) < 0.05) return;

      pendingZoomAnchorRef.current = { anchorTime, cursorOffsetX };
      pxPerSecRef.current = nextPx;
      setPxPerSec(nextPx);
    };

    ruler.addEventListener('wheel', handleWheel, { passive: false });
    return () => {
      ruler.removeEventListener('wheel', handleWheel);
    };
  }, [hasAnalysis]);

  useLayoutEffect(() => {
    const pending = pendingZoomAnchorRef.current;
    const container = scrollRef.current;
    if (!pending || !container) return;
    pendingZoomAnchorRef.current = null;
    container.scrollLeft = Math.max(0, pending.anchorTime * pxPerSec - pending.cursorOffsetX);
  }, [pxPerSec]);

  const timeToX = (t: number) => Math.max(0, t * pxPerSec);
  const xToTime = (x: number) => Math.max(0, Math.min(duration, x / pxPerSec));

  // 计算标尺刻度间隔
  const tickStep = useMemo(() => {
    if (pxPerSec >= 180) return 0.5;
    if (pxPerSec >= 90) return 1;
    if (pxPerSec >= 45) return 2;
    return 5;
  }, [pxPerSec]);

  const ticks = useMemo(() => {
    const arr: number[] = [];
    for (let t = 0; t <= duration + 0.001; t += tickStep) {
      arr.push(Number(t.toFixed(2)));
    }
    return arr;
  }, [duration, tickStep]);

  // 绘制轨道 1：音频波形 + 节拍竖线 + 段落色带
  useEffect(() => {
    const canvas = waveformCanvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const height = 84;
    canvas.width = Math.floor(timelineWidth * dpr);
    canvas.height = Math.floor(height * dpr);
    canvas.style.width = `${timelineWidth}px`;
    canvas.style.height = `${height}px`;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, timelineWidth, height);

    // 段落色带背景
    if (analysis?.sections) {
      for (const sec of analysis.sections) {
        const x0 = sec.start * pxPerSec;
        const w = Math.max(2, (sec.end - sec.start) * pxPerSec);
        const meta = SECTION_META[sec.section_type] ?? SECTION_META.verse;
        ctx.fillStyle = meta.color;
        ctx.fillRect(x0, 0, w, height);

        ctx.fillStyle = 'rgba(226, 232, 240, 0.72)';
        ctx.font = '600 10px Inter, sans-serif';
        ctx.fillText(sec.label || meta.label, x0 + 6, 13);
      }
    }

    // 节拍与强拍网格竖线
    if (analysis?.beat_grid) {
      const downbeatSet = new Set(analysis.beat_grid.downbeats.map((b) => b.toFixed(2)));
      for (const beat of analysis.beat_grid.beats) {
        const bx = beat * pxPerSec;
        const isDownbeat = downbeatSet.has(beat.toFixed(2));
        ctx.strokeStyle = isDownbeat ? 'rgba(251, 191, 36, 0.32)' : 'rgba(148, 163, 184, 0.12)';
        ctx.lineWidth = isDownbeat ? 1.2 : 1;
        ctx.beginPath();
        ctx.moveTo(bx, 0);
        ctx.lineTo(bx, height);
        ctx.stroke();
      }
    }

    // 中线
    const midY = height * 0.56;
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.16)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(timelineWidth, midY);
    ctx.stroke();

    // 波形峰值
    const wf = analysis?.waveform;
    if (wf && wf.num_buckets > 0) {
      const wfWidth = wf.duration * pxPerSec;
      const barStep = wfWidth / wf.num_buckets;
      const ampScale = height * 0.38;
      const grad = ctx.createLinearGradient(0, 14, 0, height);
      grad.addColorStop(0, '#38bdf8');
      grad.addColorStop(0.5, '#0ea5e9');
      grad.addColorStop(1, '#6366f1');
      ctx.fillStyle = grad;

      for (let i = 0; i < wf.num_buckets; i++) {
        const x = i * barStep;
        const maxV = Math.max(0, Math.min(1, wf.maxs[i] ?? 0));
        const minV = Math.min(0, Math.max(-1, wf.mins[i] ?? 0));
        const topY = midY - maxV * ampScale;
        const botY = midY - minV * ampScale;
        const barH = Math.max(1.5, botY - topY);
        ctx.fillRect(x, topY, Math.max(1, barStep - 0.3), barH);
      }
    }
  }, [analysis, pxPerSec, timelineWidth]);

  // 绘制轨道 6：60fps 关键参数曲线预览
  useEffect(() => {
    const canvas = curvesCanvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const height = 108;
    canvas.width = Math.floor(timelineWidth * dpr);
    canvas.height = Math.floor(height * dpr);
    canvas.style.width = `${timelineWidth}px`;
    canvas.style.height = `${height}px`;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, timelineWidth, height);

    // 水平参考线（0%, 50%, 100%）
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.1)';
    ctx.lineWidth = 1;
    [0.15, 0.5, 0.85].forEach((ratio) => {
      const y = ratio * height;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(timelineWidth, y);
      ctx.stroke();
    });

    if (!curves || curves.times.length < 2) return;

    const padY = 10;
    const usableH = height - padY * 2;
    for (const meta of CURVE_CHANNEL_META) {
      if (!enabledChannels.includes(meta.key)) continue;
      const values = curves.channels[meta.key];
      if (!values || values.length === 0) continue;

      ctx.strokeStyle = meta.color;
      ctx.lineWidth = 1.65;
      ctx.beginPath();
      for (let i = 0; i < values.length; i++) {
        const x = curves.times[i] * pxPerSec;
        const norm = (values[i] - meta.min) / Math.max(0.001, meta.max - meta.min);
        const clamped = Math.max(0, Math.min(1, norm));
        const y = padY + (1 - clamped) * usableH;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
  }, [curves, enabledChannels, pxPerSec, timelineWidth]);

  // 全局指针拖动：游标 Scrubbing 与事件拖动/缩放
  useEffect(() => {
    const handleMove = (e: MouseEvent) => {
      const op = dragRef.current;
      if (!op) return;

      if (op.kind === 'scrub') {
        const container = scrollRef.current;
        if (!container) return;
        const rect = container.getBoundingClientRect();
        const x = e.clientX - rect.left + container.scrollLeft;
        onSeek(xToTime(x));
        return;
      }

      const curScript = scriptRef.current;
      if (!curScript) return;
      const dt = (e.clientX - op.originX) / pxPerSec;

      if (op.kind === 'emotion' || op.kind === 'gesture' || op.kind === 'gaze') {
        let nextStart = op.origStart;
        let nextEnd = op.origEnd;
        const spanLen = Math.max(0.15, op.origEnd - op.origStart);
        if (op.edge === 'move') {
          nextStart = Math.max(0, Math.min(duration - spanLen, op.origStart + dt));
          nextEnd = nextStart + spanLen;
        } else if (op.edge === 'start') {
          nextStart = Math.max(0, Math.min(op.origEnd - 0.15, op.origStart + dt));
        } else {
          nextEnd = Math.min(duration, Math.max(op.origStart + 0.15, op.origEnd + dt));
        }
        const roundedStart = Number(nextStart.toFixed(3));
        const roundedEnd = Number(nextEnd.toFixed(3));

        if (op.kind === 'emotion') {
          onUpdateScript({
            ...curScript,
            source: 'manual',
            emotions: curScript.emotions.map((item) =>
              item.id === op.id ? { ...item, start: roundedStart, end: roundedEnd } : item,
            ),
          });
        } else if (op.kind === 'gesture') {
          onUpdateScript({
            ...curScript,
            source: 'manual',
            gestures: curScript.gestures.map((item) =>
              item.id === op.id ? { ...item, start: roundedStart, end: roundedEnd } : item,
            ),
          });
        } else {
          onUpdateScript({
            ...curScript,
            source: 'manual',
            gaze: curScript.gaze.map((item) =>
              item.id === op.id ? { ...item, start: roundedStart, end: roundedEnd } : item,
            ),
          });
        }
      } else if (op.kind === 'expression' || op.kind === 'hotkey') {
        const nextTime = Number(Math.max(0, Math.min(duration, op.origTime + dt)).toFixed(3));
        if (op.kind === 'expression') {
          onUpdateScript({
            ...curScript,
            source: 'manual',
            expressions: curScript.expressions.map((item) =>
              item.id === op.id ? { ...item, time: nextTime } : item,
            ),
          });
        } else {
          onUpdateScript({
            ...curScript,
            source: 'manual',
            hotkeys: curScript.hotkeys.map((item) =>
              item.id === op.id ? { ...item, time: nextTime } : item,
            ),
          });
        }
      }
    };

    const handleUp = () => {
      dragRef.current = null;
    };

    window.addEventListener('mousemove', handleMove);
    window.addEventListener('mouseup', handleUp);
    return () => {
      window.removeEventListener('mousemove', handleMove);
      window.removeEventListener('mouseup', handleUp);
    };
  }, [duration, onSeek, onUpdateScript, pxPerSec]);

  const startScrub = (e: React.MouseEvent) => {
    const container = scrollRef.current;
    if (!container) return;
    const rect = container.getBoundingClientRect();
    const x = e.clientX - rect.left + container.scrollLeft;
    onSeek(xToTime(x));
    dragRef.current = { kind: 'scrub' };
  };

  // 在当前游标位置新增事件
  const addEmotion = () => {
    if (!script) return;
    const start = Number(Math.min(duration - 0.3, playback.current_time).toFixed(2));
    const end = Number(Math.min(duration, start + 1.5).toFixed(2));
    const id = uid('emo');
    onUpdateScript({
      ...script,
      source: 'manual',
      emotions: [
        ...script.emotions,
        { id, start, end, emotion: 'happy', intensity: 0.8, reason: '手动添加' },
      ],
    });
    onSelectItem({ kind: 'emotion', id });
  };

  const addGesture = () => {
    if (!script) return;
    const start = Number(Math.min(duration - 0.25, playback.current_time).toFixed(2));
    const end = Number(Math.min(duration, start + 1.0).toFixed(2));
    const id = uid('ges');
    onUpdateScript({
      ...script,
      source: 'manual',
      gestures: [
        ...script.gestures,
        { id, start, end, intent: 'nod_emphasis', intensity: 0.8, direction: 0, note: '手动添加' },
      ],
    });
    onSelectItem({ kind: 'gesture', id });
  };

  const addGaze = () => {
    if (!script) return;
    const start = Number(Math.min(duration - 0.25, playback.current_time).toFixed(2));
    const end = Number(Math.min(duration, start + 1.2).toFixed(2));
    const id = uid('gaz');
    onUpdateScript({
      ...script,
      source: 'manual',
      gaze: [...script.gaze, { id, start, end, target: 'up_right', strength: 0.85 }],
    });
    onSelectItem({ kind: 'gaze', id });
  };

  const addExpression = () => {
    if (!script) return;
    const t = Number(playback.current_time.toFixed(2));
    const defaultExpr = capabilities?.expressions?.[0]?.file || 'smile.exp3.json';
    const id = uid('exp');
    onUpdateScript({
      ...script,
      source: 'manual',
      expressions: [
        ...script.expressions,
        { id, time: t, expression: defaultExpr, active: true, fade_time: 0.25 },
      ],
    });
    onSelectItem({ kind: 'expression', id });
  };

  const addHotkey = () => {
    if (!script) return;
    const t = Number(playback.current_time.toFixed(2));
    const firstHk = capabilities?.hotkeys?.[0];
    const id = uid('hk');
    onUpdateScript({
      ...script,
      source: 'manual',
      hotkeys: [
        ...script.hotkeys,
        {
          id,
          time: t,
          hotkey_id: firstHk?.hotkey_id || 'hk_custom',
          label: firstHk?.name || '模型热键',
        },
      ],
    });
    onSelectItem({ kind: 'hotkey', id });
  };

  const toggleChannel = (key: string) => {
    setEnabledChannels((prev) =>
      prev.includes(key) ? prev.filter((k) => k !== key) : [...prev, key],
    );
  };

  const playheadX = timeToX(playback.current_time);

  // 自动多泳道装箱计算（随缩放比例 pxPerSec 动态重排，彻底消除事件胶囊重叠糊团）
  const emotionLayout = useMemo(() => {
    const list = script?.emotions ?? [];
    return packLanes(list, (span) => {
      const left = timeToX(span.start);
      const width = Math.max(46, timeToX(span.end - span.start));
      return { left, right: left + width };
    });
  }, [script?.emotions, pxPerSec]);

  const gestureLayout = useMemo(() => {
    const list = script?.gestures ?? [];
    return packLanes(list, (ev) => {
      const left = timeToX(ev.start);
      const label = GESTURE_LABELS[ev.intent] || ev.intent;
      const minVisualW = Math.max(54, Math.min(110, estimateTextWidthPx(label) + 16));
      const width = Math.max(minVisualW, timeToX(ev.end - ev.start));
      return { left, right: left + width };
    });
  }, [script?.gestures, pxPerSec]);

  const gazeLayout = useMemo(() => {
    const list = script?.gaze ?? [];
    return packLanes(list, (ev) => {
      const left = timeToX(ev.start);
      const label = GAZE_LABELS[ev.target] || ev.target;
      const minVisualW = Math.max(48, Math.min(92, estimateTextWidthPx(label) + 16));
      const width = Math.max(minVisualW, timeToX(ev.end - ev.start));
      return { left, right: left + width };
    });
  }, [script?.gaze, pxPerSec]);

  const exprHotkeyLayout = useMemo(() => {
    const exprItems = (script?.expressions ?? []).map((ev) => {
      const label = `${ev.expression.replace('.exp3.json', '')} ${ev.active ? 'ON' : 'OFF'}`;
      const left = timeToX(ev.time);
      const width = Math.max(66, estimateTextWidthPx(label) + 28);
      return { id: `exp:${ev.id}`, left, right: left + width };
    });
    const hkItems = (script?.hotkeys ?? []).map((hk) => {
      const label = hk.label || hk.hotkey_id;
      const left = timeToX(hk.time);
      const width = Math.max(62, estimateTextWidthPx(label) + 28);
      return { id: `hk:${hk.id}`, left, right: left + width };
    });
    return packLanes([...exprItems, ...hkItems], (item) => ({
      left: item.left,
      right: item.right,
    }));
  }, [script?.expressions, script?.hotkeys, pxPerSec]);

  const EMO_LANE_H = 32;
  const emoTrackHeight = Math.max(48, emotionLayout.laneCount * EMO_LANE_H + 12);

  const GES_LANE_H = 28;
  const gesSubHeight = Math.max(35, gestureLayout.laneCount * GES_LANE_H + 8);
  const gazSubHeight = Math.max(35, gazeLayout.laneCount * GES_LANE_H + 8);
  const actionTrackHeight = gesSubHeight + gazSubHeight;

  const EXPR_LANE_H = 26;
  const exprTrackHeight = Math.max(52, exprHotkeyLayout.laneCount * EXPR_LANE_H + 12);

  return (
    <main className="flex flex-1 flex-col min-w-0 bg-[#090c12] overflow-hidden">
      {/* 时间轴顶部工具条 */}
      <div className="flex h-10 shrink-0 items-center justify-between gap-2 border-b border-studio-border bg-[#0e131e] px-3 text-xs">
        <div className="flex items-center gap-1.5 flex-wrap">
          <span className="font-semibold text-slate-200 mr-1">多轨导演时间轴</span>
          {analysis?.beat_grid.bpm ? (
            <span className="rounded border border-amber-400/35 bg-amber-400/10 px-1.5 py-0.5 font-mono text-[10px] text-amber-300">
              {Math.round(analysis.beat_grid.bpm)} BPM
            </span>
          ) : null}

          <div className="mx-1 h-4 w-px bg-studio-border" />

          <button
            type="button"
            disabled={!script}
            onClick={addEmotion}
            className="flex items-center gap-1 rounded border border-emerald-500/35 bg-emerald-500/10 px-2 py-0.5 text-[11px] text-emerald-200 hover:bg-emerald-500/20 disabled:opacity-35"
          >
            <Plus className="h-3 w-3" /> 情绪
          </button>
          <button
            type="button"
            disabled={!script}
            onClick={addGesture}
            className="flex items-center gap-1 rounded border border-violet-500/35 bg-violet-500/10 px-2 py-0.5 text-[11px] text-violet-200 hover:bg-violet-500/20 disabled:opacity-35"
          >
            <Plus className="h-3 w-3" /> 动作
          </button>
          <button
            type="button"
            disabled={!script}
            onClick={addGaze}
            className="flex items-center gap-1 rounded border border-cyan-500/35 bg-cyan-500/10 px-2 py-0.5 text-[11px] text-cyan-200 hover:bg-cyan-500/20 disabled:opacity-35"
          >
            <Plus className="h-3 w-3" /> 视线
          </button>
          <button
            type="button"
            disabled={!script}
            onClick={addExpression}
            className="flex items-center gap-1 rounded border border-amber-500/35 bg-amber-500/10 px-2 py-0.5 text-[11px] text-amber-200 hover:bg-amber-500/20 disabled:opacity-35"
          >
            <Plus className="h-3 w-3" /> VTS表情
          </button>
          <button
            type="button"
            disabled={!script}
            onClick={addHotkey}
            className="flex items-center gap-1 rounded border border-fuchsia-500/35 bg-fuchsia-500/10 px-2 py-0.5 text-[11px] text-fuchsia-200 hover:bg-fuchsia-500/20 disabled:opacity-35"
          >
            <Plus className="h-3 w-3" /> 热键
          </button>
        </div>

        <div className="flex items-center gap-2">
          {/* 循环入点 / 出点 */}
          <div className="hidden xl:flex items-center gap-1">
            <button
              type="button"
              disabled={!analysis}
              onClick={() =>
                onUpdateLoop(
                  playback.current_time,
                  Math.max(playback.current_time + 0.5, playback.loop_end || duration),
                  true,
                )
              }
              className="rounded border border-studio-border bg-studio-elevated px-2 py-0.5 text-[10px] text-slate-300 hover:border-amber-400/60"
              title="将当前游标设为循环起点"
            >
              设入点 [
            </button>
            <button
              type="button"
              disabled={!analysis}
              onClick={() =>
                onUpdateLoop(
                  Math.min(playback.loop_start, Math.max(0, playback.current_time - 0.5)),
                  Math.max(0.2, playback.current_time),
                  true,
                )
              }
              className="rounded border border-studio-border bg-studio-elevated px-2 py-0.5 text-[10px] text-slate-300 hover:border-amber-400/60"
              title="将当前游标设为循环终点"
            >
              设出点 ]
            </button>
            {playback.is_looping && (
              <span className="flex items-center gap-1 font-mono text-[10px] text-amber-300">
                <Repeat className="h-3 w-3" />
                {playback.loop_start.toFixed(1)}s–{playback.loop_end.toFixed(1)}s
              </span>
            )}
          </div>

          {/* 水平缩放 */}
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setPxPerSec((v) => Math.max(30, Math.round(v * 0.8)))}
              className="rounded p-1 text-slate-400 hover:bg-studio-elevated hover:text-slate-100"
              title="缩小时间轴"
            >
              <ZoomOut className="h-3.5 w-3.5" />
            </button>
            <input
              type="range"
              min={30}
              max={320}
              step={5}
              value={Math.round(pxPerSec)}
              onChange={(e) => setPxPerSec(Number(e.target.value))}
              className="studio-slider w-20"
              title="时间轴缩放（悬停顶部标尺栏滚轮缩放，Shift+滚轮横向平移）"
            />
            <button
              type="button"
              onClick={() => setPxPerSec((v) => Math.min(320, Math.round(v * 1.25)))}
              className="rounded p-1 text-slate-400 hover:bg-studio-elevated hover:text-slate-100"
              title="放大时间轴（悬停顶部标尺栏滚轮缩放）"
            >
              <ZoomIn className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>

      {/* 主时间轴区域 */}
      {!analysis ? (
        <div className="flex flex-1 flex-col items-center justify-center p-8 text-center">
          <div className="mb-3 flex h-14 w-14 items-center justify-center rounded-2xl border border-studio-border bg-studio-panel text-sky-400">
            <Sparkles className="h-7 w-7" />
          </div>
          <h3 className="text-sm font-semibold text-slate-200">
            上传音频并点击「一键分析音频」开启 6 轨仿生导演台
          </h3>
          <p className="mt-1.5 max-w-md text-xs leading-relaxed text-studio-muted">
            分析完成后将自动生成高清晰音频波形、音乐节拍与段落色带、字词音素对齐、情绪区间、动作与视线意图、VTS
            表情事件以及 60fps 关键参数实时预览曲线。拖动时间标尺即可驱动 VTube Studio 实时预览姿态。
          </p>
        </div>
      ) : (
        <div className="flex flex-1 min-h-0 overflow-hidden">
          {/* 左侧固定轨道标题列 */}
          <div className="flex w-[148px] shrink-0 flex-col border-r border-studio-border bg-[#0d111a] text-[11px] select-none">
            <div className="flex h-7 items-center justify-between px-2.5 border-b border-studio-border text-[10px] font-mono text-studio-muted">
              <span>TIMECODE</span>
              <span className="rounded bg-sky-500/12 px-1 py-0.5 font-sans text-[9px] text-sky-300/90">
                标尺滚轮缩放
              </span>
            </div>
            <div className="flex h-[84px] flex-col justify-center px-3 border-b border-studio-border">
              <div className="flex items-center gap-1.5 font-medium text-sky-300">
                <Waves className="h-3.5 w-3.5" /> 音频波形 / 节拍
              </div>
              <span className="mt-0.5 text-[10px] text-studio-muted">主歌·副歌·强拍</span>
            </div>
            <div className="flex h-[42px] items-center gap-1.5 px-3 border-b border-studio-border font-medium text-slate-200">
              <Type className="h-3.5 w-3.5 text-slate-400" /> 对齐台本 / 歌词
            </div>
            <div
              className="flex items-center gap-1.5 px-3 border-b border-studio-border font-medium text-emerald-300"
              style={{ height: `${emoTrackHeight}px` }}
            >
              <Heart className="h-3.5 w-3.5 shrink-0" /> 情绪区间轨
            </div>
            <div
              className="flex flex-col border-b border-studio-border"
              style={{ height: `${actionTrackHeight}px` }}
            >
              <div
                className="flex items-center gap-1.5 px-3 font-medium text-violet-300 border-b border-studio-border/50"
                style={{ height: `${gesSubHeight}px` }}
              >
                <Activity className="h-3.5 w-3.5 shrink-0" /> 动作意图
              </div>
              <div
                className="flex items-center gap-1.5 px-3 font-medium text-cyan-300"
                style={{ height: `${gazSubHeight}px` }}
              >
                <Eye className="h-3.5 w-3.5 shrink-0" /> 视线焦点
              </div>
            </div>
            <div
              className="flex items-center gap-1.5 px-3 border-b border-studio-border font-medium text-amber-300"
              style={{ height: `${exprTrackHeight}px` }}
            >
              <Smile className="h-3.5 w-3.5 shrink-0" /> VTS 表情 / 热键
            </div>
            <div className="flex flex-1 flex-col justify-between p-2.5 bg-[#0a0e16]">
              <div className="font-medium text-slate-200">60fps 参数曲线</div>
              <div className="text-[10px] text-studio-muted leading-snug">
                下方勾选切换通道，实时对比口型/九轴/眨眼平滑度
              </div>
            </div>
          </div>

          {/* 右侧可横向滚动多轨内容区 */}
          <div ref={scrollRef} className="relative flex-1 overflow-x-auto overflow-y-auto">
            <div className="relative" style={{ width: `${timelineWidth}px`, minHeight: '100%' }}>
              {/* 区间循环高亮罩层 */}
              {playback.is_looping && playback.loop_end > playback.loop_start && (
                <div
                  className="pointer-events-none absolute top-7 bottom-0 z-10 border-x border-amber-400/50 bg-amber-400/5"
                  style={{
                    left: `${timeToX(playback.loop_start)}px`,
                    width: `${Math.max(4, timeToX(playback.loop_end - playback.loop_start))}px`,
                  }}
                />
              )}

              {/* 标尺（仅此区域支持滚轮缩放；点击或拖动即可 Scrubbing 同步驱动 VTS 姿态预览） */}
              <div
                ref={rulerRef}
                onMouseDown={startScrub}
                className="relative h-7 cursor-ew-resize border-b border-studio-border bg-[#0d121d] select-none hover:bg-[#121928] transition-colors"
                title="拖动标尺实时预览 VTS 姿态 · 悬停此标尺栏滚动滚轮可缩放时间轴（Shift+滚轮横向平移）"
              >
                {ticks.map((t) => (
                  <div
                    key={t}
                    className="absolute top-0 bottom-0 border-l border-slate-700/70 pl-1 font-mono text-[10px] text-slate-400"
                    style={{ left: `${timeToX(t)}px` }}
                  >
                    {formatTimecode(t)}
                  </div>
                ))}
              </div>

              {/* 轨道 1：音频波形 + 节拍 + 段落色带 */}
              <div
                onMouseDown={startScrub}
                className="relative h-[84px] cursor-pointer border-b border-studio-border bg-[#0b1019]"
              >
                <canvas ref={waveformCanvasRef} className="block" />
              </div>

              {/* 轨道 2：对齐台本 / 歌词字词块 */}
              <div className="relative h-[42px] border-b border-studio-border bg-[#0c111b]">
                {analysis.words.map((w, idx) => {
                  const left = timeToX(w.start);
                  const width = Math.max(18, timeToX(w.end - w.start));
                  const isCurrent =
                    playback.current_time >= w.start && playback.current_time <= w.end;
                  return (
                    <button
                      key={`${w.text}_${idx}`}
                      type="button"
                      onClick={() => onSeek(w.start)}
                      style={{ left: `${left}px`, width: `${width}px` }}
                      className={`absolute top-1.5 bottom-1.5 truncate rounded border px-1 text-center text-[11px] transition ${
                        isCurrent
                          ? 'border-sky-300 bg-sky-500/35 text-white font-semibold'
                          : 'border-slate-700/80 bg-studio-elevated/80 text-slate-200 hover:border-sky-400/60'
                      }`}
                      title={`${w.text} (${w.start.toFixed(2)}s - ${w.end.toFixed(2)}s)`}
                    >
                      {w.text}
                    </button>
                  );
                })}
              </div>

              {/* 轨道 3：情绪区间轨（自动多泳道排版，可选中、拖动整体移动、拖拽边缘缩放） */}
              <div
                className="relative border-b border-studio-border bg-[#0b1018]"
                style={{ height: `${emoTrackHeight}px` }}
              >
                {script?.emotions.map((span) => {
                  const left = timeToX(span.start);
                  const width = Math.max(46, timeToX(span.end - span.start));
                  const lane = emotionLayout.laneById.get(span.id) ?? 0;
                  const top = 6 + lane * EMO_LANE_H;
                  const meta = EMOTION_META[span.emotion] ?? EMOTION_META.neutral;
                  const isSel = selectedItem?.kind === 'emotion' && selectedItem.id === span.id;
                  return (
                    <div
                      key={span.id}
                      style={{ left: `${left}px`, width: `${width}px`, top: `${top}px`, height: '26px' }}
                      onMouseDown={(e) => {
                        e.stopPropagation();
                        onSelectItem({ kind: 'emotion', id: span.id });
                        dragRef.current = {
                          kind: 'emotion',
                          id: span.id,
                          edge: 'move',
                          originX: e.clientX,
                          origStart: span.start,
                          origEnd: span.end,
                        };
                      }}
                      className={`group absolute flex cursor-grab items-center justify-between overflow-hidden rounded-md border px-2 text-[11px] select-none transition active:cursor-grabbing ${meta.bg} ${meta.border} ${meta.text} ${
                        isSel ? 'ring-2 ring-white/85 z-30' : 'z-10 hover:z-20 hover:brightness-115'
                      }`}
                    >
                      <div
                        onMouseDown={(e) => {
                          e.stopPropagation();
                          onSelectItem({ kind: 'emotion', id: span.id });
                          dragRef.current = {
                            kind: 'emotion',
                            id: span.id,
                            edge: 'start',
                            originX: e.clientX,
                            origStart: span.start,
                            origEnd: span.end,
                          };
                        }}
                        className="absolute left-0 top-0 bottom-0 w-1.5 cursor-ew-resize bg-white/0 hover:bg-white/40"
                      />
                      <span className="truncate font-medium">
                        {meta.label} · {Math.round(span.intensity * 100)}%
                      </span>
                      <div
                        onMouseDown={(e) => {
                          e.stopPropagation();
                          onSelectItem({ kind: 'emotion', id: span.id });
                          dragRef.current = {
                            kind: 'emotion',
                            id: span.id,
                            edge: 'end',
                            originX: e.clientX,
                            origStart: span.start,
                            origEnd: span.end,
                          };
                        }}
                        className="absolute right-0 top-0 bottom-0 w-1.5 cursor-ew-resize bg-white/0 hover:bg-white/40"
                      />
                    </div>
                  );
                })}
              </div>

              {/* 轨道 4：动作意图（上半） + 视线焦点（下半），自动多泳道排版不重叠 */}
              <div
                className="relative border-b border-studio-border bg-[#0c111a]"
                style={{ height: `${actionTrackHeight}px` }}
              >
                <div
                  className="pointer-events-none absolute inset-x-0 border-t border-studio-border/50"
                  style={{ top: `${gesSubHeight}px` }}
                />
                {script?.gestures.map((ev) => {
                  const left = timeToX(ev.start);
                  const label = GESTURE_LABELS[ev.intent] || ev.intent;
                  const minVisualW = Math.max(54, Math.min(110, estimateTextWidthPx(label) + 16));
                  const width = Math.max(minVisualW, timeToX(ev.end - ev.start));
                  const lane = gestureLayout.laneById.get(ev.id) ?? 0;
                  const top = 4 + lane * GES_LANE_H;
                  const isSel = selectedItem?.kind === 'gesture' && selectedItem.id === ev.id;
                  return (
                    <div
                      key={ev.id}
                      style={{ left: `${left}px`, width: `${width}px`, top: `${top}px`, height: '24px' }}
                      onMouseDown={(e) => {
                        e.stopPropagation();
                        onSelectItem({ kind: 'gesture', id: ev.id });
                        dragRef.current = {
                          kind: 'gesture',
                          id: ev.id,
                          edge: 'move',
                          originX: e.clientX,
                          origStart: ev.start,
                          origEnd: ev.end,
                        };
                      }}
                      className={`absolute flex cursor-grab items-center rounded border border-violet-400/55 bg-violet-500/25 px-1.5 text-[10px] text-violet-100 select-none ${
                        isSel ? 'ring-2 ring-white/85 z-30' : 'z-10 hover:z-20 hover:brightness-115'
                      }`}
                    >
                      <span className="truncate">{label}</span>
                      <div
                        onMouseDown={(e) => {
                          e.stopPropagation();
                          onSelectItem({ kind: 'gesture', id: ev.id });
                          dragRef.current = {
                            kind: 'gesture',
                            id: ev.id,
                            edge: 'end',
                            originX: e.clientX,
                            origStart: ev.start,
                            origEnd: ev.end,
                          };
                        }}
                        className="absolute right-0 top-0 bottom-0 w-1.5 cursor-ew-resize hover:bg-white/40"
                      />
                    </div>
                  );
                })}

                {script?.gaze.map((ev) => {
                  const left = timeToX(ev.start);
                  const label = GAZE_LABELS[ev.target] || ev.target;
                  const minVisualW = Math.max(48, Math.min(92, estimateTextWidthPx(label) + 16));
                  const width = Math.max(minVisualW, timeToX(ev.end - ev.start));
                  const lane = gazeLayout.laneById.get(ev.id) ?? 0;
                  const top = gesSubHeight + 4 + lane * GES_LANE_H;
                  const isSel = selectedItem?.kind === 'gaze' && selectedItem.id === ev.id;
                  return (
                    <div
                      key={ev.id}
                      style={{ left: `${left}px`, width: `${width}px`, top: `${top}px`, height: '24px' }}
                      onMouseDown={(e) => {
                        e.stopPropagation();
                        onSelectItem({ kind: 'gaze', id: ev.id });
                        dragRef.current = {
                          kind: 'gaze',
                          id: ev.id,
                          edge: 'move',
                          originX: e.clientX,
                          origStart: ev.start,
                          origEnd: ev.end,
                        };
                      }}
                      className={`absolute flex cursor-grab items-center rounded border border-cyan-400/50 bg-cyan-500/20 px-1.5 text-[10px] text-cyan-100 select-none ${
                        isSel ? 'ring-2 ring-white/85 z-30' : 'z-10 hover:z-20 hover:brightness-115'
                      }`}
                    >
                      <span className="truncate">{label}</span>
                      <div
                        onMouseDown={(e) => {
                          e.stopPropagation();
                          onSelectItem({ kind: 'gaze', id: ev.id });
                          dragRef.current = {
                            kind: 'gaze',
                            id: ev.id,
                            edge: 'end',
                            originX: e.clientX,
                            origStart: ev.start,
                            origEnd: ev.end,
                          };
                        }}
                        className="absolute right-0 top-0 bottom-0 w-1.5 cursor-ew-resize hover:bg-white/40"
                      />
                    </div>
                  );
                })}
              </div>

              {/* 轨道 5：VTS `.exp3.json` 表情与热键事件轨（多泳道错开排版，逐个清晰可点） */}
              <div
                className="relative border-b border-studio-border bg-[#0b1018]"
                style={{ height: `${exprTrackHeight}px` }}
              >
                {script?.expressions.map((ev) => {
                  const left = timeToX(ev.time);
                  const lane = exprHotkeyLayout.laneById.get(`exp:${ev.id}`) ?? 0;
                  const top = 6 + lane * EXPR_LANE_H;
                  const isSel = selectedItem?.kind === 'expression' && selectedItem.id === ev.id;
                  return (
                    <div
                      key={ev.id}
                      style={{ left: `${left}px`, top: `${top}px`, height: '21px' }}
                      onMouseDown={(e) => {
                        e.stopPropagation();
                        onSelectItem({ kind: 'expression', id: ev.id });
                        dragRef.current = {
                          kind: 'expression',
                          id: ev.id,
                          originX: e.clientX,
                          origTime: ev.time,
                        };
                      }}
                      className={`absolute flex cursor-grab items-center gap-1 rounded-full border px-2 text-[10px] select-none whitespace-nowrap ${
                        ev.active
                          ? 'border-amber-400/70 bg-amber-400/20 text-amber-100'
                          : 'border-slate-500/60 bg-slate-700/50 text-slate-300'
                      } ${isSel ? 'ring-2 ring-white z-30' : 'z-10 hover:z-20 hover:brightness-115'}`}
                      title={`${ev.expression} (${ev.active ? '开启' : '关闭'} · Fade ${ev.fade_time}s)`}
                    >
                      <Smile className="h-2.5 w-2.5 shrink-0" />
                      <span>
                        {ev.expression.replace('.exp3.json', '')} {ev.active ? 'ON' : 'OFF'}
                      </span>
                    </div>
                  );
                })}

                {script?.hotkeys.map((hk) => {
                  const left = timeToX(hk.time);
                  const lane = exprHotkeyLayout.laneById.get(`hk:${hk.id}`) ?? 0;
                  const top = 6 + lane * EXPR_LANE_H;
                  const isSel = selectedItem?.kind === 'hotkey' && selectedItem.id === hk.id;
                  return (
                    <div
                      key={hk.id}
                      style={{ left: `${left}px`, top: `${top}px`, height: '21px' }}
                      onMouseDown={(e) => {
                        e.stopPropagation();
                        onSelectItem({ kind: 'hotkey', id: hk.id });
                        dragRef.current = {
                          kind: 'hotkey',
                          id: hk.id,
                          originX: e.clientX,
                          origTime: hk.time,
                        };
                      }}
                      className={`absolute flex cursor-grab items-center gap-1 rounded-full border border-fuchsia-400/70 bg-fuchsia-500/25 px-2 text-[10px] text-fuchsia-100 select-none whitespace-nowrap ${
                        isSel ? 'ring-2 ring-white z-30' : 'z-10 hover:z-20 hover:brightness-115'
                      }`}
                    >
                      <Zap className="h-2.5 w-2.5 shrink-0" />
                      <span>{hk.label || hk.hotkey_id}</span>
                    </div>
                  );
                })}
              </div>

              {/* 轨道 6：60fps 关键参数曲线预览 */}
              <div className="relative bg-[#090d15]">
                <canvas ref={curvesCanvasRef} className="block" />
              </div>

              {/* 全局垂直播放游标线 */}
              <div
                className="pointer-events-none absolute top-0 bottom-0 z-30 w-px bg-rose-400 shadow-[0_0_8px_rgba(251,113,133,0.9)]"
                style={{ left: `${playheadX}px` }}
              >
                <div className="absolute -left-[5px] top-0 h-2.5 w-[11px] rounded-b-sm bg-rose-400" />
              </div>
            </div>
          </div>
        </div>
      )}

      {/* 底部通道勾选栏 */}
      <div className="flex shrink-0 flex-wrap items-center gap-1.5 border-t border-studio-border bg-[#0d111a] px-3 py-1.5">
        <span className="text-[10px] font-medium text-studio-muted mr-1">曲线通道：</span>
        {CURVE_CHANNEL_META.map((ch) => {
          const active = enabledChannels.includes(ch.key);
          return (
            <button
              key={ch.key}
              type="button"
              onClick={() => toggleChannel(ch.key)}
              className={`flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[10px] font-mono transition ${
                active
                  ? 'border-slate-500 bg-studio-elevated text-slate-100'
                  : 'border-transparent bg-transparent text-slate-500 hover:text-slate-300'
              }`}
            >
              <span
                className="h-2 w-2 rounded-full"
                style={{ backgroundColor: active ? ch.color : '#475569' }}
              />
              <span>{ch.label}</span>
            </button>
          );
        })}
      </div>
    </main>
  );
};
