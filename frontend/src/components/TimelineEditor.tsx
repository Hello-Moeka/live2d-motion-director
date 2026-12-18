import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  ArrowRightToLine,
  BoxSelect,
  Eye,
  Heart,
  MousePointer2,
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
import {
  TimelineContextMenu,
  type TimelineContextMenuTarget,
} from './TimelineContextMenu';
import type {
  AudioAnalysisResult,
  EmotionLabel,
  GestureIntent,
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
  selectedItems: SelectedTimelineItem[];
  onSelectItems: (items: SelectedTimelineItem[]) => void;
  onDeleteItems: (items: SelectedTimelineItem[]) => void;
  toolMode: 'pointer' | 'marquee';
  onChangeToolMode: (mode: 'pointer' | 'marquee') => void;
  onUpdateScript: (next: PerformanceScript, options?: { immediate?: boolean }) => void;
  onSeek: (timeSec: number) => void;
  onUpdateLoop: (loopStart: number, loopEnd: number, enableLoop?: boolean) => void;
}

interface GroupSnapshotItem {
  kind: SelectedTimelineItem['kind'];
  id: string;
  origStart?: number;
  origEnd?: number;
  origTime?: number;
}

type DragOperation =
  | { kind: 'scrub' }
  | {
      kind: 'marquee';
      startX: number;
      startY: number;
      baseSelection: SelectedTimelineItem[];
      additive: boolean;
    }
  | {
      kind: 'group';
      originX: number;
      items: GroupSnapshotItem[];
    }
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

interface EventHitBox {
  item: SelectedTimelineItem;
  left: number;
  top: number;
  right: number;
  bottom: number;
}

function uid(prefix: string): string {
  return `${prefix}_${Math.random().toString(36).slice(2, 10)}`;
}

function itemKey(item: SelectedTimelineItem): string {
  return `${item.kind}:${item.id}`;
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
    width += ch.charCodeAt(0) > 255 ? 11 : 6.5;
  }
  return width;
}

const RULER_H = 28;
const WAVEFORM_H = 84;
const WORDS_H = 42;
const EMO_LANE_H = 32;
const GES_LANE_H = 28;
const EXPR_LANE_H = 26;

export const TimelineEditor: React.FC<TimelineEditorProps> = ({
  analysis,
  script,
  curves,
  capabilities,
  playback,
  selectedItems,
  onSelectItems,
  onDeleteItems,
  toolMode,
  onChangeToolMode,
  onUpdateScript,
  onSeek,
  onUpdateLoop,
}) => {
  const [pxPerSec, setPxPerSec] = useState(110);
  const [autoFollow, setAutoFollow] = useState(true);
  const [enabledChannels, setEnabledChannels] = useState<string[]>(() =>
    CURVE_CHANNEL_META.filter((c) => c.defaultEnabled).map((c) => c.key),
  );
  const [marqueeBox, setMarqueeBox] = useState<{
    x0: number;
    y0: number;
    x1: number;
    y1: number;
  } | null>(null);
  const [contextMenu, setContextMenu] = useState<TimelineContextMenuTarget | null>(null);

  const scrollRef = useRef<HTMLDivElement | null>(null);
  const tracksSurfaceRef = useRef<HTMLDivElement | null>(null);
  const rulerRef = useRef<HTMLDivElement | null>(null);
  const waveformCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const curvesCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const dragRef = useRef<DragOperation | null>(null);
  const dragMutatedScriptRef = useRef(false);
  const scriptRef = useRef(script);
  scriptRef.current = script;
  const pxPerSecRef = useRef(pxPerSec);
  pxPerSecRef.current = pxPerSec;
  const pendingZoomAnchorRef = useRef<{ anchorTime: number; cursorOffsetX: number } | null>(null);

  const duration = Math.max(analysis?.duration ?? script?.duration ?? 0, 1);
  const timelineWidth = Math.max(820, Math.ceil(duration * pxPerSec) + 48);

  const timeToX = useCallback((t: number) => Math.max(0, t * pxPerSec), [pxPerSec]);
  const xToTime = useCallback(
    (x: number) => Math.max(0, Math.min(duration, x / pxPerSec)),
    [duration, pxPerSec],
  );

  const selectedKeySet = useMemo(
    () => new Set(selectedItems.map(itemKey)),
    [selectedItems],
  );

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
      const nextPx = Math.max(20, Math.min(320, Math.round(currentPx * zoomFactor * 10) / 10));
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

  // 适应全曲缩放
  const handleFitZoom = useCallback(() => {
    const container = scrollRef.current;
    const availW = container ? Math.max(360, container.clientWidth - 48) : 900;
    const fitted = Math.max(20, Math.min(320, Math.round((availW / Math.max(1, duration)) * 10) / 10));
    setPxPerSec(fitted);
    if (container) container.scrollLeft = 0;
  }, [duration]);

  // 标尺刻度间隔
  const tickStep = useMemo(() => {
    if (pxPerSec >= 180) return 0.5;
    if (pxPerSec >= 90) return 1;
    if (pxPerSec >= 45) return 2;
    if (pxPerSec >= 25) return 5;
    return 10;
  }, [pxPerSec]);

  const ticks = useMemo(() => {
    const arr: number[] = [];
    for (let t = 0; t <= duration + 0.001; t += tickStep) {
      arr.push(Number(t.toFixed(2)));
    }
    return arr;
  }, [duration, tickStep]);

  // 自动多泳道装箱计算
  const emotionLayout = useMemo(() => {
    const list = script?.emotions ?? [];
    return packLanes(list, (span) => {
      const left = timeToX(span.start);
      const width = Math.max(46, timeToX(span.end - span.start));
      return { left, right: left + width };
    });
  }, [script?.emotions, timeToX]);

  const gestureLayout = useMemo(() => {
    const list = script?.gestures ?? [];
    return packLanes(list, (ev) => {
      const left = timeToX(ev.start);
      const label = GESTURE_LABELS[ev.intent] || ev.intent;
      const minVisualW = Math.max(54, Math.min(110, estimateTextWidthPx(label) + 16));
      const width = Math.max(minVisualW, timeToX(ev.end - ev.start));
      return { left, right: left + width };
    });
  }, [script?.gestures, timeToX]);

  const gazeLayout = useMemo(() => {
    const list = script?.gaze ?? [];
    return packLanes(list, (ev) => {
      const left = timeToX(ev.start);
      const label = GAZE_LABELS[ev.target] || ev.target;
      const minVisualW = Math.max(48, Math.min(92, estimateTextWidthPx(label) + 16));
      const width = Math.max(minVisualW, timeToX(ev.end - ev.start));
      return { left, right: left + width };
    });
  }, [script?.gaze, timeToX]);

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
  }, [script?.expressions, script?.hotkeys, timeToX]);

  const emoTrackHeight = Math.max(48, emotionLayout.laneCount * EMO_LANE_H + 12);
  const gesSubHeight = Math.max(35, gestureLayout.laneCount * GES_LANE_H + 8);
  const gazSubHeight = Math.max(35, gazeLayout.laneCount * GES_LANE_H + 8);
  const actionTrackHeight = gesSubHeight + gazSubHeight;
  const exprTrackHeight = Math.max(52, exprHotkeyLayout.laneCount * EXPR_LANE_H + 12);

  // 预计算全部可框选事件的精确矩形命中框（tracksSurfaceRef 坐标系）
  const hitBoxesRef = useRef<EventHitBox[]>([]);
  hitBoxesRef.current = useMemo(() => {
    if (!script) return [];
    const boxes: EventHitBox[] = [];
    const emoTopBase = RULER_H + WAVEFORM_H + WORDS_H;
    const actionTopBase = emoTopBase + emoTrackHeight;
    const exprTopBase = actionTopBase + actionTrackHeight;

    for (const span of script.emotions) {
      const left = timeToX(span.start);
      const width = Math.max(46, timeToX(span.end - span.start));
      const lane = emotionLayout.laneById.get(span.id) ?? 0;
      const top = emoTopBase + 6 + lane * EMO_LANE_H;
      boxes.push({
        item: { kind: 'emotion', id: span.id },
        left,
        top,
        right: left + width,
        bottom: top + 26,
      });
    }

    for (const ev of script.gestures) {
      const left = timeToX(ev.start);
      const label = GESTURE_LABELS[ev.intent] || ev.intent;
      const minVisualW = Math.max(54, Math.min(110, estimateTextWidthPx(label) + 16));
      const width = Math.max(minVisualW, timeToX(ev.end - ev.start));
      const lane = gestureLayout.laneById.get(ev.id) ?? 0;
      const top = actionTopBase + 4 + lane * GES_LANE_H;
      boxes.push({
        item: { kind: 'gesture', id: ev.id },
        left,
        top,
        right: left + width,
        bottom: top + 24,
      });
    }

    for (const ev of script.gaze) {
      const left = timeToX(ev.start);
      const label = GAZE_LABELS[ev.target] || ev.target;
      const minVisualW = Math.max(48, Math.min(92, estimateTextWidthPx(label) + 16));
      const width = Math.max(minVisualW, timeToX(ev.end - ev.start));
      const lane = gazeLayout.laneById.get(ev.id) ?? 0;
      const top = actionTopBase + gesSubHeight + 4 + lane * GES_LANE_H;
      boxes.push({
        item: { kind: 'gaze', id: ev.id },
        left,
        top,
        right: left + width,
        bottom: top + 24,
      });
    }

    for (const ev of script.expressions) {
      const label = `${ev.expression.replace('.exp3.json', '')} ${ev.active ? 'ON' : 'OFF'}`;
      const left = timeToX(ev.time);
      const width = Math.max(66, estimateTextWidthPx(label) + 28);
      const lane = exprHotkeyLayout.laneById.get(`exp:${ev.id}`) ?? 0;
      const top = exprTopBase + 6 + lane * EXPR_LANE_H;
      boxes.push({
        item: { kind: 'expression', id: ev.id },
        left,
        top,
        right: left + width,
        bottom: top + 21,
      });
    }

    for (const hk of script.hotkeys) {
      const label = hk.label || hk.hotkey_id;
      const left = timeToX(hk.time);
      const width = Math.max(62, estimateTextWidthPx(label) + 28);
      const lane = exprHotkeyLayout.laneById.get(`hk:${hk.id}`) ?? 0;
      const top = exprTopBase + 6 + lane * EXPR_LANE_H;
      boxes.push({
        item: { kind: 'hotkey', id: hk.id },
        left,
        top,
        right: left + width,
        bottom: top + 21,
      });
    }

    return boxes;
  }, [
    actionTrackHeight,
    emoTrackHeight,
    emotionLayout,
    exprHotkeyLayout,
    gazeLayout,
    gesSubHeight,
    gestureLayout,
    script,
    timeToX,
  ]);

  // 绘制轨道 1：音频波形 + 节拍竖线 + 段落色带
  useEffect(() => {
    const canvas = waveformCanvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const height = WAVEFORM_H;
    canvas.width = Math.floor(timelineWidth * dpr);
    canvas.height = Math.floor(height * dpr);
    canvas.style.width = `${timelineWidth}px`;
    canvas.style.height = `${height}px`;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, timelineWidth, height);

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

    const midY = height * 0.56;
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.16)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(timelineWidth, midY);
    ctx.stroke();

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

  // 全局指针拖动：Scrubbing、选框框选、多选成组平移与单事件拖动/缩放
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

      if (op.kind === 'marquee') {
        const surface = tracksSurfaceRef.current;
        if (!surface) return;
        const rect = surface.getBoundingClientRect();
        const curX = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
        const curY = Math.max(0, Math.min(rect.height, e.clientY - rect.top));
        const rx0 = Math.min(op.startX, curX);
        const rx1 = Math.max(op.startX, curX);
        const ry0 = Math.min(op.startY, curY);
        const ry1 = Math.max(op.startY, curY);
        setMarqueeBox({ x0: rx0, y0: ry0, x1: rx1, y1: ry1 });

        const hitItems: SelectedTimelineItem[] = [];
        for (const box of hitBoxesRef.current) {
          if (box.right >= rx0 && box.left <= rx1 && box.bottom >= ry0 && box.top <= ry1) {
            hitItems.push(box.item);
          }
        }
        if (op.additive) {
          const mergedMap = new Map<string, SelectedTimelineItem>();
          for (const it of op.baseSelection) mergedMap.set(itemKey(it), it);
          for (const it of hitItems) mergedMap.set(itemKey(it), it);
          onSelectItems(Array.from(mergedMap.values()));
        } else {
          onSelectItems(hitItems);
        }
        return;
      }

      const curScript = scriptRef.current;
      if (!curScript) return;
      const rawDt = (e.clientX - op.originX) / pxPerSec;

      if (op.kind === 'group') {
        // 严格边界钳位：保持成组事件相对间距且绝不越界 [0, duration]
        let minDt = -Infinity;
        let maxDt = Infinity;
        for (const snap of op.items) {
          if (snap.origStart !== undefined && snap.origEnd !== undefined) {
            minDt = Math.max(minDt, -snap.origStart);
            maxDt = Math.min(maxDt, duration - snap.origEnd);
          } else if (snap.origTime !== undefined) {
            minDt = Math.max(minDt, -snap.origTime);
            maxDt = Math.min(maxDt, duration - snap.origTime);
          }
        }
        const dt = Math.max(minDt, Math.min(maxDt, rawDt));
        const snapMap = new Map<string, GroupSnapshotItem>();
        for (const s of op.items) snapMap.set(`${s.kind}:${s.id}`, s);

        dragMutatedScriptRef.current = true;
        onUpdateScript({
          ...curScript,
          source: 'manual',
          emotions: curScript.emotions.map((item) => {
            const s = snapMap.get(`emotion:${item.id}`);
            if (!s || s.origStart === undefined || s.origEnd === undefined) return item;
            return {
              ...item,
              start: Number((s.origStart + dt).toFixed(3)),
              end: Number((s.origEnd + dt).toFixed(3)),
            };
          }),
          gestures: curScript.gestures.map((item) => {
            const s = snapMap.get(`gesture:${item.id}`);
            if (!s || s.origStart === undefined || s.origEnd === undefined) return item;
            return {
              ...item,
              start: Number((s.origStart + dt).toFixed(3)),
              end: Number((s.origEnd + dt).toFixed(3)),
            };
          }),
          gaze: curScript.gaze.map((item) => {
            const s = snapMap.get(`gaze:${item.id}`);
            if (!s || s.origStart === undefined || s.origEnd === undefined) return item;
            return {
              ...item,
              start: Number((s.origStart + dt).toFixed(3)),
              end: Number((s.origEnd + dt).toFixed(3)),
            };
          }),
          expressions: curScript.expressions.map((item) => {
            const s = snapMap.get(`expression:${item.id}`);
            if (!s || s.origTime === undefined) return item;
            return {
              ...item,
              time: Number((s.origTime + dt).toFixed(3)),
            };
          }),
          hotkeys: curScript.hotkeys.map((item) => {
            const s = snapMap.get(`hotkey:${item.id}`);
            if (!s || s.origTime === undefined) return item;
            return {
              ...item,
              time: Number((s.origTime + dt).toFixed(3)),
            };
          }),
        });
        return;
      }

      if (op.kind === 'emotion' || op.kind === 'gesture' || op.kind === 'gaze') {
        let nextStart = op.origStart;
        let nextEnd = op.origEnd;
        const spanLen = Math.max(0.15, op.origEnd - op.origStart);
        if (op.edge === 'move') {
          nextStart = Math.max(0, Math.min(duration - spanLen, op.origStart + rawDt));
          nextEnd = nextStart + spanLen;
        } else if (op.edge === 'start') {
          nextStart = Math.max(0, Math.min(op.origEnd - 0.15, op.origStart + rawDt));
        } else {
          nextEnd = Math.min(duration, Math.max(op.origStart + 0.15, op.origEnd + rawDt));
        }
        const roundedStart = Number(nextStart.toFixed(3));
        const roundedEnd = Number(nextEnd.toFixed(3));

        dragMutatedScriptRef.current = true;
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
        const nextTime = Number(Math.max(0, Math.min(duration, op.origTime + rawDt)).toFixed(3));
        dragMutatedScriptRef.current = true;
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
      if (dragRef.current?.kind === 'marquee') {
        setMarqueeBox(null);
      }
      if (dragMutatedScriptRef.current && scriptRef.current) {
        dragMutatedScriptRef.current = false;
        onUpdateScript(scriptRef.current, { immediate: true });
      }
      dragRef.current = null;
    };

    window.addEventListener('mousemove', handleMove);
    window.addEventListener('mouseup', handleUp);
    return () => {
      window.removeEventListener('mousemove', handleMove);
      window.removeEventListener('mouseup', handleUp);
    };
  }, [duration, onSeek, onSelectItems, onUpdateScript, pxPerSec, xToTime]);

  const startScrub = (e: React.MouseEvent) => {
    if (e.button !== 0) return;
    setContextMenu(null);
    const container = scrollRef.current;
    if (!container) return;
    const rect = container.getBoundingClientRect();
    const x = e.clientX - rect.left + container.scrollLeft;
    onSeek(xToTime(x));
    dragRef.current = { kind: 'scrub' };
  };

  // 启动选框框选（选框模式、Shift+拖拽、或在轨道空白处直接拖拽）
  const startMarquee = (e: React.MouseEvent) => {
    if (e.button !== 0) return;
    setContextMenu(null);
    const surface = tracksSurfaceRef.current;
    if (!surface) return;
    const rect = surface.getBoundingClientRect();
    const startX = Math.max(0, e.clientX - rect.left);
    const startY = Math.max(0, e.clientY - rect.top);
    const additive = e.ctrlKey || e.metaKey || e.shiftKey;
    if (!additive) {
      onSelectItems([]);
    }
    dragRef.current = {
      kind: 'marquee',
      startX,
      startY,
      baseSelection: selectedItems,
      additive,
    };
    setMarqueeBox({ x0: startX, y0: startY, x1: startX, y1: startY });
  };

  const buildGroupSnapshots = (items: SelectedTimelineItem[]): GroupSnapshotItem[] => {
    if (!script) return [];
    const snaps: GroupSnapshotItem[] = [];
    for (const it of items) {
      if (it.kind === 'emotion') {
        const found = script.emotions.find((x) => x.id === it.id);
        if (found) snaps.push({ kind: 'emotion', id: it.id, origStart: found.start, origEnd: found.end });
      } else if (it.kind === 'gesture') {
        const found = script.gestures.find((x) => x.id === it.id);
        if (found) snaps.push({ kind: 'gesture', id: it.id, origStart: found.start, origEnd: found.end });
      } else if (it.kind === 'gaze') {
        const found = script.gaze.find((x) => x.id === it.id);
        if (found) snaps.push({ kind: 'gaze', id: it.id, origStart: found.start, origEnd: found.end });
      } else if (it.kind === 'expression') {
        const found = script.expressions.find((x) => x.id === it.id);
        if (found) snaps.push({ kind: 'expression', id: it.id, origTime: found.time });
      } else if (it.kind === 'hotkey') {
        const found = script.hotkeys.find((x) => x.id === it.id);
        if (found) snaps.push({ kind: 'hotkey', id: it.id, origTime: found.time });
      }
    }
    return snaps;
  };

  // 点击或开始拖动事件（支持 Ctrl/Cmd 加选反选、选框模式/Shift 直接拉选框、多选成组拖动）
  const handleEventMouseDown = (
    e: React.MouseEvent,
    item: SelectedTimelineItem,
    singleDrag: DragOperation,
  ) => {
    if (e.button !== 0) return;
    setContextMenu(null);

    // 选框模式或按住 Shift 时，穿透给选框工具处理
    if (toolMode === 'marquee' || e.shiftKey) {
      e.stopPropagation();
      startMarquee(e);
      return;
    }

    e.stopPropagation();
    const key = itemKey(item);
    const alreadySelected = selectedKeySet.has(key);

    if (e.ctrlKey || e.metaKey) {
      if (alreadySelected) {
        onSelectItems(selectedItems.filter((s) => itemKey(s) !== key));
      } else {
        onSelectItems([...selectedItems, item]);
      }
      return;
    }

    // 多选状态下拖动已选中的任意事件主体 -> 成组同步平移
    const isMoveDrag =
      (singleDrag.kind === 'emotion' || singleDrag.kind === 'gesture' || singleDrag.kind === 'gaze')
        ? singleDrag.edge === 'move'
        : true;

    if (alreadySelected && selectedItems.length > 1 && isMoveDrag) {
      dragRef.current = {
        kind: 'group',
        originX: e.clientX,
        items: buildGroupSnapshots(selectedItems),
      };
      return;
    }

    onSelectItems([item]);
    dragRef.current = singleDrag;
  };

  // 事件右键菜单
  const handleEventContextMenu = (
    e: React.MouseEvent,
    item: SelectedTimelineItem,
    itemTime: number,
    spanRange?: { start: number; end: number },
  ) => {
    e.preventDefault();
    e.stopPropagation();
    if (!selectedKeySet.has(itemKey(item))) {
      onSelectItems([item]);
    }
    setContextMenu({
      kind: 'event',
      x: e.clientX,
      y: e.clientY,
      item,
      itemTime,
      spanRange,
    });
  };

  // 轨道空白右键菜单
  const handleTrackContextMenu = (
    e: React.MouseEvent,
    track: 'emotion' | 'gesture_gaze' | 'expression_hotkey' | 'waveform',
  ) => {
    e.preventDefault();
    e.stopPropagation();
    const container = scrollRef.current;
    const rect = container?.getBoundingClientRect();
    const x = container && rect ? e.clientX - rect.left + container.scrollLeft : 0;
    setContextMenu({
      kind: 'track',
      x: e.clientX,
      y: e.clientY,
      track,
      clickTime: Number(xToTime(x).toFixed(2)),
    });
  };

  // 顶部标尺右键菜单
  const handleRulerContextMenu = (e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    const container = scrollRef.current;
    const rect = container?.getBoundingClientRect();
    const x = container && rect ? e.clientX - rect.left + container.scrollLeft : 0;
    setContextMenu({
      kind: 'ruler',
      x: e.clientX,
      y: e.clientY,
      clickTime: Number(xToTime(x).toFixed(2)),
    });
  };

  // 在指定时间新增各类事件（离散操作：0ms 立即落盘）
  const addEmotionAt = (timeSec: number, emotion: EmotionLabel = 'happy') => {
    if (!script) return;
    const start = Number(Math.max(0, Math.min(duration - 0.3, timeSec)).toFixed(2));
    const end = Number(Math.min(duration, start + 1.5).toFixed(2));
    const id = uid('emo');
    onUpdateScript(
      {
        ...script,
        source: 'manual',
        emotions: [
          ...script.emotions,
          { id, start, end, emotion, intensity: 0.8, reason: '手动添加' },
        ],
      },
      { immediate: true },
    );
    onSelectItems([{ kind: 'emotion', id }]);
  };

  const addGestureAt = (timeSec: number, intent: GestureIntent = 'nod_emphasis') => {
    if (!script) return;
    const start = Number(Math.max(0, Math.min(duration - 0.25, timeSec)).toFixed(2));
    const end = Number(Math.min(duration, start + 1.0).toFixed(2));
    const id = uid('ges');
    onUpdateScript(
      {
        ...script,
        source: 'manual',
        gestures: [
          ...script.gestures,
          { id, start, end, intent, intensity: 0.8, direction: 0, note: '手动添加' },
        ],
      },
      { immediate: true },
    );
    onSelectItems([{ kind: 'gesture', id }]);
  };

  const addGazeAt = (timeSec: number) => {
    if (!script) return;
    const start = Number(Math.max(0, Math.min(duration - 0.25, timeSec)).toFixed(2));
    const end = Number(Math.min(duration, start + 1.2).toFixed(2));
    const id = uid('gaz');
    onUpdateScript(
      {
        ...script,
        source: 'manual',
        gaze: [...script.gaze, { id, start, end, target: 'up_right', strength: 0.85 }],
      },
      { immediate: true },
    );
    onSelectItems([{ kind: 'gaze', id }]);
  };

  const addExpressionAt = (timeSec: number) => {
    if (!script) return;
    const t = Number(Math.max(0, Math.min(duration, timeSec)).toFixed(2));
    const defaultExpr = capabilities?.expressions?.[0]?.file || 'smile.exp3.json';
    const id = uid('exp');
    onUpdateScript(
      {
        ...script,
        source: 'manual',
        expressions: [
          ...script.expressions,
          { id, time: t, expression: defaultExpr, active: true, fade_time: 0.25 },
        ],
      },
      { immediate: true },
    );
    onSelectItems([{ kind: 'expression', id }]);
  };

  const addHotkeyAt = (timeSec: number) => {
    if (!script) return;
    const t = Number(Math.max(0, Math.min(duration, timeSec)).toFixed(2));
    const firstHk = capabilities?.hotkeys?.[0];
    const id = uid('hk');
    onUpdateScript(
      {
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
      },
      { immediate: true },
    );
    onSelectItems([{ kind: 'hotkey', id }]);
  };

  const handleDuplicateItemAtPlayhead = (item: SelectedTimelineItem) => {
    if (!script) return;
    const targetT = playback.current_time;
    if (item.kind === 'emotion') {
      const orig = script.emotions.find((x) => x.id === item.id);
      if (!orig) return;
      const len = Math.max(0.2, orig.end - orig.start);
      const start = Number(Math.max(0, Math.min(duration - len, targetT)).toFixed(2));
      const id = uid('emo');
      onUpdateScript(
        {
          ...script,
          source: 'manual',
          emotions: [...script.emotions, { ...orig, id, start, end: Number((start + len).toFixed(2)) }],
        },
        { immediate: true },
      );
      onSelectItems([{ kind: 'emotion', id }]);
    } else if (item.kind === 'gesture') {
      const orig = script.gestures.find((x) => x.id === item.id);
      if (!orig) return;
      const len = Math.max(0.2, orig.end - orig.start);
      const start = Number(Math.max(0, Math.min(duration - len, targetT)).toFixed(2));
      const id = uid('ges');
      onUpdateScript(
        {
          ...script,
          source: 'manual',
          gestures: [...script.gestures, { ...orig, id, start, end: Number((start + len).toFixed(2)) }],
        },
        { immediate: true },
      );
      onSelectItems([{ kind: 'gesture', id }]);
    } else if (item.kind === 'gaze') {
      const orig = script.gaze.find((x) => x.id === item.id);
      if (!orig) return;
      const len = Math.max(0.2, orig.end - orig.start);
      const start = Number(Math.max(0, Math.min(duration - len, targetT)).toFixed(2));
      const id = uid('gaz');
      onUpdateScript(
        {
          ...script,
          source: 'manual',
          gaze: [...script.gaze, { ...orig, id, start, end: Number((start + len).toFixed(2)) }],
        },
        { immediate: true },
      );
      onSelectItems([{ kind: 'gaze', id }]);
    } else if (item.kind === 'expression') {
      const orig = script.expressions.find((x) => x.id === item.id);
      if (!orig) return;
      const id = uid('exp');
      onUpdateScript(
        {
          ...script,
          source: 'manual',
          expressions: [...script.expressions, { ...orig, id, time: Number(targetT.toFixed(2)) }],
        },
        { immediate: true },
      );
      onSelectItems([{ kind: 'expression', id }]);
    } else if (item.kind === 'hotkey') {
      const orig = script.hotkeys.find((x) => x.id === item.id);
      if (!orig) return;
      const id = uid('hk');
      onUpdateScript(
        {
          ...script,
          source: 'manual',
          hotkeys: [...script.hotkeys, { ...orig, id, time: Number(targetT.toFixed(2)) }],
        },
        { immediate: true },
      );
      onSelectItems([{ kind: 'hotkey', id }]);
    }
  };

  const handleClearTrack = (track: 'emotion' | 'gesture_gaze' | 'expression_hotkey') => {
    if (!script) return;
    if (track === 'emotion') {
      onUpdateScript({ ...script, source: 'manual', emotions: [] }, { immediate: true });
      onSelectItems(selectedItems.filter((i) => i.kind !== 'emotion'));
    } else if (track === 'gesture_gaze') {
      onUpdateScript({ ...script, source: 'manual', gestures: [], gaze: [] }, { immediate: true });
      onSelectItems(selectedItems.filter((i) => i.kind !== 'gesture' && i.kind !== 'gaze'));
    } else {
      onUpdateScript({ ...script, source: 'manual', expressions: [], hotkeys: [] }, { immediate: true });
      onSelectItems(selectedItems.filter((i) => i.kind !== 'expression' && i.kind !== 'hotkey'));
    }
  };

  const toggleChannel = (key: string) => {
    setEnabledChannels((prev) =>
      prev.includes(key) ? prev.filter((k) => k !== key) : [...prev, key],
    );
  };

  const playheadX = timeToX(playback.current_time);

  // 播放期间游标到达视口最右端自动翻页滚动（或在循环回跳至左侧时自动追回），拖拽时不抢滚
  useEffect(() => {
    if (!autoFollow || playback.state !== 'playing') return;
    if (dragRef.current !== null) return;
    const container = scrollRef.current;
    if (!container) return;
    const curX = playback.current_time * pxPerSec;
    const viewLeft = container.scrollLeft;
    const viewRight = viewLeft + container.clientWidth;
    if (curX >= viewRight - 36 || curX < viewLeft) {
      container.scrollLeft = Math.max(0, curX - 48);
    }
  }, [autoFollow, playback.current_time, playback.state, pxPerSec]);

  return (
    <main className="flex flex-1 flex-col min-w-0 bg-[#090c12] overflow-hidden">
      {/* 时间轴顶部工具条 */}
      <div className="flex h-10 shrink-0 items-center justify-between gap-2 border-b border-studio-border bg-[#0e131e] px-3 text-xs">
        <div className="flex items-center gap-1.5 flex-wrap">
          <span className="font-semibold text-slate-200 mr-0.5">多轨导演时间轴</span>

          {/* 工具模式切换：指针 | 选框工具 (M) */}
          <div className="flex items-center rounded-md border border-studio-border bg-[#090c12] p-0.5">
            <button
              type="button"
              onClick={() => onChangeToolMode('pointer')}
              className={`flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-medium transition ${
                toolMode === 'pointer'
                  ? 'bg-studio-elevated text-sky-200 shadow-sm'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
              title="指针工具（点击/拖动事件，空白处或按住 Shift 拖拽亦可拉出选框）"
            >
              <MousePointer2 className="h-3 w-3" />
              <span>指针</span>
            </button>
            <button
              type="button"
              onClick={() => onChangeToolMode('marquee')}
              className={`flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-medium transition ${
                toolMode === 'marquee'
                  ? 'bg-sky-500/25 text-sky-100 border border-sky-400/50'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
              title="选框工具 (M)：拖拽跨轨框选多个事件，支持成组平移与按 Del 批量删除"
            >
              <BoxSelect className="h-3 w-3" />
              <span>选框 (M)</span>
            </button>
          </div>

          {analysis?.beat_grid.bpm ? (
            <span className="rounded border border-amber-400/35 bg-amber-400/10 px-1.5 py-0.5 font-mono text-[10px] text-amber-300">
              {Math.round(analysis.beat_grid.bpm)} BPM
            </span>
          ) : null}

          {selectedItems.length > 0 && (
            <span className="rounded border border-sky-400/45 bg-sky-500/15 px-1.5 py-0.5 text-[10px] text-sky-200">
              已选 {selectedItems.length} 项
            </span>
          )}

          <div className="mx-0.5 h-4 w-px bg-studio-border" />

          <button
            type="button"
            disabled={!script}
            onClick={() => addEmotionAt(playback.current_time, 'happy')}
            className="flex items-center gap-1 rounded border border-emerald-500/35 bg-emerald-500/10 px-2 py-0.5 text-[11px] text-emerald-200 hover:bg-emerald-500/20 disabled:opacity-35"
          >
            <Plus className="h-3 w-3" /> 情绪
          </button>
          <button
            type="button"
            disabled={!script}
            onClick={() => addGestureAt(playback.current_time, 'nod_emphasis')}
            className="flex items-center gap-1 rounded border border-violet-500/35 bg-violet-500/10 px-2 py-0.5 text-[11px] text-violet-200 hover:bg-violet-500/20 disabled:opacity-35"
          >
            <Plus className="h-3 w-3" /> 动作
          </button>
          <button
            type="button"
            disabled={!script}
            onClick={() => addGazeAt(playback.current_time)}
            className="flex items-center gap-1 rounded border border-cyan-500/35 bg-cyan-500/10 px-2 py-0.5 text-[11px] text-cyan-200 hover:bg-cyan-500/20 disabled:opacity-35"
          >
            <Plus className="h-3 w-3" /> 视线
          </button>
          <button
            type="button"
            disabled={!script}
            onClick={() => addExpressionAt(playback.current_time)}
            className="flex items-center gap-1 rounded border border-amber-500/35 bg-amber-500/10 px-2 py-0.5 text-[11px] text-amber-200 hover:bg-amber-500/20 disabled:opacity-35"
          >
            <Plus className="h-3 w-3" /> VTS表情
          </button>
          <button
            type="button"
            disabled={!script}
            onClick={() => addHotkeyAt(playback.current_time)}
            className="flex items-center gap-1 rounded border border-fuchsia-500/35 bg-fuchsia-500/10 px-2 py-0.5 text-[11px] text-fuchsia-200 hover:bg-fuchsia-500/20 disabled:opacity-35"
          >
            <Plus className="h-3 w-3" /> 热键
          </button>
        </div>

        <div className="flex shrink-0 items-center gap-2">
          <button
            type="button"
            onClick={() => setAutoFollow((prev) => !prev)}
            className={`flex shrink-0 items-center gap-1 rounded border px-2 py-0.5 text-[10px] font-medium whitespace-nowrap transition ${
              autoFollow
                ? 'border-sky-400/55 bg-sky-500/18 text-sky-200'
                : 'border-studio-border bg-studio-elevated text-slate-400 hover:text-slate-200'
            }`}
            title="播放指针到达时间轴最右端时自动翻页滚动跟随（可随时开关）"
          >
            <ArrowRightToLine className="h-3 w-3 shrink-0" />
            <span>自动跟随</span>
          </button>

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

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setPxPerSec((v) => Math.max(20, Math.round(v * 0.8)))}
              className="rounded p-1 text-slate-400 hover:bg-studio-elevated hover:text-slate-100"
              title="缩小时间轴"
            >
              <ZoomOut className="h-3.5 w-3.5" />
            </button>
            <input
              type="range"
              min={20}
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
                支持右键菜单、空白处拖拽框选与 Del 批量删除
              </div>
            </div>
          </div>

          {/* 右侧可横向滚动多轨内容区 */}
          <div ref={scrollRef} className="relative flex-1 overflow-x-auto overflow-y-auto">
            <div
              ref={tracksSurfaceRef}
              className={`relative ${toolMode === 'marquee' ? 'cursor-crosshair' : ''}`}
              style={{ width: `${timelineWidth}px`, minHeight: '100%' }}
            >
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

              {/* 标尺（仅此区域支持滚轮缩放；右键可设循环点/适应全曲缩放） */}
              <div
                ref={rulerRef}
                onMouseDown={startScrub}
                onContextMenu={handleRulerContextMenu}
                className="relative h-7 cursor-ew-resize border-b border-studio-border bg-[#0d121d] select-none hover:bg-[#121928] transition-colors"
                title="拖动标尺实时预览 VTS 姿态 · 悬停此标尺栏滚动滚轮可缩放时间轴（右键更多选项）"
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
                onContextMenu={(e) => handleTrackContextMenu(e, 'waveform')}
                className="relative h-[84px] cursor-pointer border-b border-studio-border bg-[#0b1019]"
              >
                <canvas ref={waveformCanvasRef} className="block" />
              </div>

              {/* 轨道 2：对齐台本 / 歌词字词块 */}
              <div
                onContextMenu={(e) => handleTrackContextMenu(e, 'waveform')}
                className="relative h-[42px] border-b border-studio-border bg-[#0c111b]"
              >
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

              {/* 轨道 3：情绪区间轨 */}
              <div
                onMouseDown={startMarquee}
                onContextMenu={(e) => handleTrackContextMenu(e, 'emotion')}
                className="relative border-b border-studio-border bg-[#0b1018]"
                style={{ height: `${emoTrackHeight}px` }}
              >
                {script?.emotions.map((span) => {
                  const left = timeToX(span.start);
                  const width = Math.max(46, timeToX(span.end - span.start));
                  const lane = emotionLayout.laneById.get(span.id) ?? 0;
                  const top = 6 + lane * EMO_LANE_H;
                  const meta = EMOTION_META[span.emotion] ?? EMOTION_META.neutral;
                  const item: SelectedTimelineItem = { kind: 'emotion', id: span.id };
                  const isSel = selectedKeySet.has(itemKey(item));
                  return (
                    <div
                      key={span.id}
                      style={{ left: `${left}px`, width: `${width}px`, top: `${top}px`, height: '26px' }}
                      onMouseDown={(e) =>
                        handleEventMouseDown(e, item, {
                          kind: 'emotion',
                          id: span.id,
                          edge: 'move',
                          originX: e.clientX,
                          origStart: span.start,
                          origEnd: span.end,
                        })
                      }
                      onContextMenu={(e) =>
                        handleEventContextMenu(e, item, span.start, {
                          start: span.start,
                          end: span.end,
                        })
                      }
                      className={`group absolute flex cursor-grab items-center justify-between overflow-hidden rounded-md border px-2 text-[11px] select-none transition active:cursor-grabbing ${meta.bg} ${meta.border} ${meta.text} ${
                        isSel ? 'ring-2 ring-white/90 z-30' : 'z-10 hover:z-20 hover:brightness-115'
                      }`}
                    >
                      <div
                        onMouseDown={(e) =>
                          handleEventMouseDown(e, item, {
                            kind: 'emotion',
                            id: span.id,
                            edge: 'start',
                            originX: e.clientX,
                            origStart: span.start,
                            origEnd: span.end,
                          })
                        }
                        className="absolute left-0 top-0 bottom-0 w-1.5 cursor-ew-resize bg-white/0 hover:bg-white/40"
                      />
                      <span className="truncate font-medium">
                        {meta.label} · {Math.round(span.intensity * 100)}%
                      </span>
                      <div
                        onMouseDown={(e) =>
                          handleEventMouseDown(e, item, {
                            kind: 'emotion',
                            id: span.id,
                            edge: 'end',
                            originX: e.clientX,
                            origStart: span.start,
                            origEnd: span.end,
                          })
                        }
                        className="absolute right-0 top-0 bottom-0 w-1.5 cursor-ew-resize bg-white/0 hover:bg-white/40"
                      />
                    </div>
                  );
                })}
              </div>

              {/* 轨道 4：动作意图（上半） + 视线焦点（下半） */}
              <div
                onMouseDown={startMarquee}
                onContextMenu={(e) => handleTrackContextMenu(e, 'gesture_gaze')}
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
                  const item: SelectedTimelineItem = { kind: 'gesture', id: ev.id };
                  const isSel = selectedKeySet.has(itemKey(item));
                  return (
                    <div
                      key={ev.id}
                      style={{ left: `${left}px`, width: `${width}px`, top: `${top}px`, height: '24px' }}
                      onMouseDown={(e) =>
                        handleEventMouseDown(e, item, {
                          kind: 'gesture',
                          id: ev.id,
                          edge: 'move',
                          originX: e.clientX,
                          origStart: ev.start,
                          origEnd: ev.end,
                        })
                      }
                      onContextMenu={(e) =>
                        handleEventContextMenu(e, item, ev.start, { start: ev.start, end: ev.end })
                      }
                      className={`absolute flex cursor-grab items-center rounded border border-violet-400/55 bg-violet-500/25 px-1.5 text-[10px] text-violet-100 select-none ${
                        isSel ? 'ring-2 ring-white/90 z-30' : 'z-10 hover:z-20 hover:brightness-115'
                      }`}
                    >
                      <span className="truncate">{label}</span>
                      <div
                        onMouseDown={(e) =>
                          handleEventMouseDown(e, item, {
                            kind: 'gesture',
                            id: ev.id,
                            edge: 'end',
                            originX: e.clientX,
                            origStart: ev.start,
                            origEnd: ev.end,
                          })
                        }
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
                  const item: SelectedTimelineItem = { kind: 'gaze', id: ev.id };
                  const isSel = selectedKeySet.has(itemKey(item));
                  return (
                    <div
                      key={ev.id}
                      style={{ left: `${left}px`, width: `${width}px`, top: `${top}px`, height: '24px' }}
                      onMouseDown={(e) =>
                        handleEventMouseDown(e, item, {
                          kind: 'gaze',
                          id: ev.id,
                          edge: 'move',
                          originX: e.clientX,
                          origStart: ev.start,
                          origEnd: ev.end,
                        })
                      }
                      onContextMenu={(e) =>
                        handleEventContextMenu(e, item, ev.start, { start: ev.start, end: ev.end })
                      }
                      className={`absolute flex cursor-grab items-center rounded border border-cyan-400/50 bg-cyan-500/20 px-1.5 text-[10px] text-cyan-100 select-none ${
                        isSel ? 'ring-2 ring-white/90 z-30' : 'z-10 hover:z-20 hover:brightness-115'
                      }`}
                    >
                      <span className="truncate">{label}</span>
                      <div
                        onMouseDown={(e) =>
                          handleEventMouseDown(e, item, {
                            kind: 'gaze',
                            id: ev.id,
                            edge: 'end',
                            originX: e.clientX,
                            origStart: ev.start,
                            origEnd: ev.end,
                          })
                        }
                        className="absolute right-0 top-0 bottom-0 w-1.5 cursor-ew-resize hover:bg-white/40"
                      />
                    </div>
                  );
                })}
              </div>

              {/* 轨道 5：VTS `.exp3.json` 表情与热键事件轨 */}
              <div
                onMouseDown={startMarquee}
                onContextMenu={(e) => handleTrackContextMenu(e, 'expression_hotkey')}
                className="relative border-b border-studio-border bg-[#0b1018]"
                style={{ height: `${exprTrackHeight}px` }}
              >
                {script?.expressions.map((ev) => {
                  const left = timeToX(ev.time);
                  const lane = exprHotkeyLayout.laneById.get(`exp:${ev.id}`) ?? 0;
                  const top = 6 + lane * EXPR_LANE_H;
                  const item: SelectedTimelineItem = { kind: 'expression', id: ev.id };
                  const isSel = selectedKeySet.has(itemKey(item));
                  return (
                    <div
                      key={ev.id}
                      style={{ left: `${left}px`, top: `${top}px`, height: '21px' }}
                      onMouseDown={(e) =>
                        handleEventMouseDown(e, item, {
                          kind: 'expression',
                          id: ev.id,
                          originX: e.clientX,
                          origTime: ev.time,
                        })
                      }
                      onContextMenu={(e) => handleEventContextMenu(e, item, ev.time)}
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
                  const item: SelectedTimelineItem = { kind: 'hotkey', id: hk.id };
                  const isSel = selectedKeySet.has(itemKey(item));
                  return (
                    <div
                      key={hk.id}
                      style={{ left: `${left}px`, top: `${top}px`, height: '21px' }}
                      onMouseDown={(e) =>
                        handleEventMouseDown(e, item, {
                          kind: 'hotkey',
                          id: hk.id,
                          originX: e.clientX,
                          origTime: hk.time,
                        })
                      }
                      onContextMenu={(e) => handleEventContextMenu(e, item, hk.time)}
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

              {/* 半透明蓝色虚线框选矩形（Marquee Box） */}
              {marqueeBox && (
                <div
                  className="pointer-events-none absolute z-40 border border-dashed border-sky-400 bg-sky-500/15 shadow-[0_0_12px_rgba(56,189,248,0.25)]"
                  style={{
                    left: `${marqueeBox.x0}px`,
                    top: `${marqueeBox.y0}px`,
                    width: `${Math.max(2, marqueeBox.x1 - marqueeBox.x0)}px`,
                    height: `${Math.max(2, marqueeBox.y1 - marqueeBox.y0)}px`,
                  }}
                />
              )}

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

      {/* 多场景右键菜单 */}
      <TimelineContextMenu
        menu={contextMenu}
        selectedItems={selectedItems}
        onClose={() => setContextMenu(null)}
        onSeek={onSeek}
        onDuplicateItemAtPlayhead={handleDuplicateItemAtPlayhead}
        onDeleteItems={onDeleteItems}
        onClearSelection={() => onSelectItems([])}
        onSetLoopIn={(t) =>
          onUpdateLoop(t, Math.max(t + 0.5, playback.loop_end || duration), true)
        }
        onSetLoopOut={(t) =>
          onUpdateLoop(Math.min(playback.loop_start, Math.max(0, t - 0.5)), Math.max(0.2, t), true)
        }
        onSetLoopRange={(s, e) => onUpdateLoop(s, Math.max(s + 0.2, e), true)}
        onClearLoop={() => onUpdateLoop(0, duration, false)}
        onFitZoom={handleFitZoom}
        onAddEmotionAt={addEmotionAt}
        onAddGestureAt={addGestureAt}
        onAddGazeAt={addGazeAt}
        onAddExpressionAt={addExpressionAt}
        onAddHotkeyAt={addHotkeyAt}
        onClearTrack={handleClearTrack}
      />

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
