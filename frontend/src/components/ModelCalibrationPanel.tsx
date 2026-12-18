import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  BookmarkPlus,
  Check,
  ChevronDown,
  ChevronRight,
  Crosshair,
  Eye,
  FolderHeart,
  Link2,
  Lock,
  RotateCcw,
  ShieldCheck,
  SlidersHorizontal,
  Trash2,
} from 'lucide-react';
import type {
  CalibrationParameterMeta,
  CalibrationPresetListResponse,
  CalibrationStateResponse,
  ModelCalibration,
  ParameterRangeOverride,
  VisualCenterConfig,
  VTSModelCapabilities,
} from '../types/api';

const OUTFIT_ACCESSORY_KEYWORDS = [
  '衣', '服', '装', '外套', '帽', '发', '眼镜', '配饰', '饰', '耳', '尾', '翅', '武器', '背景', '换装', '脱',
  'outfit', 'cloth', 'dress', 'coat', 'jacket', 'hair', 'hat', 'glasses', 'accessory', 'acc', 'wing', 'tail', 'weapon', 'bg', 'background',
];

function isLikelyOutfitOrAccessory(text: string): boolean {
  const lower = text.toLowerCase();
  return OUTFIT_ACCESSORY_KEYWORDS.some((kw) => lower.includes(kw));
}

export interface CalibrationBoundaryPreview {
  paramId: string;
  value: number;
  extraValues?: Record<string, number>;
}

interface ModelCalibrationPanelProps {
  calibrationState: CalibrationStateResponse | null;
  calibrationPresets: CalibrationPresetListResponse | null;
  capabilities: VTSModelCapabilities | null;
  vtsConnected: boolean;
  onUpdateCalibration: (
    next: ModelCalibration,
    boundaryPreview?: CalibrationBoundaryPreview,
  ) => void;
  onPreviewParam: (
    paramId: string,
    value: number,
    extraValues?: Record<string, number>,
  ) => void;
  onResetCalibration: () => Promise<void>;
  onSaveModelPreset: (payload: { name: string; model_name: string }) => Promise<void>;
  onApplyModelPreset: (presetId: string) => Promise<void>;
  onDeleteModelPreset: (presetId: string) => Promise<void>;
}

const GROUP_ORDER: Array<{ key: 'mouth' | 'eyes' | 'body'; title: string }> = [
  { key: 'mouth', title: '口型范围' },
  { key: 'eyes', title: '眼睛与眉毛' },
  { key: 'body', title: '头部与身体九轴' },
];

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function roundStep(v: number, step: number): number {
  const digits = step < 0.1 ? 2 : step < 1 ? 1 : 0;
  return Number(v.toFixed(digits));
}

export const ModelCalibrationPanel: React.FC<ModelCalibrationPanelProps> = ({
  calibrationState,
  calibrationPresets,
  capabilities,
  vtsConnected,
  onUpdateCalibration,
  onPreviewParam,
  onResetCalibration,
  onSaveModelPreset,
  onApplyModelPreset,
  onDeleteModelPreset,
}) => {
  const [openGroups, setOpenGroups] = useState<Record<string, boolean>>({
    mouth: true,
    eyes: true,
    body: false,
    protection: true,
    otherModels: false,
  });
  const [linkEyes, setLinkEyes] = useState(true);
  const [liveBoundaryPreview, setLiveBoundaryPreview] = useState(true);
  const [resetting, setResetting] = useState(false);

  const detectedModelName =
    (vtsConnected && capabilities?.model_info?.model_loaded && capabilities.model_info.model_name) ||
    calibrationPresets?.current_model_name ||
    '默认模型';
  const [presetModelName, setPresetModelName] = useState(detectedModelName);
  const [presetName, setPresetName] = useState(detectedModelName);
  const [savingModelPreset, setSavingModelPreset] = useState(false);

  useEffect(() => {
    setPresetModelName(detectedModelName);
    setPresetName(detectedModelName);
  }, [detectedModelName]);

  const padRef = useRef<HTMLDivElement | null>(null);
  const draggingPadRef = useRef(false);
  const calibrationRef = useRef<ModelCalibration | null>(null);
  calibrationRef.current = calibrationState?.calibration ?? null;

  const calibration = calibrationState?.calibration ?? null;
  const parameters = calibrationState?.parameters ?? [];

  const groupedParams = useMemo(() => {
    const map: Record<'mouth' | 'eyes' | 'body', CalibrationParameterMeta[]> = {
      mouth: [],
      eyes: [],
      body: [],
    };
    for (const p of parameters) {
      map[p.group]?.push(p);
    }
    return map;
  }, [parameters]);

  const updateVisualCenter = (patch: Partial<VisualCenterConfig>) => {
    const cur = calibrationRef.current;
    if (!cur) return;
    onUpdateCalibration({
      ...cur,
      visual_center: {
        ...cur.visual_center,
        ...patch,
      },
    });
  };

  // 2D 十字准星拖拽更新视觉中心
  const applyPadPointer = (clientX: number, clientY: number) => {
    const pad = padRef.current;
    if (!pad) return;
    const rect = pad.getBoundingClientRect();
    const nx = ((clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1; // [-1, 1]
    const ny = 1 - ((clientY - rect.top) / Math.max(1, rect.height)) * 2; // [-1, 1], 上为正
    const gazeX = Number(clamp(nx * 0.6, -0.6, 0.6).toFixed(2));
    const gazeY = Number(clamp(ny * 0.6, -0.6, 0.6).toFixed(2));
    updateVisualCenter({ gaze_x: gazeX, gaze_y: gazeY });
  };

  useEffect(() => {
    const handleMove = (e: MouseEvent) => {
      if (!draggingPadRef.current) return;
      applyPadPointer(e.clientX, e.clientY);
    };
    const handleUp = () => {
      draggingPadRef.current = false;
    };
    window.addEventListener('mousemove', handleMove);
    window.addEventListener('mouseup', handleUp);
    return () => {
      window.removeEventListener('mousemove', handleMove);
      window.removeEventListener('mouseup', handleUp);
    };
  });

  if (!calibrationState || !calibration) {
    return (
      <div className="rounded-xl border border-dashed border-studio-border p-5 text-center text-xs text-studio-muted">
        正在加载模型参数校准配置...
      </div>
    );
  }

  const vc = calibration.visual_center;
  const reticleLeftPct = ((vc.gaze_x / 0.6 + 1) / 2) * 100;
  const reticleTopPct = ((1 - vc.gaze_y / 0.6) / 2) * 100;

  const getEffectiveRange = (meta: CalibrationParameterMeta) => {
    const ov = calibration.overrides[meta.param_id];
    if (ov && ov.enabled) {
      return { min: ov.out_min, max: ov.out_max, offset: ov.offset, customized: true };
    }
    return {
      min: meta.default_min,
      max: meta.default_max,
      offset: 0,
      customized: false,
    };
  };

  const applyParamRange = (
    meta: CalibrationParameterMeta,
    nextMin: number,
    nextMax: number,
    previewValue?: number,
  ) => {
    const lo = roundStep(clamp(Math.min(nextMin, nextMax), meta.base_min, meta.base_max), meta.step);
    const hi = roundStep(clamp(Math.max(nextMin, nextMax), meta.base_min, meta.base_max), meta.step);

    const nextOverrides: Record<string, ParameterRangeOverride> = {
      ...calibration.overrides,
      [meta.param_id]: {
        param_id: meta.param_id,
        enabled: true,
        out_min: lo,
        out_max: hi,
        offset: calibration.overrides[meta.param_id]?.offset ?? 0,
      },
    };

    const isEyeParam = meta.param_id === 'EyeOpenLeft' || meta.param_id === 'EyeOpenRight';
    const siblingEyeId = meta.param_id === 'EyeOpenLeft' ? 'EyeOpenRight' : 'EyeOpenLeft';

    // 左右眼联动调节
    if (linkEyes && isEyeParam) {
      nextOverrides[siblingEyeId] = {
        param_id: siblingEyeId,
        enabled: true,
        out_min: lo,
        out_max: hi,
        offset: calibration.overrides[siblingEyeId]?.offset ?? 0,
      };
    }

    const boundaryPreview: CalibrationBoundaryPreview | undefined =
      liveBoundaryPreview && previewValue !== undefined
        ? {
            paramId: meta.param_id,
            value: previewValue,
            extraValues: linkEyes && isEyeParam ? { [siblingEyeId]: previewValue } : undefined,
          }
        : undefined;

    onUpdateCalibration(
      {
        ...calibration,
        overrides: nextOverrides,
      },
      boundaryPreview,
    );
  };

  const triggerBoundaryPreview = (meta: CalibrationParameterMeta, value: number) => {
    const isEyeParam = meta.param_id === 'EyeOpenLeft' || meta.param_id === 'EyeOpenRight';
    const siblingEyeId = meta.param_id === 'EyeOpenLeft' ? 'EyeOpenRight' : 'EyeOpenLeft';
    onPreviewParam(
      meta.param_id,
      value,
      linkEyes && isEyeParam ? { [siblingEyeId]: value } : undefined,
    );
  };

  const resetSingleParam = (paramId: string) => {
    const nextOverrides = { ...calibration.overrides };
    delete nextOverrides[paramId];
    if (linkEyes && (paramId === 'EyeOpenLeft' || paramId === 'EyeOpenRight')) {
      delete nextOverrides[paramId === 'EyeOpenLeft' ? 'EyeOpenRight' : 'EyeOpenLeft'];
    }
    onUpdateCalibration({
      ...calibration,
      overrides: nextOverrides,
    });
  };

  const handleResetAll = async () => {
    setResetting(true);
    try {
      await onResetCalibration();
    } finally {
      setResetting(false);
    }
  };

  const protectedExprs = calibration.protected_expressions ?? [];
  const protectedHks = calibration.protected_hotkeys ?? [];

  const toggleProtectedExpression = (file: string) => {
    const exists = protectedExprs.includes(file);
    const next = exists
      ? protectedExprs.filter((item) => item !== file)
      : [...protectedExprs, file];
    onUpdateCalibration({
      ...calibration,
      protected_expressions: next,
    });
  };

  const toggleProtectedHotkey = (hotkeyId: string) => {
    const exists = protectedHks.includes(hotkeyId);
    const next = exists
      ? protectedHks.filter((item) => item !== hotkeyId)
      : [...protectedHks, hotkeyId];
    onUpdateCalibration({
      ...calibration,
      protected_hotkeys: next,
    });
  };

  const discoveredExprs = capabilities?.expressions ?? [];
  const discoveredHks = capabilities?.hotkeys ?? [];

  const allModelPresets = calibrationPresets?.presets ?? [];
  const curModelKey = detectedModelName.trim().toLowerCase();
  const currentModelPresets = allModelPresets.filter(
    (p) => p.model_name.trim().toLowerCase() === curModelKey,
  );
  const otherModelPresets = allModelPresets.filter(
    (p) => p.model_name.trim().toLowerCase() !== curModelKey,
  );

  const handleSaveModelPresetClick = async (e: React.FormEvent) => {
    e.preventDefault();
    const targetName = presetName.trim() || detectedModelName;
    const targetModel = presetModelName.trim() || detectedModelName;
    setSavingModelPreset(true);
    try {
      await onSaveModelPreset({ name: targetName, model_name: targetModel });
    } finally {
      setSavingModelPreset(false);
    }
  };

  return (
    <div className="space-y-4 text-xs">
      {/* 0. 基于 Live2D 模型名的专属适配预设管理卡 */}
      <section className="rounded-xl border border-fuchsia-500/35 bg-[#130e1c] p-3 space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 font-semibold text-fuchsia-200">
            <FolderHeart className="h-3.5 w-3.5 text-fuchsia-400" />
            <span>Live2D 模型专属适配预设</span>
          </div>
          <span className="rounded-full border border-fuchsia-400/35 bg-fuchsia-500/15 px-1.5 py-0.5 text-[9px] text-fuchsia-200 truncate max-w-[120px]">
            {detectedModelName}
          </span>
        </div>

        <form onSubmit={handleSaveModelPresetClick} className="space-y-1.5">
          {!vtsConnected && (
            <div className="flex items-center gap-1.5">
              <span className="w-14 shrink-0 text-[10px] text-studio-muted">模型名称</span>
              <input
                type="text"
                value={presetModelName}
                onChange={(e) => setPresetModelName(e.target.value)}
                placeholder="手动输入 Live2D 模型名"
                className="flex-1 rounded border border-studio-border bg-[#090d15] px-2 py-1 text-[11px] text-slate-100 focus:border-fuchsia-400 focus:outline-none"
              />
            </div>
          )}
          <div className="flex items-center gap-1.5">
            <input
              type="text"
              value={presetName}
              onChange={(e) => setPresetName(e.target.value)}
              placeholder={`${detectedModelName} · 唱歌机位`}
              className="flex-1 rounded border border-studio-border bg-[#090d15] px-2 py-1 text-[11px] text-slate-100 focus:border-fuchsia-400 focus:outline-none"
            />
            <button
              type="submit"
              disabled={savingModelPreset}
              className="flex shrink-0 items-center gap-1 rounded-md bg-fuchsia-500 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-fuchsia-400 disabled:opacity-50 transition"
              title="将当前视觉中心 + 16项参数 Min/Max + 换装保护锁保存为此 Live2D 模型专属预设"
            >
              <BookmarkPlus className="h-3.5 w-3.5" />
              <span>{savingModelPreset ? '保存中' : '保存预设'}</span>
            </button>
          </div>
        </form>

        {/* 当前模型专属预设（置顶高亮） */}
        {currentModelPresets.length > 0 ? (
          <div className="space-y-1">
            <div className="text-[10px] font-medium text-fuchsia-300">
              当前模型专属预设（{currentModelPresets.length}）
            </div>
            <div className="space-y-1">
              {currentModelPresets.map((p) => (
                <div
                  key={p.id}
                  className="flex items-center justify-between gap-1.5 rounded-lg border border-fuchsia-400/45 bg-fuchsia-500/12 px-2 py-1.5"
                >
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-[11px] font-semibold text-fuchsia-100">
                      {p.name}
                    </div>
                    <div className="truncate text-[9px] text-fuchsia-300/75">
                      {p.model_name} · 视觉中心 ({p.calibration.visual_center.gaze_x.toFixed(2)},{' '}
                      {p.calibration.visual_center.gaze_y.toFixed(2)}) ·{' '}
                      {Object.keys(p.calibration.overrides).length} 项参数
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => void onApplyModelPreset(p.id)}
                    className="flex items-center gap-0.5 rounded bg-fuchsia-500/30 border border-fuchsia-400/50 px-2 py-0.5 text-[10px] font-medium text-fuchsia-100 hover:bg-fuchsia-500/45 transition"
                  >
                    <Check className="h-3 w-3" /> 应用
                  </button>
                  <button
                    type="button"
                    onClick={() => void onDeleteModelPreset(p.id)}
                    className="rounded p-1 text-slate-400 hover:bg-rose-500/20 hover:text-rose-300 transition"
                    title="删除此模型适配预设"
                  >
                    <Trash2 className="h-3 w-3" />
                  </button>
                </div>
              ))}
            </div>
          </div>
        ) : (
          <div className="text-[10px] text-studio-muted">
            尚未为「{detectedModelName}」保存适配预设，调好参数后点击上方「保存预设」即可随时一键复用。
          </div>
        )}

        {/* 其他模型预设（折叠可借用） */}
        {otherModelPresets.length > 0 && (
          <div className="border-t border-fuchsia-500/20 pt-1.5">
            <button
              type="button"
              onClick={() =>
                setOpenGroups((prev) => ({ ...prev, otherModels: !prev.otherModels }))
              }
              className="flex w-full items-center justify-between text-[10px] text-slate-300 hover:text-slate-100"
            >
              <span className="flex items-center gap-1">
                {openGroups.otherModels ? (
                  <ChevronDown className="h-3 w-3" />
                ) : (
                  <ChevronRight className="h-3 w-3" />
                )}
                其他模型预设（{otherModelPresets.length} · 可借用至当前模型）
              </span>
            </button>
            {openGroups.otherModels && (
              <div className="mt-1.5 space-y-1 max-h-36 overflow-y-auto pr-0.5">
                {otherModelPresets.map((p) => (
                  <div
                    key={p.id}
                    className="flex items-center justify-between gap-1.5 rounded-md border border-studio-border bg-[#0b0f17] px-2 py-1"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-[10px] font-medium text-slate-200">
                        {p.name}
                      </div>
                      <div className="truncate text-[9px] text-studio-muted">模型：{p.model_name}</div>
                    </div>
                    <button
                      type="button"
                      onClick={() => void onApplyModelPreset(p.id)}
                      className="rounded border border-studio-border bg-studio-elevated px-1.5 py-0.5 text-[10px] text-slate-200 hover:border-sky-400/60 hover:text-sky-200"
                    >
                      应用
                    </button>
                    <button
                      type="button"
                      onClick={() => void onDeleteModelPreset(p.id)}
                      className="rounded p-1 text-slate-500 hover:bg-rose-500/20 hover:text-rose-300"
                      title="删除预设"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </section>

      {/* 当前校准目标模型条 */}
      <div className="flex items-center justify-between rounded-lg border border-studio-border bg-[#0c1019] px-3 py-2">
        <div className="min-w-0">
          <div className="truncate text-[11px] font-semibold text-slate-100">
            {calibrationState.model_name || '默认模型校准档案'}
          </div>
          <div className="text-[10px] text-studio-muted">
            {vtsConnected
              ? 'VTS 已连接 · 调节即时生效（所见即所得）'
              : '当前展示通用默认档案；点击顶部「连接 VTS」后将自动加载该 Live2D 模型已保存的专属校准'}
          </div>
        </div>
        <button
          type="button"
          disabled={resetting}
          onClick={() => void handleResetAll()}
          className="flex shrink-0 items-center gap-1 rounded-md border border-studio-border bg-studio-elevated px-2 py-1 text-[10px] text-slate-300 hover:border-rose-400/50 hover:text-rose-200 transition"
          title="恢复当前模型的视觉中心与全部参数范围为默认值"
        >
          <RotateCcw className="h-3 w-3" />
          <span>全部恢复默认</span>
        </button>
      </div>

      {/* 1. 视觉中心 2D 十字准星 */}
      <section className="rounded-xl border border-sky-500/35 bg-[#0c111d] p-3 space-y-3">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-1.5 font-semibold text-sky-200">
            <Crosshair className="h-3.5 w-3.5 text-sky-400" />
            <span>视觉中心（视线与朝向基准）</span>
          </div>
          <button
            type="button"
            onClick={() =>
              updateVisualCenter({ gaze_x: 0, gaze_y: 0, head_x: 0, head_y: 0, head_z: 0 })
            }
            className="rounded border border-studio-border bg-studio-elevated px-2 py-0.5 text-[10px] text-slate-300 hover:border-sky-400/60 hover:text-sky-200"
          >
            视觉中心回正
          </button>
        </div>

        {/* 2D 十字准星取景框 */}
        <div className="space-y-1.5">
          <div
            ref={padRef}
            onMouseDown={(e) => {
              draggingPadRef.current = true;
              applyPadPointer(e.clientX, e.clientY);
            }}
            className="relative h-36 w-full cursor-crosshair overflow-hidden rounded-lg border border-sky-400/40 bg-[#070a11] select-none"
            title="按住拖动准星调整模型看向的视觉中心位置"
          >
            {/* 网格线 */}
            <div className="pointer-events-none absolute inset-0">
              <div className="absolute inset-x-0 top-1/2 border-t border-sky-400/25" />
              <div className="absolute inset-y-0 left-1/2 border-l border-sky-400/25" />
              <div className="absolute inset-x-0 top-1/4 border-t border-slate-700/30" />
              <div className="absolute inset-x-0 top-3/4 border-t border-slate-700/30" />
              <div className="absolute inset-y-0 left-1/4 border-l border-slate-700/30" />
              <div className="absolute inset-y-0 left-3/4 border-l border-slate-700/30" />
              {/* 中心原点圆圈 */}
              <div className="absolute left-1/2 top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full border border-slate-500/50" />
            </div>

            {/* 方位提示 */}
            <span className="pointer-events-none absolute left-1/2 top-1 -translate-x-1/2 text-[9px] text-slate-500">
              上 (+Y)
            </span>
            <span className="pointer-events-none absolute left-1/2 bottom-1 -translate-x-1/2 text-[9px] text-slate-500">
              下 (-Y)
            </span>
            <span className="pointer-events-none absolute left-1.5 top-1/2 -translate-y-1/2 text-[9px] text-slate-500">
              左
            </span>
            <span className="pointer-events-none absolute right-1.5 top-1/2 -translate-y-1/2 text-[9px] text-slate-500">
              右
            </span>

            {/* 动态准星点 */}
            <div
              className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2"
              style={{ left: `${reticleLeftPct}%`, top: `${reticleTopPct}%` }}
            >
              <div className="h-5 w-5 rounded-full border-2 border-sky-400 bg-sky-400/25 shadow-[0_0_12px_rgba(56,189,248,0.85)] flex items-center justify-center">
                <div className="h-1.5 w-1.5 rounded-full bg-white" />
              </div>
            </div>
          </div>

          <div className="flex items-center justify-between font-mono text-[10px] text-slate-300">
            <span>
              视线 X: <strong className="text-sky-300">{vc.gaze_x.toFixed(2)}</strong>
            </span>
            <span>
              视线 Y: <strong className="text-sky-300">{vc.gaze_y.toFixed(2)}</strong>
            </span>
          </div>
        </div>

        {/* 头部联动开关 + 头部基准角度微调 */}
        <label className="flex cursor-pointer items-center justify-between rounded-md border border-studio-border bg-studio-panel px-2.5 py-1.5 text-[11px]">
          <span className="text-slate-200">头部随视觉中心微偏（自然朝向）</span>
          <input
            type="checkbox"
            checked={vc.link_head_to_gaze}
            onChange={(e) => updateVisualCenter({ link_head_to_gaze: e.target.checked })}
            className="h-3.5 w-3.5 accent-sky-400 cursor-pointer"
          />
        </label>

        <div className="space-y-2 pt-0.5">
          {(
            [
              { key: 'head_x', label: '头部基准 Yaw (左右)' },
              { key: 'head_y', label: '头部基准 Pitch (上下)' },
              { key: 'head_z', label: '头部基准 Roll (歪头)' },
            ] as const
          ).map((axis) => (
            <div key={axis.key} className="space-y-0.5">
              <div className="flex items-center justify-between text-[10px]">
                <span className="text-slate-400">{axis.label}</span>
                <span className="font-mono text-sky-300 tabular-nums">
                  {vc[axis.key] >= 0 ? '+' : ''}
                  {vc[axis.key].toFixed(1)}°
                </span>
              </div>
              <input
                type="range"
                min={-15}
                max={15}
                step={0.5}
                value={vc[axis.key]}
                onChange={(e) => updateVisualCenter({ [axis.key]: Number(e.target.value) })}
                className="studio-slider w-full"
              />
            </div>
          ))}
        </div>
      </section>

      {/* 2. 各参数最大/最小值快速调整 */}
      <section className="space-y-2.5">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-1.5 font-semibold text-slate-200">
            <SlidersHorizontal className="h-3.5 w-3.5 text-fuchsia-300" />
            <span>参数范围快速适配（Min / Max）</span>
          </div>
        </div>

        {/* 快捷联动与实时预览开关 */}
        <div className="grid grid-cols-2 gap-1.5 text-[10px]">
          <label className="flex cursor-pointer items-center justify-between rounded-lg border border-studio-border bg-[#0c1019] px-2 py-1.5">
            <span className="flex items-center gap-1 text-slate-200">
              <Link2 className="h-3 w-3 text-sky-300" /> 左右眼联动
            </span>
            <input
              type="checkbox"
              checked={linkEyes}
              onChange={(e) => setLinkEyes(e.target.checked)}
              className="accent-sky-400 cursor-pointer"
            />
          </label>
          <label
            className="flex cursor-pointer items-center justify-between rounded-lg border border-studio-border bg-[#0c1019] px-2 py-1.5"
            title="拖动 Min/Max 滑块时即时将该边界姿态推送至 VTS 模型便于目测校准"
          >
            <span className="flex items-center gap-1 text-slate-200">
              <Eye className="h-3 w-3 text-emerald-300" /> 实时预览边界
            </span>
            <input
              type="checkbox"
              checked={liveBoundaryPreview}
              onChange={(e) => setLiveBoundaryPreview(e.target.checked)}
              className="accent-emerald-400 cursor-pointer"
            />
          </label>
        </div>

        {/* 折叠分组列表 */}
        {GROUP_ORDER.map((grp) => {
          const items = groupedParams[grp.key] ?? [];
          if (items.length === 0) return null;
          const isOpen = openGroups[grp.key] ?? false;
          const customizedCount = items.filter((m) => calibration.overrides[m.param_id]?.enabled).length;

          return (
            <div
              key={grp.key}
              className="overflow-hidden rounded-xl border border-studio-border bg-[#0c1019]"
            >
              <button
                type="button"
                onClick={() => setOpenGroups((prev) => ({ ...prev, [grp.key]: !prev[grp.key] }))}
                className="flex w-full items-center justify-between px-3 py-2 text-left hover:bg-studio-elevated/50 transition"
              >
                <div className="flex items-center gap-1.5">
                  {isOpen ? (
                    <ChevronDown className="h-3.5 w-3.5 text-sky-300" />
                  ) : (
                    <ChevronRight className="h-3.5 w-3.5 text-slate-400" />
                  )}
                  <span className="font-semibold text-slate-200">{grp.title}</span>
                  <span className="text-[10px] text-studio-muted">({items.length})</span>
                </div>
                {customizedCount > 0 && (
                  <span className="rounded-full bg-fuchsia-500/20 px-1.5 py-0.5 text-[9px] text-fuchsia-200 border border-fuchsia-400/35">
                    已调 {customizedCount}
                  </span>
                )}
              </button>

              {isOpen && (
                <div className="divide-y divide-studio-border/60 border-t border-studio-border">
                  {items.map((meta) => {
                    const eff = getEffectiveRange(meta);
                    return (
                      <div key={meta.param_id} className="p-2.5 space-y-2">
                        <div className="flex items-center justify-between gap-2">
                          <div className="min-w-0">
                            <div className="flex items-center gap-1.5">
                              <span className="font-medium text-slate-100">{meta.label}</span>
                              {eff.customized && (
                                <span className="h-1.5 w-1.5 rounded-full bg-fuchsia-400" />
                              )}
                            </div>
                            <div className="font-mono text-[9px] text-studio-muted">
                              {meta.param_id} · 硬件 [{meta.base_min}, {meta.base_max}]
                            </div>
                          </div>
                          {eff.customized && (
                            <button
                              type="button"
                              onClick={() => resetSingleParam(meta.param_id)}
                              className="rounded px-1.5 py-0.5 text-[10px] text-slate-400 hover:bg-studio-elevated hover:text-slate-100"
                              title="重置该参数范围为默认"
                            >
                              重置
                            </button>
                          )}
                        </div>

                        {/* Min 调节 */}
                        <div className="flex items-center gap-1.5 text-[10px]">
                          <button
                            type="button"
                            onClick={() => triggerBoundaryPreview(meta, eff.min)}
                            className="w-8 shrink-0 rounded border border-studio-border bg-studio-elevated py-0.5 text-center text-[9px] text-slate-300 hover:border-sky-400/60 hover:text-sky-200"
                            title="点击在 VTS 预览当前最小值姿态"
                          >
                            Min
                          </button>
                          <input
                            type="range"
                            min={meta.base_min}
                            max={meta.base_max}
                            step={meta.step}
                            value={eff.min}
                            onChange={(e) => {
                              const v = Number(e.target.value);
                              applyParamRange(meta, v, Math.max(v, eff.max), v);
                            }}
                            className="studio-slider flex-1"
                          />
                          <input
                            type="number"
                            min={meta.base_min}
                            max={meta.base_max}
                            step={meta.step}
                            value={eff.min}
                            onChange={(e) => {
                              const v = Number(e.target.value);
                              if (!Number.isFinite(v)) return;
                              applyParamRange(meta, v, Math.max(v, eff.max), v);
                            }}
                            className="w-12 rounded border border-studio-border bg-[#090d15] px-1 py-0.5 text-right font-mono text-[10px] text-sky-300 tabular-nums"
                          />
                        </div>

                        {/* Max 调节 */}
                        <div className="flex items-center gap-1.5 text-[10px]">
                          <button
                            type="button"
                            onClick={() => triggerBoundaryPreview(meta, eff.max)}
                            className="w-8 shrink-0 rounded border border-studio-border bg-studio-elevated py-0.5 text-center text-[9px] text-slate-300 hover:border-fuchsia-400/60 hover:text-fuchsia-200"
                            title="点击在 VTS 预览当前最大值姿态"
                          >
                            Max
                          </button>
                          <input
                            type="range"
                            min={meta.base_min}
                            max={meta.base_max}
                            step={meta.step}
                            value={eff.max}
                            onChange={(e) => {
                              const v = Number(e.target.value);
                              applyParamRange(meta, Math.min(eff.min, v), v, v);
                            }}
                            className="studio-slider flex-1"
                          />
                          <input
                            type="number"
                            min={meta.base_min}
                            max={meta.base_max}
                            step={meta.step}
                            value={eff.max}
                            onChange={(e) => {
                              const v = Number(e.target.value);
                              if (!Number.isFinite(v)) return;
                              applyParamRange(meta, Math.min(eff.min, v), v, v);
                            }}
                            className="w-12 rounded border border-studio-border bg-[#090d15] px-1 py-0.5 text-right font-mono text-[10px] text-fuchsia-300 tabular-nums"
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          );
        })}
      </section>

      {/* 3. 保留表情 / 换装保护锁（禁止导演误触换装、发饰或常驻动作） */}
      <section className="overflow-hidden rounded-xl border border-amber-500/35 bg-[#12100a]">
        <button
          type="button"
          onClick={() =>
            setOpenGroups((prev) => ({ ...prev, protection: !(prev.protection ?? true) }))
          }
          className="flex w-full items-center justify-between px-3 py-2 text-left hover:bg-amber-500/10 transition"
        >
          <div className="flex items-center gap-1.5">
            {openGroups.protection ? (
              <ChevronDown className="h-3.5 w-3.5 text-amber-300" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5 text-amber-400/70" />
            )}
            <ShieldCheck className="h-3.5 w-3.5 text-amber-300" />
            <span className="font-semibold text-amber-200">保留表情 / 换装保护锁</span>
          </div>
          <span className="rounded-full bg-amber-500/20 px-1.5 py-0.5 text-[9px] text-amber-200 border border-amber-400/35">
            已锁 {protectedExprs.length + protectedHks.length}
          </span>
        </button>

        {openGroups.protection && (
          <div className="border-t border-amber-500/25 p-2.5 space-y-2.5">
            <p className="text-[10px] leading-relaxed text-slate-400">
              勾选锁定的表情或热键将被移出导演可用白名单且播放循环绝不自动触发，防止误关衣服、发饰、背景或常驻表情。
            </p>

            {/* 表情列表 */}
            <div className="space-y-1">
              <div className="text-[10px] font-medium text-slate-300">
                模型表情 (.exp3.json) · {discoveredExprs.length} 项
              </div>
              {discoveredExprs.length === 0 && protectedExprs.length === 0 ? (
                <div className="rounded border border-dashed border-studio-border px-2.5 py-2 text-[10px] text-studio-muted">
                  连接 VTube Studio 后自动列出当前模型的全部表情
                </div>
              ) : (
                <div className="max-h-40 overflow-y-auto space-y-1 pr-0.5">
                  {discoveredExprs.map((expr) => {
                    const locked = protectedExprs.includes(expr.file);
                    const suspected = isLikelyOutfitOrAccessory(`${expr.name} ${expr.file}`);
                    return (
                      <label
                        key={expr.file}
                        className={`flex cursor-pointer items-center justify-between gap-2 rounded-md border px-2 py-1 text-[10px] transition ${
                          locked
                            ? 'border-amber-400/60 bg-amber-500/15 text-amber-100'
                            : 'border-studio-border bg-[#0b0f17] text-slate-300 hover:border-slate-500'
                        }`}
                      >
                        <div className="flex items-center gap-1.5 min-w-0">
                          <input
                            type="checkbox"
                            checked={locked}
                            onChange={() => toggleProtectedExpression(expr.file)}
                            className="accent-amber-400 cursor-pointer"
                          />
                          <span className="truncate font-medium">
                            {expr.name || expr.file}
                          </span>
                        </div>
                        <div className="flex items-center gap-1 shrink-0">
                          {suspected && (
                            <span className="rounded bg-rose-500/20 px-1 py-0.5 text-[9px] text-rose-200 border border-rose-400/35">
                              疑似换装/配饰
                            </span>
                          )}
                          {locked && <Lock className="h-3 w-3 text-amber-300" />}
                        </div>
                      </label>
                    );
                  })}
                  {protectedExprs
                    .filter((f) => !discoveredExprs.some((e) => e.file === f))
                    .map((file) => (
                      <label
                        key={file}
                        className="flex cursor-pointer items-center justify-between gap-2 rounded-md border border-amber-400/50 bg-amber-500/10 px-2 py-1 text-[10px] text-amber-100"
                      >
                        <div className="flex items-center gap-1.5 min-w-0">
                          <input
                            type="checkbox"
                            checked
                            onChange={() => toggleProtectedExpression(file)}
                            className="accent-amber-400 cursor-pointer"
                          />
                          <span className="truncate font-mono">{file}</span>
                        </div>
                        <Lock className="h-3 w-3 shrink-0 text-amber-300" />
                      </label>
                    ))}
                </div>
              )}
            </div>

            {/* 热键列表 */}
            {(discoveredHks.length > 0 || protectedHks.length > 0) && (
              <div className="space-y-1">
                <div className="text-[10px] font-medium text-slate-300">
                  模型热键 (Hotkeys) · {discoveredHks.length} 项
                </div>
                <div className="max-h-32 overflow-y-auto space-y-1 pr-0.5">
                  {discoveredHks.map((hk) => {
                    const locked = protectedHks.includes(hk.hotkey_id);
                    const suspected = isLikelyOutfitOrAccessory(
                      `${hk.name} ${hk.description} ${hk.file}`,
                    );
                    return (
                      <label
                        key={hk.hotkey_id}
                        className={`flex cursor-pointer items-center justify-between gap-2 rounded-md border px-2 py-1 text-[10px] transition ${
                          locked
                            ? 'border-amber-400/60 bg-amber-500/15 text-amber-100'
                            : 'border-studio-border bg-[#0b0f17] text-slate-300 hover:border-slate-500'
                        }`}
                      >
                        <div className="flex items-center gap-1.5 min-w-0">
                          <input
                            type="checkbox"
                            checked={locked}
                            onChange={() => toggleProtectedHotkey(hk.hotkey_id)}
                            className="accent-amber-400 cursor-pointer"
                          />
                          <span className="truncate font-medium">
                            {hk.name || hk.hotkey_id}
                          </span>
                        </div>
                        <div className="flex items-center gap-1 shrink-0">
                          {suspected && (
                            <span className="rounded bg-rose-500/20 px-1 py-0.5 text-[9px] text-rose-200 border border-rose-400/35">
                              疑似换装/配饰
                            </span>
                          )}
                          {locked && <Lock className="h-3 w-3 text-amber-300" />}
                        </div>
                      </label>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
};
