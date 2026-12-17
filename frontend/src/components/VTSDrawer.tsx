import React, { useEffect, useState } from 'react';
import {
  Activity,
  CheckCircle2,
  CircleDashed,
  Eye,
  Layers,
  Loader2,
  Plug,
  RefreshCw,
  Smile,
  Sparkles,
  Unplug,
  Waves,
  X,
  Zap,
} from 'lucide-react';
import type {
  ParameterBindingCheckItem,
  VTSConnectionStatus,
  VTSDriverMode,
  VTSModelCapabilities,
} from '../types/api';

interface VTSDrawerProps {
  open: boolean;
  onClose: () => void;
  status: VTSConnectionStatus;
  capabilities: VTSModelCapabilities | null;
  checklist: ParameterBindingCheckItem[];
  onConnect: (wsUrl: string) => Promise<void>;
  onDisconnect: () => Promise<void>;
  onRefreshCapabilities: () => Promise<void>;
  onSwitchMode: (mode: VTSDriverMode) => Promise<void>;
  onRegisterParams: () => Promise<void>;
  onTestPulse: (pulse: 'nod' | 'blink' | 'lipsync' | 'smile' | 'body_sway') => Promise<void>;
  onToggleExpression: (file: string, active: boolean) => Promise<void>;
  onTriggerHotkey: (hotkeyId: string) => Promise<void>;
}

const PULSE_BUTTONS: Array<{
  id: 'nod' | 'blink' | 'lipsync' | 'smile' | 'body_sway';
  label: string;
  sub: string;
  icon: React.ReactNode;
}> = [
  { id: 'nod', label: '点头测试', sub: 'FaceAngleY + VOR', icon: <Activity className="h-3.5 w-3.5" /> },
  { id: 'blink', label: '眨眼测试', sub: '快闭慢睁双目异步', icon: <Eye className="h-3.5 w-3.5" /> },
  { id: 'lipsync', label: '口型测试', sub: 'MouthOpen / VBridger', icon: <Waves className="h-3.5 w-3.5" /> },
  { id: 'smile', label: '微笑口型测试', sub: 'MouthSmile + 笑眼', icon: <Smile className="h-3.5 w-3.5" /> },
  { id: 'body_sway', label: '九轴律动测试', sub: 'SimBodyAngleX/Z + 呼吸', icon: <Sparkles className="h-3.5 w-3.5" /> },
];

export const VTSDrawer: React.FC<VTSDrawerProps> = ({
  open,
  onClose,
  status,
  capabilities,
  checklist,
  onConnect,
  onDisconnect,
  onRefreshCapabilities,
  onSwitchMode,
  onRegisterParams,
  onTestPulse,
  onToggleExpression,
  onTriggerHotkey,
}) => {
  const [wsUrl, setWsUrl] = useState(status.ws_url || 'ws://127.0.0.1:8001');
  const [busy, setBusy] = useState<string | null>(null);

  useEffect(() => {
    if (status.ws_url) setWsUrl(status.ws_url);
  }, [status.ws_url]);

  if (!open) return null;

  const runAction = async (key: string, fn: () => Promise<void>) => {
    setBusy(key);
    try {
      await fn();
    } finally {
      setBusy(null);
    }
  };

  const registeredCount = checklist.filter((item) => item.registered).length;

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/65 backdrop-blur-sm">
      <div className="flex h-full w-full max-w-2xl flex-col border-l border-studio-border bg-studio-panel shadow-2xl">
        {/* 头部 */}
        <div className="flex items-center justify-between border-b border-studio-border bg-[#0d111a] px-5 py-3.5">
          <div>
            <h2 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <Layers className="h-4 w-4 text-emerald-400" />
              <span>VTube Studio 连接与双模式驱动配置向导</span>
            </h2>
            <p className="mt-0.5 text-[11px] text-studio-muted">
              支持标准默认追踪参数直驱，或一键注册 12 项独立九轴 / VBridger 自定义增强参数
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-md p-1.5 text-slate-400 hover:bg-studio-elevated hover:text-slate-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* 内容滚动区 */}
        <div className="flex-1 overflow-y-auto p-5 space-y-5 text-xs">
          {/* 1. 连接控制与状态 */}
          <section className="rounded-xl border border-studio-border bg-[#0c1019] p-4 space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <span
                  className={`h-2.5 w-2.5 rounded-full ${
                    status.connected
                      ? 'bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.85)]'
                      : 'bg-slate-500'
                  }`}
                />
                <span className="font-semibold text-slate-100">
                  {status.connected ? '已连接 VTube Studio' : '尚未连接 VTube Studio'}
                </span>
                {status.authenticated && (
                  <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] text-emerald-300 border border-emerald-500/30">
                    已鉴权 {status.vts_version ? `v${status.vts_version}` : ''}
                  </span>
                )}
              </div>
              {status.connected && (
                <button
                  type="button"
                  disabled={busy !== null}
                  onClick={() => void runAction('refresh', onRefreshCapabilities)}
                  className="flex items-center gap-1 rounded-md border border-studio-border bg-studio-elevated px-2.5 py-1 text-[11px] text-slate-300 hover:border-sky-400/50"
                >
                  <RefreshCw className={`h-3 w-3 ${busy === 'refresh' ? 'animate-spin' : ''}`} />
                  <span>重新探测模型</span>
                </button>
              )}
            </div>

            <div className="flex gap-2">
              <input
                type="text"
                value={wsUrl}
                onChange={(e) => setWsUrl(e.target.value)}
                placeholder="ws://127.0.0.1:8001"
                className="flex-1 rounded-lg border border-studio-border bg-studio-panel px-3 py-2 font-mono text-xs text-slate-100 focus:border-sky-400 focus:outline-none"
              />
              {status.connected ? (
                <button
                  type="button"
                  disabled={busy !== null}
                  onClick={() => void runAction('disconnect', onDisconnect)}
                  className="flex items-center gap-1.5 rounded-lg border border-rose-500/50 bg-rose-500/15 px-4 py-2 font-medium text-rose-200 hover:bg-rose-500/25"
                >
                  <Unplug className="h-3.5 w-3.5" />
                  <span>断开连接</span>
                </button>
              ) : (
                <button
                  type="button"
                  disabled={busy !== null}
                  onClick={() => void runAction('connect', () => onConnect(wsUrl))}
                  className="flex items-center gap-1.5 rounded-lg bg-emerald-500 px-4 py-2 font-semibold text-slate-950 hover:bg-emerald-400 disabled:opacity-50"
                >
                  {busy === 'connect' ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Plug className="h-3.5 w-3.5" />
                  )}
                  <span>连接并鉴权</span>
                </button>
              )}
            </div>

            {status.last_error && (
              <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-[11px] text-rose-200">
                {status.last_error}
              </div>
            )}

            {/* 当前模型信息与真实表情/热键 */}
            {capabilities?.model_info.model_loaded && (
              <div className="rounded-lg border border-studio-border bg-studio-panel p-3 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-semibold text-sky-200">
                      当前模型：{capabilities.model_info.model_name}
                    </div>
                    <div className="text-[10px] text-studio-muted font-mono">
                      Live2D 参数 {capabilities.model_info.number_of_live2d_parameters} 个 · ArtMesh{' '}
                      {capabilities.model_info.number_of_live2d_artmeshes} 个 · 默认追踪通道{' '}
                      {capabilities.default_parameters.length} 个
                    </div>
                  </div>
                </div>

                {capabilities.expressions.length > 0 && (
                  <div>
                    <div className="mb-1 text-[10px] text-studio-muted">
                      模型可用 `.exp3.json` 表情（点击可直接测试切换）
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {capabilities.expressions.map((expr) => (
                        <button
                          key={expr.file}
                          type="button"
                          onClick={() => void onToggleExpression(expr.file, !expr.active)}
                          className={`rounded-md border px-2 py-1 text-[11px] transition ${
                            expr.active
                              ? 'border-amber-400/70 bg-amber-400/20 text-amber-200'
                              : 'border-studio-border bg-studio-elevated text-slate-300 hover:border-sky-400/50'
                          }`}
                        >
                          {expr.name || expr.file}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {capabilities.hotkeys.length > 0 && (
                  <div>
                    <div className="mb-1 text-[10px] text-studio-muted">模型可用热键（点击触发）</div>
                    <div className="flex flex-wrap gap-1.5">
                      {capabilities.hotkeys.map((hk) => (
                        <button
                          key={hk.hotkey_id}
                          type="button"
                          onClick={() => void onTriggerHotkey(hk.hotkey_id)}
                          className="flex items-center gap-1 rounded-md border border-studio-border bg-studio-elevated px-2 py-1 text-[11px] text-slate-300 hover:border-violet-400/60"
                        >
                          <Zap className="h-3 w-3 text-violet-300" />
                          <span>{hk.name || hk.hotkey_id}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </section>

          {/* 2. 双模式驱动切换 */}
          <section className="space-y-2.5">
            <h3 className="text-xs font-semibold text-slate-200">驱动模式选择</h3>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <button
                type="button"
                onClick={() => void runAction('mode_std', () => onSwitchMode('standard'))}
                className={`rounded-xl border p-3.5 text-left transition ${
                  status.driver_mode === 'standard'
                    ? 'border-sky-400 bg-sky-500/12 shadow-[0_0_0_1px_rgba(56,189,248,0.3)]'
                    : 'border-studio-border bg-[#0c1019] hover:border-slate-500'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-slate-100">标准兼容模式</span>
                  {status.driver_mode === 'standard' && (
                    <span className="rounded bg-sky-500/20 px-1.5 py-0.5 text-[10px] text-sky-300">
                      当前生效
                    </span>
                  )}
                </div>
                <p className="mt-1.5 text-[11px] leading-relaxed text-slate-400">
                  零模型改配，直接映射 VTS 默认面捕输入（FaceAngle/Position、MouthOpen/Smile、EyeOpen/XY、Brows），适合任何模型即连即用。
                </p>
              </button>

              <button
                type="button"
                onClick={() => void runAction('mode_enh', () => onSwitchMode('enhanced'))}
                className={`rounded-xl border p-3.5 text-left transition ${
                  status.driver_mode === 'enhanced'
                    ? 'border-fuchsia-400 bg-fuchsia-500/12 shadow-[0_0_0_1px_rgba(232,121,249,0.3)]'
                    : 'border-studio-border bg-[#0c1019] hover:border-slate-500'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-slate-100">独立九轴 / VBridger 增强模式</span>
                  {status.driver_mode === 'enhanced' && (
                    <span className="rounded bg-fuchsia-500/20 px-1.5 py-0.5 text-[10px] text-fuchsia-200">
                      当前生效
                    </span>
                  )}
                </div>
                <p className="mt-1.5 text-[11px] leading-relaxed text-slate-400">
                  额外注入 12 个自定义参数（独立身体三轴 SimBodyAngleX/Y/Z、呼吸 SimBreath、VBridger 精细口型与眉形），彻底解耦头身相位滞后！
                </p>
              </button>
            </div>
          </section>

          {/* 3. 单项动作测试脉冲 */}
          <section className="space-y-2.5">
            <h3 className="text-xs font-semibold text-slate-200">单项动作与口型测试脉冲</h3>
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
              {PULSE_BUTTONS.map((btn) => (
                <button
                  key={btn.id}
                  type="button"
                  disabled={busy !== null}
                  onClick={() => void runAction(`pulse_${btn.id}`, () => onTestPulse(btn.id))}
                  className="flex items-center gap-2 rounded-lg border border-studio-border bg-[#0c1019] px-3 py-2 text-left hover:border-sky-400/60 hover:bg-studio-elevated disabled:opacity-50 transition"
                >
                  <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-sky-500/15 text-sky-300">
                    {busy === `pulse_${btn.id}` ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      btn.icon
                    )}
                  </div>
                  <div className="min-w-0">
                    <div className="font-medium text-slate-100">{btn.label}</div>
                    <div className="truncate text-[10px] text-studio-muted">{btn.sub}</div>
                  </div>
                </button>
              ))}
            </div>
          </section>

          {/* 4. 自定义参数一键注册与绑定核对清单 */}
          <section className="space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-xs font-semibold text-slate-200">
                  增强自定义参数注册与 VTS 绑定核对清单 ({registeredCount}/{checklist.length})
                </h3>
                <p className="text-[10px] text-studio-muted">
                  点击注册后，请在 VTS「模型设置 → 参数映射」中将右侧 Live2D 参数的 Input 选为对应的 `Sim*` 参数。
                </p>
              </div>
              <button
                type="button"
                disabled={busy !== null}
                onClick={() => void runAction('register', onRegisterParams)}
                className="flex items-center gap-1.5 rounded-lg bg-fuchsia-500 px-3 py-1.5 text-xs font-semibold text-white hover:bg-fuchsia-400 disabled:opacity-50"
              >
                {busy === 'register' ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Sparkles className="h-3.5 w-3.5" />
                )}
                <span>一键注册 12 项自定义参数</span>
              </button>
            </div>

            <div className="overflow-hidden rounded-xl border border-studio-border bg-[#0c1019]">
              <table className="w-full text-left text-[11px]">
                <thead className="border-b border-studio-border bg-studio-elevated/70 text-[10px] text-slate-400">
                  <tr>
                    <th className="px-3 py-2">状态</th>
                    <th className="px-3 py-2">VTS 自定义 Input 参数</th>
                    <th className="px-3 py-2">推荐绑定 Live2D 目标</th>
                    <th className="px-3 py-2 text-right">范围</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-studio-border/60">
                  {checklist.map((item) => (
                    <tr key={item.name} className="hover:bg-studio-elevated/40">
                      <td className="px-3 py-2">
                        {item.registered ? (
                          <span className="inline-flex items-center gap-1 text-emerald-300">
                            <CheckCircle2 className="h-3.5 w-3.5" />
                            <span>已注册</span>
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 text-slate-500">
                            <CircleDashed className="h-3.5 w-3.5" />
                            <span>待注册</span>
                          </span>
                        )}
                      </td>
                      <td className="px-3 py-2">
                        <div className="font-mono font-medium text-slate-100">{item.name}</div>
                        <div className="text-[10px] text-studio-muted">{item.explanation}</div>
                      </td>
                      <td className="px-3 py-2 font-mono text-sky-300">
                        {item.recommended_live2d_target}
                      </td>
                      <td className="px-3 py-2 text-right font-mono text-slate-400">
                        [{item.min}, {item.max}]
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
};
