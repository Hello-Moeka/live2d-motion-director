import React, { useEffect, useState } from 'react';
import { Bot, KeyRound, Save, Trash2, X } from 'lucide-react';
import type { PublicConfig } from '../types/api';

interface LLMSettingsModalProps {
  open: boolean;
  config: PublicConfig | null;
  onClose: () => void;
  onSave: (payload: Record<string, unknown>) => Promise<void>;
}

const PROVIDER_PRESETS = [
  { name: 'OpenAI', baseUrl: 'https://api.openai.com/v1', model: 'gpt-4o-mini' },
  { name: 'DeepSeek', baseUrl: 'https://api.deepseek.com/v1', model: 'deepseek-chat' },
  { name: '本地 Ollama', baseUrl: 'http://127.0.0.1:11434/v1', model: 'qwen2.5:14b' },
];

export const LLMSettingsModal: React.FC<LLMSettingsModalProps> = ({
  open,
  config,
  onClose,
  onSave,
}) => {
  const [enabled, setEnabled] = useState(false);
  const [baseUrl, setBaseUrl] = useState('https://api.openai.com/v1');
  const [model, setModel] = useState('gpt-4o-mini');
  const [apiKey, setApiKey] = useState('');
  const [temperature, setTemperature] = useState(0.4);
  const [timeoutSec, setTimeoutSec] = useState(30);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (!config || !open) return;
    setEnabled(config.llm_enabled);
    setBaseUrl(config.llm_base_url);
    setModel(config.llm_model);
    setTemperature(config.llm_temperature);
    setTimeoutSec(config.llm_timeout_sec);
    setApiKey('');
  }, [config, open]);

  if (!open) return null;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    try {
      await onSave({
        llm_enabled: enabled,
        llm_base_url: baseUrl.trim(),
        llm_model: model.trim(),
        llm_temperature: temperature,
        llm_timeout_sec: timeoutSec,
        ...(apiKey.trim() ? { llm_api_key: apiKey.trim() } : {}),
      });
      onClose();
    } finally {
      setSaving(false);
    }
  };

  const handleClearKey = async () => {
    setSaving(true);
    try {
      await onSave({ clear_llm_api_key: true });
      setApiKey('');
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-4">
      <form
        onSubmit={handleSubmit}
        className="w-full max-w-lg rounded-xl border border-studio-border bg-studio-panel shadow-2xl overflow-hidden"
      >
        <div className="flex items-center justify-between border-b border-studio-border px-5 py-3.5">
          <div className="flex items-center gap-2">
            <Bot className="h-4 w-4 text-violet-300" />
            <h2 className="text-sm font-semibold text-slate-100">OpenAI 兼容 LLM 智能导演配置</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-md p-1 text-slate-400 hover:bg-studio-elevated hover:text-slate-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-4 p-5 text-xs">
          <div className="flex items-center justify-between rounded-lg border border-studio-border bg-[#0c1019] px-3.5 py-2.5">
            <div>
              <div className="font-medium text-slate-100">启用 LLM 导演编排</div>
              <div className="text-[11px] text-studio-muted">
                结合台本情绪、音乐结构与模型真实 `.exp3.json` 表情目录生成表演剧本；失败自动降级本地基线
              </div>
            </div>
            <input
              type="checkbox"
              checked={enabled}
              onChange={(e) => setEnabled(e.target.checked)}
              className="h-4 w-4 accent-violet-500 cursor-pointer"
            />
          </div>

          <div>
            <div className="mb-1.5 text-[11px] text-studio-muted">快速填充兼容端点</div>
            <div className="flex gap-2">
              {PROVIDER_PRESETS.map((p) => (
                <button
                  key={p.name}
                  type="button"
                  onClick={() => {
                    setBaseUrl(p.baseUrl);
                    setModel(p.model);
                  }}
                  className="rounded-md border border-studio-border bg-studio-elevated px-2.5 py-1 text-[11px] text-slate-200 hover:border-violet-400/60"
                >
                  {p.name}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="sm:col-span-2">
              <label className="mb-1 block text-slate-300">API Base URL</label>
              <input
                type="text"
                value={baseUrl}
                onChange={(e) => setBaseUrl(e.target.value)}
                className="w-full rounded-lg border border-studio-border bg-[#0b0f17] px-3 py-2 font-mono text-xs text-slate-100 focus:border-violet-400 focus:outline-none"
              />
            </div>

            <div>
              <label className="mb-1 block text-slate-300">模型名称 (Model)</label>
              <input
                type="text"
                value={model}
                onChange={(e) => setModel(e.target.value)}
                className="w-full rounded-lg border border-studio-border bg-[#0b0f17] px-3 py-2 font-mono text-xs text-slate-100 focus:border-violet-400 focus:outline-none"
              />
            </div>

            <div>
              <label className="mb-1 block text-slate-300">
                采样温度 ({temperature.toFixed(2)}) · 超时 ({timeoutSec}s)
              </label>
              <div className="flex items-center gap-2">
                <input
                  type="range"
                  min={0}
                  max={1.2}
                  step={0.05}
                  value={temperature}
                  onChange={(e) => setTemperature(Number(e.target.value))}
                  className="studio-slider flex-1"
                />
                <input
                  type="number"
                  min={5}
                  max={180}
                  value={timeoutSec}
                  onChange={(e) => setTimeoutSec(Number(e.target.value) || 30)}
                  className="w-14 rounded border border-studio-border bg-[#0b0f17] px-1.5 py-1 text-center font-mono text-[11px] text-slate-200"
                />
              </div>
            </div>

            <div className="sm:col-span-2">
              <div className="mb-1 flex items-center justify-between">
                <label className="flex items-center gap-1 text-slate-300">
                  <KeyRound className="h-3.5 w-3.5 text-amber-300" />
                  <span>API Key（仅保存在本机，永不回显明文）</span>
                </label>
                {config?.llm_api_key_configured && (
                  <button
                    type="button"
                    onClick={() => void handleClearKey()}
                    className="flex items-center gap-1 text-[11px] text-rose-300 hover:underline"
                  >
                    <Trash2 className="h-3 w-3" />
                    清除已存密钥 ({config.llm_api_key_masked})
                  </button>
                )}
              </div>
              <input
                type="password"
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder={
                  config?.llm_api_key_configured
                    ? `已配置 (${config.llm_api_key_masked})，留空保持不变`
                    : 'sk-...（本地 Ollama 可随意填写如 ollama）'
                }
                className="w-full rounded-lg border border-studio-border bg-[#0b0f17] px-3 py-2 font-mono text-xs text-slate-100 focus:border-violet-400 focus:outline-none"
              />
            </div>
          </div>
        </div>

        <div className="flex justify-end gap-2 border-t border-studio-border bg-[#0d111a] px-5 py-3">
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-studio-border px-3.5 py-1.5 text-xs text-slate-300 hover:bg-studio-elevated"
          >
            取消
          </button>
          <button
            type="submit"
            disabled={saving}
            className="flex items-center gap-1.5 rounded-lg bg-violet-500 px-4 py-1.5 text-xs font-semibold text-white hover:bg-violet-400 disabled:opacity-50"
          >
            <Save className="h-3.5 w-3.5" />
            <span>{saving ? '保存中...' : '保存配置'}</span>
          </button>
        </div>
      </form>
    </div>
  );
};
