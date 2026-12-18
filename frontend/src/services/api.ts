import type {
  AudioMode,
  CalibrationPresetListResponse,
  CalibrationStateResponse,
  ConfigBundle,
  ConfigBundleImportResponse,
  HealthStatus,
  JobProgress,
  LLMTestResponse,
  ModelCalibration,
  ModelCalibrationPreset,
  ParameterBindingCheckItem,
  PerformanceScript,
  PlaybackState,
  PreviewCurves,
  ProjectMeta,
  ProjectState,
  PublicConfig,
  ScriptUpdateResponse,
  StyleControls,
  StylePresetInfo,
  VTSConnectionStatus,
  VTSDriverMode,
  VTSModelCapabilities,
  WaveformPeaks,
  WSEventEnvelope,
} from '../types/api';

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    headers: init?.body instanceof FormData ? undefined : { 'Content-Type': 'application/json' },
    ...init,
  });
  if (!resp.ok) {
    let detail = `请求失败 (${resp.status})`;
    try {
      const data = (await resp.json()) as { detail?: string };
      if (data?.detail) detail = data.detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return (await resp.json()) as T;
}

export const api = {
  // System & Config
  getHealth: () => requestJson<HealthStatus>('/api/health'),
  getConfig: () => requestJson<PublicConfig>('/api/config'),
  updateConfig: (payload: Record<string, unknown>) =>
    requestJson<PublicConfig>('/api/config', {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),
  testLlmConnection: (payload: {
    llm_base_url?: string;
    llm_model?: string;
    llm_api_key?: string;
    llm_timeout_sec?: number;
  }) =>
    requestJson<LLMTestResponse>('/api/config/test-llm', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getPresets: () => requestJson<StylePresetInfo[]>('/api/presets'),
  createCustomPreset: (payload: {
    name: string;
    description?: string;
    recommended_mode: AudioMode;
    base_preset: string;
    style: StyleControls;
    director_instruction?: string;
  }) =>
    requestJson<StylePresetInfo>('/api/presets/custom', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  deleteCustomPreset: (presetId: string) =>
    requestJson<{ deleted: boolean; preset_id: string }>(`/api/presets/custom/${presetId}`, {
      method: 'DELETE',
    }),
  exportConfigBundle: () => requestJson<ConfigBundle>('/api/config/export-bundle'),
  importConfigBundle: (bundle: ConfigBundle) =>
    requestJson<ConfigBundleImportResponse>('/api/config/import-bundle', {
      method: 'POST',
      body: JSON.stringify(bundle),
    }),

  // VTS
  getVtsStatus: () => requestJson<VTSConnectionStatus>('/api/vts/status'),
  connectVts: (ws_url?: string, driver_mode?: VTSDriverMode) =>
    requestJson<VTSConnectionStatus>('/api/vts/connect', {
      method: 'POST',
      body: JSON.stringify({ ws_url, driver_mode }),
    }),
  disconnectVts: () =>
    requestJson<VTSConnectionStatus>('/api/vts/disconnect', { method: 'POST' }),
  getVtsCapabilities: (refresh = false) =>
    requestJson<VTSModelCapabilities>(`/api/vts/capabilities?refresh=${refresh ? 'true' : 'false'}`),
  setVtsMode: (mode: VTSDriverMode) =>
    requestJson<VTSConnectionStatus>('/api/vts/mode', {
      method: 'POST',
      body: JSON.stringify({ mode }),
    }),
  registerEnhancedParams: () =>
    requestJson<{
      connected: boolean;
      driver_mode: VTSDriverMode;
      registered_count: number;
      total_count: number;
      checklist: ParameterBindingCheckItem[];
      errors: string[];
    }>('/api/vts/register-parameters', { method: 'POST' }),
  getBindingChecklist: () =>
    requestJson<ParameterBindingCheckItem[]>('/api/vts/binding-checklist'),
  sendTestPulse: (
    pulse_type: 'nod' | 'blink' | 'lipsync' | 'smile' | 'body_sway',
    duration_sec = 1.2,
  ) =>
    requestJson<{
      pulse_type: string;
      duration_sec: number;
      frames_sent: number;
      sent_to_vts: boolean;
      message: string;
    }>('/api/vts/test-pulse', {
      method: 'POST',
      body: JSON.stringify({ pulse_type, duration_sec }),
    }),
  triggerExpression: (expression_file: string, active: boolean, fade_time = 0.25) =>
    requestJson<{ sent_to_vts: boolean }>('/api/vts/expression', {
      method: 'POST',
      body: JSON.stringify({ expression_file, active, fade_time }),
    }),
  triggerHotkey: (hotkey_id: string) =>
    requestJson<{ sent_to_vts: boolean }>('/api/vts/hotkey', {
      method: 'POST',
      body: JSON.stringify({ hotkey_id }),
    }),
  getVtsCalibration: () => requestJson<CalibrationStateResponse>('/api/vts/calibration'),
  updateVtsCalibration: (calibration: ModelCalibration, applyNeutralPreview = true) =>
    requestJson<CalibrationStateResponse>(
      `/api/vts/calibration?apply_neutral_preview=${applyNeutralPreview ? 'true' : 'false'}`,
      {
        method: 'PUT',
        body: JSON.stringify(calibration),
      },
    ),
  previewVtsCalibrationParam: (
    param_id: string,
    value: number,
    extra_values?: Record<string, number>,
  ) =>
    requestJson<{
      param_id: string;
      value: number;
      applied_values: Record<string, number>;
      sent_to_vts: boolean;
    }>('/api/vts/calibration/preview', {
      method: 'POST',
      body: JSON.stringify({ param_id, value, extra_values: extra_values ?? {} }),
    }),
  resetVtsCalibration: () =>
    requestJson<CalibrationStateResponse>('/api/vts/calibration/reset', {
      method: 'POST',
    }),
  listVtsCalibrationPresets: () =>
    requestJson<CalibrationPresetListResponse>('/api/vts/calibration/presets'),
  saveVtsCalibrationPreset: (payload: {
    name: string;
    model_name?: string;
    model_id?: string;
    calibration?: ModelCalibration;
  }) =>
    requestJson<ModelCalibrationPreset>('/api/vts/calibration/presets', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  applyVtsCalibrationPreset: (presetId: string) =>
    requestJson<CalibrationStateResponse>(`/api/vts/calibration/presets/${presetId}/apply`, {
      method: 'POST',
    }),
  deleteVtsCalibrationPreset: (presetId: string) =>
    requestJson<{ deleted: boolean; preset_id: string }>(
      `/api/vts/calibration/presets/${presetId}`,
      { method: 'DELETE' },
    ),

  // Projects
  listProjects: () => requestJson<ProjectMeta[]>('/api/projects'),
  createProject: (payload: {
    name: string;
    mode: AudioMode;
    script_text?: string;
    separate_vocals?: boolean;
    driver_mode?: VTSDriverMode;
  }) =>
    requestJson<ProjectMeta>('/api/projects', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getProject: (projectId: string) => requestJson<ProjectState>(`/api/projects/${projectId}`),
  updateProject: (
    projectId: string,
    payload: Partial<{
      name: string;
      mode: AudioMode;
      script_text: string;
      director_instruction: string;
      separate_vocals: boolean;
      driver_mode: VTSDriverMode;
      audio_offset_ms: number;
    }>,
  ) =>
    requestJson<ProjectMeta>(`/api/projects/${projectId}`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    }),
  deleteProject: (projectId: string) =>
    requestJson<{ deleted: boolean }>(`/api/projects/${projectId}`, { method: 'DELETE' }),
  uploadAudio: (projectId: string, file: File) => {
    const form = new FormData();
    form.append('file', file);
    return requestJson<ProjectMeta>(`/api/projects/${projectId}/audio`, {
      method: 'POST',
      body: form,
    });
  },
  getAudioUrl: (projectId: string, cacheBust?: string | number) =>
    `/api/projects/${projectId}/audio${cacheBust ? `?v=${cacheBust}` : ''}`,
  analyzeProject: (
    projectId: string,
    payload: { mode: AudioMode; separate_vocals: boolean; script_text: string },
  ) =>
    requestJson<JobProgress>(`/api/projects/${projectId}/analyze`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  directProject: (
    projectId: string,
    mode: 'local' | 'llm' | 'hybrid',
    preset?: string,
    user_instruction?: string,
  ) =>
    requestJson<ScriptUpdateResponse>(`/api/projects/${projectId}/direct`, {
      method: 'POST',
      body: JSON.stringify({ mode, preset, user_instruction }),
    }),
  updateScript: (projectId: string, script: PerformanceScript) =>
    requestJson<ScriptUpdateResponse>(`/api/projects/${projectId}/script`, {
      method: 'PUT',
      body: JSON.stringify(script),
    }),
  updateStyle: (projectId: string, style: StyleControls) =>
    requestJson<ScriptUpdateResponse>(`/api/projects/${projectId}/style`, {
      method: 'PATCH',
      body: JSON.stringify(style),
    }),
  getWaveform: (projectId: string, buckets = 1200) =>
    requestJson<WaveformPeaks>(`/api/projects/${projectId}/waveform?buckets=${buckets}`),
  getCurves: (projectId: string, channels: string[], maxPoints = 720) =>
    requestJson<PreviewCurves>(
      `/api/projects/${projectId}/curves?channels=${encodeURIComponent(channels.join(','))}&max_points=${maxPoints}`,
    ),

  // Playback
  getPlaybackStatus: () => requestJson<PlaybackState>('/api/playback/status'),
  play: (payload: {
    project_id: string;
    start_time?: number;
    is_looping?: boolean;
    loop_start?: number;
    loop_end?: number;
    recording_mode?: boolean;
    countdown_seconds?: number;
    av_offset_ms?: number;
  }) =>
    requestJson<PlaybackState>('/api/playback/play', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  pause: () => requestJson<PlaybackState>('/api/playback/pause', { method: 'POST' }),
  resume: () => requestJson<PlaybackState>('/api/playback/resume', { method: 'POST' }),
  stop: () => requestJson<PlaybackState>('/api/playback/stop', { method: 'POST' }),
  seek: (project_id: string, time_sec: number, preview_vts = true) =>
    requestJson<PlaybackState>('/api/playback/seek', {
      method: 'POST',
      body: JSON.stringify({ project_id, time_sec, preview_vts }),
    }),
  updatePlaybackSettings: (payload: {
    av_offset_ms?: number;
    volume?: number;
    is_looping?: boolean;
    loop_start?: number;
    loop_end?: number;
    countdown_seconds?: number;
    recording_mode?: boolean;
  }) =>
    requestJson<PlaybackState>('/api/playback/settings', {
      method: 'PATCH',
      body: JSON.stringify(payload),
    }),
  setVolume: (volume: number) =>
    requestJson<PlaybackState>('/api/playback/volume', {
      method: 'POST',
      body: JSON.stringify({ volume }),
    }),
};

export class EventSocket {
  private ws: WebSocket | null = null;
  private reconnectTimer: number | null = null;
  private closed = false;
  private readonly onEvent: (ev: WSEventEnvelope) => void;
  private readonly onStatus?: (connected: boolean) => void;

  constructor(onEvent: (ev: WSEventEnvelope) => void, onStatus?: (connected: boolean) => void) {
    this.onEvent = onEvent;
    this.onStatus = onStatus;
  }

  connect(): void {
    this.closed = false;
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const url = `${proto}//${window.location.host}/ws/events`;
    try {
      this.ws = new WebSocket(url);
    } catch {
      this.scheduleReconnect();
      return;
    }

    this.ws.onopen = () => {
      this.onStatus?.(true);
    };

    this.ws.onmessage = (msg) => {
      try {
        const parsed = JSON.parse(msg.data as string) as WSEventEnvelope;
        this.onEvent(parsed);
      } catch {
        // ignore malformed message
      }
    };

    this.ws.onclose = () => {
      this.onStatus?.(false);
      if (!this.closed) {
        this.scheduleReconnect();
      }
    };

    this.ws.onerror = () => {
      this.ws?.close();
    };
  }

  sendSeek(projectId: string, timeSec: number): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(
        JSON.stringify({
          type: 'seek',
          project_id: projectId,
          time_sec: timeSec,
          preview_vts: true,
        }),
      );
    }
  }

  disconnect(): void {
    this.closed = true;
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    this.ws?.close();
    this.ws = null;
  }

  private scheduleReconnect(): void {
    if (this.reconnectTimer !== null || this.closed) return;
    this.reconnectTimer = window.setTimeout(() => {
      this.reconnectTimer = null;
      this.connect();
    }, 1500);
  }
}
