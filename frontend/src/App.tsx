import React, { useCallback, useEffect, useRef, useState } from 'react';
import { CURVE_CHANNEL_META } from './constants/labels';
import { LeftSidebar } from './components/LeftSidebar';
import { LLMSettingsModal } from './components/LLMSettingsModal';
import type { CalibrationBoundaryPreview } from './components/ModelCalibrationPanel';
import { RightInspector } from './components/RightInspector';
import { TimelineEditor } from './components/TimelineEditor';
import { TopBar } from './components/TopBar';
import { VTSDrawer } from './components/VTSDrawer';
import { EventSocket, api } from './services/api';
import type {
  AudioMode,
  CalibrationPresetListResponse,
  CalibrationStateResponse,
  ConfigBundle,
  HardwareProfile,
  JobProgress,
  ModelCalibration,
  ParameterBindingCheckItem,
  PerformanceScript,
  PlaybackState,
  PreviewCurves,
  ProjectMeta,
  ProjectState,
  PublicConfig,
  SelectedTimelineItem,
  StyleControls,
  StylePresetInfo,
  SystemCapabilities,
  VTSConnectionStatus,
  VTSDriverMode,
  VTSModelCapabilities,
} from './types/api';

const DEFAULT_VTS_STATUS: VTSConnectionStatus = {
  connected: false,
  authenticated: false,
  ws_url: 'ws://127.0.0.1:8001',
  driver_mode: 'standard',
  vts_version: '',
  api_version: '',
  model_info: null,
  last_error: null,
};

const DEFAULT_PLAYBACK: PlaybackState = {
  state: 'stopped',
  state_seq: 0,
  project_id: null,
  current_time: 0,
  duration: 0,
  is_looping: false,
  loop_start: 0,
  loop_end: 0,
  av_offset_ms: 0,
  volume: 1,
  countdown_seconds: 3,
  countdown_remaining: 0,
  recording_mode: false,
  clock_mode: 'browser',
};

const TEXT_INPUT_TYPES = new Set([
  '',
  'text',
  'search',
  'url',
  'tel',
  'email',
  'password',
  'number',
]);

function isTextEditableElement(el: HTMLElement | null): boolean {
  if (!el) return false;
  if (el.isContentEditable) return true;
  if (el.tagName === 'TEXTAREA' || el.tagName === 'SELECT') return true;
  if (el.tagName === 'INPUT') {
    const inputType = ((el as HTMLInputElement).type || 'text').toLowerCase();
    return TEXT_INPUT_TYPES.has(inputType);
  }
  return false;
}

const VOLUME_STORAGE_KEY = 'live2d_director_volume';
const MUTED_STORAGE_KEY = 'live2d_director_muted';
const LAST_PROJECT_STORAGE_KEY = 'live2d_director_last_project_id';

function loadStoredLastProjectId(): string | null {
  try {
    const raw = window.localStorage.getItem(LAST_PROJECT_STORAGE_KEY);
    return raw && raw.trim() ? raw.trim() : null;
  } catch {
    return null;
  }
}

function saveStoredLastProjectId(projectId: string | null): void {
  try {
    if (projectId) {
      window.localStorage.setItem(LAST_PROJECT_STORAGE_KEY, projectId);
    } else {
      window.localStorage.removeItem(LAST_PROJECT_STORAGE_KEY);
    }
  } catch {
    // ignore
  }
}

function loadStoredVolume(): number {
  try {
    const raw = window.localStorage.getItem(VOLUME_STORAGE_KEY);
    if (raw !== null) {
      const num = Number(raw);
      if (Number.isFinite(num)) return Math.max(0, Math.min(1, num));
    }
  } catch {
    // ignore
  }
  return 0.85;
}

function loadStoredMuted(): boolean {
  try {
    return window.localStorage.getItem(MUTED_STORAGE_KEY) === 'true';
  } catch {
    return false;
  }
}

const ALL_CURVE_CHANNELS = CURVE_CHANNEL_META.map((c) => c.key);

export const App: React.FC = () => {
  const [projects, setProjects] = useState<ProjectMeta[]>([]);
  const [activeProjectId, setActiveProjectId] = useState<string | null>(null);
  const [project, setProject] = useState<ProjectState | null>(null);
  const [curves, setCurves] = useState<PreviewCurves | null>(null);

  // 本地编辑器表单态（避免每次按键打断输入）
  const [scriptText, setScriptText] = useState('');
  const [directorInstruction, setDirectorInstruction] = useState('');
  const [mode, setMode] = useState<AudioMode>('speech');
  const [separateVocals, setSeparateVocals] = useState(false);

  // 本地音量与静音状态（持久化至 localStorage）
  const [volume, setVolume] = useState<number>(loadStoredVolume);
  const [muted, setMuted] = useState<boolean>(loadStoredMuted);

  const [config, setConfig] = useState<PublicConfig | null>(null);
  const [systemCapabilities, setSystemCapabilities] = useState<SystemCapabilities | null>(null);
  const [hardwareProfile, setHardwareProfile] = useState<HardwareProfile | null>(null);
  const [presets, setPresets] = useState<StylePresetInfo[]>([]);
  const [vtsStatus, setVtsStatus] = useState<VTSConnectionStatus>(DEFAULT_VTS_STATUS);
  const [vtsCapabilities, setVtsCapabilities] = useState<VTSModelCapabilities | null>(null);
  const [checklist, setChecklist] = useState<ParameterBindingCheckItem[]>([]);
  const [calibrationState, setCalibrationState] = useState<CalibrationStateResponse | null>(null);
  const [calibrationPresets, setCalibrationPresets] =
    useState<CalibrationPresetListResponse | null>(null);
  const [playback, setPlayback] = useState<PlaybackState>(DEFAULT_PLAYBACK);

  const [activeJob, setActiveJob] = useState<JobProgress | null>(null);
  const [selectedItems, setSelectedItems] = useState<SelectedTimelineItem[]>([]);
  const [toolMode, setToolMode] = useState<'pointer' | 'marquee'>('pointer');
  const [vtsDrawerOpen, setVtsDrawerOpen] = useState(false);
  const [llmModalOpen, setLlmModalOpen] = useState(false);

  const [uploading, setUploading] = useState(false);
  const [directing, setDirecting] = useState<'local' | 'llm' | null>(null);
  const [recomputing, setRecomputing] = useState(false);
  const [saveStatus, setSaveStatus] = useState<'idle' | 'saving' | 'saved' | 'error'>('idle');
  const [lastRecomputeMs, setLastRecomputeMs] = useState<number | null>(null);
  const [audioCacheBust, setAudioCacheBust] = useState(1);
  const [toast, setToast] = useState<{ kind: 'info' | 'error' | 'ok'; text: string } | null>(null);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const wsRef = useRef<EventSocket | null>(null);
  const styleDebounceRef = useRef<number | null>(null);
  const scriptDebounceRef = useRef<number | null>(null);
  const scriptTextDebounceRef = useRef<number | null>(null);
  const instructionDebounceRef = useRef<number | null>(null);
  const volumeDebounceRef = useRef<number | null>(null);
  const calibrationDebounceRef = useRef<number | null>(null);
  const previewDebounceRef = useRef<number | null>(null);
  const latestScriptRef = useRef<PerformanceScript | null>(null);
  const scriptRevRef = useRef<number>(0);
  const scriptSaveInFlightRef = useRef<boolean>(false);
  const queuedScriptSavesRef = useRef<
    Map<string, { projectId: string; script: PerformanceScript; rev: number }>
  >(new Map());
  const pendingScriptRef = useRef<{
    projectId: string;
    script: PerformanceScript;
    rev: number;
  } | null>(null);
  const pendingScriptTextRef = useRef<{ projectId: string; text: string } | null>(null);
  const pendingInstructionRef = useRef<{ projectId: string; text: string } | null>(null);
  const lastVtsConnectedKeyRef = useRef<string>('');
  const lastPlaybackSeqRef = useRef<number>(0);
  const pauseGuardUntilRef = useRef<number>(0);
  const playbackBusyRef = useRef<boolean>(false);
  const activeProjectIdRef = useRef<string | null>(null);
  activeProjectIdRef.current = activeProjectId;

  const applyPlaybackState = useCallback(
    (next: PlaybackState, options?: { force?: boolean; resetSeq?: boolean }) => {
      const incomingSeq = typeof next.state_seq === 'number' ? next.state_seq : null;
      if (options?.resetSeq) {
        lastPlaybackSeqRef.current = incomingSeq ?? 0;
        setPlayback(next);
        return;
      }
      if (!options?.force) {
        if (incomingSeq !== null && incomingSeq < lastPlaybackSeqRef.current) {
          return;
        }
        if (
          performance.now() < pauseGuardUntilRef.current &&
          (next.state === 'playing' || next.state === 'countdown')
        ) {
          return;
        }
      }
      if (incomingSeq !== null && incomingSeq > lastPlaybackSeqRef.current) {
        lastPlaybackSeqRef.current = incomingSeq;
      }
      setPlayback(next);
    },
    [],
  );

  const showToast = useCallback((text: string, kind: 'info' | 'error' | 'ok' = 'info') => {
    setToast({ text, kind });
  }, []);

  useEffect(() => {
    if (!toast) return;
    const durationMs = toast.kind === 'error' ? 8000 : 4200;
    const t = window.setTimeout(() => setToast(null), durationMs);
    return () => window.clearTimeout(t);
  }, [toast]);

  const loadCurves = useCallback(async (projectId: string) => {
    try {
      const data = await api.getCurves(projectId, ALL_CURVE_CHANNELS, 720);
      setCurves(data);
    } catch {
      setCurves(null);
    }
  }, []);

  const drainScriptSaveQueue = useCallback(async () => {
    if (scriptSaveInFlightRef.current) return;
    scriptSaveInFlightRef.current = true;
    try {
      while (queuedScriptSavesRef.current.size > 0) {
        const nextEntry = queuedScriptSavesRef.current.entries().next().value as
          | [string, { projectId: string; script: PerformanceScript; rev: number }]
          | undefined;
        if (!nextEntry) break;
        const [jobPid, job] = nextEntry;
        queuedScriptSavesRef.current.delete(jobPid);
        try {
          const res = await api.updateScript(job.projectId, job.script);
          setLastRecomputeMs(res.recompute_ms);
          // 仅当本次响应仍为当前工程最新修订号且无更新排队快照时才同步 state，彻底杜绝旧响应回滚
          if (
            job.projectId === activeProjectIdRef.current &&
            job.rev === scriptRevRef.current &&
            !queuedScriptSavesRef.current.has(job.projectId)
          ) {
            latestScriptRef.current = res.script;
            setProject((prev) =>
              prev && prev.meta.project_id === job.projectId
                ? { ...prev, script: res.script, motion_summary: res.motion_summary }
                : prev,
            );
            setSaveStatus('saved');
            setRecomputing(false);
            void loadCurves(job.projectId);
          }
        } catch (err) {
          if (
            job.projectId === activeProjectIdRef.current &&
            job.rev === scriptRevRef.current &&
            !queuedScriptSavesRef.current.has(job.projectId)
          ) {
            setSaveStatus('error');
            setRecomputing(false);
            showToast(err instanceof Error ? err.message : '剧本自动保存失败', 'error');
          }
        }
      }
    } finally {
      scriptSaveInFlightRef.current = false;
    }
  }, [loadCurves, showToast]);

  const commitScriptSave = useCallback(
    (pid: string, nextScript: PerformanceScript, rev: number) => {
      if (
        pendingScriptRef.current &&
        pendingScriptRef.current.projectId === pid &&
        pendingScriptRef.current.rev === rev
      ) {
        pendingScriptRef.current = null;
      }
      // 单在途串行合并队列：同一工程连续快速操作只保留最新快照，按严格单调顺序发出 PUT
      queuedScriptSavesRef.current.set(pid, { projectId: pid, script: nextScript, rev });
      if (pid === activeProjectIdRef.current) {
        setRecomputing(true);
        setSaveStatus('saving');
      }
      void drainScriptSaveQueue();
    },
    [drainScriptSaveQueue],
  );

  const flushPendingSaves = useCallback(
    (useKeepalive = false) => {
      if (scriptDebounceRef.current !== null) {
        window.clearTimeout(scriptDebounceRef.current);
        scriptDebounceRef.current = null;
      }
      const pendingScript = pendingScriptRef.current;
      pendingScriptRef.current = null;

      if (useKeepalive) {
        const toSend = new Map(queuedScriptSavesRef.current);
        queuedScriptSavesRef.current.clear();
        if (pendingScript) {
          const existing = toSend.get(pendingScript.projectId);
          if (!existing || pendingScript.rev >= existing.rev) {
            toSend.set(pendingScript.projectId, pendingScript);
          }
        }
        for (const item of toSend.values()) {
          try {
            void fetch(`/api/projects/${item.projectId}/script`, {
              method: 'PUT',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify(item.script),
              keepalive: true,
            });
          } catch {
            // ignore
          }
        }
      } else if (pendingScript) {
        commitScriptSave(pendingScript.projectId, pendingScript.script, pendingScript.rev);
      }

      if (scriptTextDebounceRef.current !== null) {
        window.clearTimeout(scriptTextDebounceRef.current);
        scriptTextDebounceRef.current = null;
      }
      const pendingText = pendingScriptTextRef.current;
      if (pendingText) {
        pendingScriptTextRef.current = null;
        if (useKeepalive) {
          try {
            void fetch(`/api/projects/${pendingText.projectId}`, {
              method: 'PATCH',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ script_text: pendingText.text }),
              keepalive: true,
            });
          } catch {
            // ignore
          }
        } else {
          void api.updateProject(pendingText.projectId, { script_text: pendingText.text });
        }
      }

      if (instructionDebounceRef.current !== null) {
        window.clearTimeout(instructionDebounceRef.current);
        instructionDebounceRef.current = null;
      }
      const pendingInstr = pendingInstructionRef.current;
      if (pendingInstr) {
        pendingInstructionRef.current = null;
        if (useKeepalive) {
          try {
            void fetch(`/api/projects/${pendingInstr.projectId}`, {
              method: 'PATCH',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ director_instruction: pendingInstr.text }),
              keepalive: true,
            });
          } catch {
            // ignore
          }
        } else {
          void api.updateProject(pendingInstr.projectId, {
            director_instruction: pendingInstr.text,
          });
        }
      }
    },
    [commitScriptSave],
  );

  useEffect(() => {
    const onBeforeUnload = () => {
      flushPendingSaves(true);
    };
    window.addEventListener('beforeunload', onBeforeUnload);
    return () => window.removeEventListener('beforeunload', onBeforeUnload);
  }, [flushPendingSaves]);

  const loadProject = useCallback(
    async (projectId: string) => {
      // 切换工程前先把上一个工程尚未发出的防抖改动立即刷盘
      if (activeProjectIdRef.current && activeProjectIdRef.current !== projectId) {
        flushPendingSaves(false);
      } else {
        if (scriptTextDebounceRef.current !== null) {
          window.clearTimeout(scriptTextDebounceRef.current);
          scriptTextDebounceRef.current = null;
          pendingScriptTextRef.current = null;
        }
        if (instructionDebounceRef.current !== null) {
          window.clearTimeout(instructionDebounceRef.current);
          instructionDebounceRef.current = null;
          pendingInstructionRef.current = null;
        }
      }
      try {
        const state = await api.getProject(projectId);
        scriptRevRef.current += 1;
        latestScriptRef.current = state.script;
        saveStoredLastProjectId(projectId);
        setProject(state);
        setActiveProjectId(projectId);
        setScriptText(state.meta.script_text);
        setDirectorInstruction(state.meta.director_instruction ?? '');
        setMode(state.meta.mode);
        setSeparateVocals(state.meta.separate_vocals);
        setActiveJob(state.active_job);
        setSelectedItems([]);
        setRecomputing(false);
        setSaveStatus(state.has_script ? 'saved' : 'idle');
        setPlayback((prev) => ({
          ...prev,
          project_id: projectId,
          duration: state.analysis?.duration ?? state.script?.duration ?? 0,
          av_offset_ms: state.meta.audio_offset_ms,
        }));
        if (state.has_motion) {
          await loadCurves(projectId);
        } else {
          setCurves(null);
        }
      } catch (err) {
        showToast(err instanceof Error ? err.message : '加载工程失败', 'error');
      }
    },
    [flushPendingSaves, loadCurves, showToast],
  );

  const syncVtsConnectedResources = useCallback((st: VTSConnectionStatus) => {
    setVtsStatus(st);
    const key = st.connected
      ? `1:${st.model_info?.model_id ?? ''}:${st.model_info?.model_name ?? ''}`
      : '0';
    if (key === lastVtsConnectedKeyRef.current) return;
    lastVtsConnectedKeyRef.current = key;
    if (st.connected) {
      void Promise.all([
        api.getVtsCapabilities(false),
        api.getBindingChecklist(),
        api.getVtsCalibration(),
        api.listVtsCalibrationPresets(),
      ])
        .then(([caps, cl, cal, calPresets]) => {
          setVtsCapabilities(caps);
          setChecklist(cl);
          setCalibrationState(cal);
          setCalibrationPresets(calPresets);
        })
        .catch(() => {
          // ignore
        });
    }
  }, []);

  // 初始化引导加载
  useEffect(() => {
    void (async () => {
      try {
        const [health, cfg, presetList, vtsSt, caps, checkList, calState, calPresets, pb, projList] =
          await Promise.all([
            api.getHealth(),
            api.getConfig(),
            api.getPresets(),
            api.getVtsStatus(),
            api.getVtsCapabilities(false),
            api.getBindingChecklist(),
            api.getVtsCalibration(),
            api.listVtsCalibrationPresets(),
            api.getPlaybackStatus(),
            api.listProjects(),
          ]);
        setSystemCapabilities(health.capabilities);
        setHardwareProfile(health.hardware ?? null);
        setConfig(cfg);
        setPresets(presetList);
        lastVtsConnectedKeyRef.current = vtsSt.connected
          ? `1:${vtsSt.model_info?.model_id ?? ''}:${vtsSt.model_info?.model_name ?? ''}`
          : '0';
        setVtsStatus(vtsSt);
        setVtsCapabilities(caps);
        setChecklist(checkList);
        setCalibrationState(calState);
        setCalibrationPresets(calPresets);
        applyPlaybackState(pb, { resetSeq: true });
        setProjects(projList);
        if (projList.length > 0) {
          const lastProjectId = loadStoredLastProjectId();
          const preferred =
            (lastProjectId && projList.find((p) => p.project_id === lastProjectId)) || projList[0];
          await loadProject(preferred.project_id);
        }
      } catch (err) {
        showToast(
          err instanceof Error ? `后端未连接：${err.message}` : '无法连接后端 API 服务',
          'error',
        );
      }
    })();
  }, [loadProject, showToast]);

  // WebSocket 实时事件订阅（任务进度、VTS 状态、30fps 播放游标）
  useEffect(() => {
    const socket = new EventSocket((ev) => {
      if (ev.type === 'hello') {
        const data = ev.data as {
          vts_status?: VTSConnectionStatus;
          playback_state?: PlaybackState;
        };
        if (data.vts_status) syncVtsConnectedResources(data.vts_status);
        if (data.playback_state) applyPlaybackState(data.playback_state, { resetSeq: true });
      } else if (ev.type === 'vts_status') {
        syncVtsConnectedResources(ev.data as unknown as VTSConnectionStatus);
      } else if (ev.type === 'playback_state') {
        applyPlaybackState(ev.data as unknown as PlaybackState);
      } else if (ev.type === 'job_progress') {
        const job = ev.data as unknown as JobProgress;
        if (job.project_id === activeProjectIdRef.current) {
          setActiveJob(job);
          if (job.status === 'completed' && job.project_id) {
            void loadProject(job.project_id);
            showToast(job.message || '音频分析与台本对齐已完成', 'ok');
          } else if (job.status === 'failed') {
            showToast(job.error || '音频分析失败', 'error');
          }
        }
      }
    });
    socket.connect();
    wsRef.current = socket;
    return () => {
      socket.disconnect();
      wsRef.current = null;
    };
  }, [applyPlaybackState, loadProject, showToast, syncVtsConnectedResources]);

  // 同步 HTML5 <audio> 音量与静音状态，并初始化同步后端音量
  useEffect(() => {
    const audio = audioRef.current;
    if (audio) {
      audio.volume = muted ? 0 : Math.max(0, Math.min(1, volume));
      audio.muted = muted;
    }
  }, [volume, muted, activeProjectId, audioCacheBust]);

  useEffect(() => {
    const effVol = muted ? 0 : volume;
    void api.setVolume(effVol).catch(() => {
      // 后端尚未就绪时忽略
    });
    // 仅首次挂载同步本地保存音量到后端
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // 同步 HTML5 <audio> 播放器与后端单调时钟
  useEffect(() => {
    const audio = audioRef.current;
    if (!audio || !project?.meta.audio_filename) return;

    if (playback.state === 'playing') {
      if (Math.abs(audio.currentTime - playback.current_time) > 0.14) {
        audio.currentTime = Math.max(0, playback.current_time);
      }
      if (audio.paused) {
        void audio.play().catch(() => {
          // 浏览器自动播放策略拦截时忽略
        });
      }
    } else if (playback.state === 'countdown') {
      if (!audio.paused) audio.pause();
      audio.currentTime = Math.max(0, playback.current_time);
    } else if (playback.state === 'paused') {
      if (!audio.paused) audio.pause();
    } else {
      if (!audio.paused) audio.pause();
      if (Math.abs(audio.currentTime - playback.current_time) > 0.08) {
        audio.currentTime = Math.max(0, playback.current_time);
      }
    }
  }, [playback.state, playback.current_time, project?.meta.audio_filename]);

  // 工程操作
  const handleCreateProject = async (name: string, projMode: AudioMode) => {
    const meta = await api.createProject({ name, mode: projMode });
    setProjects((prev) => [meta, ...prev]);
    await loadProject(meta.project_id);
    showToast(`已创建工程「${meta.name}」`, 'ok');
  };

  const handleDeleteProject = async (projectId: string) => {
    await api.deleteProject(projectId);
    const nextList = projects.filter((p) => p.project_id !== projectId);
    setProjects(nextList);
    if (nextList.length > 0) {
      await loadProject(nextList[0].project_id);
    } else {
      saveStoredLastProjectId(null);
      setActiveProjectId(null);
      setProject(null);
      setCurves(null);
    }
    showToast('已删除工程', 'info');
  };

  const handleUploadAudio = async (file: File) => {
    if (!activeProjectId) return;
    setUploading(true);
    try {
      const updated = await api.uploadAudio(activeProjectId, file);
      setAudioCacheBust((v) => v + 1);
      setProjects((prev) =>
        prev.map((p) => (p.project_id === activeProjectId ? updated : p)),
      );
      setProject((prev) => (prev ? { ...prev, meta: updated } : prev));
      showToast(`已上传音频：${updated.audio_filename}`, 'ok');
    } catch (err) {
      showToast(err instanceof Error ? err.message : '音频上传失败', 'error');
    } finally {
      setUploading(false);
    }
  };

  const handleAnalyze = async () => {
    if (!activeProjectId) return;
    try {
      const job = await api.analyzeProject(activeProjectId, {
        mode,
        separate_vocals: separateVocals,
        script_text: scriptText,
      });
      setActiveJob(job);
    } catch (err) {
      showToast(err instanceof Error ? err.message : '启动分析任务失败', 'error');
    }
  };

  const handleChangeScriptText = useCallback(
    (nextVal: string) => {
      setScriptText(nextVal);
      if (!activeProjectId) return;
      const pid = activeProjectId;
      if (scriptTextDebounceRef.current !== null) {
        window.clearTimeout(scriptTextDebounceRef.current);
      }
      pendingScriptTextRef.current = { projectId: pid, text: nextVal };
      scriptTextDebounceRef.current = window.setTimeout(() => {
        pendingScriptTextRef.current = null;
        void api
          .updateProject(pid, { script_text: nextVal })
          .then((updated) => {
            setProjects((prev) => prev.map((p) => (p.project_id === pid ? updated : p)));
            setProject((prev) =>
              prev && prev.meta.project_id === pid ? { ...prev, meta: updated } : prev,
            );
          })
          .catch(() => {
            // 静默容错，避免频繁打断文本输入
          });
      }, 300);
    },
    [activeProjectId],
  );

  const handleChangeDirectorInstruction = useCallback(
    (nextVal: string) => {
      setDirectorInstruction(nextVal);
      if (!activeProjectId) return;
      const pid = activeProjectId;
      if (instructionDebounceRef.current !== null) {
        window.clearTimeout(instructionDebounceRef.current);
      }
      pendingInstructionRef.current = { projectId: pid, text: nextVal };
      instructionDebounceRef.current = window.setTimeout(() => {
        pendingInstructionRef.current = null;
        void api
          .updateProject(pid, { director_instruction: nextVal })
          .then((updated) => {
            setProjects((prev) => prev.map((p) => (p.project_id === pid ? updated : p)));
            setProject((prev) =>
              prev && prev.meta.project_id === pid ? { ...prev, meta: updated } : prev,
            );
          })
          .catch(() => {
            // 静默容错
          });
      }, 300);
    },
    [activeProjectId],
  );

  const handleDirect = async (dirMode: 'local' | 'llm') => {
    if (!activeProjectId) return;
    setDirecting(dirMode);
    try {
      const res = await api.directProject(
        activeProjectId,
        dirMode,
        undefined,
        directorInstruction,
      );
      scriptRevRef.current += 1;
      latestScriptRef.current = res.script;
      setSaveStatus('saved');
      setProject((prev) =>
        prev
          ? {
              ...prev,
              has_script: true,
              has_motion: true,
              script: res.script,
              motion_summary: res.motion_summary,
            }
          : prev,
      );
      setLastRecomputeMs(res.recompute_ms);
      await loadCurves(activeProjectId);
      if (res.fallback_reason) {
        showToast(`LLM 编排已回退本地基线：${res.fallback_reason}`, 'error');
      } else {
        showToast(
          `${dirMode === 'llm' ? 'LLM 智能' : '本地'}导演编排完成（${Math.round(res.recompute_ms)}ms）`,
          'ok',
        );
      }
    } catch (err) {
      showToast(err instanceof Error ? err.message : '导演编排失败', 'error');
    } finally {
      setDirecting(null);
    }
  };

  // 统一版本化剧本保存管线：离散增删改立即落盘，连续拖拽/滑块防抖 150ms，彻底杜绝并发覆盖与旧响应回滚
  const handleUpdateScript = useCallback(
    (nextScript: PerformanceScript, options?: { immediate?: boolean }) => {
      const pid = activeProjectIdRef.current;
      if (!pid) return;
      const rev = ++scriptRevRef.current;
      latestScriptRef.current = nextScript;
      setProject((prev) =>
        prev && prev.meta.project_id === pid ? { ...prev, script: nextScript } : prev,
      );
      setSaveStatus('saving');

      if (scriptDebounceRef.current !== null) {
        window.clearTimeout(scriptDebounceRef.current);
        scriptDebounceRef.current = null;
      }

      if (options?.immediate) {
        pendingScriptRef.current = null;
        commitScriptSave(pid, nextScript, rev);
      } else {
        pendingScriptRef.current = { projectId: pid, script: nextScript, rev };
        scriptDebounceRef.current = window.setTimeout(() => {
          scriptDebounceRef.current = null;
          commitScriptSave(pid, nextScript, rev);
        }, 150);
      }
    },
    [commitScriptSave],
  );

  // 风格滑块与预设切换统一基于 latestScriptRef.current 合并走 handleUpdateScript，杜绝与表情编辑竞态抢跑
  const handleStyleChange = useCallback(
    (nextStyle: StyleControls, options?: { immediate?: boolean }) => {
      const pid = activeProjectIdRef.current;
      if (!pid) return;
      const curScript = latestScriptRef.current;
      if (curScript) {
        handleUpdateScript({ ...curScript, style: nextStyle }, options);
        return;
      }
      // 尚未生成剧本时的回退路径
      const rev = ++scriptRevRef.current;
      if (styleDebounceRef.current !== null) {
        window.clearTimeout(styleDebounceRef.current);
        styleDebounceRef.current = null;
      }
      setSaveStatus('saving');
      const run = () => {
        setRecomputing(true);
        void api
          .updateStyle(pid, nextStyle)
          .then((res) => {
            setLastRecomputeMs(res.recompute_ms);
            if (pid === activeProjectIdRef.current && rev === scriptRevRef.current) {
              latestScriptRef.current = res.script;
              setProject((prev) =>
                prev && prev.meta.project_id === pid
                  ? { ...prev, script: res.script, motion_summary: res.motion_summary }
                  : prev,
              );
              setSaveStatus('saved');
              setRecomputing(false);
              return loadCurves(pid);
            }
            return undefined;
          })
          .catch((err) => {
            if (pid === activeProjectIdRef.current && rev === scriptRevRef.current) {
              setSaveStatus('error');
              setRecomputing(false);
              showToast(err instanceof Error ? err.message : '轨迹重算失败', 'error');
            }
          });
      };
      if (options?.immediate) {
        run();
      } else {
        styleDebounceRef.current = window.setTimeout(run, 150);
      }
    },
    [handleUpdateScript, loadCurves, showToast],
  );

  // 播放、Scrubbing、循环与延迟补偿（防并发连击、乐观停音、版本号防旧帧回滚）
  const handlePlay = useCallback(async () => {
    if (!activeProjectId || playbackBusyRef.current) return;
    playbackBusyRef.current = true;
    pauseGuardUntilRef.current = 0;
    try {
      if (playback.state === 'paused' && playback.project_id === activeProjectId) {
        const next = await api.resume();
        applyPlaybackState(next, { force: true });
      } else {
        const next = await api.play({
          project_id: activeProjectId,
          start_time: playback.current_time >= playback.duration - 0.05 ? 0 : playback.current_time,
          is_looping: playback.is_looping,
          loop_start: playback.loop_start,
          loop_end: playback.loop_end,
          recording_mode: playback.recording_mode,
          countdown_seconds: playback.recording_mode ? playback.countdown_seconds || 3 : 0,
          av_offset_ms: playback.av_offset_ms,
        });
        applyPlaybackState(next, { force: true });
      }
    } catch (err) {
      showToast(err instanceof Error ? err.message : '启动播放失败', 'error');
    } finally {
      playbackBusyRef.current = false;
    }
  }, [activeProjectId, applyPlaybackState, playback, showToast]);

  const handlePause = useCallback(async () => {
    // 瞬间同步停音 + 乐观置为 paused + 320ms 旧帧防护窗，绝不被乱序 WS 帧拉回播放
    audioRef.current?.pause();
    pauseGuardUntilRef.current = performance.now() + 320;
    setPlayback((prev) => ({
      ...prev,
      state: prev.state === 'stopped' ? 'stopped' : 'paused',
      countdown_remaining: 0,
    }));
    playbackBusyRef.current = true;
    try {
      const next = await api.pause();
      applyPlaybackState(next, { force: true });
    } catch (err) {
      audioRef.current?.pause();
      showToast(err instanceof Error ? `暂停同步失败：${err.message}` : '暂停请求失败', 'error');
    } finally {
      playbackBusyRef.current = false;
    }
  }, [applyPlaybackState, showToast]);

  const handleStop = useCallback(async () => {
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
    }
    pauseGuardUntilRef.current = performance.now() + 320;
    setPlayback((prev) => ({
      ...prev,
      state: 'stopped',
      current_time: 0,
      countdown_remaining: 0,
    }));
    playbackBusyRef.current = true;
    try {
      const next = await api.stop();
      applyPlaybackState(next, { force: true });
    } catch (err) {
      audioRef.current?.pause();
      showToast(err instanceof Error ? `停止同步失败：${err.message}` : '停止请求失败', 'error');
    } finally {
      playbackBusyRef.current = false;
    }
  }, [applyPlaybackState, showToast]);

  const handleDeleteItems = useCallback(
    (items: SelectedTimelineItem[]) => {
      const curScript = latestScriptRef.current ?? project?.script;
      if (!curScript || items.length === 0) return;
      const emoIds = new Set(items.filter((i) => i.kind === 'emotion').map((i) => i.id));
      const gesIds = new Set(items.filter((i) => i.kind === 'gesture').map((i) => i.id));
      const gazIds = new Set(items.filter((i) => i.kind === 'gaze').map((i) => i.id));
      const expIds = new Set(items.filter((i) => i.kind === 'expression').map((i) => i.id));
      const hkIds = new Set(items.filter((i) => i.kind === 'hotkey').map((i) => i.id));

      handleUpdateScript(
        {
          ...curScript,
          source: 'manual',
          emotions: curScript.emotions.filter((e) => !emoIds.has(e.id)),
          gestures: curScript.gestures.filter((g) => !gesIds.has(g.id)),
          gaze: curScript.gaze.filter((g) => !gazIds.has(g.id)),
          expressions: curScript.expressions.filter((e) => !expIds.has(e.id)),
          hotkeys: curScript.hotkeys.filter((h) => !hkIds.has(h.id)),
        },
        { immediate: true },
      );
      const removedKeys = new Set(items.map((i) => `${i.kind}:${i.id}`));
      setSelectedItems((prev) => prev.filter((i) => !removedKeys.has(`${i.kind}:${i.id}`)));
      showToast(items.length === 1 ? '已删除选中事件' : `已批量删除 ${items.length} 项事件`, 'info');
    },
    [handleUpdateScript, project?.script, showToast],
  );

  const handleShiftSelectedItems = useCallback(
    (deltaSec: number) => {
      const curScript = latestScriptRef.current ?? project?.script;
      if (!curScript || selectedItems.length === 0) return;
      const dur = Math.max(0.1, curScript.duration);
      const emoIds = new Set(selectedItems.filter((i) => i.kind === 'emotion').map((i) => i.id));
      const gesIds = new Set(selectedItems.filter((i) => i.kind === 'gesture').map((i) => i.id));
      const gazIds = new Set(selectedItems.filter((i) => i.kind === 'gaze').map((i) => i.id));
      const expIds = new Set(selectedItems.filter((i) => i.kind === 'expression').map((i) => i.id));
      const hkIds = new Set(selectedItems.filter((i) => i.kind === 'hotkey').map((i) => i.id));

      const shiftSpan = <T extends { id: string; start: number; end: number }>(item: T): T => {
        const len = Math.max(0.1, item.end - item.start);
        const nextStart = Math.max(0, Math.min(dur - len, item.start + deltaSec));
        return {
          ...item,
          start: Number(nextStart.toFixed(3)),
          end: Number(Math.min(dur, nextStart + len).toFixed(3)),
        };
      };

      const shiftPoint = <T extends { id: string; time: number }>(item: T): T => ({
        ...item,
        time: Number(Math.max(0, Math.min(dur, item.time + deltaSec)).toFixed(3)),
      });

      handleUpdateScript(
        {
          ...curScript,
          source: 'manual',
          emotions: curScript.emotions.map((e) => (emoIds.has(e.id) ? shiftSpan(e) : e)),
          gestures: curScript.gestures.map((g) => (gesIds.has(g.id) ? shiftSpan(g) : g)),
          gaze: curScript.gaze.map((g) => (gazIds.has(g.id) ? shiftSpan(g) : g)),
          expressions: curScript.expressions.map((e) => (expIds.has(e.id) ? shiftPoint(e) : e)),
          hotkeys: curScript.hotkeys.map((h) => (hkIds.has(h.id) ? shiftPoint(h) : h)),
        },
        { immediate: true },
      );
    },
    [handleUpdateScript, project?.script, selectedItems],
  );

  // 全局键盘快捷键：Space 播放/暂停（仅放行文本输入，滑块/复选框/按钮聚焦均不吞 Space）、Delete/Backspace 删除、Esc 清空、M 选框
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      const activeEl = document.activeElement as HTMLElement | null;
      const inTextInput = isTextEditableElement(activeEl);

      if (e.key === 'Escape') {
        if (selectedItems.length > 0) {
          setSelectedItems([]);
        }
        return;
      }

      if (inTextInput) return;

      if (e.code === 'Delete' || e.code === 'Backspace') {
        if (selectedItems.length > 0 && project?.script) {
          e.preventDefault();
          handleDeleteItems(selectedItems);
        }
        return;
      }

      if (e.code === 'KeyM' && !e.repeat && !e.ctrlKey && !e.metaKey && !e.altKey) {
        e.preventDefault();
        setToolMode((prev) => (prev === 'marquee' ? 'pointer' : 'marquee'));
        return;
      }

      if (e.code !== 'Space' || e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
      if (!activeProjectId || !project?.has_motion) return;
      // 防止焦点停留在按钮/滑块/复选框上导致 keyup 再次触发按钮点击造成“先暂停又立刻重播”
      if (activeEl && (activeEl.tagName === 'BUTTON' || activeEl.tagName === 'INPUT')) {
        activeEl.blur();
      }
      e.preventDefault();
      if (playback.state === 'playing' || playback.state === 'countdown') {
        void handlePause();
      } else {
        void handlePlay();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [
    activeProjectId,
    handleDeleteItems,
    handlePause,
    handlePlay,
    playback.state,
    project?.has_motion,
    project?.script,
    selectedItems,
  ]);

  const syncBackendVolume = useCallback((effVol: number, immediate = false) => {
    if (volumeDebounceRef.current !== null) {
      window.clearTimeout(volumeDebounceRef.current);
      volumeDebounceRef.current = null;
    }
    if (immediate) {
      void api.setVolume(effVol);
      return;
    }
    volumeDebounceRef.current = window.setTimeout(() => {
      void api.setVolume(effVol);
    }, 80);
  }, []);

  const handleChangeVolume = useCallback(
    (nextVol: number) => {
      const clamped = Math.max(0, Math.min(1, nextVol));
      setVolume(clamped);
      const nextMuted = clamped <= 0.001;
      setMuted(nextMuted);
      try {
        window.localStorage.setItem(VOLUME_STORAGE_KEY, String(clamped));
        window.localStorage.setItem(MUTED_STORAGE_KEY, String(nextMuted));
      } catch {
        // ignore
      }
      syncBackendVolume(nextMuted ? 0 : clamped, false);
    },
    [syncBackendVolume],
  );

  const handleToggleMute = useCallback(() => {
    setMuted((prev) => {
      const nextMuted = !prev;
      const restoredVol = !nextMuted && volume <= 0.001 ? 0.8 : volume;
      if (!nextMuted && volume <= 0.001) {
        setVolume(restoredVol);
      }
      try {
        window.localStorage.setItem(VOLUME_STORAGE_KEY, String(restoredVol));
        window.localStorage.setItem(MUTED_STORAGE_KEY, String(nextMuted));
      } catch {
        // ignore
      }
      syncBackendVolume(nextMuted ? 0 : restoredVol, true);
      return nextMuted;
    });
  }, [syncBackendVolume, volume]);

  const handleSeek = useCallback(
    (timeSec: number) => {
      if (!activeProjectId) return;
      setPlayback((prev) => ({ ...prev, current_time: timeSec }));
      if (audioRef.current) {
        audioRef.current.currentTime = Math.max(0, timeSec);
      }
      if (wsRef.current) {
        wsRef.current.sendSeek(activeProjectId, timeSec);
      } else {
        void api.seek(activeProjectId, timeSec, true);
      }
    },
    [activeProjectId],
  );

  const handleToggleLoop = async () => {
    const dur = project?.analysis?.duration ?? playback.duration;
    const next = await api.updatePlaybackSettings({
      is_looping: !playback.is_looping,
      loop_start: playback.loop_start,
      loop_end: playback.loop_end > playback.loop_start ? playback.loop_end : dur,
    });
    applyPlaybackState(next, { force: true });
  };

  const handleUpdateLoop = async (loopStart: number, loopEnd: number, enableLoop = true) => {
    const next = await api.updatePlaybackSettings({
      is_looping: enableLoop,
      loop_start: Number(loopStart.toFixed(2)),
      loop_end: Number(loopEnd.toFixed(2)),
    });
    applyPlaybackState(next, { force: true });
  };

  const handleToggleRecordingMode = async () => {
    const next = await api.updatePlaybackSettings({
      recording_mode: !playback.recording_mode,
      countdown_seconds: playback.countdown_seconds || 3,
    });
    applyPlaybackState(next, { force: true });
  };

  const handleChangeAvOffset = async (offsetMs: number) => {
    const clamped = Math.max(-2000, Math.min(2000, offsetMs));
    setPlayback((prev) => ({ ...prev, av_offset_ms: clamped }));
    await api.updatePlaybackSettings({ av_offset_ms: clamped });
  };

  // VTS 控制
  const handleConnectVts = async (wsUrl: string) => {
    const st = await api.connectVts(wsUrl);
    setVtsStatus(st);
    const [caps, cl, cal, calPresets] = await Promise.all([
      api.getVtsCapabilities(false),
      api.getBindingChecklist(),
      api.getVtsCalibration(),
      api.listVtsCalibrationPresets(),
    ]);
    setVtsCapabilities(caps);
    setChecklist(cl);
    setCalibrationState(cal);
    setCalibrationPresets(calPresets);
    if (st.connected) {
      showToast(`已连接 VTS（${st.model_info?.model_name || wsUrl}）`, 'ok');
    } else if (st.last_error) {
      showToast(st.last_error, 'error');
    }
  };

  const handleDisconnectVts = async () => {
    const st = await api.disconnectVts();
    setVtsStatus(st);
    const [cal, calPresets] = await Promise.all([
      api.getVtsCalibration().catch(() => null),
      api.listVtsCalibrationPresets().catch(() => null),
    ]);
    if (cal) setCalibrationState(cal);
    if (calPresets) setCalibrationPresets(calPresets);
    showToast('已断开 VTS 连接', 'info');
  };

  const handleRefreshCapabilities = async () => {
    const [caps, cl, cal, calPresets] = await Promise.all([
      api.getVtsCapabilities(true),
      api.getBindingChecklist(),
      api.getVtsCalibration(),
      api.listVtsCalibrationPresets(),
    ]);
    setVtsCapabilities(caps);
    setChecklist(cl);
    setCalibrationState(cal);
    setCalibrationPresets(calPresets);
    showToast('已刷新模型参数与表情列表', 'ok');
  };

  const handleUpdateCalibration = useCallback(
    (nextCal: ModelCalibration, boundaryPreview?: CalibrationBoundaryPreview) => {
      setCalibrationState((prev) => (prev ? { ...prev, calibration: nextCal } : prev));
      if (calibrationDebounceRef.current !== null) {
        window.clearTimeout(calibrationDebounceRef.current);
      }
      if (previewDebounceRef.current !== null) {
        window.clearTimeout(previewDebounceRef.current);
        previewDebounceRef.current = null;
      }
      calibrationDebounceRef.current = window.setTimeout(() => {
        void (async () => {
          try {
            // 带边界预览时抑制中性帧覆盖，先保存校准再串联单帧原子注入边界姿态（零回弹竞态）
            const updated = await api.updateVtsCalibration(nextCal, !boundaryPreview);
            setCalibrationState(updated);
            if (boundaryPreview) {
              await api.previewVtsCalibrationParam(
                boundaryPreview.paramId,
                boundaryPreview.value,
                boundaryPreview.extraValues,
              );
            }
          } catch (err) {
            showToast(err instanceof Error ? err.message : '保存模型校准失败', 'error');
          }
        })();
      }, 35);
    },
    [showToast],
  );

  const handlePreviewCalibrationParam = useCallback(
    (paramId: string, value: number, extraValues?: Record<string, number>) => {
      if (previewDebounceRef.current !== null) {
        window.clearTimeout(previewDebounceRef.current);
      }
      previewDebounceRef.current = window.setTimeout(() => {
        void api.previewVtsCalibrationParam(paramId, value, extraValues).catch(() => {
          // 未连接或预览异常时静默忽略
        });
      }, 25);
    },
    [],
  );

  const handleResetCalibration = async () => {
    const updated = await api.resetVtsCalibration();
    setCalibrationState(updated);
    showToast('已恢复当前模型默认参数范围与视觉中心', 'ok');
  };

  const handleSaveModelCalibrationPreset = async (payload: {
    name: string;
    model_name: string;
  }) => {
    try {
      const saved = await api.saveVtsCalibrationPreset({
        name: payload.name,
        model_name: payload.model_name,
        calibration: calibrationState?.calibration,
      });
      const latest = await api.listVtsCalibrationPresets();
      setCalibrationPresets(latest);
      showToast(`已保存模型适配预设「${saved.name}」（模型：${saved.model_name}）`, 'ok');
    } catch (err) {
      showToast(err instanceof Error ? err.message : '保存模型适配预设失败', 'error');
    }
  };

  const handleApplyModelCalibrationPreset = async (presetId: string) => {
    try {
      const updated = await api.applyVtsCalibrationPreset(presetId);
      setCalibrationState(updated);
      showToast('已应用模型适配预设并同步刷新 VTS', 'ok');
    } catch (err) {
      showToast(err instanceof Error ? err.message : '应用模型适配预设失败', 'error');
    }
  };

  const handleDeleteModelCalibrationPreset = async (presetId: string) => {
    try {
      await api.deleteVtsCalibrationPreset(presetId);
      const latest = await api.listVtsCalibrationPresets();
      setCalibrationPresets(latest);
      showToast('已删除模型适配预设', 'info');
    } catch (err) {
      showToast(err instanceof Error ? err.message : '删除模型适配预设失败', 'error');
    }
  };

  const handleSwitchVtsMode = async (driverMode: VTSDriverMode) => {
    const st = await api.setVtsMode(driverMode);
    setVtsStatus(st);
    showToast(
      `已切换至${driverMode === 'enhanced' ? '独立九轴 / VBridger 增强模式' : '标准兼容模式'}`,
      'ok',
    );
  };

  const handleRegisterParams = async () => {
    const res = await api.registerEnhancedParams();
    setChecklist(res.checklist);
    showToast(
      res.connected
        ? `自定义参数注册完成：${res.registered_count}/${res.total_count} 项已就绪`
        : '当前未连接 VTS，请先连接后再执行一键注册',
      res.connected ? 'ok' : 'info',
    );
  };

  const handleTestPulse = async (
    pulse: 'nod' | 'blink' | 'lipsync' | 'smile' | 'body_sway',
  ) => {
    const res = await api.sendTestPulse(pulse, 1.2);
    showToast(res.message, res.sent_to_vts ? 'ok' : 'info');
  };

  const handleToggleExpression = async (file: string, active: boolean) => {
    await api.triggerExpression(file, active, 0.25);
    const caps = await api.getVtsCapabilities(true);
    setVtsCapabilities(caps);
  };

  const handleTriggerHotkey = async (hotkeyId: string) => {
    await api.triggerHotkey(hotkeyId);
    showToast('已触发模型热键', 'ok');
  };

  const handleSaveConfig = async (payload: Record<string, unknown>) => {
    const updated = await api.updateConfig(payload);
    setConfig(updated);
    showToast('系统配置已保存', 'ok');
  };

  const handleApplyPreset = useCallback(
    (preset: StylePresetInfo) => {
      const currentSeed =
        latestScriptRef.current?.style.seed ??
        project?.script?.style.seed ??
        project?.meta.default_seed ??
        42;
      handleStyleChange(
        {
          ...preset.style,
          preset: preset.base_preset || preset.style.preset,
          seed: currentSeed,
        },
        { immediate: true },
      );
      if (preset.director_instruction && preset.director_instruction.trim()) {
        handleChangeDirectorInstruction(preset.director_instruction);
      }
    },
    [
      handleChangeDirectorInstruction,
      handleStyleChange,
      project?.meta.default_seed,
      project?.script?.style.seed,
    ],
  );

  const handleSaveCustomPreset = async (payload: {
    name: string;
    recommended_mode: AudioMode;
    base_preset: string;
    style: StyleControls;
  }) => {
    try {
      const created = await api.createCustomPreset({
        ...payload,
        director_instruction: directorInstruction,
      });
      setPresets((prev) => [...prev, created]);
      showToast(`已保存自定义全局预设「${created.name}」`, 'ok');
    } catch (err) {
      showToast(err instanceof Error ? err.message : '保存自定义预设失败', 'error');
    }
  };

  const handleDeleteCustomPreset = async (presetId: string) => {
    try {
      await api.deleteCustomPreset(presetId);
      setPresets((prev) => prev.filter((p) => p.id !== presetId));
      showToast('已删除自定义全局预设', 'info');
    } catch (err) {
      showToast(err instanceof Error ? err.message : '删除预设失败', 'error');
    }
  };

  const handleExportConfigBundle = async () => {
    try {
      const bundle = await api.exportConfigBundle();
      const blob = new Blob([JSON.stringify(bundle, null, 2)], {
        type: 'application/json;charset=utf-8',
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      const stamp = new Date().toISOString().slice(0, 10);
      a.download = `live2d-director-config-${stamp}.json`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
      showToast(
        `已导出配置包（含 ${Object.keys(bundle.vts_calibrations).length} 套模型校准与 ${bundle.custom_presets.length} 套自定义预设）`,
        'ok',
      );
    } catch (err) {
      showToast(err instanceof Error ? err.message : '导出配置包失败', 'error');
    }
  };

  const handleImportConfigBundle = async (file: File) => {
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as ConfigBundle;
      const res = await api.importConfigBundle(parsed);
      setConfig(res.config);
      setCalibrationState(res.calibration);
      setPresets(res.presets);
      const calPresets = await api.listVtsCalibrationPresets().catch(() => null);
      if (calPresets) setCalibrationPresets(calPresets);
      showToast(
        `配置包导入成功：已恢复 ${res.imported_calibrations} 套模型校准、${res.imported_calibration_presets ?? 0} 套模型适配预设与 ${res.imported_presets} 套自定义风格预设`,
        'ok',
      );
    } catch (err) {
      showToast(err instanceof Error ? `导入配置包失败：${err.message}` : '导入配置包失败', 'error');
    }
  };

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-studio-bg text-slate-100">
      {/* 隐藏 HTML5 同步音频源 */}
      {activeProjectId && project?.meta.audio_filename && (
        <audio
          ref={audioRef}
          src={api.getAudioUrl(activeProjectId, audioCacheBust)}
          preload="auto"
          className="hidden"
        />
      )}

      {/* 顶部顶栏 */}
      <TopBar
        projects={projects}
        activeProjectId={activeProjectId}
        onSelectProject={(id) => void loadProject(id)}
        onCreateProject={handleCreateProject}
        onDeleteProject={handleDeleteProject}
        saveStatus={saveStatus}
        vtsStatus={vtsStatus}
        onOpenVtsDrawer={() => setVtsDrawerOpen(true)}
        config={config}
        onOpenLlmModal={() => setLlmModalOpen(true)}
        playback={playback}
        canPlay={Boolean(project?.has_motion)}
        onPlay={() => void handlePlay()}
        onPause={() => void handlePause()}
        onStop={() => void handleStop()}
        onToggleLoop={() => void handleToggleLoop()}
        onToggleRecordingMode={() => void handleToggleRecordingMode()}
        onChangeAvOffset={(ms) => void handleChangeAvOffset(ms)}
        volume={volume}
        muted={muted}
        onChangeVolume={handleChangeVolume}
        onToggleMute={handleToggleMute}
        onExportBundle={handleExportConfigBundle}
        onImportBundle={handleImportConfigBundle}
      />

      {/* 三栏主工作区 */}
      <div className="flex flex-1 min-h-0 overflow-hidden">
        <LeftSidebar
          project={project}
          scriptText={scriptText}
          onChangeScriptText={handleChangeScriptText}
          onImportRecognizedScript={(recognized) => {
            if (scriptTextDebounceRef.current !== null) {
              window.clearTimeout(scriptTextDebounceRef.current);
              scriptTextDebounceRef.current = null;
            }
            setScriptText(recognized);
            if (activeProjectId) {
              const pid = activeProjectId;
              void api.updateProject(pid, { script_text: recognized }).then((updated) => {
                setProjects((prev) => prev.map((p) => (p.project_id === pid ? updated : p)));
                setProject((prev) =>
                  prev && prev.meta.project_id === pid ? { ...prev, meta: updated } : prev,
                );
              });
            }
            showToast('已将本地 ASR 识别文本导入台本编辑区，可随时插入表情标签', 'ok');
          }}
          directorInstruction={directorInstruction}
          onChangeDirectorInstruction={handleChangeDirectorInstruction}
          mode={mode}
          onChangeMode={(m) => {
            setMode(m);
            if (activeProjectId) {
              const pid = activeProjectId;
              void api.updateProject(pid, { mode: m }).then((updated) => {
                setProjects((prev) => prev.map((p) => (p.project_id === pid ? updated : p)));
                setProject((prev) =>
                  prev && prev.meta.project_id === pid ? { ...prev, meta: updated } : prev,
                );
              });
            }
          }}
          separateVocals={separateVocals}
          onChangeSeparateVocals={(v) => {
            setSeparateVocals(v);
            if (activeProjectId) {
              const pid = activeProjectId;
              void api.updateProject(pid, { separate_vocals: v }).then((updated) => {
                setProjects((prev) => prev.map((p) => (p.project_id === pid ? updated : p)));
                setProject((prev) =>
                  prev && prev.meta.project_id === pid ? { ...prev, meta: updated } : prev,
                );
              });
            }
          }}
          onUploadAudio={handleUploadAudio}
          uploading={uploading}
          onAnalyze={handleAnalyze}
          activeJob={activeJob}
          onDirect={handleDirect}
          directing={directing}
          llmReady={Boolean(config?.llm_enabled && config?.llm_api_key_configured)}
          systemCapabilities={systemCapabilities}
          hardwareProfile={hardwareProfile}
        />

        <TimelineEditor
          analysis={project?.analysis ?? null}
          script={project?.script ?? null}
          curves={curves}
          capabilities={vtsCapabilities}
          playback={playback}
          selectedItems={selectedItems}
          onSelectItems={setSelectedItems}
          onDeleteItems={handleDeleteItems}
          toolMode={toolMode}
          onChangeToolMode={setToolMode}
          onUpdateScript={handleUpdateScript}
          onSeek={handleSeek}
          onUpdateLoop={(s, e, en) => void handleUpdateLoop(s, e, en)}
        />

        <RightInspector
          script={project?.script ?? null}
          presets={presets}
          capabilities={vtsCapabilities}
          selectedItems={selectedItems}
          onClearSelection={() => setSelectedItems([])}
          onDeleteItems={handleDeleteItems}
          onShiftSelectedItems={handleShiftSelectedItems}
          onUpdateScript={handleUpdateScript}
          onStyleChange={handleStyleChange}
          onApplyPreset={handleApplyPreset}
          onSaveCustomPreset={handleSaveCustomPreset}
          onDeleteCustomPreset={handleDeleteCustomPreset}
          recomputing={recomputing}
          lastRecomputeMs={lastRecomputeMs}
          vtsConnected={vtsStatus.connected}
          calibrationState={calibrationState}
          calibrationPresets={calibrationPresets}
          onUpdateCalibration={handleUpdateCalibration}
          onPreviewCalibrationParam={handlePreviewCalibrationParam}
          onResetCalibration={handleResetCalibration}
          onSaveModelPreset={handleSaveModelCalibrationPreset}
          onApplyModelPreset={handleApplyModelCalibrationPreset}
          onDeleteModelPreset={handleDeleteModelCalibrationPreset}
        />
      </div>

      {/* 3 秒录制预备拍倒计时醒目浮层 */}
      {playback.state === 'countdown' && (
        <div className="pointer-events-none fixed inset-0 z-40 flex items-center justify-center bg-black/35 backdrop-blur-[2px]">
          <div className="flex flex-col items-center rounded-2xl border border-rose-500/60 bg-[#0d111a]/95 px-10 py-6 shadow-2xl">
            <div className="text-xs font-semibold uppercase tracking-widest text-rose-300">
              录制预备拍 · 请启动 OBS 录屏
            </div>
            <div className="mt-2 font-mono text-6xl font-bold text-white tabular-nums">
              {Math.ceil(playback.countdown_remaining)}
            </div>
            <div className="mt-2 text-[11px] text-studio-muted">
              模型正在保持自然呼吸待机，倒计时归零后自动进入 60fps 同步表演
            </div>
          </div>
        </div>
      )}

      {/* VTS 双模式驱动向导抽屉 */}
      <VTSDrawer
        open={vtsDrawerOpen}
        onClose={() => setVtsDrawerOpen(false)}
        status={vtsStatus}
        capabilities={vtsCapabilities}
        checklist={checklist}
        onConnect={handleConnectVts}
        onDisconnect={handleDisconnectVts}
        onRefreshCapabilities={handleRefreshCapabilities}
        onSwitchMode={handleSwitchVtsMode}
        onRegisterParams={handleRegisterParams}
        onTestPulse={handleTestPulse}
        onToggleExpression={handleToggleExpression}
        onTriggerHotkey={handleTriggerHotkey}
      />

      {/* LLM 智能导演设置弹窗 */}
      <LLMSettingsModal
        open={llmModalOpen}
        config={config}
        onClose={() => setLlmModalOpen(false)}
        onSave={handleSaveConfig}
      />

      {/* 右下角轻提示 Toast（支持点击关闭，长诊断信息完整展示） */}
      {toast && (
        <div
          onClick={() => setToast(null)}
          title="点击关闭提示"
          className={`fixed bottom-4 right-4 z-50 max-w-lg cursor-pointer rounded-lg border px-3.5 py-2.5 text-xs leading-relaxed shadow-xl backdrop-blur break-words ${
            toast.kind === 'error'
              ? 'border-rose-500/60 bg-rose-950/95 text-rose-100'
              : toast.kind === 'ok'
                ? 'border-emerald-500/50 bg-emerald-950/90 text-emerald-100'
                : 'border-sky-500/50 bg-slate-900/95 text-sky-100'
          }`}
        >
          {toast.text}
        </div>
      )}
    </div>
  );
};

export default App;
