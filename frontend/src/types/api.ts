export type AudioMode = 'speech' | 'singing';
export type VTSDriverMode = 'standard' | 'enhanced';
export type JobStatus = 'pending' | 'running' | 'completed' | 'failed' | 'cancelled';

export type EmotionLabel =
  | 'neutral'
  | 'happy'
  | 'tender'
  | 'excited'
  | 'sad'
  | 'surprised'
  | 'angry'
  | 'shy'
  | 'playful'
  | 'focused';

export type GestureIntent =
  | 'none'
  | 'nod_emphasis'
  | 'head_tilt_curious'
  | 'lean_in'
  | 'sway_groove'
  | 'high_note_lift'
  | 'eyes_closed_singing'
  | 'breath_lift'
  | 'look_away_think';

export type GazeTarget =
  | 'camera'
  | 'up_left'
  | 'up_right'
  | 'down_lyrics'
  | 'left'
  | 'right';

export type MusicSectionType =
  | 'intro'
  | 'verse'
  | 'pre_chorus'
  | 'chorus'
  | 'instrumental'
  | 'outro';

export interface VTSParameterInfo {
  name: string;
  added_by: string;
  value: number;
  min: number;
  max: number;
  default_value: number;
}

export interface VTSExpressionInfo {
  name: string;
  file: string;
  active: boolean;
  deactivate_when_key_is_let_go: boolean;
  auto_deactivate_after_seconds: boolean;
  seconds_remaining: number;
}

export interface VTSHotkeyInfo {
  name: string;
  type: string;
  description: string;
  file: string;
  hotkey_id: string;
}

export interface VTSModelInfo {
  model_loaded: boolean;
  model_name: string;
  model_id: string;
  vts_model_name: string;
  vts_model_icon_name: string;
  live2d_model_name: string;
  number_of_live2d_parameters: number;
  number_of_live2d_artmeshes: number;
  has_physics_file: boolean;
}

export interface VTSModelCapabilities {
  model_info: VTSModelInfo;
  default_parameters: VTSParameterInfo[];
  custom_parameters: VTSParameterInfo[];
  live2d_parameters: VTSParameterInfo[];
  expressions: VTSExpressionInfo[];
  hotkeys: VTSHotkeyInfo[];
}

export interface VTSConnectionStatus {
  connected: boolean;
  authenticated: boolean;
  ws_url: string;
  driver_mode: VTSDriverMode;
  vts_version: string;
  api_version: string;
  model_info: VTSModelInfo | null;
  last_error: string | null;
}

export interface ParameterBindingCheckItem {
  name: string;
  explanation: string;
  source_channel: string;
  recommended_live2d_target: string;
  min: number;
  max: number;
  default_value: number;
  registered: boolean;
}

export interface ParameterRangeOverride {
  param_id: string;
  enabled: boolean;
  out_min: number;
  out_max: number;
  offset: number;
}

export interface VisualCenterConfig {
  gaze_x: number;
  gaze_y: number;
  head_x: number;
  head_y: number;
  head_z: number;
  link_head_to_gaze: boolean;
}

export interface ModelCalibration {
  model_id: string;
  visual_center: VisualCenterConfig;
  overrides: Record<string, ParameterRangeOverride>;
  protected_expressions?: string[];
  protected_hotkeys?: string[];
}

export interface CalibrationParameterMeta {
  param_id: string;
  label: string;
  group: 'mouth' | 'eyes' | 'body';
  group_label: string;
  base_min: number;
  base_max: number;
  default_min: number;
  default_max: number;
  default_value: number;
  step: number;
  enhanced_only: boolean;
}

export interface CalibrationStateResponse {
  model_id: string;
  model_name: string;
  connected: boolean;
  calibration: ModelCalibration;
  parameters: CalibrationParameterMeta[];
}

export interface ModelCalibrationPreset {
  id: string;
  name: string;
  model_name: string;
  model_id: string;
  calibration: ModelCalibration;
  updated_at: string;
}

export interface CalibrationPresetListResponse {
  current_model_name: string;
  current_model_id: string;
  presets: ModelCalibrationPreset[];
}

export interface WaveformPeaks {
  sample_rate: number;
  duration: number;
  num_buckets: number;
  mins: number[];
  maxs: number[];
}

export interface AlignedWord {
  text: string;
  start: number;
  end: number;
  confidence: number;
  char_offset: number | null;
}

export interface MusicSection {
  section_type: MusicSectionType;
  start: number;
  end: number;
  energy_mean: number;
  label: string;
}

export interface BeatGrid {
  bpm: number;
  beats: number[];
  downbeats: number[];
  onset_strength: number[];
}

export interface AudioAnalysisResult {
  audio_sha256: string;
  mode: AudioMode;
  duration: number;
  fps: number;
  sample_rate: number;
  vocals_separated: boolean;
  waveform: WaveformPeaks;
  beat_grid: BeatGrid;
  sections: MusicSection[];
  words: AlignedWord[];
  cleaned_script: string;
  alignment_method: string;
}

export interface EmotionSpan {
  id: string;
  start: number;
  end: number;
  emotion: EmotionLabel;
  intensity: number;
  reason: string;
}

export interface GestureEvent {
  id: string;
  start: number;
  end: number;
  intent: GestureIntent;
  intensity: number;
  direction: number;
  note: string;
}

export interface GazeEvent {
  id: string;
  start: number;
  end: number;
  target: GazeTarget;
  strength: number;
}

export interface ExpressionEvent {
  id: string;
  time: number;
  expression: string;
  active: boolean;
  fade_time: number;
}

export interface HotkeyEvent {
  id: string;
  time: number;
  hotkey_id: string;
  label: string;
}

export interface StyleControls {
  preset: string;
  amplitude: number;
  energy: number;
  groove: number;
  blink_rate: number;
  gaze_activity: number;
  lipsync_gain: number;
  smoothing: number;
  randomness: number;
  seed: number;
}

export interface PerformanceScript {
  mode: AudioMode;
  duration: number;
  source: 'local' | 'llm' | 'manual';
  summary: string;
  style: StyleControls;
  emotions: EmotionSpan[];
  gestures: GestureEvent[];
  gaze: GazeEvent[];
  expressions: ExpressionEvent[];
  hotkeys: HotkeyEvent[];
}

export interface JobProgress {
  job_id: string;
  project_id: string | null;
  stage: string;
  status: JobStatus;
  progress: number;
  message: string;
  error: string | null;
  updated_at: string;
}

export interface ProjectMeta {
  project_id: string;
  name: string;
  mode: AudioMode;
  audio_filename: string | null;
  audio_path: string | null;
  script_text: string;
  director_instruction?: string;
  default_seed?: number | null;
  separate_vocals: boolean;
  driver_mode: VTSDriverMode;
  audio_offset_ms: number;
  created_at: string;
  updated_at: string;
}

export interface MotionSummary {
  fps: number;
  duration: number;
  num_frames: number;
  preset: string;
  seed: number;
  expression_event_count: number;
  hotkey_event_count: number;
}

export interface ProjectState {
  meta: ProjectMeta;
  has_analysis: boolean;
  has_script: boolean;
  has_motion: boolean;
  analysis: AudioAnalysisResult | null;
  script: PerformanceScript | null;
  motion_summary: MotionSummary | null;
  active_job: JobProgress | null;
}

export interface SystemCapabilities {
  asr_available: boolean;
  cuda_available: boolean;
  demucs_available: boolean;
  sounddevice_available: boolean;
}

export type HardwareTier = 'gpu_high' | 'gpu_mid' | 'cpu_strong' | 'cpu_lite';

export interface HardwareProfile {
  tier: HardwareTier;
  tier_label: string;
  has_cuda: boolean;
  gpu_name: string;
  gpu_vram_gb: number;
  cpu_cores: number;
  ram_gb: number;
  asr_available?: boolean;
  demucs_available?: boolean;
  sounddevice_available?: boolean;
  recommended_whisper_model: string;
  recommended_whisper_device: string;
  recommended_whisper_compute_type?: string;
  recommended_separator_backend: string;
  separator_device?: string;
  fallback_chain_summary: string;
}

export interface HealthStatus {
  status: string;
  version: string;
  vts_connected: boolean;
  vts_authenticated: boolean;
  driver_mode: VTSDriverMode;
  engines: Record<string, boolean>;
  capabilities: SystemCapabilities;
  hardware?: HardwareProfile | null;
}

export interface PublicConfig {
  vts_ws_url: string;
  vts_default_mode: VTSDriverMode;
  fps: number;
  audio_offset_ms: number;
  countdown_seconds: number;
  llm_enabled: boolean;
  llm_base_url: string;
  llm_model: string;
  llm_timeout_sec: number;
  llm_temperature: number;
  llm_api_key_configured: boolean;
  llm_api_key_masked: string;
  whisper_model_size: string;
  whisper_device: string;
}

export interface LLMTestResponse {
  ok: boolean;
  latency_ms: number;
  model: string;
  base_url: string;
  reply_preview: string;
  error: string | null;
}

export interface StylePresetInfo {
  id: string;
  name: string;
  subtitle: string;
  description: string;
  recommended_mode: AudioMode;
  accent_color: string;
  style: StyleControls;
  is_custom?: boolean;
  base_preset?: string;
  director_instruction?: string;
}

export interface CustomGlobalPreset {
  id: string;
  name: string;
  description: string;
  recommended_mode: AudioMode;
  base_preset: string;
  style: StyleControls;
  director_instruction: string;
  created_at: string;
}

export interface ConfigBundle {
  version: string;
  exported_at: string;
  app_config: Record<string, unknown>;
  vts_calibrations: Record<string, ModelCalibration>;
  custom_presets: CustomGlobalPreset[];
  model_calibration_presets?: ModelCalibrationPreset[];
}

export interface ConfigBundleImportResponse {
  imported_calibrations: number;
  imported_presets: number;
  imported_calibration_presets?: number;
  config: PublicConfig;
  calibration: CalibrationStateResponse;
  presets: StylePresetInfo[];
  calibration_presets?: ModelCalibrationPreset[];
}

export interface ScriptUpdateResponse {
  script: PerformanceScript;
  motion_summary: MotionSummary;
  recompute_ms: number;
  fallback_reason: string | null;
}

export interface PreviewCurves {
  fps: number;
  duration: number;
  num_frames: number;
  times: number[];
  channels: Record<string, number[]>;
}

export interface PlaybackState {
  state: 'stopped' | 'countdown' | 'playing' | 'paused';
  state_seq?: number;
  project_id: string | null;
  current_time: number;
  duration: number;
  is_looping: boolean;
  loop_start: number;
  loop_end: number;
  av_offset_ms: number;
  volume?: number;
  countdown_seconds: number;
  countdown_remaining: number;
  recording_mode: boolean;
  clock_mode: 'browser' | 'local_audio';
}

export type SelectedTimelineItem =
  | { kind: 'emotion'; id: string }
  | { kind: 'gesture'; id: string }
  | { kind: 'gaze'; id: string }
  | { kind: 'expression'; id: string }
  | { kind: 'hotkey'; id: string };

export interface WSEventEnvelope {
  type: 'hello' | 'pong' | 'job_progress' | 'vts_status' | 'playback_state';
  timestamp: number;
  data: Record<string, unknown>;
}
