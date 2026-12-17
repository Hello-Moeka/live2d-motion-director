import type {
  AudioMode,
  EmotionLabel,
  GazeTarget,
  GestureIntent,
  MusicSectionType,
} from '../types/api';

export const EMOTION_META: Record<
  EmotionLabel,
  { label: string; bg: string; border: string; text: string }
> = {
  neutral: { label: '平静自然', bg: 'bg-slate-600/35', border: 'border-slate-400/50', text: 'text-slate-200' },
  happy: { label: '开心微笑', bg: 'bg-emerald-500/30', border: 'border-emerald-400/60', text: 'text-emerald-200' },
  tender: { label: '深情温柔', bg: 'bg-sky-500/30', border: 'border-sky-400/60', text: 'text-sky-200' },
  excited: { label: '元气激动', bg: 'bg-pink-500/30', border: 'border-pink-400/60', text: 'text-pink-200' },
  sad: { label: '委屈忧伤', bg: 'bg-indigo-500/35', border: 'border-indigo-400/60', text: 'text-indigo-200' },
  surprised: { label: '惊讶挑眉', bg: 'bg-amber-500/30', border: 'border-amber-400/60', text: 'text-amber-200' },
  angry: { label: '生气严肃', bg: 'bg-rose-600/35', border: 'border-rose-400/60', text: 'text-rose-200' },
  shy: { label: '害羞脸红', bg: 'bg-fuchsia-500/30', border: 'border-fuchsia-400/60', text: 'text-fuchsia-200' },
  playful: { label: '调皮灵动', bg: 'bg-violet-500/30', border: 'border-violet-400/60', text: 'text-violet-200' },
  focused: { label: '专注认真', bg: 'bg-cyan-600/30', border: 'border-cyan-400/60', text: 'text-cyan-200' },
};

export const GESTURE_LABELS: Record<GestureIntent, string> = {
  none: '无特定动作',
  nod_emphasis: '重音点头',
  head_tilt_curious: '好奇歪头',
  lean_in: '交流前倾',
  sway_groove: '节拍律动',
  high_note_lift: '高音仰头',
  eyes_closed_singing: '闭眼深情唱',
  breath_lift: '换气微抬',
  look_away_think: '移目思考',
};

export const GAZE_LABELS: Record<GazeTarget, string> = {
  camera: '直视镜头',
  up_left: '左上方',
  up_right: '右上方',
  down_lyrics: '垂目看词',
  left: '左侧',
  right: '右侧',
};

export const SECTION_META: Record<MusicSectionType, { label: string; color: string }> = {
  intro: { label: '前奏', color: 'rgba(100, 116, 139, 0.28)' },
  verse: { label: '主歌', color: 'rgba(56, 189, 248, 0.20)' },
  pre_chorus: { label: '预副歌', color: 'rgba(167, 139, 250, 0.25)' },
  chorus: { label: '副歌', color: 'rgba(244, 114, 182, 0.26)' },
  instrumental: { label: '间奏', color: 'rgba(251, 191, 36, 0.22)' },
  outro: { label: '尾声', color: 'rgba(52, 211, 153, 0.22)' },
};

export const CURVE_CHANNEL_META: Array<{
  key: string;
  label: string;
  color: string;
  min: number;
  max: number;
  defaultEnabled: boolean;
}> = [
  { key: 'mouth_open', label: 'MouthOpen', color: '#38bdf8', min: 0, max: 1, defaultEnabled: true },
  { key: 'head_x', label: 'FaceAngleX', color: '#34d399', min: -1, max: 1, defaultEnabled: true },
  { key: 'head_y', label: 'FaceAngleY', color: '#fbbf24', min: -1, max: 1, defaultEnabled: true },
  { key: 'head_z', label: 'FaceAngleZ', color: '#a78bfa', min: -1, max: 1, defaultEnabled: false },
  { key: 'body_x', label: 'SimBodyAngleX', color: '#f472b6', min: -1, max: 1, defaultEnabled: true },
  { key: 'body_z', label: 'SimBodyAngleZ', color: '#fb923c', min: -1, max: 1, defaultEnabled: true },
  { key: 'eye_open_left', label: 'EyeOpenLeft', color: '#22d3ee', min: 0, max: 1, defaultEnabled: true },
  { key: 'eye_open_right', label: 'EyeOpenRight', color: '#818cf8', min: 0, max: 1, defaultEnabled: false },
  { key: 'mouth_smile', label: 'MouthSmile', color: '#facc15', min: 0, max: 1, defaultEnabled: false },
  { key: 'breath', label: 'SimBreath', color: '#4ade80', min: 0, max: 1, defaultEnabled: false },
];

export const INLINE_QUICK_TAGS: Array<{ tag: string; label: string }> = [
  { tag: '[微笑]', label: '微笑' },
  { tag: '[深情]', label: '深情' },
  { tag: '[惊讶]', label: '惊讶' },
  { tag: '[闭眼]', label: '闭眼' },
  { tag: '[wink]', label: 'wink' },
  { tag: '[害羞]', label: '害羞' },
  { tag: '[点头]', label: '点头' },
  { tag: '[歪头]', label: '歪头' },
];

export const MODE_LABELS: Record<AudioMode, string> = {
  speech: '演说 / 杂谈',
  singing: '唱歌 / 翻唱',
};

export function formatTimecode(sec: number): string {
  const clamped = Math.max(0, Number.isFinite(sec) ? sec : 0);
  const mins = Math.floor(clamped / 60);
  const secs = Math.floor(clamped % 60);
  const ms = Math.floor((clamped - Math.floor(clamped)) * 100);
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}.${String(ms).padStart(2, '0')}`;
}
