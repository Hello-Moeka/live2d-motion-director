<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://shieldcn.dev/header/graph.svg?title=Live2D+Motion+Director&subtitle=%E9%9D%A2%E5%90%91+VTube+Studio+%E7%9A%84%E5%8E%BB%E4%BA%BA%E6%9C%BA%E6%84%9F%E4%BB%BF%E7%94%9F%E9%9D%A2%E6%8D%95%E9%A9%B1%E5%8A%A8%E5%BC%95%E6%93%8E&align=left&mode=dark" />
    <img alt="Live2D Motion Director" src="https://shieldcn.dev/header/graph.svg?title=Live2D+Motion+Director&subtitle=%E9%9D%A2%E5%90%91+VTube+Studio+%E7%9A%84%E5%8E%BB%E4%BA%BA%E6%9C%BA%E6%84%9F%E4%BB%BF%E7%94%9F%E9%9D%A2%E6%8D%95%E9%A9%B1%E5%8A%A8%E5%BC%95%E6%93%8E&align=left&mode=light" />
  </picture>
</p>

<p align="center">
  <strong>纯音频优先（Audio-First）——无需手写台本，上传干声或混音即可由本地 GPU 自动完成人声分离、ASR 听写与音素对齐，经本地/LLM 混合导演与 60fps 仿生动力学合成，实时驱动 VTube Studio 演绎自然逼真的唱歌与演说表演。</strong>
</p>

<p align="center">
  <a href="#快速开始">快速开始</a> ·
  <a href="#系统架构">系统架构</a> ·
  <a href="docs/VTS_SETUP.md">VTS 双模式与录制指南</a> ·
  <a href="CHANGELOG.md">更新日志</a> ·
  <a href="#配置与接口说明">配置与接口</a> ·
  <a href="#开发与测试">开发与测试</a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="GNU AGPL-3.0 License" src="https://shieldcn.dev/badge/License-AGPL--3.0-blue.svg?variant=secondary" /></a>
  <img alt="Python 3.11" src="https://shieldcn.dev/badge/Python-3.11-blue.svg?variant=branded&logo=python" />
  <img alt="VTube Studio Public API v1.0" src="https://shieldcn.dev/badge/VTube%20Studio-API%20v1.0-purple.svg?variant=secondary" />
  <img alt="60fps Motion Engine" src="https://shieldcn.dev/badge/Motion-60fps%20Bionic-cyan.svg?variant=secondary" />
  <img alt="Dual Mode 9-Axis and VBridger" src="https://shieldcn.dev/badge/Driver-Standard%20%2B%209--Axis%20%2F%20VBridger-orange.svg?variant=secondary" />
</p>

---

## 核心特性

### 1. 去人机感仿生动力学引擎
- **音素 + 共振峰双通道融合口型**：结合 `PhonemeSegment` 协同发音前瞻与声学包络/共振峰特征，遇双唇音 `BILABIAL`（`b / p / m`）执行二阶滤波后强闭口门控，同步输出标准口型与 VBridger 7 路精细嘴型通道。
- **二阶弹簧阻尼九轴运动链**：基于 $y + k_1\dot{y} + k_2\ddot{y} = x + k_3\dot{x}$ 临界步长子步迭代求解（60fps 永不发散），独立解耦头部三轴、躯干三轴、空间位移与呼吸，内置 **80–130ms 头身相位滞后** 与跨轴反向平衡，消除僵硬“纸片平移”。
- **强镜头聚焦眼动、三段式停顿眨眼与眼睑-视线联动**：导演层与眼动层协同保障 85%–92% 时间稳稳聚焦镜头、收敛微扫视杜绝眼神乱飘；采用「余弦平滑闭合 `62–76ms` + 谷底完全闭合停顿 `26–42ms`（防止单帧尖刺被 VTS 平滑吞成半眨抽搐）+ 柔和弹开 `130–165ms`」三段式双目同步眨眼（异步 `0–4ms`），配合对数正态间隔、笑眼上限联动、VOR 反向补偿与 **眼睑-视线垂直联动**（下视自然微垂上眼睑）；全预设内置自然睁眼上限（`eye_open_ceiling` `0.75 ~ 0.84`、硬顶 `≤0.90`）并与 VTS `EyeOpen` 生理映射协同杜绝瞪眼。
- **从容多模态表演策略与 8 套内置预设（6 唱歌 + 2 演说）+ 自定义全局预设**：唱歌模式内置 **乐句级 5 模态动作语汇状态机**，每段语汇保持 **8–16 拍（`≥3.8s`，常见 `4.0–8.0s`）** 并以 `0.95Hz`（~0.85s）丝滑交叉淡入淡出（演说模式自动合并 `<0.70s` 短间隔语段），在轻盈微摇、倾诉歪头前倾、节拍点拍、`1.45–2.45s` 动静留白、温柔侧颜间从容切换。首位内置实机精调推荐版 **`user_tuned_singing`**（自动联动 8 项推荐滑块值），其余涵盖 `natural_cover_singing`、`idol_fresh_singing`、`energetic_singing`、`ballad_singing`、`cool_stage_singing` 与 `natural_speech`、`passionate_speech`，并支持将当前参数一键存为跨项目复用的 **自定义全局预设**。
- **新建工程自动独立随机种子**：每个新建项目自动生成唯一 `default_seed`，避免不同作品共享同一随机轨迹。

### 2. 真人面捕随机性与不确定性机理
通过 `StyleControls.randomness`（`0.0 ~ 1.0`）与可复现随机种子 `seed` 统一调制 6 项结构化随机机理——相同 `seed` 逐帧一致，一键「换一条演绎」即可获得宛如真人重录的新 Take：
- **OU 均值回归基准漂移**：头/肩中轴在数十秒尺度内缓慢微移再自然回归，杜绝全程死锁 `0°`。
- **马尔可夫非机械交替 + 反应时间抖动**：点头/歪头/摇摆方向避免机械左右交替，事件触发叠加 `-35ms ~ +55ms` 人类反应抖动与幅值起伏。
- **泊松偶发微动作**：在低强度间隙自然穿插微歪头思考、嘴角不对称微扬、单侧微挑眉、话前微张嘴预备与深呼吸换姿。
- **动态面部左右非对称**：左右眉高低、眼睑开合微差与眨眼 10–22ms 异步随时间缓慢演变。
- **`<3Hz` 1/f 生理微震颤**：消除静止帧成为绝对笔直死线，同时严禁 `>4Hz` 高频抽搐。
- **发声与口型临场微扰**：相同元音开口度随临场发声力度自然起伏。

### 3. 纯音频优先与干声/混音双兼容管线
- **零台本开箱体验**：默认以「纯音频优先」运行，台本区可选折叠；留空台本时直接由本地 CUDA `faster-whisper`（`float16`）自动听写词/字级时间戳与文本，自动注入时间轴并供 LLM 导演理解语义；无模型权重或离线环境自动降级为 `EnergyFallbackAligner` 能量岛对齐与纯声学驱动。
- **全格式解码与缓存**：支持导入 `WAV / MP3 / FLAC / M4A` 音频，通过 FFmpeg 标准化为 `44.1kHz` 与 `16kHz` 并按 SHA256 缓存，同时生成 2000 桶 `WaveformPeaks` 供前端高帧率渲染。
- **进程内 CUDA 人声分离**：纯人声干声一键直通零耗时；带伴奏混音优先通过进程内 PyTorch CUDA `demucs` 分离（全链路走 `soundfile` 原子读写，彻底兼容 Windows 中文路径与现代 `torchaudio`），未安装重型模型依赖时自动降级为 `spectral_center` 人声增强滤波；`audio-separator` 独立提供于 `[ml-extra]` 扩展组。
- **60fps 声学与音乐结构特征**：严格对齐 60fps 输出 10 通道 `AcousticFrames`（非对称 25ms/90ms RMS 包络、VAD、吸气换气检测、`librosa.yin` 周期性门控 F0、4.5–7.5Hz 颤音、共振峰元音特征）、唱歌模式 `BeatGrid` / `MusicSection` 以及中英日跨语种 8 类音素（含双唇音前置闭口段）。
- **4 级硬件自动探测与纯 CPU 多级兜底 (`audio/hardware.py`)**：后端启动自动探测 GPU 显存、CPU 核心数与物理内存并输出硬件档位（无需独显也可开箱运行），运行时遇 CUDA OOM 或缺重型依赖逐级平滑降级不崩溃：

| 硬件档位 | 触发条件 | ASR 听写 / 对齐策略 | 人声分离策略 |
| --- | --- | --- | --- |
| `gpu_high`（高性能 GPU） | CUDA 且 VRAM ≥ 8 GB | `faster-whisper` `medium` (`cuda/float16`) → `cpu/int8` → 能量岛 | CUDA `htdemucs` → CPU `htdemucs` → `spectral_center` |
| `gpu_mid`（中端 GPU） | CUDA 且 VRAM 4–8 GB | `faster-whisper` `small` (`cuda/int8_float16`) → `cpu/int8` → 能量岛 | CUDA `htdemucs` → CPU `htdemucs` → `spectral_center` |
| `cpu_strong`（纯 CPU 强算力） | 无满足条件 CUDA，CPU ≥ 8 核且 RAM ≥ 12 GB | `faster-whisper` `small` (`cpu/int8`) → `EnergyFallbackAligner` | CPU `htdemucs` → `spectral_center` |
| `cpu_lite`（纯 CPU 轻量兜底） | 低配 CPU 或未安装 `[ml]` 扩展 | `faster-whisper` `tiny` (`cpu/int8`) 或纯声学 `EnergyFallbackAligner` | 纯 NumPy/SciPy `spectral_center`（零大模型秒级增强） |

- **Windows CUDA DLL 自动注册**：`audio/aligner.py` 与 `start.ps1` 自动扫描并注册 `.venv` 内 `nvidia/*/bin`（cuBLAS / cuDNN / NVRTC）与 `torch/lib`，开箱免手动配置系统 CUDA `PATH`。

### 4. 本地 + LLM 混合导演编排与换装保护
- **零外网纯本地基线 (`LocalDirector`)**：解析台本内联标签（如 `[微笑]`、`[深情]`、`[惊讶]`、`[闭眼]`、`[wink]`），融合音乐段落、高音/高能/换气段与模型真实 `.exp3.json` 表情目录，内置动作冷却（`≥4.2s`）与情绪合并（`<3.5s`）从容节奏约束，离线即可生成完整 `PerformanceScript`。
- **可选 OpenAI 兼容 LLM 导演 (`LLMDirector`)**：兼容 OpenAI、DeepSeek、本地 Ollama 及第三方中转站，默认优先采用 `stream=True` 流式保活聚合（有效规避长音频/中转站 30–60s 断连，默认超时 `120s`，最高支持 `600s`），自动向 LLM 注入对齐台本、8 套预设清单、从容节奏原则、紧凑输出预算与当前模型真实表情/热键白名单；支持为工程配置 **附加导演提示词 (`director_instruction`)** 与快捷人设芯片高优先级引导风格，内置弹窗一键「测试连通性」测速，异常时输出明确诊断并自动回退本地基线。
- **换装 / 配饰 / 常驻表情保护锁**：自动识别中英文换装、外套、发饰、眼镜、配饰、背景等项，并支持用户在面板中手动勾选 `protected_expressions` / `protected_hotkeys`；受保护条目从导演白名单与播放触发双层剔除，绝不误关模型衣服或常驻装饰。

### 5. 双模式 VTS 驱动、实时模型校准与本地 Web 可视化工作台
- **双模式自适应驱动与防 651 播放容错**：支持零配置「标准兼容模式 (`standard`)」与自动注册 12 个 `Sim*` 自定义参数的「独立九轴 / VBridger 增强模式 (`enhanced`)」；本地已有 `vts_token.json` 时后端启动自动轻量重连 VTS，连接后立即加载按 `model_id` 持久化的 `ModelCalibration`（`data/vts_calibration.json`）并推送首帧预览，实时热更新任意参数 `Min/Max` 范围覆写、视觉中心 XY + 头部联动微偏及换装保护锁；未覆写时对 VTS `EyeOpenLeft/Right` 保持生理上限防瞪眼；支持 **时间轴移动/起播/区间循环 VTS 表情差集回溯同步**（拖动或跳转时自动切换到目标时刻前一个应激活的表情并关闭残留表情，绝不误触保护锁或狂闪历史热键）；表情触发自动解析展示名/后缀并预拦截缺失文件，全链路捕获 VTS 651/652 异常绝不中断 60fps 播放，内置 0.15s 保活心跳与 0.45s 平滑归位。
- **暗色后期多轨工作台与可靠自动保存**：React + Vite + TypeScript 本地 Web UI，提供单行齐整响应式顶栏（全控件防折行防重叠、1280px–1920px 零挤压）、6 轨 Canvas/SVG 时间轴（顶部标尺栏支持光标锚点滚轮缩放与 `Shift + 滚轮` 横向平移；播放指针触达视口最右端自动翻页滚动跟随且拖拽时不抢滚；情绪/动作/表情轨采用 **自动多泳道装箱排版**；支持 **选框工具 (`M`) / `Shift` 拖拽跨轨框选多选**、**成组同步平移**、**4 类上下文右键菜单** 及跨 Tab 顶部多选批量编辑条）、左栏实时硬件档位与兜底链徽标、全局快捷键（`Space` 播放/暂停、`Delete`/`Backspace` 批量删除、`Esc` 清空选区、`M` 切换选框）、顶栏实时保存状态徽标（前后端串行队列 + 纯表情/热键改动零重算快路径 + 重启自动恢复上次工程与播控模式）、实时音量调节/一键静音与 **整体配置包一键导出/导入**（脱敏应用配置 + 全部模型校准 + 按模型名适配预设 + 自定义全局预设，永不导出明文 API Key）、右侧双 Tab（**8 套内置预设 + 自定义全局预设** 与 **「模型适配 / 视觉中心」按 Live2D 模型名专属适配预设 / 2D 十字准星 / 参数边界预览 / 换装保护锁**）、VTS 绑定向导与 5 项动作测试脉冲、3 秒预备拍倒计时与毫秒级 `av_offset_ms` 音画延迟校准。

---

## 系统架构

系统采用“**离线深度理解 → 声明式可编辑剧本 → 确定性仿生动力学 → 单调时钟音画同步推流**”四段式流水线，将耗时特征分析与 60fps 实时驱动彻底解耦：

![Live2D Motion Director 系统架构与仿生驱动流水线](assets/architecture.svg)

---

## 技术栈

| 分层 | 核心技术 | 职责与说明 |
| --- | --- | --- |
| 后端运行环境 | Python 3.11 (`uv`) · FastAPI · Uvicorn · Pydantic v2 | 异步 REST / WebSocket 接口、全局 Schema 校验与工程持久化 |
| VTS 通讯层 | `websockets` (`asyncio`) · 单调时钟 (`perf_counter`) | VTS Public API v1.0 鉴权、能力探测、双模式映射、60fps 推流与本地 Mock VTS |
| 音频与对齐层 | FFmpeg · `librosa` · `scipy` · `soundfile` · `pypinyin` | 标准化解码、60fps 声学/BPM 特征提取、能量岛回退对齐与中英日音素映射 |
| 可选 ML 扩展 (`[ml]`) | `torch` / `torchaudio` (`pytorch-cu126` 索引) · `faster-whisper` · `demucs` · `nvidia-cublas-cu12` · `nvidia-cudnn-cu12` | 本地 GPU 加速零台本自动听写与进程内人声分离（额外 `audio-separator` 独立在 `[ml-extra]` 组） |
| 可选声卡直出 (`[audio-playback]`) | `sounddevice` | 支持直接通过本机音频设备同步播放 WAV，未安装时自动切换浏览器时钟协同 |
| 混合导演层 | `openai` Python SDK (`AsyncOpenAI`) + 本地规则引擎 | 支持任意 OpenAI 兼容端点，内置本地零外网基线与失败自动回退 |
| 前端工作台 | React 18 · Vite 6 · TypeScript 5.7 · Tailwind CSS 3 | 6 轨可视化时间轴编辑器、风格/随机感调参面板、VTS 向导与实时 WebSocket 同步 |

---

## 快速开始

### 环境要求

- **操作系统**：Windows 10 / 11（PowerShell 5.1+）
- **Python**：3.11（推荐使用 [`uv`](https://docs.astral.sh/uv/) 管理虚拟环境）
- **Node.js**：18+ 与 npm（用于构建和运行前端工作台）
- **FFmpeg**：需已安装并位于系统 `PATH` 中
- **VTube Studio**：开启 Public API（默认 `ws://127.0.0.1:8001`，详见 [VTS 配置指南](docs/VTS_SETUP.md)）
- **可选 GPU**：配备 NVIDIA CUDA 显卡时可安装 `[ml]` 扩展组加速人声分离与语音对齐

### 1. 克隆仓库与安装依赖

```powershell
# 克隆仓库
git clone https://github.com/Hello-Moeka/live2d-motion-director.git
cd live2d-motion-director

# （可选）按需复制环境变量模板
# Copy-Item .env.example .env

# 1) 安装后端 Python 3.11 依赖
cd backend
# 纯 CPU 轻量模式（免 CUDA / 零大模型，自动启用 cpu_lite 纯声学对齐 + spectral_center 增强与全部测试）
uv sync --python 3.11 --extra dev --extra audio-playback

# NVIDIA CUDA GPU 完整版（推荐：自动通过 pyproject.toml 的 pytorch-cu126 索引安装 PyTorch CUDA + faster-whisper + demucs + sounddevice）
uv sync --python 3.11 --extra dev --extra ml --extra audio-playback

# （可选）额外安装 audio-separator 扩展
# uv sync --python 3.11 --extra dev --extra ml --extra ml-extra --extra audio-playback

# 2) 安装前端依赖
cd ..\frontend
npm install
```

### 2. 一键启动工作台（推荐）

在仓库根目录直接运行 [`start.ps1`](start.ps1)，脚本会自动配置 `PYTHONUTF8=1`、`PYTHONPATH`（规避 Windows 中文路径 `.pth` 编码问题）以及 `.venv` 内的 CUDA DLL 路径（`nvidia/*/bin` 与 `torch/lib`），并同时启动 FastAPI 后端（`http://127.0.0.1:8000`）与 Vite 前端（`http://127.0.0.1:5173`）：

```powershell
# 同时启动前后端（按 Ctrl+C 统一优雅停止）
.\start.ps1

# 仅启动后端（支持开发热重载）
.\start.ps1 -BackendOnly -Reload

# 仅启动前端工作台
.\start.ps1 -FrontendOnly
```

> [!NOTE]
> 如需手动在 `backend/` 目录下直接运行后端命令，请先设置 UTF-8 与 `PYTHONPATH` 环境变量：
> ```powershell
> cd backend
> $env:PYTHONUTF8 = "1"; $env:PYTHONPATH = "$PWD\src"
> uv run uvicorn --app-dir src live2d_director.api.main:app --host 127.0.0.1 --port 8000
> ```

### 3. 五步完成首支表演录制（纯音频优先）

1. 浏览器访问 **`http://127.0.0.1:5173`**，确认左栏本地加速徽标（`GPU ASR 就绪` / `Demucs 就绪`），点击顶栏 **VTS 状态胶囊** 连接本机 VTube Studio（首次请在 VTS 内点击 **Allow**）。
2. 新建工程，在左栏上传音频（干声或带伴奏混音），选择 **演说** 或 **唱歌** 模式（混音可开启「人声/伴奏分离」）；**无需手写台本**（可选展开折叠台本区补充精确歌词或插入 `[微笑]`、`[深情]`、`[闭眼]`、`[wink]` 等标签）。
3. 点击 **一键分析音频**，本地 GPU 自动完成人声分离、60fps 声学/节拍提取与 ASR 自动听写对齐（可一键将识别文本导入台本区）；可按需填写 **附加导演提示词** 或点选快捷人设芯片，再点击 **本地导演编排** 或 **LLM 智能导演编排**。
4. 在中央 6 轨时间轴顶部标尺栏使用滚轮以光标为锚点缩放（`Shift + 滚轮` 横向平移；重叠事件自动多泳道展开不遮挡），可用 **`M` 选框工具 / `Shift` 拖拽** 框选多个事件成组平移、按 **`Delete`/`Backspace`** 批量删除、右键轨道/事件/标尺呼出快捷菜单，按 `Space` 随时播放/暂停、在顶栏调节实时音量；在右栏切换 **8 套内置预设（推荐首选 `user_tuned_singing`）**、将调好的参数 **存为自定义全局预设**，或切到 **「模型适配 / 视觉中心」** Tab 按 Live2D 模型名保存/切换多套专属适配预设、拖动 2D 十字准星、微调参数 Min/Max 与锁定换装/常驻表情；顶栏支持一键导出/导入整套配置包。
5. 开启顶栏 **3 秒预备拍倒计时**，配合 OBS 按下录屏并启动同步播放；如需校准音画偏移，参考 [VTube Studio 双模式配置与 OBS 录制指南](docs/VTS_SETUP.md)。

---

## 配置与接口说明

完整环境变量模板见 [`.env.example`](.env.example)（复制为 `.env` 按需调整，`.env` 已被 `.gitignore` 忽略）。

<details>
<summary><strong>展开查看全部环境变量（前缀 <code>LIVE2D_DIRECTOR_</code>，支持 <code>.env</code> 文件）</strong></summary>

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `LIVE2D_DIRECTOR_VTS_WS_URL` | `ws://127.0.0.1:8001` | VTube Studio Public API WebSocket 地址 |
| `LIVE2D_DIRECTOR_VTS_PLUGIN_NAME` | `Live2D Motion Director` | VTS 鉴权弹窗显示的插件名 |
| `LIVE2D_DIRECTOR_VTS_PLUGIN_DEVELOPER` | `Moeka` | VTS 鉴权弹窗显示的开发者名 |
| `LIVE2D_DIRECTOR_VTS_TOKEN_PATH` | `<repo>/data/vts_token.json` | 本地持久化 VTS 鉴权 Token 文件路径 |
| `LIVE2D_DIRECTOR_VTS_DEFAULT_MODE` | `standard` | 默认驱动模式：`standard` 或 `enhanced` |
| `LIVE2D_DIRECTOR_DATA_DIR` | `<repo>/data` | 工程数据、音频缓存与运行配置根目录 |
| `LIVE2D_DIRECTOR_FPS` | `60` | 动作合成与推流帧率（支持 `24 ~ 120`） |
| `LIVE2D_DIRECTOR_AUDIO_OFFSET_MS` | `0.0` | 默认音画延迟补偿偏移（毫秒，范围 `-2000 ~ 2000`） |
| `LIVE2D_DIRECTOR_COUNTDOWN_SECONDS` | `3.0` | 录制模式默认预备拍倒计时（秒） |
| `LIVE2D_DIRECTOR_RESET_DURATION_SEC` | `0.45` | 停止推流时平滑归位时长（秒） |
| `LIVE2D_DIRECTOR_LLM_ENABLED` | `false` | 是否启用 OpenAI 兼容 LLM 导演 |
| `LIVE2D_DIRECTOR_LLM_API_KEY` | *(空，服务端敏感)* | OpenAI 兼容 API Key（API 仅返回脱敏掩码，不回显明文） |
| `LIVE2D_DIRECTOR_LLM_BASE_URL` | `https://api.openai.com/v1` | OpenAI 兼容接口地址（可填 DeepSeek / Ollama 等） |
| `LIVE2D_DIRECTOR_LLM_MODEL` | `gpt-4o-mini` | 导演编排使用的 LLM 模型名 |
| `LIVE2D_DIRECTOR_LLM_TIMEOUT_SEC` | `120.0` | LLM 请求超时时间（秒，范围 `1 ~ 600`，长歌曲或中转站建议 `120 ~ 240`） |
| `LIVE2D_DIRECTOR_PERFORMANCE_PROFILE` | `auto` | 硬件性能档位策略（`auto` / `gpu_high` / `gpu_mid` / `cpu_strong` / `cpu_lite`） |
| `LIVE2D_DIRECTOR_WHISPER_MODEL_SIZE` | `auto` | `faster-whisper` 模型规格（`auto` 按档位自动挑选，或显式指定模型名） |
| `LIVE2D_DIRECTOR_WHISPER_DEVICE` | `auto` | ASR 推理设备（`auto` / `cuda` / `cpu`） |
| `LIVE2D_DIRECTOR_API_HOST` | `127.0.0.1` | FastAPI 监听地址 |
| `LIVE2D_DIRECTOR_API_PORT` | `8000`（`api/main.py` 默认） | FastAPI 监听端口（与 `frontend/vite.config.ts` 代理一致） |

</details>

<details>
<summary><strong>展开查看核心 REST / WebSocket 接口分组</strong></summary>

- **系统、预设与配置包**：`GET /api/health`（返回 7 项 `engines`、4 项 `capabilities` 与实时硬件档位 `hardware`）、`GET / PUT /api/config`、`POST /api/config/test-llm`（连通性与延迟测速）、`GET /api/config/export-bundle`、`POST /api/config/import-bundle`、`GET /api/presets`、`POST /api/presets/custom`、`DELETE /api/presets/custom/{preset_id}`
- **VTS 控制、模型校准与向导**：`GET /api/vts/status`、`POST /api/vts/connect`、`POST /api/vts/disconnect`、`GET /api/vts/capabilities`、`POST /api/vts/mode`、`POST /api/vts/register-parameters`、`GET /api/vts/binding-checklist`、`POST /api/vts/test-pulse`、`POST /api/vts/expression`、`POST /api/vts/hotkey`、`GET / PUT /api/vts/calibration`、`POST /api/vts/calibration/{preview,reset}`、`GET / POST /api/vts/calibration/presets`、`POST /api/vts/calibration/presets/{preset_id}/apply`、`DELETE /api/vts/calibration/presets/{preset_id}`
- **工程与分析编排**：`GET / POST /api/projects`、`GET / PATCH / DELETE /api/projects/{id}`、`POST / GET /api/projects/{id}/audio`、`POST /api/projects/{id}/analyze`、`POST /api/projects/{id}/direct`、`PUT /api/projects/{id}/script`、`PATCH /api/projects/{id}/style`、`GET /api/projects/{id}/curves`
- **同步播放与实时事件**：`GET /api/playback/status`、`POST /api/playback/{play,pause,resume,stop,seek,volume}`、`PATCH /api/playback/settings`、`WS /ws/events`

</details>

---

## 项目目录结构

```text
live2d-motion-director/
├── LICENSE                             # GNU AGPL-3.0 开源许可证
├── CHANGELOG.md                        # 版本变更日志
├── .env.example                        # 环境变量配置模板（含安全占位）
├── start.ps1                           # Windows PowerShell 5.1 一键启动脚本
├── assets/
│   └── architecture.svg                # 系统架构与仿生驱动流水线矢量图
├── docs/
│   └── VTS_SETUP.md                    # VTube Studio 双模式配置、模型校准与 OBS 录制指南
├── data/                               # 本地运行时持久化目录（已被 .gitignore 忽略）
│   ├── runtime_config.json             # 本机配置（VTS URL、LLM 设置等）
│   ├── vts_token.json                  # VTS 插件鉴权 Token
│   ├── vts_calibration.json            # 按 model_id 保存的参数 Min/Max、视觉中心与换装保护锁
│   ├── vts_calibration_presets.json    # 按 Live2D 模型名保存的多套可复用适配预设
│   ├── custom_presets.json             # 用户保存的跨项目自定义全局预设
│   ├── projects/                       # 各工程元数据、音频、分析缓存、剧本与轨迹
│   └── cache/                          # FFmpeg 标准化音频与 CUDA 人声分离 SHA256 缓存
├── backend/
│   ├── pyproject.toml                  # uv + Python 3.11 工程配置与依赖分组
│   ├── src/live2d_director/
│   │   ├── config.py                   # AppSettings 环境变量配置
│   │   ├── schemas/                    # 全局 Pydantic v2 数据契约 (vts/audio/script/motion/project)
│   │   ├── vts/                        # VTS 协议、鉴权客户端、双模式映射、60fps 推流与 Mock Server
│   │   ├── audio/                      # 4 级硬件探测(hardware)、FFmpeg 标准化、人声分离、声学特征、BPM 与强对齐管线
│   │   ├── motion/                     # 仿生动力学：口型、二阶弹簧九轴、眨眼 VOR、随机性与预设
│   │   ├── director/                   # 纯本地离线导演、OpenAI 兼容 LLM 导演与统一门面
│   │   ├── sync/                       # 单调时钟音画同步播放引擎与音频输出封装
│   │   └── api/                        # FastAPI 路由、工程持久化、运行时编排与 WebSocket 广播
│   └── tests/                          # pytest 自动化单元与联调测试套件
└── frontend/
    ├── package.json                    # React 18 + Vite 6 + TypeScript + Tailwind CSS 配置
    ├── vite.config.ts                  # /api 与 /ws 开发代理配置
    └── src/
        ├── components/                 # TopBar、LeftSidebar、TimelineEditor、TimelineContextMenu、RightInspector、ModelCalibrationPanel、VTSDrawer、LLMSettingsModal
        ├── services/                   # REST / WebSocket 客户端封装
        └── types/                      # 前后端对齐 TypeScript 类型定义
```

---

## 开发与测试

所有后端自动化测试均内置合成音频与本地异步 `MockVTSServer`，**无需启动实体 VTube Studio 或联网下载模型**即可运行：

```powershell
# 后端单元测试与静态代码检查（当前套件共 190 项测试）
cd backend
uv run --no-sync pytest -v
uv run --no-sync ruff check src tests

# 前端 TypeScript 类型检查与生产构建
cd ..\frontend
npx tsc --noEmit
npm run build
```

> [!TIP]
> 详细规划与演进记录见 [CHANGELOG.md](CHANGELOG.md) 与 `.planning/` 目录（`PROJECT.md`、`REQUIREMENTS.md`、`ROADMAP.md`、`research/ARCHITECTURE.md`）。

---

## License

本项目采用 [GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE) 开源许可 — Copyright (c) 2026 [Hello-Moeka](https://github.com/Hello-Moeka/live2d-motion-director)。

若你修改本项目并用于公开分发或网络服务部署，请遵循 GNU AGPL-3.0 协议条款公开对应修改源码。
