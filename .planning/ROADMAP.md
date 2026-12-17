# Roadmap: Live2D Motion Director

## Overview

本项目分 5 个阶段从底层协议到可视化工作台逐步构建「去人机感」的 Live2D 仿真面捕驱动引擎：先打通 VTube Studio WebSocket 双模式通讯与 60fps 稳态推流底座，再建设适配干声与带伴奏混音的声学/音素对齐分析管线，随后打造核心的多层次仿生动作动力学与微表情引擎，进而叠加本地+LLM 混合导演编排层，最终交付本地 Web 多轨可视化工作台与音画同步录制工具。

## Phases

**Phase Numbering:**
- Integer phases (1, 2, 3): Planned milestone work
- Decimal phases (2.1, 2.2): Urgent insertions (marked with INSERTED)

- [x] **Phase 1: 项目脚手架与 VTS 双模式通讯驱动** - 搭建 Python 3.11 (`uv`) 与工程目录，完成 VTS 鉴权、参数/表情探测、标准与增强自定义双模式推流、60fps 调度器与 Mock 测试闭环。
- [x] **Phase 2: 音频处理、人声分离与台本强对齐** - 实现多格式音频解码、CUDA 人声/伴奏分离、60fps 声学特征与节拍段落分析，以及 `faster-whisper` 台本词/音素级时间轴对齐。
- [x] **Phase 3: 去人机感仿生动作与微表情引擎** - 实现音素+共振峰口型、二阶弹簧阻尼九轴联动、对数正态非对称眨眼与 VOR 眼神微动、演说/唱歌双策略、表情淡入淡出及 6 项真人随机性机理。
- [x] **Phase 4: 本地 + LLM 混合导演编排系统** - 定义 `PerformanceScript` 剧本模型，实现纯本地内联标签+声学基线与 OpenAI 兼容 LLM 导演编排，并支持秒级轨迹重算。
- [x] **Phase 5: 本地 Web 工作台、音画同步录制与文档完善** - 构建 React/Vite/TS 多轨时间轴可视化工作台、VTS 配置向导、单调时钟音画同步播放/延迟校准录制辅助及项目文档。

## Phase Details

### Phase 1: 项目脚手架与 VTS 双模式通讯驱动
**Goal**: 建立可靠的 `live2d_director` 工程基础与 VTube Studio Public API 双向通信核心，实现开箱即用标准模式与独立九轴/VBridger 自定义参数增强模式的 60fps 稳定推流与自动化测试验证。
**Depends on**: Nothing (first phase)
**Requirements**: [VTS-01, VTS-02, VTS-03, VTS-04, VTS-05]
**Success Criteria** (what must be TRUE):
  1. 后端 Python 3.11 虚拟环境可通过 `uv` 一键同步，Mock VTS WebSocket 服务器与单元测试全量通过。
  2. 客户端可连接实体或 Mock VTS，完成自动鉴权、Token 持久化、断线重连，并读取当前模型的 Input/Live2D 参数范围、`.exp3.json` 表情与热键列表。
  3. 用户可切换「标准兼容模式」与「独立九轴/VBridger 增强模式」，增强模式下能自动通过 `ParameterCreationRequest` 注册自定义参数并验证注册状态。
  4. 60fps 参数推流器在单调时钟下稳定输出（帧间隔抖动可控、不触发 VTS 1 秒失控超时），停止时可平滑插值归位。
**Plans**: 3 plans

Plans:
- [x] 01-01: Python 3.11 (`uv`) 与 `live2d_director` 工程骨架、配置模型与基础日志/测试基础设施
- [x] 01-02: VTS WebSocket 协议客户端（鉴权、Token 持久化、重连、模型/参数/表情/热键探测与 Mock Server）
- [x] 01-03: 双模式参数映射器（标准兼容 + 自定义九轴/VBridger 注册）与 60fps 单调时钟推流调度器

### Phase 2: 音频处理、人声分离与台本强对齐
**Goal**: 打通纯人声干声与带伴奏混音双输入管线，利用本机 RTX 3090 CUDA 算力产出高精度的 60fps 声学特征、音乐节拍段落与词/音素级时间轴。
**Depends on**: Phase 1
**Requirements**: [AUD-01, AUD-02, AUD-03, AUD-04, AUD-05]
**Success Criteria** (what must be TRUE):
  1. 用户导入 WAV/MP3/FLAC/M4A 音频后，系统通过 FFmpeg 完成标准化解码并生成可用于前端渲染的波形峰值数据，且带伴奏音频可成功分离并缓存人声/伴奏双轨。
  2. 干声特征提取器输出与音频总时长精确对齐的 60fps 序列，包含非对称音量包络、静音/换气吸气标志、F0 音高曲线、颤音强度及元音共振峰特征。
  3. 唱歌模式下伴奏分析器输出 BPM、节拍与强拍时间戳及能量段落划分；演说/唱歌台本经 `faster-whisper` 强约束对齐后输出词级时间戳与中英日音素/元音序列。
**Plans**: 3 plans

Plans:
- [x] 02-01: FFmpeg 音频标准化管线、波形峰值缓存与可选 CUDA 人声/伴奏分离模块
- [x] 02-02: 60fps 干声声学特征提取（包络、换气、F0 音高/颤音、共振峰）与伴奏节拍/段落分析
- [x] 02-03: 基于 `faster-whisper` 的台本/歌词强约束对齐与中英日音素/闭唇音映射器

### Phase 3: 去人机感仿生动作与微表情引擎
**Goal**: 构建多层耦合的仿生动作动力学与微表情合成引擎，将声学特征与意图指令转化为具备呼吸感、惯性滞后、精准口型与自然眼动的 60fps 参数帧流。
**Depends on**: Phase 2
**Requirements**: [MOT-01, MOT-02, MOT-03, MOT-04, MOT-05, MOT-06]
**Success Criteria** (what must be TRUE):
  1. 口型合成在闭唇音处明确闭口、元音切换平滑无高频抽搐，且同步产出标准口型与 VBridger 精细嘴型通道。
  2. 头部、身体九轴与位移具备二阶弹簧阻尼惯性、头身相位滞后与 Perlin 呼吸微漂移，静止换气或间奏期间不僵硬站桩。
  3. 眨眼呈现对数正态非均匀间隔、快闭慢睁曲线与转头协同眨眼；视线具备 VOR 前庭反射与微扫视，笑眼上限随情绪微笑自然联动。
  4. 「演说模式」与「唱歌模式」表现出可感知的行为差异，支持风格预设与随机种子复现，同时支持 VTS `.exp3.json` 表情淡入淡出与热键触发。
**Plans**: 4 plans

Plans:
- [x] 03-01: 音素 + 共振峰融合口型合成器（标准口型与 VBridger 精细嘴型）
- [x] 03-02: 二阶弹簧阻尼九轴运动链（头身相位滞后、呼吸律动与多频 Perlin 微漂移）
- [x] 03-03: 生理眨眼（对数正态/非对称/连眨/笑眼联动）与 VOR 眼动微扫视引擎
- [x] 03-04: 演说/唱歌双场景策略、面部微表情融合、VTS 表情/热键控制、6 项真人随机性机理与风格预设系统

### Phase 4: 本地 + LLM 混合导演编排系统
**Goal**: 建立声明式 `PerformanceScript` 导演剧本中间层，让纯本地规则基线与可选 OpenAI 兼容 LLM 共同服务于语义驱动的表情与动作编排，并实现快速重算闭环。
**Depends on**: Phase 3
**Requirements**: [DIR-01, DIR-02, DIR-03, DIR-04]
**Success Criteria** (what must be TRUE):
  1. 断网或未配置 LLM API Key 时，本地导演基线可根据台本内联标签与声学特征独立生成完整合法的 `PerformanceScript` 并驱动动作引擎。
  2. 配置 OpenAI 兼容 LLM 后，系统能结合对齐歌词/台本、音乐段落及当前模型可用 VTS 表情目录生成结构化剧本；当 LLM 返回格式异常或超时时自动降级本地基线。
  3. 修改剧本中的任意情绪区间、动作意图或表情事件后，可在数秒内重算受影响的 60fps 轨迹并支持多种子快速对比。
**Plans**: 2 plans

Plans:
- [x] 04-01: `PerformanceScript` Pydantic 数据模型与纯本地内联标签/声学规则导演基线
- [x] 04-02: OpenAI 兼容 LLM 导演编排器（上下文注入、Schema 校验/回退）与增量轨迹重算器

### Phase 5: 本地 Web 工作台、音画同步录制与文档完善
**Goal**: 交付直观可控的本地 Web 可视化工作台与高精度音画同步回放录制系统，并按规范完善仓库 README 与 VTS 配置文档，完成端到端生产闭环。
**Depends on**: Phase 4
**Requirements**: [WEB-01, WEB-02, WEB-03, WEB-04, WEB-05, REC-01, REC-02]
**Success Criteria** (what must be TRUE):
  1. 用户可在浏览器中新建工程、上传音频与台本、查看处理进度，并在 VTS 面板完成连接、标准/增强模式切换与自定义参数绑定测试。
  2. 用户可在多轨时间轴上查看波形、对齐字幕、情绪区间、动作/视线与表情事件，拖拽编辑事件并调节风格滑块后即时生效。
  3. 启动同步播放或录制模式时，3 秒预备拍倒计时后音频与 VTS 60fps 驱动共享单调时钟精确同步，支持毫秒级音画延迟补偿校准、指定片段循环及起止平滑姿态过渡。
  4. 仓库根目录 `README.md` 与 VTS 参数配置指南完整准确，前后端构建与自动化测试全部通过。
**Plans**: 4 plans

Plans:
- [x] 05-01: FastAPI 工程管理、异步任务调度、VTS 控制 API 与 React + Vite + TypeScript 前端底座
- [x] 05-02: 音画同步播放/录制引擎（单调时钟对齐、延迟补偿、预备拍倒计时、循环预览与平滑起止）
- [x] 05-03: 多轨可视化时间轴编辑器、风格微调面板与 VTS 双模式参数绑定向导 UI
- [x] 05-04: 端到端集成测试、使用 `readme-writer` + `readme-beautifier` 编写根目录 `README.md` 及 VTS 配置文档

## Progress

**Execution Order:**
Phases execute in numeric order: 1 → 2 → 3 → 4 → 5

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. 项目脚手架与 VTS 双模式通讯驱动 | 3/3 | Complete | 2026-12-17 |
| 2. 音频处理、人声分离与台本强对齐 | 3/3 | Complete | 2026-12-17 |
| 3. 去人机感仿生动作与微表情引擎 | 4/4 | Complete | 2026-12-17 |
| 4. 本地 + LLM 混合导演编排系统 | 2/2 | Complete | 2026-12-17 |
| 5. 本地 Web 工作台、音画同步录制与文档完善 | 4/4 | Complete | 2026-12-17 |
