# Requirements: Live2D Motion Director

**Defined:** 2026-12-17
**Core Value:** 彻底消除“人机感”——让没有真人摄像头或面捕设备的 Live2D 模型展现出具备生理惯性、呼吸微动、情绪张力、精准音素口型、非对称眨眼与自然眼神交流的仿生级表演。

## v1 Requirements

Requirements for initial release. Each maps to roadmap phases.

### VTS 通讯与双模式驱动（Phase 1）

- [x] **VTS-01**: 支持通过 WebSocket（默认 `ws://127.0.0.1:8001`）连接 VTube Studio，完成 `AuthenticationTokenRequest` / `AuthenticationRequest` 鉴权、本地持久化存储 Token 与断线自动重连。
- [x] **VTS-02**: 支持动态查询当前模型信息、全部 Input 参数与 Live2D 参数范围（`InputParameterListRequest` / `Live2DParameterListRequest`）、表情状态列表（`ExpressionStateRequest`）以及热键列表（`HotkeysInCurrentModelRequest`）。
- [x] **VTS-03**: 支持双模式驱动切换——「标准兼容模式」（映射至 VTS 默认追踪参数）与「独立九轴/VBridger 增强模式」（调用 `ParameterCreationRequest` 注册自定义参数并校验创建/绑定状态）。
- [x] **VTS-04**: 提供 60fps 高精度参数推流调度器（`InjectParameterDataRequest`），基于单调时钟抑制帧漂移、支持参数平滑归位并防止超过 1 秒超时丢失控制权。
- [x] **VTS-05**: 内置 Mock VTS WebSocket 服务器与单元测试套件，确保无实体 VTS 进程时核心协议、鉴权、双模式切换与推流逻辑可全自动化验证。

### 音频处理、人声分离与台本对齐（Phase 2）

- [x] **AUD-01**: 支持导入 WAV/MP3/FLAC/M4A 音频并通过 FFmpeg 标准化解码、生成多分辨率波形峰值缓存。
- [x] **AUD-02**: 支持带伴奏音频自动或手动触发人声/伴奏分离（利用 RTX 3090 CUDA 加速，如 Demucs/audio-separator）并缓存分离轨道，输入纯人声干声时可一键跳过。
- [x] **AUD-03**: 提取 60fps 干声声学特征——非对称 Attack/Release 音量包络、静音与换气吸气段检测、F0 基频音高曲线与颤音（vibrato）检测、共振峰/频谱质心元音特征。
- [x] **AUD-04**: 在唱歌模式下分析伴奏音乐结构——BPM 检测、节拍/强拍网格、onset 打击点及能量段落（主歌/预副歌/副歌/间奏）识别。
- [x] **AUD-05**: 基于 `faster-whisper`（CUDA）与用户提供的台本/歌词执行强约束时间轴对齐，生成词/字级时间戳及中英日音素/元音（A/I/U/E/O/闭唇音）序列。

### 去人机感仿生动作与微表情引擎（Phase 3）

- [x] **MOT-01**: 实现音素与声学共振峰融合口型合成，确保闭唇音（b/p/m）精准闭口、元音开合/展唇/圆唇平滑过渡，同时输出标准口型与 VBridger 精细口型通道。
- [x] **MOT-02**: 构建分层有机九轴运动链（头部 XYZ、身体 XYZ、位移 XYZ），融合呼吸律动、多频 Perlin 噪声微漂移、二阶弹簧阻尼动力学（Natural Frequency / Damping / Response）与头身相位滞后/反向平衡。
- [x] **MOT-03**: 实现生理眨眼与眼动引擎——对数正态非均匀眨眼间隔、快闭慢睁非对称曲线、自然连眨、大角度转头协同眨眼、笑眼上限联动、VOR 前庭眼动反射与自然视线微扫视。
- [x] **MOT-04**: 提供双场景表演策略——「演说/杂谈模式」（重音点头、转折歪头、换气微抬与面向镜头交流感）与「唱歌模式」（节拍 8 字/钟摆律动、高音仰头挑眉、深情长音闭眼、间奏沉浸律动）。
- [x] **MOT-05**: 实现面部微表情参数融合（眉毛高低/八字眉、嘴角微笑/抿嘴、鼓腮、怒容等情绪连续调制）及基于时间轴的 VTS `.exp3.json` 表情淡入淡出与 Hotkey 触发控制。
- [x] **MOT-06**: 提供可配置的表演风格预设与物理调优参数接口（幅度、活力、律动感、眨眼频率、眼神活跃度、弹簧平滑度、真人随机感与随机种子可复现）。

### 混合导演编排系统（Phase 4）

- [x] **DIR-01**: 定义严格 Schema（Pydantic）的 `PerformanceScript` 表演剧本数据模型（分句情绪区间、姿态意图事件、视线焦点事件、表情/热键事件与全局风格覆写）。
- [x] **DIR-02**: 实现纯本地情感与规则导演基线——解析台本内联情绪标签（如 `[开心]`、`[深情]`、`[惊讶]`、`[闭眼]`）并融合声学能量/音高/段落特征，零外网依赖即可生成完整表演剧本。
- [x] **DIR-03**: 实现 OpenAI 兼容 LLM 导演编排器——自动注入对齐后的台本/歌词、音乐段落摘要与当前模型可用 VTS 表情/热键目录，输出导演级剧本并经结构化校验，异常时自动回退本地基线。
- [x] **DIR-04**: 支持剧本编辑后秒级重算 60fps 参数轨迹，支持单条事件增量调整与多种子快速对比。

### 本地 Web 工作台与音画同步录制（Phase 5）

- [x] **WEB-01**: 提供工程管理与导入向导（新建/打开/保存工程、上传音频与台本、选择演说/唱歌模式与分离选项、实时任务进度展示）。
- [x] **WEB-02**: 提供 VTS 连接与双模式配置面板（实时连接状态、当前模型与可用表情展示、标准/增强九轴一键切换、自定义参数绑定核对向导与单项测试按钮）。
- [x] **WEB-03**: 提供多轨可视化时间轴编辑器（音频波形、对齐歌词/台本、情绪区间轨、动作/视线意图轨、VTS 表情事件轨、关键参数曲线预览，支持缩放与事件增删改拖）。
- [x] **WEB-04**: 提供实时表演风格与微调面板（预设切换、幅度/律动/眨眼/眼神/口型/真人随机感滑块、换种子演绎、LLM 导演配置与一键重生成）。
- [x] **WEB-05**: 按仓库文档规范完成高质量 `README.md` 与 VTS 独立九轴/VBridger 配置说明文档。
- [x] **REC-01**: 构建高精度音画同步播放引擎——本地音频播放与 60fps VTS 推流共享单调时钟，支持指定片段循环预览与任意时刻定位拖动（scrubbing）。
- [x] **REC-02**: 提供录制辅助工具——支持 3 秒预备拍倒计时、正负毫秒级音画延迟补偿校准（适配 VTS 渲染与 OBS 录屏延迟）以及录制开始/结束自动平滑进入与回正姿态。

## v2 Requirements

Deferred to future release. Tracked but not in current roadmap.

### 实时与自动化生态扩展

- **LIVE-01**: 支持实时麦克风低延迟音频流驱动（用于实时直播场景）。
- **OBS-01**: 支持通过 OBS WebSocket 自动联动启停录屏与按台本分段自动导出。
- **CAST-01**: 支持多台 VTS 实例或同屏多角色协同表演编排。
- **XFER-01**: 支持导入真人面捕参考视频提取个人习惯微动作风格迁移参数。

## Out of Scope

Explicitly excluded. Documented to prevent scope creep.

| Feature | Reason |
|---------|--------|
| 自建 Live2D 渲染引擎 | VTube Studio 已提供成熟模型渲染与物理模拟，重复造轮子偏离外部 API 驱动定位 |
| 自动生成唱歌或说话音频（TTS/SVC） | 音频均由用户提供，聚焦驱动自然度而非语音合成 |
| 云端在线 SaaS 托管 | 需直接访问本机 `ws://127.0.0.1:8001` 与本地 GPU 算力，本地 Web 工作台最适配 |
| 视频自动剪辑或平台投稿 | v1 止于提供高精度音画同步回放录制辅助，具体录屏由用户熟悉的 OBS 完成 |

## Traceability

Which phases cover which requirements. Updated during roadmap creation.

| Requirement | Phase | Status |
|-------------|-------|--------|
| VTS-01 | Phase 1 | Complete |
| VTS-02 | Phase 1 | Complete |
| VTS-03 | Phase 1 | Complete |
| VTS-04 | Phase 1 | Complete |
| VTS-05 | Phase 1 | Complete |
| AUD-01 | Phase 2 | Complete |
| AUD-02 | Phase 2 | Complete |
| AUD-03 | Phase 2 | Complete |
| AUD-04 | Phase 2 | Complete |
| AUD-05 | Phase 2 | Complete |
| MOT-01 | Phase 3 | Complete |
| MOT-02 | Phase 3 | Complete |
| MOT-03 | Phase 3 | Complete |
| MOT-04 | Phase 3 | Complete |
| MOT-05 | Phase 3 | Complete |
| MOT-06 | Phase 3 | Complete |
| DIR-01 | Phase 4 | Complete |
| DIR-02 | Phase 4 | Complete |
| DIR-03 | Phase 4 | Complete |
| DIR-04 | Phase 4 | Complete |
| WEB-01 | Phase 5 | Complete |
| WEB-02 | Phase 5 | Complete |
| WEB-03 | Phase 5 | Complete |
| WEB-04 | Phase 5 | Complete |
| WEB-05 | Phase 5 | Complete |
| REC-01 | Phase 5 | Complete |
| REC-02 | Phase 5 | Complete |

**Coverage:**
- v1 requirements: 27 total
- Completed & verified: 27 ✓
- Unmapped: 0 ✓

---
*Requirements defined: 2026-12-17*
*Last updated: 2026-12-17 after v1.0 full-stack verification (27/27 Complete)*
