# Live2D Motion Director

## What This Is

**Live2D Motion Director**（Live2D 仿真面捕驱动引擎，Python 包名 `live2d_director`）是一款面向虚拟主播与视频创作者的仿生动作驱动系统。用户输入台本（或歌词）与音频（纯人声干声或带伴奏混音），系统通过声学特征提取、语音音素时间轴对齐、本地+LLM 混合导演编排与多层次仿生动力学合成，经由 VTube Studio Public API（默认 `ws://127.0.0.1:8001`）以 60fps 实时驱动 Live2D 模型，用于高质量唱歌、演说等视频录制。

## Core Value

**彻底消除“人机感”**——让没有真人摄像头或面捕设备的 Live2D 模型展现出具备生理惯性、呼吸微动、情绪张力、精准音素口型、非对称眨眼与自然眼神交流的仿生级表演。

## Requirements

### Validated

- [x] **双模式 VTS 驱动**：已实现标准兼容模式与 12 路 `Sim*` 自定义参数增强模式（`vts/client.py`, `vts/mapper.py`, `vts/streamer.py`, `vts/mock_server.py`），通过 17 项自动化测试。
- [x] **干声与混音全兼容分析**：已实现 FFmpeg 44.1k/16k 标准化、SHA256 缓存、CUDA 人声分离（含 `spectral_center` 降级）、60fps 10 通道声学特征、BPM/段落分析与中英日音素强对齐（`audio/`），通过 20 项自动化测试。
- [x] **多层次去人机感仿生引擎（含真人随机性机理）**：已实现音素+共振峰口型与 `BILABIAL` 强闭口、二阶弹簧阻尼九轴运动链与头身相位滞后、对数正态非对称眨眼与 VOR 眼动反射、演说/唱歌双策略、4 套预设及 6 项真人随机性机理（`motion/`），通过 28 项自动化测试。
- [x] **本地 + LLM 混合导演编排**：已实现零外网纯本地基线（支持内联标签与模型表情匹配及受控随机 Take）与 OpenAI 兼容 LLM 导演（异常自动降级本地基线）与快速轨迹重算（`director/`），通过 23 项自动化测试。
- [x] **本地 Web 可视化工作台与音画同步录制**：已实现单调时钟同步播放/延迟校准/3 秒倒计时录制引擎（`sync/`，8 项测试）、FastAPI 全量 API 与 WebSocket 事件流（`api/`，6 项测试）、React/Vite/TS 6 轨后期工作台（`frontend/`，0 错误构建）以及 `start.ps1`、`docs/VTS_SETUP.md`、`README.md`。

### Active

*(v1.0 全部需求已验证完成)*

### Out of Scope

- **替代 VTube Studio 渲染引擎** — 本项目作为外部驱动端运行，完全复用 VTube Studio 的模型渲染、物理模拟（头发/服饰惯性）与背景合成能力。
- **实时低延迟直播对话推流** — v1 聚焦离线精修分析与高精度音画同步回放录制，以获得预见性表情编排与最高拟真度；实时流式驱动留待 v2 评估。
- **自动合成唱歌或演说人声（TTS/SVC）** — 音频素材由用户直接提供，本项目专注于声画动作映射与表情导演。
- **自动接管 OBS 推流或视频平台投稿** — v1 通过音画同步回放、3 秒预备拍倒计时、毫秒级延迟补偿与平滑起止姿态配合用户自有 OBS/VTS 录屏工作流。

## Context

- **本机开发环境（已实测）**：
  - OS: Windows
  - GPU: NVIDIA GeForce RTX 3090 (24 GB VRAM) — 支持 CUDA 加速的人声/伴奏分离与 `faster-whisper` 语音对齐
  - Python: 3.13 + Astral CPython 3.11.18 + `uv 0.13.7`（后端锁定 Python 3.11 以保证 PyTorch/CUDA 与音频生态依赖最佳 wheel 兼容性）
  - Node.js: v26.13.0 + npm 11.20.0
  - FFmpeg: 9.1-full_build（已在系统 PATH）
  - Git: 2.56.0
- **VTube Studio Public API 关键行为约束**：
  - 外部插件只能通过 `InjectParameterDataRequest` 向 Input Parameters（默认追踪参数或经 `ParameterCreationRequest` 注册的自定义参数）注入数值，由 VTS 映射驱动底层 Live2D 参数与模型物理。
  - 若连续约 1 秒未向 VTS 注入参数数据，VTS 会自动将该输入通道控制权交还默认追踪或归位；因此稳定持续的 60fps 推流调度器与平滑入/出过渡是必须项。
  - 支持通过 `ExpressionStateRequest` 与 `ExpressionActivationRequest` 查询并按 `fadeTime` 淡入淡出 `.exp3.json` 表情，也可通过 `HotkeysInCurrentModelRequest` / `HotkeyTriggerRequest` 触发模型热键。
  - 自定义参数命名需满足 4–32 位字母数字（无空格），撤销插件鉴权 Token 时 VTS 会清理其注册的自定义参数。

## Constraints

- **技术栈**：后端采用 Python 3.11（`uv` 管理）+ FastAPI + Pydantic v2 + WebSockets；前端采用 React + Vite + TypeScript；音视频解码标准化依赖 FFmpeg。
- **时序与稳定性**：动作推流需稳定运行在 60fps（单调时钟补偿漂移），禁止在高频推流循环中执行阻塞 I/O 或同步模型推理。
- **动态适配与降级**：严禁硬编码单一 Live2D 模型特有的 `.exp3.json` 名称或假定固定参数范围；所有参数范围与可用表情均须在连接后动态查询，且在未配置或离线 LLM 不可用时纯本地模式可独立完成端到端生产。
- **版本控制与文档**：遵循全局规范使用 Git 维护版本，并在变更影响功能/配置时同步更新项目文档与 `README.md`。

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| VTS 双模式自适应驱动（标准兼容 + 自定义独立九轴/VBridger 增强） | 兼顾零配置快速上手与高阶用户头身解耦、精细口型的拟真上限 | ✓ Good — 12 路 `Sim*` 参数全部通过 VTS 规范与 Mock VTS 回归 |
| 混合导演架构（本地声学规则基线 + 可选 OpenAI 兼容 LLM） | 保证离线可用与确定性兜底，同时利用 LLM 语义理解提升歌切/演说情绪贴合度 | ✓ Good — 零外网基线 + LLM 白名单校验与自动降级均已验证 |
| 同时支持纯人声干声与带伴奏混音（内置可选 CUDA 人声分离） | 干声保口型与换气精度，伴奏保 BPM 节拍与副歌能量起伏 | ✓ Good — 干声直通 + 延迟导入 CUDA 分离/频谱降级与缓存已验证 |
| 本地 Web 工作台（FastAPI + React/Vite/TS） | 多轨时间轴预览、事件拖拽微调与参数曲线调试需要强交互视觉反馈 | ✓ Good — 6 轨工作台、VTS 抽屉、随机感调参与全栈 API 联调通过 |
| 后端锁定 Python 3.11 (`uv`) + 前后端分离架构 | 确保 PyTorch CUDA、人声分离与音频分析轮子兼容，前后端职责清晰易于独立测试 | ✓ Good — 116 项后端测试与前端生产构建全通过 |
| 结构化真人面捕随机性机理（`randomness` + 独立子 RNG） | 模拟真人重录多条 Take 的自然不确定性同时保持同 `seed` 100% 复现 | ✓ Good — OU 慢漂移、马尔可夫方向、泊松微动作、1/f 微震颤全落地 |

---
*Last updated: 2026-12-17 after v1.0 full-stack implementation & verification*
