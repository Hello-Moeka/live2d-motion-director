# 系统架构与仿生设计蓝图：Live2D Motion Director

## 1. 总体数据流架构

系统围绕“**离线深度理解 + 声明式剧本可编辑 + 确定性仿生动力学 + 高精度音画同步推流**”四段式流水线设计，彻底解耦耗时 AI 推理与 60fps 实时驱动：

```mermaid
flowchart LR
    A["输入素材\n音频 (干声/混音) + 台本/歌词"] --> B["音频预处理与分离\nFFmpeg + CUDA 人声分离"]
    B --> C["多维特征分析与强对齐\n60fps 声学/BPM/音素时间轴"]
    C --> D["混合导演编排层\n本地基线 + 可选 OpenAI LLM"]
    VTS_META["VTS 动态探测\n可用参数/表情/热键目录"] --> D
    D --> E["PerformanceScript\n可编辑多轨导演剧本"]
    E --> F["去人机感仿生动力学引擎\n口型/二阶弹簧九轴/眨眼/VOR"]
    F --> G["60fps MotionTrack\n完整帧序列与表情事件表"]
    G --> H["单调时钟同步调度器\n音频播放 + 延迟补偿 + VTS 推流"]
    H --> I["VTube Studio Public API\nws://127.0.0.1:8001"]
    H --> J["本地音频输出\n配合 OBS 录屏"]
```

---

## 2. 仓库目录结构规划

```text
Live2D仿真驱动/
├── .planning/                  # GSD 规划、需求、路线图与研究文档
│   └── research/
│       └── ARCHITECTURE.md
├── backend/
│   ├── pyproject.toml          # uv + Python 3.11 工程配置
│   ├── src/
│   │   └── live2d_director/
│   │       ├── __init__.py
│   │       ├── config.py       # 应用设置、预设与路径配置
│   │       ├── schemas/        # Pydantic v2 通用数据结构 (Project, Script, Track)
│   │       ├── vts/            # VTS WebSocket 客户端、鉴权、双模式参数注册与映射
│   │       ├── audio/          # FFmpeg 解码、CUDA 人声分离、声学特征、BPM 与对齐
│   │       ├── director/       # 本地规则基线、OpenAI 兼容 LLM 导演、增量重算
│   │       ├── motion/         # 仿生动力学：口型、九轴弹簧链、眨眼、VOR、微表情
│   │       ├── sync/           # 60fps 单调时钟调度、音频同步回放与延迟补偿
│   │       └── api/            # FastAPI 路由与 WebSocket 状态推送
│   └── tests/                  # pytest 单元/集成测试与 Mock VTS 服务器
│       └── fixtures/
└── frontend/                   # React + Vite + TypeScript 本地可视化工作台
    ├── package.json
    └── src/
        ├── components/         # VTS 面板、导入向导、多轨 Canvas 时间轴、风格滑块
        ├── stores/             # 工程与播放状态管理
        └── services/           # FastAPI REST / WebSocket 客户端
```

---

## 3. VTube Studio Public API 协议与双模式参数映射

### 3.1 协议约束与动态探测
- **连接端点**：默认 `ws://127.0.0.1:8001`（支持配置自定义端口）。
- **鉴权流程**：首次请求 `AuthenticationTokenRequest` 弹出 VTS 授权确认，获取 Token 后持久化至本地文件（不入库 Git）；后续使用 `AuthenticationRequest` 自动登录。
- **动态模型感知**：连接并加载模型后，立即调用：
  - `CurrentModelRequest`：获取模型 ID 与名称。
  - `InputParameterListRequest` / `Live2DParameterListRequest`：读取当前可用输入参数与底层 Live2D 参数的精确 `min` / `max` / `defaultValue`。
  - `ExpressionStateRequest`：读取当前模型全部 `.exp3.json` 表情文件与激活状态，避免硬编码表情名。
  - `HotkeysInCurrentModelRequest`：读取可用热键列表。
- **保活与超时防线**：VTS 在 `InjectParameterDataRequest` 连续约 1 秒无数据后会收回控制权并归回追踪默认值。调度器需在播放或待机保持状态以稳定 60fps 持续推流，并在停止/结束时执行 0.4–0.6s 的平滑回中插值。

### 3.2 双模式驱动参数表

| 控制维度 | 标准兼容模式（VTS Default Inputs） | 增强模式（Custom Parameters via `ParameterCreationRequest`） | 典型归一化/目标范围 |
|---|---|---|---|
| 头部三轴 | `FaceAngleX`, `FaceAngleY`, `FaceAngleZ` | 复用 `FaceAngleX/Y/Z` 或自定义 `SimHeadAngleX/Y/Z` | X/Y/Z: `[-30, 30]` |
| 身体九轴 | 由 VTS 内置“头带身”物理或 `FacePositionX/Y/Z` 间接带动 | 独立解耦 `SimBodyAngleX`, `SimBodyAngleY`, `SimBodyAngleZ` | `[-10, 10]` |
| 空间位移 | `FacePositionX`, `FacePositionY`, `FacePositionZ` | `FacePositionX`, `FacePositionY`, `FacePositionZ` | X/Y: `[-10, 10]`, Z: `[-10, 10]` |
| 生理呼吸 | 依托模型内置呼吸物理 | `SimBreath`（叠加上提与微吸气胸腔起伏） | `[0, 1]` |
| 基础口型 | `MouthOpen`, `MouthSmile`, `VoiceVolume`, `VoiceFrequency` | `MouthOpen`, `MouthSmile` + VBridger 扩展口型 | `MouthOpen`: `[0, 1]`, `MouthSmile`: `[0, 1]` |
| VBridger 口型 | —（自动降级融合至 `MouthOpen` / `MouthSmile`） | `SimJawOpen`, `SimMouthFunnel`, `SimMouthPucker`, `SimMouthShrug`, `SimMouthStretch`, `SimMouthPress`, `SimCheekPuff` | `[0, 1]`（部分对称通道 `[-1, 1]`） |
| 眼睑与眨眼 | `EyeOpenLeft`, `EyeOpenRight` | `EyeOpenLeft`, `EyeOpenRight`（支持独立单眼微差与闭眼） | `[0, 1]` |
| 眼神视线 | `EyeLeftX`, `EyeLeftY`, `EyeRightX`, `EyeRightY` | `EyeLeftX`, `EyeLeftY`, `EyeRightX`, `EyeRightY` | `[-1, 1]` |
| 眉毛情绪 | `Brows`, `BrowLeftY`, `BrowRightY` | `BrowLeftY`, `BrowRightY` + `SimBrowForm`（八字/挑眉） | `[0, 1]` / `[-1, 1]` |
| 情绪表情 | `FaceAngry` + `.exp3.json` (`ExpressionActivationRequest`) | `FaceAngry` + `SimEmotionValence` + `.exp3.json` (`fadeTime`) | 连续参数 + 离散淡入淡出 |

> 注：所有自定义参数名严格遵守 VTS API 规范（4–32 位纯字母数字，无空格与特殊符号）。

---

## 4. “去人机感”核心数学与动力学设计

### 4.1 二阶弹簧阻尼动力学（Second-Order Dynamics）
直接按音频能量或关键帧线性插值会产生典型的折线感与机械启停。引擎借鉴《Giving Personality to Procedural Animations using Second Order Systems》，对九轴姿态与眉毛等连续通道采用二阶系统离散求解：

$$y + k_1 \dot{y} + k_2 \ddot{y} = x + k_3 \dot{x}$$

其中由物理直观参数（自然频率 $f$、阻尼比 $\zeta$、初始响应 $r$）导出系数：

$$k_1 = \frac{\zeta}{\pi f}, \quad k_2 = \frac{1}{(2\pi f)^2}, \quad k_3 = \frac{r \zeta}{2\pi f}$$

- 通过调节 $(f, \zeta, r)$ 可分别模拟：头部轻盈灵敏的点头（高频微欠阻尼产生轻微回弹过冲）与躯干沉稳厚重的跟随意动（较低 $f$、较高 $\zeta$）。
- 使用半隐式欧拉或精确时间步子迭代保证在 $dt = 1/60\,\text{s}$ 下无数值发散。

### 4.2 头身相位滞后链与反向平衡
- **时间滞后**：躯干目标姿态由头部意图经低通与 $60\text{–}150\,\text{ms}$ 延迟缓冲后驱动，同时叠加反向平衡（头向右侧偏转/扬起时，躯干呈现微弱反向补偿，避免整张纸片同步平移）。
- **呼吸与多频 Perlin 漂移**：将 $0.22\text{–}0.30\,\text{Hz}$ 生理呼吸正弦波与低频（$0.08\,\text{Hz}$、$0.19\,\text{Hz}$）多倍频 Perlin 噪声叠加到 `FaceAngleY`、`SimBodyAngleX/Z`、`FacePositionY` 与 `SimBreath`，消除静音与间奏期的“僵硬站桩”。

### 4.3 生理眨眼与 VOR 前庭眼动反射
- **对数正态间隔（Log-normal Interval）**：真人眨眼间隔并非固定周期或均匀分布，采用均值约 $3.2\text{–}4.0\,\text{s}$ 的对数正态采样生成自然停顿，按概率（约 $12\%$）触发短间隔连眨（Double Blink）。
- **非对称生理包络**：闭眼相快速有力（约 $65\text{–}85\,\text{ms}$），睁眼相舒缓回弹（约 $140\text{–}200\,\text{ms}$），左右眼保留 $10\text{–}20\,\text{ms}$ 微小异步与幅值差。
- **行为耦合**：头部快速大角度转动时提升协同眨眼概率；情绪微笑度上升时自动压低 `EyeOpenLeft/Right` 睁眼上限模拟“笑眼弯弯”。
- **VOR 前庭眼动反射与微扫视**：头部向某方向转动时，眼球瞬间向反方向施加一定比例的补偿偏移以维持“注视镜头/观众”的眼神焦点（演说模式强度高于唱歌沉浸模式），并叠加微小幅度的高频微扫视（Micro-saccade）防止“死鱼眼”。

### 4.4 音素 + 共振峰双通道融合口型
- **语音强约束对齐**：通过 `faster-whisper` 获取词/字级时间戳后，映射为中英日音素类别（`SIL` 静音、`BILABIAL` 双唇闭合音 b/p/m、`A`、`I`、`U`、`E`、`O`、`FRICATIVE` 唇齿/摩擦音）。
- **声学动态包络**：提取干声非对称包络（快 Attack $\sim 25\,\text{ms}$ / 慢 Release $\sim 90\,\text{ms}$）与第一/第二共振峰能量比（F1 控制下颌开合度，F2 控制展唇/圆唇趋向）。
- **闭唇强约束**：遇 `BILABIAL` 音素瞬间强制将 `MouthOpen` / `SimJawOpen` 压低至闭口阈值，形成清晰的咬字质感；长音与颤音段则随 F0 与能量微幅波动嘴型张合。

---

## 5. 技术选型清单（针对 Python 3.11 + RTX 3090 24GB）

| 模块 | 选型方案 | 选用理由 |
|---|---|---|
| 后端框架 | Python 3.11 (`uv`) + FastAPI + Uvicorn + Pydantic v2 | 异步高并发，与 PyTorch/CUDA 音频生态轮子兼容性最佳 |
| VTS 通信 | `websockets` (asyncio) | 轻量可控，原生支持单调时钟高频循环与断线重连 |
| 音频解码 | FFmpeg CLI + `soundfile` / `numpy` | 全格式标准化解码与稳定波形读取 |
| 人声分离 | `audio-separator` / `demucs` (PyTorch CUDA) | 充分利用 RTX 3090 24GB 显存秒级分离伴奏与干声 |
| 语音对齐 | `faster-whisper` (CTranslate2 CUDA) + 音素映射表 | 高精度、低显存占用、支持多语种词级时间戳 |
| 声学/音乐分析 | `librosa` + `scipy` + `praat-parselmouth` / `torchcrepe` | 精确提取 F0 基频、颤音、共振峰与 BPM/节拍网格 |
| 混合导演 | `openai` Python SDK (可自定义 `base_url`) + 本地规则引擎 | 统一兼容 OpenAI / DeepSeek / 本地 Ollama 等后端 |
| 前端工作台 | React + Vite + TypeScript + Canvas/SVG 多轨时间轴 | 高帧率波形与曲线渲染，交互响应迅速 |
| 测试体系 | `pytest` + `pytest-asyncio` + 自研 Mock VTS WS Server | 无实体 VTS 进程亦可完成端到端自动化回归 |
