# Changelog

本项目遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 风格记录版本变更。

## [Unreleased]

### Added
- **时间轴多选框选、成组平移与键盘快捷删除**：
  - 工具栏新增「指针 / 选框 (`M`)」模式切换，支持选框模式、`Shift` 拖拽或轨道空白拖拽跨情绪/动作视线/表情热键 3 大轨道实时高亮框选，支持 `Ctrl/Cmd + 点击` 加选反选与多选成组同步平移（边界钳位 `[0, duration]`）。
  - 全局支持 `Delete` / `Backspace` 批量删除选中事件（严格放行输入框与可编辑区域防误删）及 `Esc` 清空选区；右侧栏选中编辑与多选批量操作卡片置顶于 Tab 之上，跨「模型适配 / 视觉中心」Tab 仍可直接编辑与删除。
- **多场景上下文右键菜单 (`TimelineContextMenu.tsx`)**：
  - 覆盖 4 类上下文场景（事件块/胶囊、各轨道空白精确时间戳快速添加/清空、顶部时间标尺栏循环点/全曲缩放、带选区空白批量删除），具备自动视口防溢出定位。
- **基于 Live2D 模型名的适配预设**：
  - 新增 `ModelCalibrationPreset` Schema 与 `data/vts_calibration_presets.json` 持久化，支持 `/api/vts/calibration/presets` CRUD 及 `/apply` 即时热更新 VTS，并完整纳入 `ConfigBundle` 配置包导入导出。
  - 前端「模型适配 / 视觉中心」面板顶部新增「Live2D 模型专属适配预设」管理卡，当前模型预设自动置顶高亮，其他模型预设折叠可借用。
- **启动 4 级硬件自动探测与纯 CPU 多级兜底 (`audio/hardware.py`)**：
  - 新增 `AppSettings.performance_profile`（`auto` / `gpu_high` / `gpu_mid` / `cpu_strong` / `cpu_lite`）并将 `whisper_model_size` 默认更新为 `auto`；后端启动零外部依赖探测 GPU 显存、CPU 核数与物理内存，并经 `GET /api/health` 的 `hardware` 字段暴露给前端左栏展示档位徽标与兜底链。
  - `AudioPipeline`、`VocalSeparator` 与 `FasterWhisperASR` 落地完整 `CUDA Demucs → CPU Demucs → spectral_center` 及 `CUDA ASR → CPU int8 → EnergyFallbackAligner` 多级运行时兜底，无显卡电脑 100% 稳定运行。
- **时间轴播放指针自动翻页跟随**：
  - `TimelineEditor.tsx` 工具栏新增默认开启的「自动跟随」开关；播放指针到达视口最右端或区间循环跳回左侧时自动翻页滚动保持游标可见，拖拽期间自动暂停跟随不抢滚。
- **时间轴移动/起播/循环回跳 VTS 表情差集回溯同步 (`sync/player.py`, `api/runtime.py`)**：
  - 新增 `compute_active_expressions_at_time` 与 `_reconcile_expressions_at_time`：按 `(time, active)` 升序（同时间戳先关后开）重放目标时刻前的表情事件，严格按差集仅关闭残留表情、切换开启前一个应激活的 VTS 表情（已激活表情零冗余重发，绝不触碰受保护的换装/配饰表情）。
  - 统一接入 `seek` 拖动/点击跳转、中间时刻起播 (`play`/`resume`) 与区间循环回跳 (`loop_end → loop_start`)，同步预标历史表情与热键 ID 为已消费，彻底杜绝表情错乱或中间起播狂闪历史事件。

### Changed
- 开源协议切换为 **GNU Affero General Public License v3.0 (AGPL-3.0)**。
- 后端自动化测试扩充至 **190 passed**，`ruff check` 与前端 `tsc --noEmit` / `vite build` 保持 0 错误。

### Fixed
- **彻底修复顶栏在常见视口下错位与文字换行挤压**：`TopBar.tsx` 全控件补齐 `whitespace-nowrap shrink-0`、导出/导入改为紧凑图标按钮并增加主容器横向溢出保护，在 `1280px–1920px` 视口下严格单行齐整、零折行、零重叠。
- **彻底根治重启后表情/热键与模型校准丢失，并支持启动自动重连 VTS**：
  - 后端新增每工程串行写锁 `_get_project_lock(project_id)` 与纯 `expressions`/`hotkeys`/`summary` 改动零物理帧重算快路径，并在 `get_project_state` 与 `play()` 加载时自动以 `script.json` 为准自愈修复旧版残留的 `motion_track.json` 事件脱节。
  - 前端升级为 `latestScriptRef` + 单调 `scriptRevRef` + 按工程合并的单在途串行 `PUT` 保存队列，离散增删改 0ms 即刻落盘，切换工程与页面关闭（`beforeunload` + `keepalive`）自动 flush，并在顶栏新增「保存中… / 已自动保存 / 保存失败」实时状态指示。
  - 修复 `connect_vts()` 连接握手期因状态未就绪误载空 `"default"` 校准的问题，连接后自动恢复该 Live2D 模型专属校准并推送一帧预览；完整持久化并恢复 `recording_mode` / `countdown_seconds`、上次打开的工程 ID 及左侧台本/模式/分离开关实时落盘。
  - 后端启动（lifespan）检测到本地已有 `vts_token.json` 时自动执行一次非阻塞轻量重连 VTS，重连后自动拉取模型能力与专属校准，离线时静默跳过。
- **彻底根治偶发播放无法暂停的问题**：
  - 后端为 `PlaybackStateResponse` 引入单调递增版本号 `state_seq` 与播放代次 `_playback_epoch`，并在 60fps 推流循环中改用无阻塞发帧（`wait_response=False` + `0.15s` 超时容错），杜绝旧循环在取消间隙继续广播 `"playing"` 覆盖 `"paused"` 或因 VTS 抖动阻塞暂停。
  - 前端统一按 `state_seq` 丢弃乱序旧帧，触发暂停/停止时同步立刻暂停本地音频并启用 320ms 防回滚保护窗与防连击重入。
  - 修正全局 `Space` 快捷键焦点判定：仅对文本输入框放行，`input[type=range|checkbox]`（滑块/复选框）聚焦不再吞 `Space`；播控按钮点击与空格触发前主动 `blur()` 消除按钮 `keyup` 二次重播。

## [1.0.0] - 2026-12-17

### Added

- **Phase 1 — 项目底座与 VTube Studio 双模式通讯 (`schemas/`, `vts/`)**
  - 建立 Python 3.11 (`uv`) + FastAPI + Pydantic v2 全局数据契约（`vts`、`audio`、`script`、`motion`、`project`）。
  - 实现 `VTSClient` 异步 WebSocket 客户端：自动鉴权握手、Token 原子持久化、指数退避重连及当前模型参数/表情/热键动态能力探测。
  - 实现 `DualModeParameterMapper` 双模式参数映射：开箱即用「标准兼容模式 (`standard`)」与自动注册 12 个 `Sim*` 自定义参数的「独立九轴 / VBridger 增强模式 (`enhanced`)」，内置 `EyeOpen` 生理上限映射防瞪眼。
  - 实现 60fps 单调时钟推流器 `VTSParameterStreamer`（0.15s 保活心跳防 VTS 1 秒失控超时、0.45s cubic ease-out 平滑归位）与本地异步 `MockVTSServer`。
  - 支持按 `model_id` 持久化 `ModelCalibration`（`data/vts_calibration.json`）实时热更新参数 `Min/Max` 覆写、视觉中心 XY 偏移与头部联动微偏。

- **Phase 2 — 纯音频优先与 CUDA 音频/音素分析管线 (`audio/`)**
  - 实现 FFmpeg 多格式音频标准化（44.1kHz / 16kHz）与 SHA256 缓存、2000 桶多分辨率波形峰值提取。
  - 支持纯人声干声零耗时直通与进程内 PyTorch CUDA `demucs` 人声分离（全链路 `soundfile` 原子读写，兼容 Windows 中文路径，缺重型依赖自动降级 `spectral_center` 滤波）。
  - 实现 60fps 10 通道 `AcousticFrames`（非对称 25ms/90ms 包络、VAD、换气吸气检测、`librosa.yin` 基频音高与 4.5–7.5Hz 颤音、共振峰元音特征）及唱歌模式 BPM / 强拍 / 音乐段落划分。
  - 集成 CUDA `faster-whisper` 自动听写与强约束对齐（零台本开箱自动听写 + `EnergyFallbackAligner` 离线回退），支持中英日跨语种 8 类音素映射与双唇音前置闭口约束，并自动注册 Windows CUDA DLL 搜索路径。

- **Phase 3 — 去人机感仿生动力学与真人随机性引擎 (`motion/`)**
  - 实现音素 + 共振峰双通道融合口型与 `BILABIAL` 强闭口门控，同步输出标准口型与 7 路 VBridger 精细口型。
  - 实现临界步长子步迭代二阶弹簧阻尼九轴运动链、80–130ms 头身相位滞后与跨轴反向平衡、非等周期呼吸振荡器与多倍频 Perlin 漂移。
  - 实现强镜头聚焦眼动、三段式停顿同步眨眼（余弦闭合 `62–76ms` + 谷底完全闭合停顿 `26–42ms` + 柔和弹开 `130–165ms`，双目异步 `0–4ms`）、VOR 前庭眼动反射与眼睑-视线垂直联动（全预设睁眼硬顶 `≤0.90`）。
  - 落地 6 项真人面捕随机性与不确定性机理（OU 基准慢漂移、马尔可夫非机械方向转移与反应抖动、泊松偶发微动作、动态左右非对称、`<3Hz` 1/f 生理微震颤、发声临场微扰），由 `randomness` 调制且同 `seed` 100% 可复现。
  - 实现唱歌模式乐句级 5 模态从容动作语汇状态机（8–16 拍 / `≥3.8s` 窗口、`0.95Hz` 丝滑过渡），内置 8 套风格预设（含首位实机精调推荐版 `user_tuned_singing`、6 唱歌 + 2 演说）。

- **Phase 4 — 本地 + LLM 混合导演编排与换装保护 (`director/`)**
  - 实现零外网纯本地基线 `LocalDirector`（解析中英文内联标签、4.2s 动作冷却与 3.5s 情绪合并、85%–92% 镜头聚焦原则、受控随机多 Take）。
  - 实现 OpenAI 兼容异步导演 `LLMDirector`：优先 `stream=True` 流式保活防长音频/中转站超时（默认 `120s`，上限 `600s`）、参数不兼容自动降级重试、紧凑输出预算、高优先级工程附加导演提示词（`director_instruction`）、一键连通性测速（`test_connection`）及异常优雅回退本地基线。
  - 实现换装 / 配饰 / 常驻表情保护锁（`is_likely_outfit_or_accessory` 自动识别 + 用户手动锁定 `protected_expressions` / `protected_hotkeys`），防止导演误触衣服与配饰。

- **Phase 5 — 本地 Web 后期工作台、音画同步录制与工程文档 (`sync/`, `api/`, `frontend/`, `docs/`)**
  - 实现单调时钟高精度同步播放引擎 `SyncPlaybackEngine`（支持 `sounddevice` 直出与浏览器时钟协同、正负毫秒级 `av_offset_ms` 校准、3 秒预备拍倒计时、起止平滑姿态、实时音量调节与防 VTS 651 报错容错）。
  - 实现 FastAPI REST + WebSocket 服务与 React 18 + Vite 6 + TypeScript + Tailwind CSS 暗色后期工作台：
    - 纯音频优先左栏（默认折叠可选台本、本地加速徽标、LLM 附加导演提示词与人设芯片）。
    - 6 轨 Canvas/SVG 时间轴（顶部标尺栏光标锚点滚轮缩放、`Shift + 滚轮` 平移、情绪/动作/表情轨自动多泳道防重叠排版、Scrubbing 实时预览）。
    - 全局 `Space` 播放/暂停、顶栏实时音量滑块/一键静音、整体配置包一键导出/导入（脱敏无明文密钥）。
    - 右侧双 Tab：8 套内置预设 + 跨项目自定义全局预设 CRUD；「模型适配 / 视觉中心」2D XY 十字准星、16 项参数 Min/Max 实时边界预览（含左右眼同帧联动）与换装保护锁面板。
    - 新建工程自动分配专属随机种子（`default_seed`）。
  - 交付 Windows 一键启动脚本 `start.ps1`（UTF-8 中文路径适配 + CUDA DLL `PATH` 自动注册 + 完整进程树清理）、`docs/VTS_SETUP.md`、`assets/architecture.svg`、`.env.example`、`LICENSE`（GNU AGPL-3.0）与根目录 `README.md`。
  - 自动化验证：后端 170 项 pytest 单元测试全通过、`ruff check` 0 错误、前端 `tsc --noEmit` 与 `vite build` 0 错误、`svg-lint` 0 错误 0 警告。
