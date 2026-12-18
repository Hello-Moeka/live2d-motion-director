# VTube Studio 双模式配置与 OBS 音画同步录制指南

本指南说明如何将 **Live2D Motion Director** 连接至本地 VTube Studio（VTS），完成「标准兼容模式」零配置接入与「独立九轴 / VBridger 增强模式」精细参数绑定，并配合 OBS Studio 实现毫秒级对齐的唱歌/演说视频录制。

---

## 1. 开启 VTube Studio Public API

1. 启动 **VTube Studio** 并加载目标 Live2D 模型。
2. 点击界面左侧齿轮打开 **设置（Settings）** → 切换到 **常规设置（General Settings，第一项齿轮图标）**。
3. 向下滚动至 **VTube Studio Plugins** 区域，打开 **Start API (Allow Plugins)** 开关。
4. 确认 API 端口为默认的 **`8001`**（WebSocket 地址 `ws://127.0.0.1:8001`）。如需修改端口，请同步在工作台顶部 VTS 连接抽屉或环境变量 `LIVE2D_DIRECTOR_VTS_WS_URL` 中更新。
5. 首次在 Live2D Motion Director 点击「连接 VTS」时，VTube Studio 会弹出插件授权提示：
   - 插件名：`Live2D Motion Director`
   - 开发者：`Moeka`
   - 点击 **Allow（允许）** 完成鉴权。
6. 鉴权成功后，Token 会自动原子写入本地文件 `data/vts_token.json`（已被 `.gitignore` 忽略），后续重连无需重复弹窗授权。

> [!TIP]
> 若你在 VTS 设置中手动撤销了插件授权，VTS 会清除该插件曾注册的所有自定义参数；下次连接时本系统会自动检测 Token 失效并重新发起授权，随后在 VTS 抽屉点击「一键注册自定义参数」即可恢复。

---

## 2. 模式一：标准兼容模式（`standard`，开箱即用）

无需在 VTube Studio 内修改任何模型绑定，连接即可直接驱动绝大多数标准 Live2D 模型。

- **映射通道**：自动动态读取当前模型的真实参数范围，将 60fps 归一化轨迹限幅映射到 VTS 默认追踪输入参数：
  - 头部与位移：`FaceAngleX`、`FaceAngleY`、`FaceAngleZ`、`FacePositionX`、`FacePositionY`、`FacePositionZ`
  - 嘴型与发声：`MouthOpen`、`MouthSmile`、`VoiceVolume`、`VoiceFrequency`、`CheekPuff`
  - 眼部与视线：`EyeOpenLeft`、`EyeOpenRight`、`EyeLeftX`、`EyeLeftY`、`EyeRightX`、`EyeRightY`
  - 眉毛与情绪：`Brows`、`BrowLeftY`、`BrowRightY`、`FaceAngry`
- **头身柔化耦合**：在没有独立身体自定义参数时，映射器会将一部分躯干律动柔化耦合到 `FacePosition` 与 `FaceAngle` 补偿中，并由 VTS 自带物理带动身体与头发惯性。
- **表情与热键**：通过 `ExpressionStateRequest` 与 `HotkeysInCurrentModelRequest` 动态读取当前模型真实存在的 `.exp3.json` 表情与热键，支持按 `fadeTime` 淡入淡出。

---

## 3. 模式二：独立九轴 / VBridger 增强模式（`enhanced`）

如果你希望实现**真正的头身相位滞后解耦**（避免“头身同步纸片平移”）与 **VBridger 精细音素口型**（圆唇、撅嘴、展唇、双唇紧抿闭口），请切换到增强模式。

### 3.1 一键注册 12 个自定义参数

1. 在 Web 工作台顶栏点击 **VTS 状态胶囊** 打开配置抽屉。
2. 将驱动模式切换为 **独立九轴 / VBridger 增强模式 (`enhanced`)**。
3. 点击 **一键注册自定义参数**（对应后端接口 `POST /api/vts/register-parameters`）。
4. 系统通过 VTS `ParameterCreationRequest` 幂等创建以下 12 个符合 VTS 规范（4–32 位纯字母数字）的输入参数：

| VTS 自定义输入参数名 | 数值范围 (`min ~ max`) | 默认值 | `MotionFrame` 逻辑通道 | 推荐绑定的 Live2D 输出参数 | 作用说明 |
| --- | :---: | :---: | --- | --- | --- |
| `SimBodyAngleX` | `-10.0 ~ 10.0` | `0.0` | `body_x` | `ParamBodyAngleX` | 独立躯干左右转动（带 80–130ms 相位滞后） |
| `SimBodyAngleY` | `-10.0 ~ 10.0` | `0.0` | `body_y` | `ParamBodyAngleY` | 独立躯干前后俯仰与高音前倾 |
| `SimBodyAngleZ` | `-10.0 ~ 10.0` | `0.0` | `body_z` | `ParamBodyAngleZ` | 独立躯干左右侧倾与唱歌 8 字律动 |
| `SimBreath` | `0.0 ~ 1.0` | `0.5` | `breath` | `ParamBreath` | 生理呼吸与换气段吸气胸腔起伏 |
| `SimJawOpen` | `0.0 ~ 1.0` | `0.0` | `jaw_open` | `ParamJawOpen` | VBridger 下颌开合通道 |
| `SimMouthFunnel` | `0.0 ~ 1.0` | `0.0` | `mouth_funnel` | `ParamMouthFunnel` | VBridger 圆唇漏斗形（O / U 元音） |
| `SimMouthPucker` | `0.0 ~ 1.0` | `0.0` | `mouth_pucker` | `ParamMouthPucker` | VBridger 撅嘴聚拢（U 元音） |
| `SimMouthShrug` | `0.0 ~ 1.0` | `0.0` | `mouth_shrug` | `ParamMouthShrug` | VBridger 上唇微耸微表情 |
| `SimMouthStretch` | `0.0 ~ 1.0` | `0.0` | `mouth_stretch` | `ParamMouthStretch` | VBridger 嘴角横拉（I / E 元音） |
| `SimMouthPress` | `0.0 ~ 1.0` | `0.0` | `mouth_press` | `ParamMouthPressLipOpen` | VBridger 双唇紧抿闭口（b / p / m 闭唇音） |
| `SimCheekPuff` | `0.0 ~ 1.0` | `0.0` | `cheek_puff` | `ParamCheekPuff` | 鼓腮微表情通道 |
| `SimBrowForm` | `-1.0 ~ 1.0` | `0.0` | `brow_form` | `ParamBrowLForm` / `ParamBrowRForm` | 眉形连续调制（负为八字/皱眉，正为挑眉） |

### 3.2 在 VTube Studio 中绑定模型参数

1. 在 VTS 中打开 **设置 → 模型设置（人像图标）**，向下滚动到 **参数绑定列表**。
2. 对你希望启用的通道（如 `ParamBodyAngleX/Y/Z`、`ParamBreath` 或 VBridger 口型参数）：
   - 将 **Input（输入）** 下拉框修改为上表对应的 `Sim*` 自定义参数（例如 `SimBodyAngleX` → `ParamBodyAngleX`）。
   - 将 **Smoothing（平滑）** 适当调低（建议 `5 ~ 15`），因为本引擎内部已完成二阶弹簧阻尼物理求解，过高的 VTS 平滑会引入额外画面延迟。
   - **头身解耦关键提示**：若已绑定 `SimBodyAngleX/Y/Z`，请检查模型原本是否还存在 `FaceAngleX/Y/Z → ParamBodyAngleX/Y/Z` 的绑定；建议禁用原有“头带身”旧绑定，避免动作幅度双重叠加。
3. 对于非 VBridger 模型：只需绑定 `SimBodyAngleX/Y/Z`、`SimBreath` 与 `SimBrowForm`，口型仍可继续走 VTS 默认 `MouthOpen` / `MouthSmile`，增强模式会同时注入基础口型与 VBridger 扩展通道，向下完全兼容。

### 3.3 单项动作核对测试

在 VTS 配置抽屉的 **核对测试区** 依次点击以下 5 个测试按钮（对应 `POST /api/vts/test-pulse`）：

- **点头测试 (`nod`)**：确认头部上下俯仰自然且带轻微回弹。
- **眨眼测试 (`blink`)**：确认双眼正常闭合再舒缓睁开。
- **口型测试 (`lipsync`)**：确认 `MouthOpen` 及 VBridger 下颌/展唇/圆唇/闭唇通道张合方向正确。
- **微笑口型测试 (`smile`)**：确认 `MouthSmile` 嘴角上扬与笑眼上限联动自然（无反向）。
- **九轴律动测试 (`body_sway`)**：确认增强模式下 `SimBodyAngleX/Z` 与 `SimBreath` 头身独立解耦、相位滞后明显且无模型穿模。

---

## 4. 模型参数校准、2D 视觉中心与换装保护锁

不同 Live2D 模型（尤其是自定义立绘与第三方模型）在睁眼上限、嘴部开合幅度、初始站位视角以及换装/配饰表情命名上存在较大差异。系统在 Web 工作台右侧栏内置了 **「模型适配 / 视觉中心」** Tab，所有校准均按 `model_id` 持久化至 `data/vts_calibration.json` 并在连接模型后自动加载、零延迟热更新。

### 4.1 视觉中心 2D 十字准星（Visual Center）
- **拖动 XY 取景框**：直接在 2D 十字准星中拖动焦点（`gaze_x / gaze_y ∈ [-0.6, 0.6]`），模型视线会实时看向对应屏幕方位，便于配合 OBS 构图或双人连麦站位调整“看镜头”方向。
- **头部随视觉中心微偏 (`link_head_to_gaze`)**：默认开启，视觉中心偏移时自动叠加柔和的头部水平（`gaze_x × 9°`）与俯仰（`gaze_y × 6°`）联动；亦可通过下方 `Head X / Y / Z`（`±15°`）单独微调基础头姿。
- 点击 **视觉中心回正** 即可一键归零。

### 4.2 各参数最大/最小值快速适配与实时边界预览
- 按 **「口型范围」**（`MouthOpen`、`MouthSmile`）、**「眼睛与眉毛」**（`EyeOpenLeft`、`EyeOpenRight`、`Brows`、`BrowLeftY`、`BrowRightY`）与 **「头部与身体九轴」**（`FaceAngleX/Y/Z`、`FacePositionX/Y/Z`、`SimBodyAngleX/Y/Z`）三大分组展开。
- **实时预览边界**：开启后，拖动或点击任意参数的 `Min` / `Max` 滑块或预览按钮时，系统会立即将目标边界值注入 VTS，实现“所见即所得”的目测调校；开启 **「左右眼联动」** 时，`EyeOpenLeft` 与 `EyeOpenRight` 会在同一帧内同步预览与保存。
- **防瞪眼机制说明**：当某模型未配置 `EyeOpenLeft/Right` 显式覆写时，映射器自动执行生理上限保护（避免 VTS `max = 1.5 ~ 1.9` 导致正常睁眼变成瞪眼）；若你显式启用了覆写，系统会严格尊重你自调的 `[out_min, out_max]`。

### 4.3 保留表情 / 换装保护锁
- 在同一面板底部展开 **「保留表情 / 换装保护锁」**，系统会列出当前已连接 VTS 模型的全部 `.exp3.json` 表情与热键，并自动为疑似换装、外套、帽子、发饰、眼镜、配饰、武器或背景项标注 **`疑似换装/配饰`** 徽标。
- 勾选任意条目后，该条目会被写入当前模型的 `protected_expressions` / `protected_hotkeys`：
  - **导演层剔除**：本地导演与 LLM 导演均将其从可用白名单中排除，绝不自动编排。
  - **播放层拦截**：即便历史剧本中包含对应事件，播放循环也会安全跳过，绝不误关你的模型衣服或常驻装饰。

### 4.4 按 Live2D 模型名保存与切换多套适配预设
- 在 **「模型适配 / 视觉中心」** 面板顶部的 **「Live2D 模型专属适配预设」** 管理卡中，系统会自动识别当前已连接的 Live2D 模型名称（未连接时也可手动输入模型名）。
- 可将当前调好的 **视觉中心 + 16 项参数 Min/Max + 换装保护锁** 打包保存为该模型的命名预设（例如 `Hiyori · 唱歌机位`、`Hiyori · 杂谈坐姿`），全部持久化至 `data/vts_calibration_presets.json`（对应接口 `GET / POST /api/vts/calibration/presets`）。
- 预设列表自动将 **当前模型专属预设** 置顶高亮，其余模型预设折叠收纳于「其他模型预设」中便于跨模型借用；点击 **应用**（`POST /api/vts/calibration/presets/{preset_id}/apply`）立即热更新 `DualModeParameterMapper` 并向 VTS 推送预览帧。

### 4.5 整体配置包一键导出与导入
- 在工作台顶栏点击 **导出配置**（`GET /api/config/export-bundle`），可将脱敏应用配置（绝不包含明文 LLM API Key）、全部模型的参数校准与保护锁、全部 **按 Live2D 模型名保存的适配预设**、以及全部自定义全局预设打包为单个 `.json` 文件备份或迁移至其他设备。
- 点击 **导入配置**（`POST /api/config/import-bundle`）选择 `.json` 文件即可合并恢复，本机原有 API Key 会安全保留且 VTS 校准与预设列表立即热刷新。

---

## 5. 配合 OBS 录屏与毫秒级音画同步校准

### 5.1 推荐录屏配置

1. **画面采集**：在 OBS 中添加 **游戏采集（Game Capture）** 选择 VTube Studio 窗口（如需透明背景，请在 VTS 背景中选择「透明背景（Color Picker → Transparent in capture）」并勾选 OBS「允许透明度」），或使用 VTS 内置 **Spout2** 采集获得最低渲染延迟。
2. **音频录制**：
   - 若直接同步录制原声：在 OBS 采集对应播放设备音轨，或采用后期导入原音频无损合流（推荐：原音频质量无损且对齐精度最高）。
3. **帧率一致**：建议 OBS 录制帧率与 VTS 渲染帧率均设为 **60 fps**，与本引擎 60fps 推流周期严密对齐。

### 5.2 3 秒预备拍与起止平滑姿态

在工作台顶栏开启 **录制倒计时模式** 后点击播放：
1. 引擎先进入 **3 秒预备拍倒计时**（期间持续向 VTS 推送保活心跳，杜绝 VTS 1 秒无注入超时交还控制权）。
2. 你可在倒计时开始时按下 OBS 录制热键。
3. 正式起播时，模型会经过约 **0.45s 平滑 ease-in** 自然过渡到首帧姿态，播放结束或停止时执行 **0.45s–0.5s 平滑 ease-out 归位**，避免画面开头/结尾瞬间跳变。

### 5.3 毫秒级 `av_offset_ms` 延迟校准流程

由于 VTS 渲染管线、模型物理延迟与 OBS 采集缓冲的存在，口型画面与声音之间通常存在 `20ms ~ 80ms` 的系统固有偏移。

1. 在时间轴选中一段包含清晰双唇爆破音（`b / p / m`，如“爸爸”“明白”“pop”）或强重音节拍的 **3–5 秒区间**，开启 **区间循环**。
2. 录制一小段测试视频并在播放器/剪辑软件中逐帧检查闭唇或张嘴时刻与声波起点的偏差：
   - **画面比声音慢（口型滞后）**：将工作台顶栏的 **`A/V 偏移 (ms)` 调大（正值，如 `+40ms` ~ `+80ms`）**，令动作轨迹相对音频提前推送。
   - **画面比声音快（口型抢拍）**：将 **`A/V 偏移 (ms)` 调小（负值，如 `-30ms`）**，令动作轨迹略微延后。
3. 校准后的 `audio_offset_ms` 会自动保存在当前工程元数据中，后续重开工程无需重复校准。

---

## 6. 常见问题排查

| 现象 | 可能原因 | 解决方法 |
| --- | --- | --- |
| 连接 VTS 失败或超时 | VTS 未开启 Public API 或端口不一致 | 检查 VTS Settings → Start API 是否开启，确认端口为 `8001` 且未被防火墙拦截 |
| 暂停或静默 1 秒后模型突然弹回默认姿势 | VTS 在连续约 1 秒无输入注入时会收回控制权 | 确保通过工作台播放/预览通道驱动（内置 0.15s 保活心跳），不要手动断开推流器 |
| 增强模式注册参数成功但模型身体不动 | 尚未在 VTS 模型设置中将 `SimBodyAngleX/Y/Z` 绑定到 `ParamBodyAngleX/Y/Z` | 按第 3.2 节在 VTS 模型设置中完成输入→输出绑定，并运行「九轴律动测试」验证 |
| 嘴型动作太粘滞/有明显滞后 | VTS 参数绑定页的 Smoothing 数值过高 | 将 VTS 内对应口型与头部参数的 Smoothing 调低至 `5 ~ 15`，并将 `av_offset_ms` 适当设为正值 |
| 个别模型睁眼过大或嘴巴张合幅度不合适 | 不同模型的 Live2D 参数区间或比例尺不同 | 切换右侧 **「模型适配 / 视觉中心」** Tab，微调对应参数的 `Min/Max` 并开启实时边界预览 |
| 导演误触了模型换装/配饰表情 | 模型存在非标准命名的换装 `.exp3.json` 或热键 | 在 **「保留表情 / 换装保护锁」** 中勾选锁定对应表情/热键后重新编排 |
| Windows 下直接运行 `python -m` 提示找不到 `live2d_director` | 仓库路径含中文字符导致 Windows Python 3.11 读取 `.pth` 时受 GBK 编码影响 | 使用根目录 `.\start.ps1` 启动，或在终端显式设置 `$env:PYTHONUTF8="1"; $env:PYTHONPATH="$PWD\src"` |
