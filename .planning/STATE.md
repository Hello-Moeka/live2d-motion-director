---
gsd_state_version: '1.0'
status: completed
progress:
  total_phases: 5
  completed_phases: 5
  total_plans: 16
  completed_plans: 16
  percent: 100
---

# Project State

## Project Reference

See: [.planning/PROJECT.md](file:///e:/OpenCode/Live2D仿真驱动/.planning/PROJECT.md) (updated 2026-12-17)

**Core value:** 彻底消除“人机感”——让没有真人摄像头或面捕设备的 Live2D 模型展现出具备生理惯性、呼吸微动、情绪张力、精准音素口型、非对称眨眼与自然眼神交流的仿生级表演。
**Current focus:** v1.0 全栈交付验收完成（Phase 1–5 全部完成）

## Current Position

Phase: 5 of 5 (本地 Web 工作台、音画同步录制与文档完善)
Plan: 4 of 4 in current phase
Status: Completed (100%)
Last activity: 2026-12-17 — 修复 VTS 651 播放中断，新增 `user_tuned_singing` 精调预设（共 8 套内置）与自定义全局预设、整套配置包导出/导入、换装/常驻表情保护锁、新建工程随机种子、从容动作节奏与时间轴自动多泳道排版

Progress: [██████████] 100%

## Performance Metrics

**Velocity:**
- Total plans completed: 16 / 16 (+ RTX 3090 CUDA / Audio-First / LLM 流式防超时 / 眼动与模型校准 / 8 预设、保护锁、配置包与多泳道排版)
- Verification summary: `uv run --no-sync pytest -v` **170 passed (27.31s)**, `uv run --no-sync ruff check src tests` 0 errors, `frontend` `tsc --noEmit` & `npm run build` 0 errors, `svg-lint` 0 errors / 0 warnings

**By Phase:**

| Phase | Plans | Status | Key Verification |
|-------|-------|--------|------------------|
| 1. 项目脚手架与 VTS 双模式通讯驱动 | 3/3 | Complete | `test_schemas` 16 + `test_vts_*` 23 = 39 passed（含 `ModelCalibration` 保护锁与视觉中心） |
| 2. 音频处理、人声分离与台本强对齐 | 3/3 | Complete | `test_audio_*` 24 passed + RTX 3090 CUDA `faster-whisper` & 进程内 `demucs` 实测通过 |
| 3. 去人机感仿生动作与微表情引擎 | 4/4 | Complete | `test_motion_*` 32 passed（8 套预设含 `user_tuned_singing`、8–16 拍从容语汇与眼动精修） |
| 4. 本地 + LLM 混合导演编排系统 | 2/2 | Complete | `test_director` 52 passed（4.2s 动作冷却、换装/配饰自动保护、85%–92% 镜头聚焦与流式防超时） |
| 5. 本地 Web 工作台、音画同步录制与文档完善 | 4/4 | Complete | `test_sync_player` 10 + `test_api` 13 + 防 651 容错/自定义预设/配置包/多泳道时间轴/保护锁 UI |

## Accumulated Context

### Decisions

- [Init]: VTS 驱动采用双模式自适应（标准追踪参数兼容 + 自定义参数独立九轴/VBridger 增强）
- [Init]: 表演编排采用混合导演模式（本地声学规则/标签基线 + 可选 OpenAI 兼容 LLM）
- [Init]: 音频输入兼容纯人声干声与带伴奏混音（可选 RTX 3090 CUDA 人声分离）
- [Init]: 交互采用本地 Web 工作台（Python 3.11 FastAPI + React/Vite/TS）
- [Phase 3–5]: 落地真人面捕随机性与不确定性机理（`StyleControls.randomness` + 独立子 RNG 可复现多条 Take）
- [Phase 5]: 通过 `start.ps1` 显式注入 `PYTHONUTF8=1` 与 `PYTHONPATH` 彻底规避 Windows Python 3.11 在中文路径下读取 `.pth` 的 GBK 解码问题
- [Post-v1.0]: 配置 `pytorch-cu126` 显式索引与 `ml` / `ml-extra` 分组，落地 Windows CUDA DLL 自动注册、进程内 PyTorch CUDA Demucs 与纯音频优先（Audio-First）默认无台本工作流

### Pending Todos

None.

### Blockers/Concerns

None.

## Deferred Items

| Category | Item | Status | Deferred At | Milestone |
|----------|------|--------|-------------|-----------|
| v2 | 实时麦克风低延迟流驱动 (`LIVE-01`) | Deferred | 2026-12-17 | v2 |
| v2 | OBS WebSocket 自动联动启停录屏 (`OBS-01`) | Deferred | 2026-12-17 | v2 |
| v2 | 多角色协同表演 (`CAST-01`) & 参考视频风格迁移 (`XFER-01`) | Deferred | 2026-12-17 | v2 |

## Session Continuity

Last session: 2026-12-17
Stopped at: 完成防 VTS 651 中断、精调/自定义全局预设、配置包导入导出、换装保护锁、多泳道时间轴及 Git 提交
Resume file: None
