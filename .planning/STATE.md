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

See: [.planning/PROJECT.md](PROJECT.md) (updated 2026-12-17)

**Core value:** 彻底消除“人机感”——让没有真人摄像头或面捕设备的 Live2D 模型展现出具备生理惯性、呼吸微动、情绪张力、精准音素口型、非对称眨眼与自然眼神交流的仿生级表演。
**Current focus:** v1.0 全栈交付验收完成（Phase 1–5 全部完成）

## Current Position

Phase: 5 of 5 (本地 Web 工作台、音画同步录制与文档完善)
Plan: 4 of 4 in current phase
Status: Completed (100%)
Last activity: 2026-12-18 — 根治重启后表情/热键与模型校准丢失（每工程串行写锁、前端单在途串行保存队列、纯表情/热键零重算快路径与加载自愈、启动自动重连 VTS 及顶栏保存状态指示）并推送至 `origin/main`

Progress: [██████████] 100%

## Performance Metrics

**Velocity:**
- Total plans completed: 16 / 16 (+ RTX 3090 CUDA / Audio-First / LLM 流式防超时 / 眼动与模型校准 / 8 预设与多泳道 / 选框多选与按模型名预设 / 播控与持久化防丢失加固)
- Verification summary: `uv run --no-sync pytest -v` **178 passed (24.34s)**, `uv run --no-sync ruff check src tests` 0 errors, `frontend` `tsc --noEmit` & `npm run build` 0 errors, `svg-lint` 0 errors / 0 warnings

**By Phase:**

| Phase | Plans | Status | Key Verification |
|-------|-------|--------|------------------|
| 1. 项目脚手架与 VTS 双模式通讯驱动 | 3/3 | Complete | `test_schemas` 16 + `test_vts_*` 23 = 39 passed（含 `ModelCalibrationPreset` 与视觉中心） |
| 2. 音频处理、人声分离与台本强对齐 | 3/3 | Complete | `test_audio_*` 24 passed + RTX 3090 CUDA `faster-whisper` & 进程内 `demucs` 实测通过 |
| 3. 去人机感仿生动作与微表情引擎 | 4/4 | Complete | `test_motion_*` 32 passed（8 套预设含 `user_tuned_singing`、8–16 拍从容语汇与眼动精修） |
| 4. 本地 + LLM 混合导演编排系统 | 2/2 | Complete | `test_director` 52 passed（4.2s 动作冷却、换装/配饰自动保护、85%–92% 镜头聚焦与流式防超时） |
| 5. 本地 Web 工作台、音画同步录制与文档完善 | 4/4 | Complete | `test_sync_player` 10 + `test_api` 21 + 串行保存队列/快路径自愈/重启恢复/启动自动重连 VTS |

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

Last session: 2026-12-18
Stopped at: 根治重启后表情/热键与模型校准丢失、支持启动自动重连 VTS、同步文档并推送至 origin/main
Resume file: None
