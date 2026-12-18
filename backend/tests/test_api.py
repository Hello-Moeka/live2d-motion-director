"""FastAPI 后端路由、工程持久化、VTS 联调、异步分析、剧本重算、播放控制与 WebSocket 集成测试。"""

from __future__ import annotations

import asyncio
import io
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from live2d_director.api.app import create_app
from live2d_director.api.models import SaveCalibrationPresetRequest
from live2d_director.api.runtime import DirectorRuntime
from live2d_director.config import AppSettings
from live2d_director.schemas import (
    EmotionLabel,
    EmotionSpan,
    ExpressionEvent,
    HotkeyEvent,
    ParameterRangeOverride,
    StyleControls,
)
from live2d_director.vts.mock_server import MockVTSServer


def _make_wav_bytes(duration_sec: float = 1.2, sr: int = 44100) -> bytes:
    """合成一段包含说话语段与停顿的纯净 WAV 字节流（零外部文件依赖）。"""
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    env = np.where((t > 0.1) & (t < duration_sec - 0.1), 0.45, 0.01).astype(np.float32)
    wave = env * (0.65 * np.sin(2.0 * np.pi * 220.0 * t) + 0.25 * np.sin(2.0 * np.pi * 440.0 * t))
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _make_test_app(tmp_path: Path):
    settings = AppSettings(
        data_dir=tmp_path / "data",
        vts_token_path=tmp_path / "data" / "vts_token.json",
    )
    settings.ensure_directories()
    # 单元测试禁用大模型下载，保持纯离线秒级稳定回归（生产默认 use_asr=True）
    runtime = DirectorRuntime(settings=settings, use_asr=False)
    return create_app(settings=settings, runtime=runtime)


def test_health_presets_and_config_never_leaks_api_key(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path)
    with TestClient(app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        health = resp.json()
        assert health["status"] == "ok"
        assert "engines" in health
        assert "capabilities" in health
        for cap_key in ("asr_available", "cuda_available", "demucs_available", "sounddevice_available"):
            assert cap_key in health["capabilities"]
            assert isinstance(health["capabilities"][cap_key], bool)
        hw = health["hardware"]
        assert hw is not None
        assert app.state.runtime._hardware_profile_raw is not None
        assert hw["tier"] in ("gpu_high", "gpu_mid", "cpu_strong", "cpu_lite")
        assert hw["cpu_cores"] >= 1
        assert hw["ram_gb"] > 0
        assert isinstance(hw["fallback_chain_summary"], str) and len(hw["fallback_chain_summary"]) > 0
        for hw_key in (
            "tier_label",
            "has_cuda",
            "gpu_name",
            "gpu_vram_gb",
            "cpu_cores",
            "ram_gb",
            "recommended_whisper_model",
            "recommended_whisper_device",
            "recommended_separator_backend",
            "fallback_chain_summary",
        ):
            assert hw_key in hw

        presets_resp = client.get("/api/presets")
        assert presets_resp.status_code == 200
        presets = presets_resp.json()
        preset_ids = {item["id"] for item in presets}
        expected_ids = {
            "user_tuned_singing",
            "natural_cover_singing",
            "idol_fresh_singing",
            "energetic_singing",
            "ballad_singing",
            "cool_stage_singing",
            "natural_speech",
            "passionate_speech",
        }
        assert expected_ids == preset_ids
        singing_presets = [p for p in presets if p["recommended_mode"] == "singing"]
        speech_presets = [p for p in presets if p["recommended_mode"] == "speech"]
        assert len(singing_presets) == 6
        assert len(speech_presets) == 2
        assert singing_presets[0]["id"] == "user_tuned_singing"
        tuned_style = singing_presets[0]["style"]
        assert tuned_style["amplitude"] == 1.0
        assert tuned_style["energy"] == 0.85
        assert tuned_style["groove"] == 0.8
        assert tuned_style["blink_rate"] == 1.2
        assert tuned_style["gaze_activity"] == 1.05
        assert tuned_style["lipsync_gain"] == 1.35
        assert tuned_style["smoothing"] == 0.5
        assert tuned_style["randomness"] == 0.72
        for item in presets:
            assert 0.0 <= item["style"]["randomness"] <= 1.0
            assert item["description"]

        secret = "sk-live2d-super-secret-9876543210"
        upd = client.put(
            "/api/config",
            json={
                "vts_ws_url": "ws://127.0.0.1:18001",
                "llm_enabled": True,
                "llm_api_key": secret,
                "llm_base_url": "https://api.deepseek.com/v1",
                "llm_model": "deepseek-chat",
                "audio_offset_ms": -35.0,
            },
        )
        assert upd.status_code == 200
        cfg = upd.json()
        assert cfg["vts_ws_url"] == "ws://127.0.0.1:18001"
        assert cfg["llm_enabled"] is True
        assert cfg["llm_api_key_configured"] is True
        assert "****" in cfg["llm_api_key_masked"]
        assert secret not in upd.text

        # 再次更新其他配置，不传 key 应保留已有密钥
        upd2 = client.put("/api/config", json={"llm_temperature": 0.6})
        assert upd2.status_code == 200
        assert upd2.json()["llm_api_key_configured"] is True
        assert secret not in upd2.text

        # 显式清除密钥
        upd3 = client.put("/api/config", json={"clear_llm_api_key": True})
        assert upd3.status_code == 200
        assert upd3.json()["llm_api_key_configured"] is False
        assert upd3.json()["llm_api_key_masked"] == ""


def test_project_crud_and_audio_upload_streaming(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path)
    wav_bytes = _make_wav_bytes(1.0)

    with TestClient(app) as client:
        # Create
        create_resp = client.post(
            "/api/projects",
            json={
                "name": "测试翻唱工程",
                "mode": "singing",
                "script_text": "[微笑]星光闪烁",
                "separate_vocals": False,
            },
        )
        assert create_resp.status_code == 201
        meta = create_resp.json()
        pid = meta["project_id"]
        assert meta["name"] == "测试翻唱工程"
        assert meta["mode"] == "singing"

        # List
        list_resp = client.get("/api/projects")
        assert list_resp.status_code == 200
        assert any(p["project_id"] == pid for p in list_resp.json())

        # Patch
        patch_resp = client.patch(f"/api/projects/{pid}", json={"name": "新工程名", "audio_offset_ms": 25.0})
        assert patch_resp.status_code == 200
        assert patch_resp.json()["name"] == "新工程名"
        assert patch_resp.json()["audio_offset_ms"] == 25.0

        # Reject invalid extension
        bad_upload = client.post(
            f"/api/projects/{pid}/audio",
            files={"file": ("notes.txt", b"not audio", "text/plain")},
        )
        assert bad_upload.status_code == 400

        # Upload WAV
        up_resp = client.post(
            f"/api/projects/{pid}/audio",
            files={"file": ("demo.wav", wav_bytes, "audio/wav")},
        )
        assert up_resp.status_code == 200
        assert up_resp.json()["audio_filename"] == "demo.wav"

        # Stream WAV back
        audio_resp = client.get(f"/api/projects/{pid}/audio")
        assert audio_resp.status_code == 200
        assert audio_resp.content == wav_bytes

        # Delete
        del_resp = client.delete(f"/api/projects/{pid}")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True
        assert client.get(f"/api/projects/{pid}").status_code == 404


@pytest.mark.asyncio
async def test_vts_routes_end_to_end_with_mock_server(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path)
    runtime = app.state.runtime

    async with MockVTSServer(host="127.0.0.1", port=0) as mock_vts:
        status = await runtime.connect_vts(ws_url=mock_vts.url)
        assert status.connected is True
        assert status.authenticated is True
        assert status.model_info is not None
        assert status.model_info.model_loaded is True

        caps = await runtime.refresh_vts_capabilities()
        assert len(caps.expressions) >= 1
        assert len(caps.default_parameters) >= 1

        # 切换为增强模式并幂等注册 12 个自定义参数
        mode_status = await runtime.set_vts_mode(status.driver_mode.ENHANCED)
        assert mode_status.driver_mode.value == "enhanced"

        reg = await runtime.register_enhanced_parameters()
        assert reg["connected"] is True
        assert reg["total_count"] == 12
        assert reg["registered_count"] == 12
        checklist = runtime.get_binding_checklist()
        assert len(checklist) == 12
        assert all(item.registered for item in checklist)

        # 发送单项测试脉冲（点头与九轴身体晃动）
        nod_res = await runtime.send_test_pulse("nod", duration_sec=0.35)
        assert nod_res.sent_to_vts is True
        assert nod_res.frames_sent >= 12

        sway_res = await runtime.send_test_pulse("body_sway", duration_sec=0.35)
        assert sway_res.sent_to_vts is True
        assert len(mock_vts.injected_frames) >= 20

        # 手动触发一个表情
        expr_file = caps.expressions[0].file
        assert await runtime.trigger_expression(expr_file, active=True, fade_time=0.2) is True

        disc = await runtime.disconnect_vts()
        assert disc.connected is False


def test_async_analyze_direct_script_edit_recompute_and_curves(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path)
    wav_bytes = _make_wav_bytes(1.2)

    with TestClient(app) as client:
        pid = client.post(
            "/api/projects",
            json={
                "name": "演说全链路测试",
                "mode": "speech",
                "script_text": "[微笑]大家好，[点头]欢迎来到直播间！",
            },
        ).json()["project_id"]

        assert client.post(
            f"/api/projects/{pid}/audio",
            files={"file": ("speech.wav", wav_bytes, "audio/wav")},
        ).status_code == 200

        # 启动异步音频分析任务
        job_resp = client.post(
            f"/api/projects/{pid}/analyze",
            json={"mode": "speech", "separate_vocals": False},
        )
        assert job_resp.status_code == 202
        job_id = job_resp.json()["job_id"]

        # 轮询至任务完成
        final_job = None
        for _ in range(100):
            polled = client.get(f"/api/projects/{pid}/jobs/{job_id}").json()
            if polled["status"] in ("completed", "failed"):
                final_job = polled
                break
            time.sleep(0.05)

        assert final_job is not None
        assert final_job["status"] == "completed", f"分析失败: {final_job}"
        assert "音频分析与台本对齐完成" in final_job["message"]

        # 检查工程状态已自动带有 analysis、script 与 motion_summary
        state = client.get(f"/api/projects/{pid}").json()
        assert state["has_analysis"] is True
        assert state["has_script"] is True
        assert state["has_motion"] is True
        assert state["motion_summary"]["fps"] == 60
        assert state["motion_summary"]["num_frames"] >= 60

        # 获取重采样波形峰值
        wf = client.get(f"/api/projects/{pid}/waveform?buckets=120").json()
        assert wf["num_buckets"] == 120
        assert len(wf["mins"]) == 120

        # 触发本地导演编排
        direct = client.post(
            f"/api/projects/{pid}/direct",
            json={"mode": "local", "preset": "passionate_speech"},
        )
        assert direct.status_code == 200
        direct_data = direct.json()
        assert direct_data["script"]["style"]["preset"] == "passionate_speech"
        assert direct_data["recompute_ms"] >= 0.0

        # 未配置 LLM Key 时，LLM 编排应通过真实 DirectorService 优雅回退至本地基线
        llm_fallback = client.post(
            f"/api/projects/{pid}/direct",
            json={"mode": "llm", "preset": "passionate_speech"},
        )
        assert llm_fallback.status_code == 200
        assert llm_fallback.json()["fallback_reason"] is not None
        assert llm_fallback.json()["motion_summary"]["num_frames"] >= 60

        # 编辑剧本并秒级重算
        script = direct_data["script"]
        script["emotions"].append(
            EmotionSpan(start=0.2, end=0.9, emotion=EmotionLabel.PLAYFUL, intensity=0.88).model_dump()
        )
        script["expressions"].append(
            ExpressionEvent(time=0.3, expression="smile.exp3.json", active=True, fade_time=0.25).model_dump()
        )
        put_resp = client.put(f"/api/projects/{pid}/script", json=script)
        assert put_resp.status_code == 200
        assert put_resp.json()["motion_summary"]["expression_event_count"] >= 1

        # 调整风格滑块（含真人随机感 randomness 与新种子）并重算
        new_style = StyleControls(
            preset="natural_speech",
            amplitude=1.35,
            energy=0.9,
            groove=0.8,
            blink_rate=1.2,
            gaze_activity=1.1,
            lipsync_gain=1.05,
            smoothing=0.45,
            randomness=0.85,
            seed=2026,
        )
        style_resp = client.patch(f"/api/projects/{pid}/style", json=new_style.model_dump())
        assert style_resp.status_code == 200
        assert style_resp.json()["motion_summary"]["seed"] == 2026
        assert style_resp.json()["script"]["style"]["randomness"] == 0.85

        # 获取降采样关键参数曲线
        curves_resp = client.get(
            f"/api/projects/{pid}/curves?channels=mouth_open,head_x,body_z,eye_open_left&max_points=80"
        )
        assert curves_resp.status_code == 200
        curves = curves_resp.json()
        assert set(curves["channels"].keys()) == {"mouth_open", "head_x", "body_z", "eye_open_left"}
        assert len(curves["times"]) <= 80
        assert len(curves["channels"]["mouth_open"]) == len(curves["times"])


def test_playback_controls_and_websocket_stream(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path)
    wav_bytes = _make_wav_bytes(1.0)

    with TestClient(app) as client:
        pid = client.post("/api/projects", json={"name": "同步播放测试", "mode": "speech"}).json()["project_id"]
        client.post(f"/api/projects/{pid}/audio", files={"file": ("play.wav", wav_bytes, "audio/wav")})
        job_id = client.post(f"/api/projects/{pid}/analyze").json()["job_id"]
        for _ in range(100):
            if client.get(f"/api/jobs/{job_id}").json()["status"] == "completed":
                break
            time.sleep(0.04)

        with client.websocket_connect("/ws/events") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "hello"
            assert "vts_status" in hello["data"]
            assert "playback_state" in hello["data"]

            ws.send_json({"type": "ping"})
            pong = ws.receive_json()
            assert pong["type"] == "pong"

            # 调整毫秒级 A/V 偏移与区间循环
            settings_resp = client.patch(
                "/api/playback/settings",
                json={
                    "av_offset_ms": -40.0,
                    "is_looping": True,
                    "loop_start": 0.1,
                    "loop_end": 0.7,
                    "countdown_seconds": 0.1,
                },
            )
            assert settings_resp.status_code == 200
            assert settings_resp.json()["av_offset_ms"] == -40.0
            ev_settings = ws.receive_json()
            assert ev_settings["type"] == "playback_state"
            assert ev_settings["data"]["av_offset_ms"] == -40.0

            # Seek 实时预览
            seek_resp = client.post(
                "/api/playback/seek",
                json={"project_id": pid, "time_sec": 0.35, "preview_vts": True},
            )
            assert seek_resp.status_code == 200
            assert abs(seek_resp.json()["current_time"] - 0.35) < 0.01
            ev_seek = ws.receive_json()
            assert ev_seek["type"] == "playback_state"

            # 实时音量调节与静音（同步至 SyncPlaybackEngine 并广播 WebSocket）
            vol_resp = client.post("/api/playback/volume", json={"volume": 0.45})
            assert vol_resp.status_code == 200
            assert vol_resp.json()["volume"] == 0.45
            ev_vol = ws.receive_json()
            assert ev_vol["type"] == "playback_state"
            assert ev_vol["data"]["volume"] == 0.45
            assert client.post("/api/playback/volume", json={"volume": 0.0}).json()["volume"] == 0.0
            ws.receive_json()
            assert client.post("/api/playback/volume", json={"volume": 1.5}).status_code == 422

            # 启动带预备拍倒计时的录制播放
            play_resp = client.post(
                "/api/playback/play",
                json={
                    "project_id": pid,
                    "start_time": 0.1,
                    "recording_mode": True,
                    "countdown_seconds": 0.12,
                },
            )
            assert play_resp.status_code == 200
            assert play_resp.json()["state"] == "countdown"

            # 暂停 -> 恢复 -> 停止
            pause_resp = client.post("/api/playback/pause")
            assert pause_resp.status_code == 200
            assert pause_resp.json()["state"] == "paused"

            resume_resp = client.post("/api/playback/resume")
            assert resume_resp.status_code == 200
            assert resume_resp.json()["state"] == "playing"

            stop_resp = client.post("/api/playback/stop")
            assert stop_resp.status_code == 200
            assert stop_resp.json()["state"] == "stopped"
            assert stop_resp.json()["current_time"] == 0.0


@pytest.mark.asyncio
async def test_vts_test_pulse_disconnected_graceful(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path)
    runtime = app.state.runtime
    res = await runtime.send_test_pulse("blink", duration_sec=0.3)
    assert res.sent_to_vts is False
    assert res.frames_sent >= 12
    await asyncio.sleep(0)


def test_audio_first_zero_script_analyze_message(tmp_path: Path) -> None:
    """验证无手写台本（纯音频优先）分析完成后的精准中文提示文案。"""
    app = _make_test_app(tmp_path)
    wav_bytes = _make_wav_bytes(1.0)

    with TestClient(app) as client:
        pid = client.post(
            "/api/projects",
            json={"name": "纯音频直驱测试", "mode": "speech", "script_text": ""},
        ).json()["project_id"]
        assert client.post(
            f"/api/projects/{pid}/audio",
            files={"file": ("pure.wav", wav_bytes, "audio/wav")},
        ).status_code == 200

        job_id = client.post(
            f"/api/projects/{pid}/analyze",
            json={"mode": "speech", "separate_vocals": False, "script_text": ""},
        ).json()["job_id"]

        final_job = None
        for _ in range(120):
            polled = client.get(f"/api/projects/{pid}/jobs/{job_id}").json()
            if polled["status"] in ("completed", "failed"):
                final_job = polled
                break
            time.sleep(0.05)

        assert final_job is not None
        assert final_job["status"] == "completed", f"纯音频分析失败: {final_job}"
        msg = final_job["message"]
        assert ("纯声学分析完成" in msg) or ("ASR 自动识别" in msg)


def test_config_timeout_range_and_test_llm_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """验证 llm_timeout_sec 默认 120s、放宽至 600s 及 POST /api/config/test-llm 密钥复用与脱敏。"""
    app = _make_test_app(tmp_path)
    with TestClient(app) as client:
        cfg = client.get("/api/config").json()
        assert cfg["llm_timeout_sec"] == 120.0

        # 支持 240s / 600s，超出 600s 返回 422
        assert client.put("/api/config", json={"llm_timeout_sec": 240.0}).json()["llm_timeout_sec"] == 240.0
        assert client.put("/api/config", json={"llm_timeout_sec": 600.0}).status_code == 200
        assert client.put("/api/config", json={"llm_timeout_sec": 601.0}).status_code == 422

        # 未配置 API Key 时给出清晰中文错误
        no_key = client.post("/api/config/test-llm", json={})
        assert no_key.status_code == 200
        assert no_key.json()["ok"] is False
        assert "API Key" in (no_key.json()["error"] or "")

        # 保存密钥后，不传 llm_api_key 自动复用已保存密钥，且响应中绝不泄露明文
        saved_secret = "sk-relay-saved-secret-abcdef1234"
        assert client.put(
            "/api/config",
            json={
                "llm_api_key": saved_secret,
                "llm_base_url": "https://relay.example.com/v1",
                "llm_model": "gpt-6.3-astra",
            },
        ).status_code == 200

        from live2d_director.director import llm_director as llm_mod

        captured: dict[str, object] = {}

        async def fake_test_connection(self, config_override=None):
            eff = config_override or self.config
            captured["api_key"] = eff.api_key
            captured["base_url"] = eff.base_url
            captured["model"] = eff.model
            captured["timeout_sec"] = eff.timeout_sec
            return {
                "ok": True,
                "latency_ms": 182.5,
                "model": eff.model,
                "base_url": eff.base_url,
                "reply_preview": "OK",
                "error": None,
            }

        monkeypatch.setattr(llm_mod.LLMDirector, "test_connection", fake_test_connection, raising=False)

        res = client.post(
            "/api/config/test-llm",
            json={"llm_timeout_sec": 180.0},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["ok"] is True
        assert data["latency_ms"] == 182.5
        assert data["model"] == "gpt-6.3-astra"
        assert data["reply_preview"] == "OK"
        assert saved_secret not in res.text
        assert captured["api_key"] == saved_secret
        assert captured["timeout_sec"] == 180.0

    # 真实调用未 monkeypatch 的 LLMDirector.test_connection（指向不可达本机端口，验证真实链路不抛 500 且返回清晰诊断）
    monkeypatch.undo()
    with TestClient(app) as client:
        real_err = client.post(
            "/api/config/test-llm",
            json={
                "llm_base_url": "http://127.0.0.1:1/v1",
                "llm_model": "gpt-6.3-astra",
                "llm_timeout_sec": 5.0,
            },
        )
        assert real_err.status_code == 200
        err_data = real_err.json()
        assert err_data["ok"] is False
        assert err_data["model"] == "gpt-6.3-astra"
        assert err_data["error"]
        assert saved_secret not in real_err.text


def test_director_instruction_persistence_and_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证 ProjectMeta.director_instruction 持久化并透传给 DirectorService.generate_script_with_metadata。"""
    app = _make_test_app(tmp_path)
    wav_bytes = _make_wav_bytes(1.0)

    with TestClient(app) as client:
        pid = client.post(
            "/api/projects",
            json={"name": "导演提示词测试", "mode": "singing"},
        ).json()["project_id"]
        assert client.post(
            f"/api/projects/{pid}/audio",
            files={"file": ("song.wav", wav_bytes, "audio/wav")},
        ).status_code == 200

        instruction = "高冷御姐少笑，副歌克制侧颜凝视"
        patch_resp = client.patch(
            f"/api/projects/{pid}",
            json={"director_instruction": instruction},
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["director_instruction"] == instruction

        job_id = client.post(f"/api/projects/{pid}/analyze").json()["job_id"]
        for _ in range(120):
            if client.get(f"/api/jobs/{job_id}").json()["status"] == "completed":
                break
            time.sleep(0.04)

        from live2d_director.director.service import DirectorService

        seen_instructions: list[str] = []
        orig_method = DirectorService.generate_script_with_metadata

        async def spy_generate(self, analysis, **kwargs):
            seen_instructions.append(str(kwargs.get("user_instruction", "")))
            return await orig_method(self, analysis, **kwargs)

        monkeypatch.setattr(DirectorService, "generate_script_with_metadata", spy_generate)

        # 不显式传 user_instruction 时，应自动读取已持久化的 project.meta.director_instruction
        resp1 = client.post(f"/api/projects/{pid}/direct", json={"mode": "local"})
        assert resp1.status_code == 200
        assert seen_instructions[-1] == instruction

        # 显式传入新的 user_instruction 时，应更新持久化并透传
        new_instruction = "元气俏皮灵动，多轻快点拍"
        resp2 = client.post(
            f"/api/projects/{pid}/direct",
            json={"mode": "local", "user_instruction": new_instruction},
        )
        assert resp2.status_code == 200
        assert seen_instructions[-1] == new_instruction
        assert client.get(f"/api/projects/{pid}").json()["meta"]["director_instruction"] == new_instruction


@pytest.mark.asyncio
async def test_vts_calibration_persistence_hot_update_preview_and_reset(tmp_path: Path) -> None:
    """端到端验证模型校准持久化、Visual Center 热更新推流、单参数边界预览与一键重置。"""
    app = _make_test_app(tmp_path)
    runtime = app.state.runtime

    # 未连接 VTS 时也可读取并编辑默认校准档案
    default_state = runtime.get_vts_calibration()
    assert default_state.model_id == "default"
    param_ids = {p.param_id for p in default_state.parameters}
    assert {"MouthOpen", "MouthSmile", "EyeOpenLeft", "EyeOpenRight", "FaceAngleX", "SimBodyAngleX"} <= param_ids

    async with MockVTSServer(host="127.0.0.1", port=0) as mock_vts:
        status = await runtime.connect_vts(ws_url=mock_vts.url)
        assert status.connected is True

        connected_state = runtime.get_vts_calibration()
        assert connected_state.connected is True
        assert connected_state.model_id == "mock-model-001"

        # 更新视觉中心与 EyeOpenLeft / MouthOpen 范围覆写，验证持久化 + 即时热更新推流 VTS
        mock_vts.injected_frames.clear()
        new_cal = connected_state.calibration.model_copy(
            update={
                "visual_center": connected_state.calibration.visual_center.model_copy(
                    update={
                        "gaze_x": 0.25,
                        "gaze_y": -0.15,
                        "head_x": 4.0,
                        "link_head_to_gaze": True,
                    }
                ),
                "overrides": {
                    "MouthOpen": ParameterRangeOverride(
                        param_id="MouthOpen",
                        enabled=True,
                        out_min=0.05,
                        out_max=0.78,
                        offset=0.0,
                    ),
                    "EyeOpenLeft": ParameterRangeOverride(
                        param_id="EyeOpenLeft",
                        enabled=True,
                        out_min=0.0,
                        out_max=0.82,
                        offset=0.0,
                    ),
                },
            }
        )
        updated = await runtime.update_vts_calibration(new_cal)
        assert updated.calibration.visual_center.gaze_x == 0.25
        assert "MouthOpen" in updated.calibration.overrides
        assert (tmp_path / "data" / "vts_calibration.json").is_file()
        # 应已立刻向 VTS 推送一帧预览
        assert len(mock_vts.injected_frames) >= 1
        last_vals = mock_vts.injected_frames[-1].values
        assert abs(last_vals["EyeLeftX"] - 0.25) < 0.05
        assert abs(last_vals["FaceAngleX"] - (4.0 + 0.25 * 9.0)) < 0.2
        assert abs(last_vals["EyeOpenLeft"] - 0.82) < 0.05

        # 单参数边界预览：把 MouthOpen 临时张到 0.78 注入 VTS
        prev_resp = await runtime.preview_vts_calibration_param("MouthOpen", 0.78)
        assert prev_resp.sent_to_vts is True
        assert abs(mock_vts.injected_frames[-1].values["MouthOpen"] - 0.78) < 0.01

        # 左右眼联动边界预览：单帧同时写入 EyeOpenLeft 与 EyeOpenRight
        # 且保存校准时 apply_neutral_preview=False 不覆盖边界姿态
        prev_count_before = len(mock_vts.injected_frames)
        await runtime.update_vts_calibration(new_cal, apply_neutral_preview=False)
        assert len(mock_vts.injected_frames) == prev_count_before

        dual_eye_resp = await runtime.preview_vts_calibration_param(
            "EyeOpenLeft", 0.35, extra_values={"EyeOpenRight": 0.35}
        )
        assert dual_eye_resp.sent_to_vts is True
        assert dual_eye_resp.applied_values == {"EyeOpenLeft": 0.35, "EyeOpenRight": 0.35}
        dual_vals = mock_vts.injected_frames[-1].values
        assert abs(dual_vals["EyeOpenLeft"] - 0.35) < 0.01
        assert abs(dual_vals["EyeOpenRight"] - 0.35) < 0.01

        # 一键重置校准并同步刷新 VTS 回正
        reset_state = await runtime.reset_vts_calibration()
        assert reset_state.calibration.visual_center.gaze_x == 0.0
        assert reset_state.calibration.overrides == {}
        assert abs(mock_vts.injected_frames[-1].values["EyeLeftX"]) < 0.02

        await runtime.disconnect_vts()


def test_vts_calibration_http_routes(tmp_path: Path) -> None:
    """验证 /api/vts/calibration REST 路由 GET/PUT/preview/reset 正常响应。"""
    app = _make_test_app(tmp_path)
    with TestClient(app) as client:
        r_get = client.get("/api/vts/calibration")
        assert r_get.status_code == 200
        body = r_get.json()
        assert body["model_id"] == "default"
        assert len(body["parameters"]) >= 12

        cal = body["calibration"]
        cal["visual_center"]["gaze_x"] = -0.2
        cal["overrides"]["MouthOpen"] = {
            "param_id": "MouthOpen",
            "enabled": True,
            "out_min": 0.0,
            "out_max": 0.75,
            "offset": 0.0,
        }
        r_put = client.put("/api/vts/calibration", json=cal)
        assert r_put.status_code == 200
        assert r_put.json()["calibration"]["visual_center"]["gaze_x"] == -0.2

        r_prev = client.post(
            "/api/vts/calibration/preview",
            json={"param_id": "MouthOpen", "value": 0.75},
        )
        assert r_prev.status_code == 200
        assert r_prev.json()["param_id"] == "MouthOpen"
        assert r_prev.json()["sent_to_vts"] is False

        r_reset = client.post("/api/vts/calibration/reset")
        assert r_reset.status_code == 200
        assert r_reset.json()["calibration"]["visual_center"]["gaze_x"] == 0.0
        assert r_reset.json()["calibration"]["overrides"] == {}


def test_random_project_seed_custom_presets_and_config_bundle(tmp_path: Path) -> None:
    """验证新建项目自动随机种子、自定义全局预设 CRUD 与整体配置包导出/导入（绝不泄露密钥）。"""
    app = _make_test_app(tmp_path)
    with TestClient(app) as client:
        # 1. 新建项目自动生成随机 default_seed（非硬编码 42）
        p1 = client.post("/api/projects", json={"name": "随机种子工程A", "mode": "singing"}).json()
        p2 = client.post("/api/projects", json={"name": "随机种子工程B", "mode": "singing"}).json()
        assert isinstance(p1["default_seed"], int) and 100000 <= p1["default_seed"] <= 999999
        assert isinstance(p2["default_seed"], int) and 100000 <= p2["default_seed"] <= 999999
        assert p1["default_seed"] != 42

        # 2. 保存自定义全局预设并验证出现在 /api/presets
        custom_resp = client.post(
            "/api/presets/custom",
            json={
                "name": "我的高甜翻唱专属",
                "description": "个人定制高甜口型与灵动眨眼",
                "recommended_mode": "singing",
                "base_preset": "user_tuned_singing",
                "style": {
                    "preset": "user_tuned_singing",
                    "amplitude": 1.05,
                    "energy": 0.9,
                    "groove": 0.85,
                    "blink_rate": 1.25,
                    "gaze_activity": 1.0,
                    "lipsync_gain": 1.4,
                    "smoothing": 0.5,
                    "randomness": 0.72,
                    "seed": 123456,
                },
                "director_instruction": "温柔微笑，减少大幅度甩头",
            },
        )
        assert custom_resp.status_code == 201
        custom_id = custom_resp.json()["id"]
        assert custom_resp.json()["is_custom"] is True

        all_presets = client.get("/api/presets").json()
        assert any(p["id"] == custom_id and p["is_custom"] is True for p in all_presets)

        # 3. 写入敏感 API Key + 模型校准（含保护锁）后导出配置包：绝不泄露明文密钥
        secret_key = "sk-bundle-never-export-99887766"
        assert client.put(
            "/api/config",
            json={"llm_api_key": secret_key, "llm_model": "gpt-6.3-astra", "llm_timeout_sec": 180.0},
        ).status_code == 200
        cal = client.get("/api/vts/calibration").json()["calibration"]
        cal["protected_expressions"] = ["jacket.exp3.json"]
        cal["protected_hotkeys"] = ["hk_coat"]
        assert client.put("/api/vts/calibration", json=cal).status_code == 200

        export_resp = client.get("/api/config/export-bundle")
        assert export_resp.status_code == 200
        assert secret_key not in export_resp.text
        bundle = export_resp.json()
        assert bundle["app_config"]["llm_model"] == "gpt-6.3-astra"
        assert "llm_api_key" not in bundle["app_config"]
        assert "default" in bundle["vts_calibrations"]
        assert bundle["vts_calibrations"]["default"]["protected_expressions"] == ["jacket.exp3.json"]
        assert len(bundle["custom_presets"]) == 1

        # 4. 删除自定义预设后重新导入配置包，应完整恢复且保留本机 API Key
        assert client.delete(f"/api/presets/custom/{custom_id}").status_code == 200
        assert not any(p["id"] == custom_id for p in client.get("/api/presets").json())

        imp_resp = client.post("/api/config/import-bundle", json=bundle)
        assert imp_resp.status_code == 200
        imp = imp_resp.json()
        assert imp["imported_calibrations"] >= 1
        assert imp["imported_presets"] == 1
        assert any(p["id"] == custom_id for p in imp["presets"])
        assert client.get("/api/config").json()["llm_api_key_configured"] is True


@pytest.mark.asyncio
async def test_vts_expression_missing_651_protection_and_locked_skip(tmp_path: Path) -> None:
    """验证不存在的表情不触发 VTS error 651、展示名自动解析、保护锁在播放循环中安全跳过。"""
    app = _make_test_app(tmp_path)
    runtime = app.state.runtime

    async with MockVTSServer(host="127.0.0.1", port=0) as mock_vts:
        status = await runtime.connect_vts(ws_url=mock_vts.url)
        assert status.connected is True
        caps = runtime.get_vts_capabilities()
        first_expr = caps.expressions[0]

        # 1. 不存在的表情直接拦截返回 False，不向 VTS 盲发导致 error 651
        before_acts = len(mock_vts.expression_activations)
        assert await runtime.trigger_expression("non_existent_face.exp3.json", active=True) is False
        assert len(mock_vts.expression_activations) == before_acts

        # 2. 展示名或省略后缀可自动解析为真实 file
        stem = first_expr.file.replace(".exp3.json", "")
        assert await runtime.trigger_expression(stem, active=True) is True
        assert mock_vts.expression_activations[-1]["expressionFile"] == first_expr.file

        # 3. 锁定该表情为换装/常驻保护后，播放循环自动触发应安全跳过
        cal = runtime.get_vts_calibration().calibration
        await runtime.update_vts_calibration(
            cal.model_copy(update={"protected_expressions": [first_expr.file]})
        )
        acts_before_lock = len(mock_vts.expression_activations)
        assert await runtime.trigger_expression(first_expr.file, active=False, from_playback=True) is False
        assert len(mock_vts.expression_activations) == acts_before_lock

        await runtime.disconnect_vts()


@pytest.mark.asyncio
async def test_model_calibration_presets_crud_apply_and_bundle_roundtrip(tmp_path: Path) -> None:
    """验证基于 Live2D 模型名的适配预设 CRUD、同名覆盖、优先排序、apply 热刷新 VTS 与配置包导入导出。"""
    app = _make_test_app(tmp_path)
    runtime = app.state.runtime

    async with MockVTSServer(host="127.0.0.1", port=0, model_name="HiYori Pro") as mock_vts:
        status = await runtime.connect_vts(ws_url=mock_vts.url)
        assert status.connected is True

        # 1. 保存另一模型的预设 + 当前模型（HiYori Pro）的预设
        other_preset = runtime.save_vts_calibration_preset(
            SaveCalibrationPresetRequest(
                name="其他模型预设",
                model_name="OtherAvatar",
            )
        )
        assert other_preset.model_name == "OtherAvatar"

        cal_state = runtime.get_vts_calibration()
        tuned_cal = cal_state.calibration.model_copy(
            update={
                "visual_center": cal_state.calibration.visual_center.model_copy(
                    update={"gaze_x": 0.3, "gaze_y": 0.1, "head_x": 5.0, "link_head_to_gaze": True}
                ),
                "protected_expressions": ["coat.exp3.json"],
            }
        )

        hiyori_preset = runtime.save_vts_calibration_preset(
            SaveCalibrationPresetRequest(
                name="HiYori Pro · 唱歌机位",
                model_name="HiYori Pro",
                calibration=tuned_cal,
            )
        )
        # 同 (model_name, name) 再次保存应覆盖更新而非重复新增
        hiyori_preset_v2 = runtime.save_vts_calibration_preset(
            SaveCalibrationPresetRequest(
                name="HiYori Pro · 唱歌机位",
                model_name="HiYori Pro",
                calibration=tuned_cal,
            )
        )
        assert hiyori_preset_v2.id == hiyori_preset.id

        # 2. 列表应把匹配当前模型名 HiYori Pro 的预设排在首位
        listed = runtime.list_vts_calibration_presets()
        assert listed.current_model_name == "HiYori Pro"
        assert len(listed.presets) == 2
        assert listed.presets[0].id == hiyori_preset.id

        # 3. 先重置当前校准，再 apply 该模型预设，验证立即热更新 VTS 并推送预览帧
        await runtime.reset_vts_calibration()
        mock_vts.injected_frames.clear()
        applied = await runtime.apply_vts_calibration_preset(hiyori_preset.id)
        assert applied.calibration.visual_center.gaze_x == 0.3
        assert applied.calibration.protected_expressions == ["coat.exp3.json"]
        assert len(mock_vts.injected_frames) >= 1
        assert abs(mock_vts.injected_frames[-1].values["EyeLeftX"] - 0.3) < 0.05

        # 4. 导出 ConfigBundle 包含 model_calibration_presets；删除后导入可完整恢复
        bundle = runtime.export_config_bundle()
        assert len(bundle.model_calibration_presets) == 2
        assert runtime.delete_vts_calibration_preset(hiyori_preset.id) is True
        assert len(runtime.list_vts_calibration_presets().presets) == 1

        imp = await runtime.import_config_bundle(bundle)
        assert imp.imported_calibration_presets == 2
        assert len(runtime.list_vts_calibration_presets().presets) == 2

        await runtime.disconnect_vts()


def test_model_calibration_presets_http_routes(tmp_path: Path) -> None:
    """验证 /api/vts/calibration/presets HTTP 路由 CRUD 与 404 处理。"""
    app = _make_test_app(tmp_path)
    with TestClient(app) as client:
        r_list = client.get("/api/vts/calibration/presets")
        assert r_list.status_code == 200
        assert r_list.json()["presets"] == []

        r_create = client.post(
            "/api/vts/calibration/presets",
            json={"name": "星奈 · 杂谈机位", "model_name": "星奈"},
        )
        assert r_create.status_code == 201
        preset_id = r_create.json()["id"]

        r_apply = client.post(f"/api/vts/calibration/presets/{preset_id}/apply")
        assert r_apply.status_code == 200

        assert client.post("/api/vts/calibration/presets/not_exist/apply").status_code == 404
        assert client.delete(f"/api/vts/calibration/presets/{preset_id}").status_code == 200
        assert client.delete(f"/api/vts/calibration/presets/{preset_id}").status_code == 404


@pytest.mark.asyncio
async def test_playback_state_seq_monotonic_and_pause_anti_rollback(tmp_path: Path) -> None:
    """验证 state_seq 单调递增、pause 彻底终止后台循环且绝不被旧循环广播回滚为 playing。"""
    app = _make_test_app(tmp_path)
    runtime = app.state.runtime
    wav_bytes = _make_wav_bytes(2.0)

    meta = runtime.store.create_project(name="暂停防回滚测试", mode="speech")
    runtime.store.save_audio(meta.project_id, "demo.wav", wav_bytes)
    job = await runtime.start_analyze_job(meta.project_id)
    for _ in range(120):
        cur = runtime.get_job(job.job_id)
        if cur is not None and cur.status.value == "completed":
            break
        await asyncio.sleep(0.03)

    from live2d_director.api.models import PlaybackPlayRequest

    # 记录所有通过 EventHub 广播出去的 playback_state 事件
    broadcasted: list[dict[str, object]] = []
    orig_broadcast = runtime.hub.broadcast

    async def spy_broadcast(event_type: str, data: dict[str, object]) -> None:
        if event_type == "playback_state":
            broadcasted.append(dict(data))
        await orig_broadcast(event_type, data)

    runtime.hub.broadcast = spy_broadcast  # type: ignore[method-assign]

    st_play = await runtime.play(PlaybackPlayRequest(project_id=meta.project_id, start_time=0.0))
    assert st_play.state == "playing"
    assert st_play.state_seq >= 1
    await asyncio.sleep(0.08)

    # 触发 pause：验证后台任务彻底终止、state_seq 严格递增、后续等待 120ms 内绝无 playing 回滚广播
    st_pause = await runtime.pause_playback()
    assert st_pause.state == "paused"
    assert st_pause.state_seq > st_play.state_seq
    assert runtime._playback_task is None
    pause_seq = st_pause.state_seq

    await asyncio.sleep(0.12)
    assert runtime.get_playback_state().state == "paused"
    after_pause_events = [ev for ev in broadcasted if int(ev.get("state_seq", 0)) > pause_seq]
    assert after_pause_events == []

    # 所有已广播事件的 state_seq 必须严格单调递增
    seqs = [int(ev["state_seq"]) for ev in broadcasted]
    assert seqs == sorted(seqs)
    assert len(set(seqs)) == len(seqs)

    # 再次在已暂停状态下幂等调用 pause，仍保持 paused 且 seq 递增
    st_pause2 = await runtime.pause_playback()
    assert st_pause2.state == "paused"
    assert st_pause2.state_seq > pause_seq

    await runtime.stop_playback()


@pytest.mark.asyncio
async def test_restart_persists_model_calibration_and_recording_mode(tmp_path: Path) -> None:
    """回归验证重启后端后：模型专属校准在 connect_vts 时正确加载进 mapper 并首帧推流，且 recording_mode 恢复。"""
    from live2d_director.api.models import PlaybackSettingsRequest

    settings = AppSettings(
        data_dir=tmp_path / "data",
        vts_token_path=tmp_path / "data" / "vts_token.json",
    )
    settings.ensure_directories()

    model_id = "avatar-restart-99"
    async with MockVTSServer(
        host="127.0.0.1",
        port=0,
        model_id=model_id,
        model_name="RestartModel",
    ) as mock_vts:
        # 1. 第一个 Runtime 实例：连接 VTS，保存该模型的非默认校准与录制倒计时模式
        runtime1 = DirectorRuntime(settings=settings, use_asr=False)
        st1 = await runtime1.connect_vts(ws_url=mock_vts.url)
        assert st1.connected is True

        cal1 = runtime1.get_vts_calibration().calibration
        assert cal1.model_id == model_id
        tuned_cal = cal1.model_copy(
            update={
                "visual_center": cal1.visual_center.model_copy(
                    update={"gaze_x": 0.14, "gaze_y": -0.22}
                ),
                "overrides": {
                    "MouthOpen": ParameterRangeOverride(
                        param_id="MouthOpen",
                        enabled=True,
                        out_min=0.04,
                        out_max=0.72,
                    )
                },
            }
        )
        await runtime1.update_vts_calibration(tuned_cal)

        pb_updated = await runtime1.update_playback_settings(
            PlaybackSettingsRequest(recording_mode=True, countdown_seconds=4.0)
        )
        assert pb_updated.recording_mode is True
        assert pb_updated.countdown_seconds == pytest.approx(4.0)

        await runtime1.disconnect_vts()

        # 2. 模拟后端重启：用同一 data_dir 构造全新 DirectorRuntime
        runtime2 = DirectorRuntime(settings=settings, use_asr=False)
        restored_pb = runtime2.get_playback_state()
        assert restored_pb.recording_mode is True
        assert restored_pb.countdown_seconds == pytest.approx(4.0)

        # 3. 重连同一 VTS 模型：mapper 必须直接加载该 model_id 的持久化校准（绝不落回 default），并立即推流首帧生效
        mock_vts.injected_frames.clear()
        st2 = await runtime2.connect_vts(ws_url=mock_vts.url)
        assert st2.connected is True
        assert runtime2._vts_mapper is not None
        active_cal = runtime2._vts_mapper.calibration
        assert active_cal.model_id == model_id
        assert active_cal.visual_center.gaze_x == pytest.approx(0.14)
        assert active_cal.visual_center.gaze_y == pytest.approx(-0.22)
        assert "MouthOpen" in active_cal.overrides
        assert active_cal.overrides["MouthOpen"].out_min == pytest.approx(0.04)
        assert active_cal.overrides["MouthOpen"].out_max == pytest.approx(0.72)

        assert len(mock_vts.injected_frames) >= 1
        last_vals = mock_vts.injected_frames[-1].values
        assert abs(last_vals["EyeLeftY"] - (-0.22)) < 0.05
        assert abs(last_vals["MouthOpen"] - 0.04) < 0.02

        await runtime2.disconnect_vts()


async def _prepare_analyzed_project(runtime: DirectorRuntime, name: str = "表达式测试") -> str:
    """辅助函数：创建工程、上传音频并等待离线分析+基线编排完成。"""
    meta = runtime.store.create_project(name=name, mode="singing")
    runtime.store.save_audio(meta.project_id, "demo.wav", _make_wav_bytes(1.4))
    job = await runtime.start_analyze_job(meta.project_id)
    for _ in range(120):
        cur = runtime.get_job(job.job_id)
        if cur is not None and cur.status.value == "completed":
            return meta.project_id
        await asyncio.sleep(0.03)
    raise AssertionError("分析任务未在超时时间内完成")


@pytest.mark.asyncio
async def test_expression_hotkey_fast_path_skips_motion_recompute_and_syncs_track(
    tmp_path: Path,
) -> None:
    """验证仅增删改表情/热键时走零重算快路径，保留帧数据并精确同步磁盘与内存 motion_track。"""
    app = _make_test_app(tmp_path)
    runtime = app.state.runtime
    pid = await _prepare_analyzed_project(runtime, "表情快路径测试")

    orig_track = runtime.store.load_motion_track(pid)
    orig_script = runtime.store.load_script(pid)
    assert orig_track is not None and orig_script is not None
    orig_frame_count = len(orig_track.frames)
    assert orig_frame_count > 0

    # 模拟当前播放器已加载该工程轨迹
    runtime._playback = runtime._playback.model_copy(update={"project_id": pid})
    runtime._playback_track = orig_track

    synth_calls = 0
    real_synth = runtime._synthesize_motion

    def spy_synth(analysis, script):
        nonlocal synth_calls
        synth_calls += 1
        return real_synth(analysis, script)

    runtime._synthesize_motion = spy_synth  # type: ignore[method-assign]

    # 1. 仅新增 2 条表情 + 1 条热键 -> 必须走快路径（不重算物理帧）
    new_exprs = [
        ExpressionEvent(id="exp_a", time=0.2, expression="smile.exp3.json", active=True),
        ExpressionEvent(id="exp_b", time=0.8, expression="blush.exp3.json", active=True),
    ]
    new_hks = [HotkeyEvent(id="hk_a", time=0.5, hotkey_id="hk_wave", label="挥手")]
    edited = orig_script.model_copy(update={"expressions": new_exprs, "hotkeys": new_hks})
    res1 = await runtime.update_script_and_recompute(pid, edited)
    assert synth_calls == 0
    assert len(res1.script.expressions) == 2
    assert len(res1.script.hotkeys) == 1

    disk_track = runtime.store.load_motion_track(pid)
    assert disk_track is not None
    assert len(disk_track.frames) == orig_frame_count
    assert [e.id for e in disk_track.expression_events] == ["exp_a", "exp_b"]
    assert [h.id for h in disk_track.hotkey_events] == ["hk_a"]
    assert runtime._playback_track is not None
    assert [e.id for e in runtime._playback_track.expression_events] == ["exp_a", "exp_b"]

    # 2. 删除 1 条表情 -> 仍走快路径，且精确同步
    edited2 = res1.script.model_copy(update={"expressions": [new_exprs[0]]})
    await runtime.update_script_and_recompute(pid, edited2)
    assert synth_calls == 0
    disk_track2 = runtime.store.load_motion_track(pid)
    assert disk_track2 is not None
    assert [e.id for e in disk_track2.expression_events] == ["exp_a"]

    # 3. 修改 style.energy -> 必须触发真实 60fps 重算
    edited3 = edited2.model_copy(
        update={"style": edited2.style.model_copy(update={"energy": 1.25})}
    )
    await runtime.update_script_and_recompute(pid, edited3)
    assert synth_calls == 1


@pytest.mark.asyncio
async def test_concurrent_script_and_style_updates_preserve_expressions_and_hotkeys(
    tmp_path: Path,
) -> None:
    """验证并发执行表情/热键保存与风格滑块更新时，每工程串行锁确保零丢失、零错位。"""
    app = _make_test_app(tmp_path)
    runtime = app.state.runtime
    pid = await _prepare_analyzed_project(runtime, "并发锁防丢失测试")

    base_script = runtime.store.load_script(pid)
    assert base_script is not None

    # 注入微小延迟以放大并发竞争，验证每工程锁严格串行化
    real_synth = runtime._synthesize_motion

    def slow_synth(analysis, script):
        time.sleep(0.05)
        return real_synth(analysis, script)

    runtime._synthesize_motion = slow_synth  # type: ignore[method-assign]

    target_exprs = [
        ExpressionEvent(id="exp_keep_1", time=0.15, expression="smile.exp3.json", active=True),
        ExpressionEvent(id="exp_keep_2", time=0.75, expression="blush.exp3.json", active=True),
    ]
    target_hks = [HotkeyEvent(id="hk_keep_1", time=0.45, hotkey_id="hk_wave", label="挥手")]

    script_with_keys = base_script.model_copy(
        update={"expressions": target_exprs, "hotkeys": target_hks}
    )
    style_next = base_script.style.model_copy(update={"energy": 1.15, "amplitude": 1.3})

    # 先发起包含新表情/热键的保存，再并发紧跟风格更新：串行锁下风格更新必读到新表情并完整保留
    t1 = asyncio.create_task(runtime.update_script_and_recompute(pid, script_with_keys))
    await asyncio.sleep(0.005)
    t2 = asyncio.create_task(runtime.update_style_and_recompute(pid, style_next))
    await asyncio.gather(t1, t2)

    final_script = runtime.store.load_script(pid)
    final_track = runtime.store.load_motion_track(pid)
    assert final_script is not None and final_track is not None
    assert final_script.style.energy == pytest.approx(1.15)
    assert [e.id for e in final_script.expressions] == ["exp_keep_1", "exp_keep_2"]
    assert [h.id for h in final_script.hotkeys] == ["hk_keep_1"]
    assert [e.id for e in final_track.expression_events] == ["exp_keep_1", "exp_keep_2"]
    assert [h.id for h in final_track.hotkey_events] == ["hk_keep_1"]


@pytest.mark.asyncio
async def test_stale_motion_track_expressions_self_heal_on_load_and_play(tmp_path: Path) -> None:
    """验证 script.json 与 motion_track.json 表情/热键脱节时，加载工程与启动播放均可自动自愈。"""
    from live2d_director.api.models import PlaybackPlayRequest

    app = _make_test_app(tmp_path)
    runtime = app.state.runtime
    pid = await _prepare_analyzed_project(runtime, "脱节自愈测试")

    script = runtime.store.load_script(pid)
    track = runtime.store.load_motion_track(pid)
    assert script is not None and track is not None

    truth_expr = ExpressionEvent(id="exp_truth", time=0.3, expression="smile.exp3.json", active=True)
    stale_expr = ExpressionEvent(id="exp_stale", time=0.6, expression="祈祷.exp3.json", active=True)
    truth_hk = HotkeyEvent(id="hk_truth", time=0.9, hotkey_id="hk_wave", label="挥手")

    # 制造磁盘脱节：script 只有 1 条真实表情 + 1 条热键，而 motion_track 多出旧的「祈祷.exp3.json」且缺热键
    runtime.store.save_script(
        pid, script.model_copy(update={"expressions": [truth_expr], "hotkeys": [truth_hk]})
    )
    runtime.store.save_motion_track(
        pid, track.model_copy(update={"expression_events": [truth_expr, stale_expr], "hotkey_events": []})
    )

    # 1. get_project_state 加载时自动自愈
    state = runtime.get_project_state(pid)
    assert state is not None
    healed_disk = runtime.store.load_motion_track(pid)
    assert healed_disk is not None
    assert [e.id for e in healed_disk.expression_events] == ["exp_truth"]
    assert [h.id for h in healed_disk.hotkey_events] == ["hk_truth"]

    # 2. 再次制造脱节并调用 play()，验证播放加载前也会自动自愈
    runtime.store.save_motion_track(
        pid, track.model_copy(update={"expression_events": [stale_expr], "hotkey_events": []})
    )
    await runtime.play(PlaybackPlayRequest(project_id=pid, start_time=0.0))
    assert runtime._playback_track is not None
    assert [e.id for e in runtime._playback_track.expression_events] == ["exp_truth"]
    assert [h.id for h in runtime._playback_track.hotkey_events] == ["hk_truth"]
    await runtime.stop_playback()


@pytest.mark.asyncio
async def test_startup_auto_connect_vts_when_token_exists_and_silent_when_offline(
    tmp_path: Path,
) -> None:
    """验证启动自动重连 VTS：存在 token 且 VTS 在线时自动连接恢复校准；VTS 未开时静默跳过且无红字报错。"""
    token_path = tmp_path / "data" / "vts_token.json"
    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_path.write_text('{"token": "cached-token"}', encoding="utf-8")

    # 场景 A：VTS 在线 -> 自动重连并加载模型能力与已保存校准
    async with MockVTSServer(
        host="127.0.0.1",
        port=0,
        model_id="auto-conn-model",
        model_name="AutoRabbit",
    ) as mock_vts:
        settings_online = AppSettings(
            data_dir=tmp_path / "data",
            vts_token_path=token_path,
            vts_ws_url=mock_vts.url,
        )
        settings_online.ensure_directories()
        rt_seed = DirectorRuntime(settings=settings_online, use_asr=False)
        base_cal = rt_seed.store.get_calibration("auto-conn-model")
        rt_seed.store.save_calibration(
            base_cal.model_copy(
                update={
                    "visual_center": base_cal.visual_center.model_copy(update={"gaze_x": -0.18})
                }
            )
        )

        rt_online = DirectorRuntime(settings=settings_online, use_asr=False)
        connected = await rt_online.auto_connect_vts_if_token_exists(timeout_sec=3.0)
        assert connected is True
        assert rt_online.get_vts_status().connected is True
        assert rt_online._vts_mapper is not None
        assert rt_online._vts_mapper.calibration.model_id == "auto-conn-model"
        assert rt_online._vts_mapper.calibration.visual_center.gaze_x == pytest.approx(-0.18)
        await rt_online.disconnect_vts()

    # 场景 B：VTS 未开（不可达端口）-> 静默返回 False，不抛错且不遗留 last_error
    settings_offline = AppSettings(
        data_dir=tmp_path / "data_off",
        vts_token_path=token_path,
        vts_ws_url="ws://127.0.0.1:19876",
    )
    settings_offline.ensure_directories()
    rt_offline = DirectorRuntime(settings=settings_offline, use_asr=False)
    connected_off = await rt_offline.auto_connect_vts_if_token_exists(timeout_sec=1.5)
    assert connected_off is False
    assert rt_offline.get_vts_status().connected is False
    assert rt_offline.get_vts_status().last_error is None


def test_health_hardware_profile_pure_cpu_none_gpu_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """回归验证纯 CPU 机器返回 gpu_name=None, gpu_vram_gb=None 时 /api/health 正确透传真实档位与内存。"""
    import live2d_director.audio.hardware as hw_mod

    cpu_strong_profile = hw_mod.build_hardware_profile(
        has_cuda=False,
        gpu_name=None,
        gpu_vram_gb=None,
        cpu_cores=8,
        ram_gb=16.0,
        asr_available=True,
        demucs_available=True,
        sounddevice_available=False,
    )
    monkeypatch.setattr(hw_mod, "detect_hardware_profile", lambda **_: cpu_strong_profile)

    app_strong = _make_test_app(tmp_path / "strong")
    with TestClient(app_strong) as client:
        hw = client.get("/api/health").json()["hardware"]
        assert hw["tier"] == "cpu_strong"
        assert hw["has_cuda"] is False
        assert hw["gpu_name"] == ""
        assert hw["gpu_vram_gb"] == pytest.approx(0.0)
        assert hw["cpu_cores"] == 8
        assert hw["ram_gb"] == pytest.approx(16.0)
        assert hw["recommended_whisper_device"] == "cpu"

    cpu_lite_profile = hw_mod.build_hardware_profile(
        has_cuda=False,
        gpu_name=None,
        gpu_vram_gb=None,
        cpu_cores=4,
        ram_gb=8.0,
        asr_available=False,
        demucs_available=False,
        sounddevice_available=False,
    )
    monkeypatch.setattr(hw_mod, "detect_hardware_profile", lambda **_: cpu_lite_profile)

    app_lite = _make_test_app(tmp_path / "lite")
    with TestClient(app_lite) as client:
        hw = client.get("/api/health").json()["hardware"]
        assert hw["tier"] == "cpu_lite"
        assert hw["has_cuda"] is False
        assert hw["gpu_name"] == ""
        assert hw["gpu_vram_gb"] == pytest.approx(0.0)
        assert hw["cpu_cores"] == 4
        assert hw["ram_gb"] == pytest.approx(8.0)
        assert hw["recommended_separator_backend"] == "spectral_center"


@pytest.mark.asyncio
async def test_seek_and_mid_play_reconcile_vts_expressions_and_respect_protected(
    tmp_path: Path,
) -> None:
    """回归验证时间轴拖动 seek / 中间起播 / 循环回跳均按差集精准回溯 VTS 表情且不碰受保护换装、不狂闪历史热键。"""
    from live2d_director.api.models import PlaybackPlayRequest, PlaybackSeekRequest

    app = _make_test_app(tmp_path)
    runtime = app.state.runtime
    pid = await _prepare_analyzed_project(runtime, "表情回溯同步测试")

    async with MockVTSServer(host="127.0.0.1", port=0) as mock_vts:
        st = await runtime.connect_vts(ws_url=mock_vts.url)
        assert st.connected is True

        # MockVTSServer 默认有 smile.exp3.json / blush.exp3.json / sad.exp3.json
        # 将 sad.exp3.json 设为受保护常驻/换装表情并手动预先激活，验证拖动时间轴绝不关闭它
        cal = runtime.get_vts_calibration().calibration
        await runtime.update_vts_calibration(
            cal.model_copy(update={"protected_expressions": ["sad.exp3.json"]})
        )
        assert await runtime.trigger_expression("sad.exp3.json", active=True) is True

        # 构造时间线：
        # 0.20s 开启 smile，0.55s 关闭 smile；0.60s 开启 blush，1.10s 关闭 blush；0.30s 有历史热键 hk_wave
        script = runtime.store.load_script(pid)
        assert script is not None
        timeline_script = script.model_copy(
            update={
                "expressions": [
                    ExpressionEvent(id="exp_a_on", time=0.20, expression="smile.exp3.json", active=True),
                    ExpressionEvent(id="exp_a_off", time=0.55, expression="smile.exp3.json", active=False),
                    ExpressionEvent(id="exp_b_on", time=0.60, expression="blush.exp3.json", active=True),
                    ExpressionEvent(id="exp_b_off", time=1.10, expression="blush.exp3.json", active=False),
                ],
                "hotkeys": [
                    HotkeyEvent(id="hk_early", time=0.30, hotkey_id="hk_wave", label="挥手"),
                ],
            }
        )
        await runtime.update_script_and_recompute(pid, timeline_script)

        # 1. seek 到 0.40s（表情 A 开启后、关闭前）-> 自动激活 smile
        mock_vts.expression_activations.clear()
        await runtime.seek(PlaybackSeekRequest(project_id=pid, time_sec=0.40, preview_vts=True))
        assert [
            (a["expressionFile"], a["active"]) for a in mock_vts.expression_activations
        ] == [("smile.exp3.json", True)]

        # 同一区间内再次拖动到 0.45s -> smile 已处于激活态，零冗余 RPC
        mock_vts.expression_activations.clear()
        await runtime.seek(PlaybackSeekRequest(project_id=pid, time_sec=0.45, preview_vts=True))
        assert mock_vts.expression_activations == []

        # 2. 继续 seek 到 0.80s（表情 B 激活区间）-> 自动关闭 smile 并激活 blush
        mock_vts.expression_activations.clear()
        await runtime.seek(PlaybackSeekRequest(project_id=pid, time_sec=0.80, preview_vts=True))
        assert [
            (a["expressionFile"], a["active"]) for a in mock_vts.expression_activations
        ] == [("smile.exp3.json", False), ("blush.exp3.json", True)]

        # 3. 拖回 0.0s（所有表情之前）-> 自动关闭 blush，且绝不关闭受保护的 sad.exp3.json
        mock_vts.expression_activations.clear()
        await runtime.seek(PlaybackSeekRequest(project_id=pid, time_sec=0.0, preview_vts=True))
        assert [
            (a["expressionFile"], a["active"]) for a in mock_vts.expression_activations
        ] == [("blush.exp3.json", False)]
        assert "sad.exp3.json" in runtime._active_expressions

        # 4. 从中间时刻 0.75s 直接起播 -> 直接激活 blush，不重放已关闭的 smile 与 0.30s 历史热键
        mock_vts.expression_activations.clear()
        mock_vts.triggered_hotkeys.clear()
        await runtime.play(PlaybackPlayRequest(project_id=pid, start_time=0.75))
        await asyncio.sleep(0.08)
        assert [
            (a["expressionFile"], a["active"]) for a in mock_vts.expression_activations
        ] == [("blush.exp3.json", True)]
        assert mock_vts.triggered_hotkeys == []

        await runtime.stop_playback()
        await runtime.disconnect_vts()
