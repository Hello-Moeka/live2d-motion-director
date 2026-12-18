"""基于本地 JSON + 目录结构的工程与缓存持久化存储。"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from live2d_director.config import AppSettings
from live2d_director.schemas import (
    AudioAnalysisResult,
    AudioMode,
    CustomGlobalPreset,
    JobProgress,
    ModelCalibration,
    ModelCalibrationPreset,
    MotionTrack,
    PerformanceScript,
    ProjectMeta,
    ProjectState,
    VTSDriverMode,
)

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._\-\u4e00-\u9fff]+")
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac"}


def _atomic_write_text(path: Path, text: str) -> None:
    """原子写入 UTF-8 文本文件，避免中断导致 JSON 损坏。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """原子写入二进制文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_bytes(data)
    os.replace(tmp_path, path)


def sanitize_filename(filename: str) -> str:
    """清理上传文件名，防止路径遍历并保留合法后缀。"""
    base = Path(filename).name.strip() or "audio.wav"
    cleaned = _SAFE_FILENAME_RE.sub("_", base)
    return cleaned[:120] or "audio.wav"


def summarize_motion_track(track: MotionTrack) -> dict[str, Any]:
    """生成轻量 MotionTrack 摘要信息供工程视图展示。"""
    return {
        "fps": track.fps,
        "duration": track.duration,
        "num_frames": track.num_frames,
        "preset": track.preset,
        "seed": track.seed,
        "expression_event_count": len(track.expression_events),
        "hotkey_event_count": len(track.hotkey_events),
    }


class ProjectStore:
    """管理本地磁盘上的工程元数据、音频文件以及分析/剧本/轨迹缓存。"""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self.settings.ensure_directories()

    @property
    def runtime_config_path(self) -> Path:
        return self.settings.data_dir / "runtime_config.json"

    @property
    def vts_calibration_path(self) -> Path:
        return self.settings.data_dir / "vts_calibration.json"

    @property
    def vts_calibration_presets_path(self) -> Path:
        return self.settings.data_dir / "vts_calibration_presets.json"

    @property
    def custom_presets_path(self) -> Path:
        return self.settings.data_dir / "custom_presets.json"

    def project_dir(self, project_id: str) -> Path:
        # 防止恶意路径穿越
        safe_id = re.sub(r"[^A-Za-z0-9_\-]", "", project_id)
        if not safe_id or safe_id != project_id:
            raise ValueError(f"非法工程 ID: {project_id!r}")
        return self.settings.projects_dir / safe_id

    def _meta_path(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "meta.json"

    def _analysis_path(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "analysis.json"

    def _script_path(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "script.json"

    def _motion_path(self, project_id: str) -> Path:
        return self.project_dir(project_id) / "motion_track.json"

    def list_projects(self) -> list[ProjectMeta]:
        """列出全部工程元信息，按最近更新时间倒序排列。"""
        projects: list[ProjectMeta] = []
        if not self.settings.projects_dir.exists():
            return projects
        for entry in self.settings.projects_dir.iterdir():
            if not entry.is_dir():
                continue
            meta_file = entry / "meta.json"
            if not meta_file.is_file():
                continue
            try:
                projects.append(ProjectMeta.model_validate_json(meta_file.read_text(encoding="utf-8")))
            except Exception:
                continue
        projects.sort(key=lambda item: item.updated_at, reverse=True)
        return projects

    def create_project(
        self,
        name: str,
        mode: AudioMode = AudioMode.SPEECH,
        script_text: str = "",
        director_instruction: str = "",
        separate_vocals: bool = False,
        driver_mode: VTSDriverMode = VTSDriverMode.STANDARD,
    ) -> ProjectMeta:
        """创建新工程目录并写入 `meta.json`。"""
        extra: dict[str, Any] = {}
        if "director_instruction" in ProjectMeta.model_fields:
            extra["director_instruction"] = director_instruction
        if "default_seed" in ProjectMeta.model_fields:
            extra["default_seed"] = secrets.randbelow(899999) + 100000
        meta = ProjectMeta(
            name=name.strip(),
            mode=mode,
            script_text=script_text,
            separate_vocals=separate_vocals,
            driver_mode=driver_mode,
            audio_offset_ms=self.settings.audio_offset_ms,
            **extra,
        )
        pdir = self.project_dir(meta.project_id)
        (pdir / "audio").mkdir(parents=True, exist_ok=True)
        _atomic_write_text(self._meta_path(meta.project_id), meta.model_dump_json(indent=2))
        return meta

    def get_project_meta(self, project_id: str) -> ProjectMeta | None:
        """加载单个工程的元信息，不存在返回 None。"""
        try:
            meta_file = self._meta_path(project_id)
        except ValueError:
            return None
        if not meta_file.is_file():
            return None
        return ProjectMeta.model_validate_json(meta_file.read_text(encoding="utf-8"))

    def update_project_meta(self, project_id: str, **updates: Any) -> ProjectMeta:
        """局部更新工程元信息并刷新 `updated_at`。"""
        meta = self.get_project_meta(project_id)
        if meta is None:
            raise KeyError(f"工程不存在: {project_id}")
        valid_fields = set(ProjectMeta.model_fields.keys())
        filtered = {k: v for k, v in updates.items() if v is not None and k in valid_fields}
        filtered["updated_at"] = datetime.now(UTC)
        updated = meta.model_copy(update=filtered)
        _atomic_write_text(self._meta_path(project_id), updated.model_dump_json(indent=2))
        return updated

    def delete_project(self, project_id: str) -> bool:
        """彻底删除工程目录及其全部缓存文件。"""
        try:
            pdir = self.project_dir(project_id)
        except ValueError:
            return False
        if not pdir.exists():
            return False
        shutil.rmtree(pdir)
        return True

    def save_audio(self, project_id: str, filename: str, content: bytes) -> ProjectMeta:
        """保存工程上传的音频文件并更新工程元数据。"""
        meta = self.get_project_meta(project_id)
        if meta is None:
            raise KeyError(f"工程不存在: {project_id}")
        safe_name = sanitize_filename(filename)
        ext = Path(safe_name).suffix.lower()
        if ext and ext not in ALLOWED_AUDIO_EXTENSIONS:
            raise ValueError(
                f"不支持的音频格式 '{ext}'，仅支持 {', '.join(sorted(ALLOWED_AUDIO_EXTENSIONS))}"
            )
        audio_dir = self.project_dir(project_id) / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        # 清理旧音频文件，保持工程目录整洁
        for old_file in audio_dir.iterdir():
            if old_file.is_file():
                old_file.unlink(missing_ok=True)
        target = audio_dir / safe_name
        _atomic_write_bytes(target, content)
        return self.update_project_meta(
            project_id,
            audio_filename=safe_name,
            audio_path=str(target.resolve()),
        )

    def get_audio_path(self, project_id: str) -> Path | None:
        """解析工程音频文件的绝对路径。"""
        meta = self.get_project_meta(project_id)
        if meta is None or not meta.audio_path:
            return None
        path = Path(meta.audio_path)
        return path if path.is_file() else None

    def save_analysis(self, project_id: str, analysis: AudioAnalysisResult) -> None:
        """持久化音频分析结果。"""
        if self.get_project_meta(project_id) is None:
            raise KeyError(f"工程不存在: {project_id}")
        _atomic_write_text(self._analysis_path(project_id), analysis.model_dump_json())
        self.update_project_meta(project_id)

    def load_analysis(self, project_id: str) -> AudioAnalysisResult | None:
        """加载工程缓存的音频分析结果。"""
        path = self._analysis_path(project_id)
        if not path.is_file():
            return None
        return AudioAnalysisResult.model_validate_json(path.read_text(encoding="utf-8"))

    def save_script(self, project_id: str, script: PerformanceScript) -> None:
        """持久化可编辑表演剧本。"""
        if self.get_project_meta(project_id) is None:
            raise KeyError(f"工程不存在: {project_id}")
        _atomic_write_text(self._script_path(project_id), script.model_dump_json(indent=2))
        self.update_project_meta(project_id)

    def load_script(self, project_id: str) -> PerformanceScript | None:
        """加载工程缓存的表演剧本。"""
        path = self._script_path(project_id)
        if not path.is_file():
            return None
        return PerformanceScript.model_validate_json(path.read_text(encoding="utf-8"))

    def save_motion_track(self, project_id: str, track: MotionTrack) -> None:
        """持久化 60fps 动作参数轨迹缓存。"""
        if self.get_project_meta(project_id) is None:
            raise KeyError(f"工程不存在: {project_id}")
        _atomic_write_text(self._motion_path(project_id), track.model_dump_json())
        self.update_project_meta(project_id)

    def load_motion_track(self, project_id: str) -> MotionTrack | None:
        """加载工程缓存的 60fps 动作参数轨迹。"""
        path = self._motion_path(project_id)
        if not path.is_file():
            return None
        return MotionTrack.model_validate_json(path.read_text(encoding="utf-8"))

    def get_project_state(
        self, project_id: str, active_job: JobProgress | None = None
    ) -> ProjectState | None:
        """构建完整工程状态视图（供前端工作台一次加载）。"""
        meta = self.get_project_meta(project_id)
        if meta is None:
            return None
        analysis = self.load_analysis(project_id)
        script = self.load_script(project_id)
        track = self.load_motion_track(project_id)
        return ProjectState(
            meta=meta,
            has_analysis=analysis is not None,
            has_script=script is not None,
            has_motion=track is not None,
            analysis=analysis,
            script=script,
            motion_summary=summarize_motion_track(track) if track is not None else None,
            active_job=active_job,
        )

    def load_runtime_config(self) -> dict[str, Any]:
        """读取持久化的本机运行时配置覆盖（如 VTS URL 与 LLM 设置）。"""
        if not self.runtime_config_path.is_file():
            return {}
        try:
            data = json.loads(self.runtime_config_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def save_runtime_config(self, payload: dict[str, Any]) -> None:
        """原子持久化本机运行时配置覆盖。"""
        _atomic_write_text(
            self.runtime_config_path,
            json.dumps(payload, ensure_ascii=False, indent=2),
        )

    def load_all_calibrations(self) -> dict[str, ModelCalibration]:
        """读取 `data/vts_calibration.json` 中按 `model_id` 保存的全部模型校准档案。"""
        if not self.vts_calibration_path.is_file():
            return {}
        try:
            raw = json.loads(self.vts_calibration_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        if not isinstance(raw, dict):
            return {}
        result: dict[str, ModelCalibration] = {}
        for key, val in raw.items():
            try:
                cal = ModelCalibration.model_validate(val)
                result[str(key)] = cal.model_copy(update={"model_id": str(key)})
            except Exception:
                continue
        return result

    def get_calibration(self, model_id: str | None = None) -> ModelCalibration:
        """按 `model_id` 读取校准档案，缺失时回退至 `default` 或全新默认配置。"""
        target_id = (model_id or "").strip() or "default"
        all_cals = self.load_all_calibrations()
        if target_id in all_cals:
            return all_cals[target_id]
        if target_id != "default" and "default" in all_cals:
            return all_cals["default"].model_copy(update={"model_id": target_id})
        return ModelCalibration(model_id=target_id)

    def save_calibration(self, calibration: ModelCalibration) -> ModelCalibration:
        """持久化指定模型的参数范围校准与视觉中心配置。"""
        target_id = (calibration.model_id or "").strip() or "default"
        normalized = ModelCalibration.model_validate(
            {**calibration.model_dump(mode="python"), "model_id": target_id}
        )
        all_cals = self.load_all_calibrations()
        all_cals[target_id] = normalized
        serialized = {k: v.model_dump(mode="json") for k, v in all_cals.items()}
        _atomic_write_text(
            self.vts_calibration_path,
            json.dumps(serialized, ensure_ascii=False, indent=2),
        )
        return normalized

    def reset_calibration(self, model_id: str | None = None) -> ModelCalibration:
        """清除指定模型的自定义校准并恢复默认。"""
        target_id = (model_id or "").strip() or "default"
        all_cals = self.load_all_calibrations()
        all_cals.pop(target_id, None)
        serialized = {k: v.model_dump(mode="json") for k, v in all_cals.items()}
        _atomic_write_text(
            self.vts_calibration_path,
            json.dumps(serialized, ensure_ascii=False, indent=2),
        )
        return ModelCalibration(model_id=target_id)

    def merge_calibrations(self, incoming: dict[str, ModelCalibration]) -> int:
        """合并导入多套模型校准档案（同名 model_id 覆盖，其余保留）。"""
        all_cals = self.load_all_calibrations()
        count = 0
        for key, cal in incoming.items():
            target_id = (key or cal.model_id or "").strip() or "default"
            normalized = ModelCalibration.model_validate(
                {**cal.model_dump(mode="python"), "model_id": target_id}
            )
            all_cals[target_id] = normalized
            count += 1
        serialized = {k: v.model_dump(mode="json") for k, v in all_cals.items()}
        _atomic_write_text(
            self.vts_calibration_path,
            json.dumps(serialized, ensure_ascii=False, indent=2),
        )
        return count

    def list_custom_presets(self) -> list[CustomGlobalPreset]:
        """读取 `data/custom_presets.json` 中的全部自定义全局预设。"""
        if not self.custom_presets_path.is_file():
            return []
        try:
            raw = json.loads(self.custom_presets_path.read_text(encoding="utf-8"))
        except Exception:
            return []
        if not isinstance(raw, list):
            return []
        items: list[CustomGlobalPreset] = []
        for entry in raw:
            try:
                items.append(CustomGlobalPreset.model_validate(entry))
            except Exception:
                continue
        return items

    def _write_custom_presets(self, presets: list[CustomGlobalPreset]) -> None:
        payload = [p.model_dump(mode="json") for p in presets]
        _atomic_write_text(
            self.custom_presets_path,
            json.dumps(payload, ensure_ascii=False, indent=2),
        )

    def save_custom_preset(self, preset: CustomGlobalPreset) -> CustomGlobalPreset:
        """新增或覆盖保存一条自定义全局预设。"""
        items = self.list_custom_presets()
        replaced = False
        for idx, existing in enumerate(items):
            if existing.id == preset.id:
                items[idx] = preset
                replaced = True
                break
        if not replaced:
            items.insert(0, preset)
        self._write_custom_presets(items)
        return preset

    def delete_custom_preset(self, preset_id: str) -> bool:
        """删除指定自定义全局预设。"""
        items = self.list_custom_presets()
        next_items = [p for p in items if p.id != preset_id]
        if len(next_items) == len(items):
            return False
        self._write_custom_presets(next_items)
        return True

    def merge_custom_presets(self, incoming: list[CustomGlobalPreset]) -> int:
        """导入合并自定义全局预设（同 ID 覆盖，新增置顶）。"""
        existing_map = {p.id: p for p in self.list_custom_presets()}
        count = 0
        for item in incoming:
            validated = CustomGlobalPreset.model_validate(item.model_dump(mode="python"))
            existing_map[validated.id] = validated
            count += 1
        self._write_custom_presets(list(existing_map.values()))
        return count

    def list_calibration_presets(self) -> list[ModelCalibrationPreset]:
        """读取 `data/vts_calibration_presets.json` 中全部基于 Live2D 模型名的适配预设。"""
        if not self.vts_calibration_presets_path.is_file():
            return []
        try:
            raw = json.loads(self.vts_calibration_presets_path.read_text(encoding="utf-8"))
        except Exception:
            return []
        if not isinstance(raw, list):
            return []
        items: list[ModelCalibrationPreset] = []
        for entry in raw:
            try:
                items.append(ModelCalibrationPreset.model_validate(entry))
            except Exception:
                continue
        return items

    def _write_calibration_presets(self, presets: list[ModelCalibrationPreset]) -> None:
        payload = [p.model_dump(mode="json") for p in presets]
        _atomic_write_text(
            self.vts_calibration_presets_path,
            json.dumps(payload, ensure_ascii=False, indent=2),
        )

    def get_calibration_preset(self, preset_id: str) -> ModelCalibrationPreset | None:
        for item in self.list_calibration_presets():
            if item.id == preset_id:
                return item
        return None

    def save_calibration_preset(self, preset: ModelCalibrationPreset) -> ModelCalibrationPreset:
        """按 `(model_name, name)` 覆盖更新或新建持久化保存模型适配预设。"""
        items = self.list_calibration_presets()
        validated = ModelCalibrationPreset.model_validate(preset.model_dump(mode="python"))
        target_key = (validated.model_name.strip().lower(), validated.name.strip().lower())
        replaced = False
        for idx, existing in enumerate(items):
            existing_key = (existing.model_name.strip().lower(), existing.name.strip().lower())
            if existing.id == validated.id or existing_key == target_key:
                # 覆盖同名预设时保留原 ID，避免前端引用跳变
                validated = validated.model_copy(update={"id": existing.id})
                items[idx] = validated
                replaced = True
                break
        if not replaced:
            items.insert(0, validated)
        self._write_calibration_presets(items)
        return validated

    def delete_calibration_preset(self, preset_id: str) -> bool:
        items = self.list_calibration_presets()
        next_items = [p for p in items if p.id != preset_id]
        if len(next_items) == len(items):
            return False
        self._write_calibration_presets(next_items)
        return True

    def merge_calibration_presets(self, incoming: list[ModelCalibrationPreset]) -> int:
        """导入合并基于模型名的适配预设（按 id 或 (model_name, name) 合并覆盖）。"""
        count = 0
        for item in incoming:
            self.save_calibration_preset(item)
            count += 1
        return count
