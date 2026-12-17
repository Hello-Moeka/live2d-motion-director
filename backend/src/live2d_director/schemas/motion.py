"""60fps 归一化仿生动作帧与完整轨迹数据契约。

所有连续控制通道统一定义在归一化物理空间中（对称轴为 [-1.0, 1.0]，非负轴为 [0.0, 1.0]），
由 `live2d_director.vts.mapper` 根据当前模型实测参数范围动态映射至标准或增强 VTS 输入通道。
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from live2d_director.schemas.script import ExpressionEvent, HotkeyEvent


class MotionFrame(BaseModel):
    """单帧（1/60s）归一化仿生逻辑通道快照（含全部标准 + 增强九轴/VBridger 通道）。"""

    time: float = Field(default=0.0, ge=0.0, description="该帧对应时间戳（秒）")

    # 头部三轴（归一化 [-1, 1]，映射至 FaceAngleX/Y/Z）
    head_x: float = Field(default=0.0, ge=-1.0, le=1.0, description="头部左右转动 Yaw（正右负左）")
    head_y: float = Field(default=0.0, ge=-1.0, le=1.0, description="头部上下俯仰 Pitch（正仰负低）")
    head_z: float = Field(default=0.0, ge=-1.0, le=1.0, description="头部左右歪头 Roll（正右倾负左倾）")

    # 独立身体三轴（归一化 [-1, 1]，增强模式映射至 SimBodyAngleX/Y/Z）
    body_x: float = Field(default=0.0, ge=-1.0, le=1.0, description="身体左右转动 Yaw")
    body_y: float = Field(default=0.0, ge=-1.0, le=1.0, description="身体前后俯仰 Pitch")
    body_z: float = Field(default=0.0, ge=-1.0, le=1.0, description="身体左右侧倾 Roll")

    # 空间位移三轴（归一化 [-1, 1]，映射至 FacePositionX/Y/Z）
    pos_x: float = Field(default=0.0, ge=-1.0, le=1.0, description="水平重心位移 X")
    pos_y: float = Field(default=0.0, ge=-1.0, le=1.0, description="垂直起伏位移 Y")
    pos_z: float = Field(default=0.0, ge=-1.0, le=1.0, description="前后景深拉近位移 Z")

    # 生理呼吸（归一化 [0, 1]，增强模式映射至 SimBreath）
    breath: float = Field(default=0.5, ge=0.0, le=1.0, description="呼吸胸腔起伏 [0, 1]")

    # 标准口型通道（归一化 [0, 1]）
    mouth_open: float = Field(default=0.0, ge=0.0, le=1.0, description="基础嘴部张合 [0, 1]")
    mouth_smile: float = Field(
        default=0.5, ge=0.0, le=1.0, description="嘴角微笑度 [0, 1]（0.5 中性，>0.5 微笑，<0.5 严肃/撇嘴）"
    )
    voice_volume: float = Field(default=0.0, ge=0.0, le=1.0, description="语音包络音量 [0, 1]")
    voice_frequency: float = Field(default=0.5, ge=0.0, le=1.0, description="归一化音高频率 [0, 1]")

    # VBridger 精细口型与脸颊通道（增强模式 [0, 1]）
    jaw_open: float = Field(default=0.0, ge=0.0, le=1.0, description="下颌开合度 SimJawOpen")
    mouth_funnel: float = Field(default=0.0, ge=0.0, le=1.0, description="圆唇漏斗形 SimMouthFunnel (O/U)")
    mouth_pucker: float = Field(default=0.0, ge=0.0, le=1.0, description="撅嘴聚拢度 SimMouthPucker (U)")
    mouth_shrug: float = Field(default=0.0, ge=0.0, le=1.0, description="上唇微耸 SimMouthShrug")
    mouth_stretch: float = Field(default=0.0, ge=0.0, le=1.0, description="嘴角横拉 SimMouthStretch (I/E)")
    mouth_press: float = Field(default=0.0, ge=0.0, le=1.0, description="双唇紧抿闭口 SimMouthPress (b/p/m)")
    cheek_puff: float = Field(default=0.0, ge=0.0, le=1.0, description="鼓腮 SimCheekPuff / CheekPuff")

    # 眼睑与双目视线
    eye_open_left: float = Field(default=1.0, ge=0.0, le=1.0, description="左眼睁开度 [0, 1]")
    eye_open_right: float = Field(default=1.0, ge=0.0, le=1.0, description="右眼睁开度 [0, 1]")
    eye_left_x: float = Field(default=0.0, ge=-1.0, le=1.0, description="左眼水平视线 [-1, 1]")
    eye_left_y: float = Field(default=0.0, ge=-1.0, le=1.0, description="左眼垂直视线 [-1, 1]")
    eye_right_x: float = Field(default=0.0, ge=-1.0, le=1.0, description="右眼水平视线 [-1, 1]")
    eye_right_y: float = Field(default=0.0, ge=-1.0, le=1.0, description="右眼垂直视线 [-1, 1]")

    # 眉毛与微表情通道
    brows: float = Field(default=0.5, ge=0.0, le=1.0, description="双眉综合高度 [0, 1]")
    brow_left_y: float = Field(default=0.5, ge=0.0, le=1.0, description="左眉高度 [0, 1]")
    brow_right_y: float = Field(default=0.5, ge=0.0, le=1.0, description="右眉高度 [0, 1]")
    brow_form: float = Field(
        default=0.0, ge=-1.0, le=1.0, description="眉形变形 SimBrowForm（-1 皱眉/八字眉，+1 开心挑眉）"
    )
    face_angry: float = Field(default=0.0, ge=0.0, le=1.0, description="怒容/严肃紧张度 FaceAngry [0, 1]")

    @classmethod
    def neutral(cls, time: float = 0.0) -> MotionFrame:
        """返回一个自然放松的中性归位姿态帧。"""
        return cls(time=time)


class MotionTrack(BaseModel):
    """完整的 60fps 仿生动作轨迹及离散表情/热键事件表。"""

    fps: int = Field(default=60, gt=0)
    duration: float = Field(..., ge=0.0)
    frames: list[MotionFrame] = Field(default_factory=list)
    expression_events: list[ExpressionEvent] = Field(default_factory=list)
    hotkey_events: list[HotkeyEvent] = Field(default_factory=list)
    preset: str = Field(default="natural_speech")
    seed: int = Field(default=42, ge=0)

    @property
    def num_frames(self) -> int:
        return len(self.frames)

    def frame_at_time(self, time_sec: float) -> MotionFrame | None:
        """按时间戳 O(1) 定位最近帧（越界时钳位至首尾帧，空轨迹返回 None）。"""
        if not self.frames:
            return None
        idx = int(round(time_sec * self.fps))
        idx = max(0, min(idx, len(self.frames) - 1))
        return self.frames[idx]
