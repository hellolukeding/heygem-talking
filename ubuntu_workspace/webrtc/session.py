"""
会话管理 - 管理多个客户端的数字人会话
"""
import asyncio
import time
import uuid
import threading
from typing import Dict, Optional, Callable, Any, Awaitable
from dataclasses import dataclass, field
import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from .video_track import FrameBuffer


@dataclass
class DigitalHumanSession:
    """
    数字人会话
    - 每个客户端一个独立会话
    - 包含音频缓冲、帧缓冲、状态管理
    """
    session_id: str
    created_at: float = field(default_factory=time.time)

    # 帧缓冲
    frame_buffer: FrameBuffer = field(default_factory=lambda: FrameBuffer(max_size=30))

    # 音频缓冲
    audio_buffer: list = field(default_factory=list)
    audio_buffer_lock: threading.Lock = field(default_factory=threading.Lock)

    # 当前音频能量 (0.0 - 1.0)
    audio_energy: float = 0.0

    # 会话状态
    is_active: bool = True
    last_activity: float = field(default_factory=time.time)

    # 配置
    reference_frame: Optional[np.ndarray] = None
    sample_rate: int = 16000

    # 文本输入
    pending_text: Optional[str] = None
    text_ready: bool = False

    # WebSocket 回调
    ws_callback: Optional[Callable] = None

    # 统计
    audio_chunks_received: int = 0
    frames_rendered: int = 0

    def add_audio(self, audio_data: np.ndarray):
        """添加音频数据"""
        with self.audio_buffer_lock:
            self.audio_buffer.append(audio_data)
            self.audio_chunks_received += 1
            self.last_activity = time.time()

    def get_audio_batch(self, batch_size: int = 1600) -> Optional[np.ndarray]:
        """
        获取音频批次
        返回指定大小的音频数据，从缓冲区移除
        """
        with self.audio_buffer_lock:
            if len(self.audio_buffer) == 0:
                return None

            # 合并所有音频
            all_audio = np.concatenate(self.audio_buffer)

            if len(all_audio) < batch_size:
                # 不足一个批次，返回 None
                return None

            # 取出一个批次
            batch = all_audio[:batch_size]
            remaining = all_audio[batch_size:]

            # 更新缓冲区
            self.audio_buffer.clear()
            if len(remaining) > 0:
                self.audio_buffer.append(remaining)

            return batch

    def get_audio_available(self) -> int:
        """获取可用音频样本数"""
        with self.audio_buffer_lock:
            return sum(len(a) for a in self.audio_buffer)

    def touch(self):
        """更新活动时间"""
        self.last_activity = time.time()

    @property
    def idle_time(self) -> float:
        """获取空闲时间"""
        return time.time() - self.last_activity

    @property
    def stats(self) -> dict:
        """获取统计信息"""
        return {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "is_active": self.is_active,
            "last_activity": self.last_activity,
            "idle_time": self.idle_time,
            "audio_chunks_received": self.audio_chunks_received,
            "frames_rendered": self.frames_rendered,
            "audio_buffer_size": self.get_audio_available(),
            "frame_buffer_size": self.frame_buffer.size
        }


class SessionManager:
    """
    会话管理器
    - 管理多个客户端会话
    - 自动清理过期会话
    """

    def __init__(
        self,
        max_sessions: int = 10,
        session_timeout: float = 300.0,  # 5分钟
        cleanup_interval: float = 60.0  # 1分钟清理一次
    ):
        """
        Args:
            max_sessions: 最大会话数
            session_timeout: 会话超时时间 (秒)
            cleanup_interval: 清理间隔 (秒)
        """
        self.max_sessions = max_sessions
        self.session_timeout = session_timeout
        self.cleanup_interval = cleanup_interval

        self._sessions: Dict[str, DigitalHumanSession] = {}
        self._lock = threading.Lock()

        # 清理任务
        self._cleanup_task = None
        self._running = False

    def create_session(self, session_id: Optional[str] = None) -> DigitalHumanSession:
        """
        创建新会话

        Args:
            session_id: 可选的会话ID，不提供则自动生成

        Returns:
            新创建的会话
        """
        with self._lock:
            # 检查会话数量限制
            if len(self._sessions) >= self.max_sessions:
                # 尝试清理过期会话
                self._cleanup_expired()

                # 如果还是满的，抛出异常
                if len(self._sessions) >= self.max_sessions:
                    raise RuntimeError(f"Maximum sessions ({self.max_sessions}) reached")

            # 生成会话ID
            if session_id is None:
                session_id = str(uuid.uuid4())[:8]

            # 创建会话
            session = DigitalHumanSession(session_id=session_id)
            self._sessions[session_id] = session

            return session

    def get_session(self, session_id: str) -> Optional[DigitalHumanSession]:
        """获取会话"""
        with self._lock:
            session = self._sessions.get(session_id)
            if session:
                session.touch()
            return session

    def remove_session(self, session_id: str) -> bool:
        """移除会话"""
        with self._lock:
            if session_id in self._sessions:
                del self._sessions[session_id]
                return True
            return False

    def _cleanup_expired(self):
        """清理过期会话 (内部方法，需要已持有锁)"""
        expired = [
            sid for sid, session in self._sessions.items()
            if session.idle_time > self.session_timeout
        ]
        for sid in expired:
            del self._sessions[sid]

    async def start_cleanup_task(self):
        """启动自动清理任务"""
        self._running = True
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())

    async def stop_cleanup_task(self):
        """停止自动清理任务"""
        self._running = False
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass

    async def _cleanup_loop(self):
        """清理循环"""
        while self._running:
            await asyncio.sleep(self.cleanup_interval)
            with self._lock:
                self._cleanup_expired()

    @property
    def session_count(self) -> int:
        """当前会话数"""
        with self._lock:
            return len(self._sessions)

    @property
    def session_ids(self) -> list:
        """所有会话ID"""
        with self._lock:
            return list(self._sessions.keys())

    def get_all_stats(self) -> list:
        """获取所有会话统计"""
        with self._lock:
            return [session.stats for session in self._sessions.values()]


class PipelineSessionManager(SessionManager):
    """
    带流式管道的会话管理器
    - 每个会话绑定一个 StreamingPipeline
    """

    def __init__(
        self,
        pipeline_factory: Callable[[], Any],  # 返回 StreamingPipeline
        **kwargs
    ):
        """
        Args:
            pipeline_factory: 创建 StreamingPipeline 的工厂函数
            **kwargs: 传递给 SessionManager 的参数
        """
        super().__init__(**kwargs)
        self.pipeline_factory = pipeline_factory
        self._pipelines: Dict[str, Any] = {}

    def create_session(self, session_id: Optional[str] = None) -> DigitalHumanSession:
        """创建带管道的会话"""
        session = super().create_session(session_id)

        # 创建管道
        pipeline = self.pipeline_factory()
        self._pipelines[session.session_id] = pipeline

        return session

    def get_pipeline(self, session_id: str) -> Optional[Any]:
        """获取会话的管道"""
        return self._pipelines.get(session_id)

    def remove_session(self, session_id: str) -> bool:
        """移除会话和管道"""
        result = super().remove_session(session_id)
        if result and session_id in self._pipelines:
            del self._pipelines[session_id]
        return result
