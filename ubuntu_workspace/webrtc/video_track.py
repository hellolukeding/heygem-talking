"""
数字人视频轨道 - 基于 aiortc MediaStreamTrack
"""
import asyncio
import time
import logging
import numpy as np
import cv2
from typing import Optional, Callable
from fractions import Fraction

from aiortc import MediaStreamTrack
from aiortc.mediastreams import MediaStreamError
import av

logger = logging.getLogger(__name__)

# 导入简化的数字人渲染器
from .digital_human import get_renderer


class DigitalHumanVideoTrack(MediaStreamTrack):
    """
    数字人视频轨道
    - 从流式管道获取渲染帧
    - 支持 30fps 输出
    - 自动帧率控制
    """

    kind = "video"

    def __init__(
        self,
        frame_generator: Optional[Callable[[], np.ndarray]] = None,
        fps: int = 30,
        width: int = 256,
        height: int = 256
    ):
        """
        Args:
            frame_generator: 帧生成函数，返回 numpy array (H, W, 3) RGB
            fps: 输出帧率
            width: 输出宽度
            height: 输出高度
        """
        super().__init__()
        self.frame_generator = frame_generator
        self.fps = fps
        self.width = width
        self.height = height

        # 帧率控制
        self._frame_interval = 1.0 / fps
        self._last_frame_time = 0.0
        self._frame_count = 0
        self._start_time = None

        # 默认帧 (黑色背景)
        self._default_frame = np.zeros((height, width, 3), dtype=np.uint8)

        # 添加文字到默认帧
        cv2.putText(
            self._default_frame,
            "Waiting for audio...",
            (20, height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        # 动画测试帧
        self._test_frame_index = 0

    def _generate_test_frame(self, audio_energy: float = 0.0) -> np.ndarray:
        """生成测试帧 - 使用参考人脸 + 嘴部动画"""
        # 尝试使用简化数字人渲染器
        try:
            from .digital_human import get_renderer
            renderer = get_renderer()
            if renderer.is_ready:
                return renderer.render_frame(audio_energy=audio_energy)
        except Exception as e:
            logger.error(f"Digital human render error: {e}")
            import traceback
            traceback.print_exc()

        # 默认帧 - 简单动画
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # 渐变背景
        for i in range(self.height):
            intensity = int(30 + 20 * np.sin(i / 30.0 + self._test_frame_index * 0.1))
            frame[i, :] = [intensity, intensity + 10, intensity + 30]

        # 绘制脉动圆圈
        center = (self.width // 2, self.height // 2)
        radius = int(50 + 20 * np.sin(self._test_frame_index * 0.15))
        cv2.circle(frame, center, radius, (100, 150, 255), -1)

        # 绘制文字
        cv2.putText(
            frame,
            "Loading Model...",
            (self.width // 2 - 80, self.height // 2 - 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        # FPS 显示
        if self._start_time:
            elapsed = time.time() - self._start_time
            fps = self._frame_count / elapsed if elapsed > 0 else 0
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1,
                cv2.LINE_AA
            )

        self._test_frame_index += 1
        return frame

    async def recv(self):
        """
        接收下一帧
        aiortc 会持续调用此方法获取视频帧
        """
        if self._start_time is None:
            self._start_time = time.time()

        # 计算下一帧时间
        pts = self._frame_count
        time_base = Fraction(1, self.fps)

        # 帧率控制
        current_time = time.time()
        elapsed = current_time - self._last_frame_time
        if elapsed < self._frame_interval:
            await asyncio.sleep(self._frame_interval - elapsed)

        self._last_frame_time = time.time()

        # 获取帧
        if self.frame_generator is not None:
            try:
                frame = self.frame_generator()
                if frame is None:
                    frame = self._generate_test_frame()
            except Exception:
                frame = self._generate_test_frame()
        else:
            frame = self._generate_test_frame()

        # 确保帧尺寸正确
        if frame.shape[:2] != (self.height, self.width):
            frame = cv2.resize(frame, (self.width, self.height))

        # 确保是 RGB 格式
        if frame.shape[2] == 4:
            frame = frame[:, :, :3]
        elif len(frame.shape) == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)

        # 转换为 VideoFrame
        video_frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
        video_frame.pts = pts
        video_frame.time_base = time_base

        self._frame_count += 1

        return video_frame

    def stop(self):
        """停止轨道"""
        self._running = False
        super().stop()

    def set_frame_generator(self, generator: Callable[[], np.ndarray]):
        """设置帧生成器"""
        self.frame_generator = generator

    @property
    def stats(self) -> dict:
        """获取统计信息"""
        elapsed = time.time() - self._start_time if self._start_time else 0
        actual_fps = self._frame_count / elapsed if elapsed > 0 else 0
        return {
            "frame_count": self._frame_count,
            "elapsed_time": elapsed,
            "actual_fps": actual_fps,
            "target_fps": self.fps
        }


class FrameBuffer:
    """
    帧缓冲区
    - 线程安全的帧存储
    - 支持最新帧获取
    """

    def __init__(self, max_size: int = 10):
        import threading
        self._buffer = []
        self._max_size = max_size
        self._lock = threading.Lock()
        self._latest_frame = None

    def put(self, frame: np.ndarray):
        """添加帧到缓冲区"""
        with self._lock:
            self._latest_frame = frame.copy()
            self._buffer.append(frame.copy())
            if len(self._buffer) > self._max_size:
                self._buffer.pop(0)

    def get_latest(self) -> Optional[np.ndarray]:
        """获取最新帧"""
        with self._lock:
            return self._latest_frame.copy() if self._latest_frame is not None else None

    def get_all(self) -> list:
        """获取所有帧"""
        with self._lock:
            return self._buffer.copy()

    def clear(self):
        """清空缓冲区"""
        with self._lock:
            self._buffer.clear()
            self._latest_frame = None

    @property
    def size(self) -> int:
        """缓冲区大小"""
        with self._lock:
            return len(self._buffer)


class AudioSynchronizedVideoTrack(DigitalHumanVideoTrack):
    """
    音频同步视频轨道
    - 与音频输入同步
    - 支持帧缓冲
    - 根据音频能量驱动动画
    """

    def __init__(
        self,
        frame_buffer: FrameBuffer,
        session=None,
        fps: int = 30,
        width: int = 256,
        height: int = 256
    ):
        """
        Args:
            frame_buffer: 帧缓冲区
            session: 会话对象 (用于获取音频能量)
            fps: 输出帧率
            width: 输出宽度
            height: 输出高度
        """
        self.frame_buffer = frame_buffer
        self.session = session
        super().__init__(
            frame_generator=self._get_frame_from_buffer,
            fps=fps,
            width=width,
            height=height
        )

    def _get_frame_from_buffer(self) -> Optional[np.ndarray]:
        """从缓冲区获取帧，如果没有则使用音频能量渲染"""
        frame = self.frame_buffer.get_latest()
        if frame is not None:
            return frame

        # 没有缓冲帧，使用音频能量渲染
        if self.session is not None:
            energy = getattr(self.session, 'audio_energy', 0.0)
            return self._generate_test_frame(audio_energy=energy)

        return None
