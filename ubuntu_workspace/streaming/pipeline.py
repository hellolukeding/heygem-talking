"""
流式推理管道 - 协调音频处理和视频渲染
"""
import torch
import numpy as np
import cv2
from typing import Optional, Tuple, Callable, Generator
from collections import deque
import time
import threading
from queue import Queue

from .audio_processor import AudioStreamProcessor
from .dinet_renderer import DINetStreamRenderer


class StreamingPipeline:
    """
    完整的流式数字人渲染管道
    - 音频输入 -> PPG 特征提取 -> DINet 渲染 -> 视频输出
    - 支持异步处理
    - 支持帧缓冲和同步
    """

    def __init__(
        self,
        wenet_encoder,
        dinet_model,
        device: str = 'cuda',
        fp16: bool = True,
        sample_rate: int = 16000,
        audio_chunk_size: int = 1600,  # 100ms
        audio_overlap: int = 640,  # 40ms
        output_size: Tuple[int, int] = (256, 256),
        frame_buffer_size: int = 30
    ):
        """
        Args:
            wenet_encoder: WeNet ConformerEncoder 模型
            dinet_model: DINet 模型
            device: 设备
            fp16: 是否使用 FP16
            sample_rate: 音频采样率
            audio_chunk_size: 音频块大小
            audio_overlap: 音频重叠大小
            output_size: 输出帧尺寸
            frame_buffer_size: 帧缓冲区大小
        """
        self.device = device
        self.fp16 = fp16
        self.sample_rate = sample_rate
        self.output_size = output_size

        # 创建音频处理器
        self.audio_processor = AudioStreamProcessor(
            wenet_encoder=wenet_encoder,
            device=device,
            sample_rate=sample_rate,
            chunk_size=audio_chunk_size,
            overlap_size=audio_overlap,
            fp16=fp16
        )

        # 创建 DINet 渲染器
        self.dinet_renderer = DINetStreamRenderer(
            dinet_model=dinet_model,
            device=device,
            fp16=fp16,
            output_size=output_size
        )

        # 帧缓冲区
        self.frame_buffer = deque(maxlen=frame_buffer_size)

        # 统计信息
        self.total_audio_chunks = 0
        self.total_frames_rendered = 0
        self.total_pipeline_time = 0.0

        # 异步处理
        self._audio_queue = Queue(maxsize=10)
        self._frame_queue = Queue(maxsize=30)
        self._running = False
        self._worker_thread = None

    def set_reference_frame(self, frame: np.ndarray) -> bool:
        """
        设置参考帧

        Args:
            frame: BGR 或 RGB 格式的参考图像

        Returns:
            是否成功
        """
        return self.dinet_renderer.set_reference_frame(frame)

    def reset(self):
        """重置管道状态"""
        self.audio_processor.reset()
        self.frame_buffer.clear()
        self.total_audio_chunks = 0
        self.total_frames_rendered = 0
        self.total_pipeline_time = 0.0

    def process_audio_chunk(
        self,
        audio_chunk: np.ndarray,
        render: bool = True
    ) -> Optional[np.ndarray]:
        """
        处理单个音频块并可选地渲染帧

        Args:
            audio_chunk: 音频样本 (int16 or float32)
            render: 是否渲染输出帧

        Returns:
            渲染的帧 (H, W, 3) RGB 或 None
        """
        start_time = time.time()

        # 1. 音频特征提取
        ppg = self.audio_processor.process_chunk(audio_chunk)

        if ppg is None:
            return None

        self.total_audio_chunks += 1

        if not render:
            return None

        # 2. 转换 PPG 为 DINet 输入格式
        audio_feature = self.audio_processor.get_ppg_for_dinet(ppg, target_frames=20)

        # 3. 渲染帧
        frame = self.dinet_renderer.render_frame(audio_feature)

        # 4. 添加到缓冲区
        self.frame_buffer.append(frame)

        self.total_frames_rendered += 1
        self.total_pipeline_time += time.time() - start_time

        return frame

    def process_audio_stream(
        self,
        audio_generator: Generator[np.ndarray, None, None]
    ) -> Generator[np.ndarray, None, None]:
        """
        流式处理音频生成器

        Args:
            audio_generator: 产生音频块的生成器

        Yields:
            渲染的视频帧 (H, W, 3) RGB
        """
        for audio_chunk in audio_generator:
            frame = self.process_audio_chunk(audio_chunk, render=True)
            if frame is not None:
                yield frame

    def _async_worker(self):
        """异步处理工作线程"""
        while self._running:
            try:
                audio_chunk = self._audio_queue.get(timeout=0.1)
                if audio_chunk is None:
                    break

                frame = self.process_audio_chunk(audio_chunk, render=True)
                if frame is not None:
                    self._frame_queue.put(frame)

            except Exception:
                continue

    def start_async(self):
        """启动异步处理模式"""
        if self._running:
            return

        self._running = True
        self._worker_thread = threading.Thread(target=self._async_worker, daemon=True)
        self._worker_thread.start()

    def stop_async(self):
        """停止异步处理模式"""
        self._running = False
        if self._worker_thread:
            self._audio_queue.put(None)
            self._worker_thread.join(timeout=2.0)
            self._worker_thread = None

    def push_audio_async(self, audio_chunk: np.ndarray):
        """
        异步推送音频块

        Args:
            audio_chunk: 音频样本
        """
        if self._running:
            try:
                self._audio_queue.put_nowait(audio_chunk)
            except Exception:
                pass

    def get_frame_async(self, timeout: float = 0.1) -> Optional[np.ndarray]:
        """
        异步获取渲染帧

        Args:
            timeout: 超时时间

        Returns:
            渲染的帧或 None
        """
        if not self._running:
            return None

        try:
            return self._frame_queue.get(timeout=timeout)
        except Exception:
            return None

    @property
    def stats(self) -> dict:
        """获取统计信息"""
        audio_stats = self.audio_processor.stats
        renderer_stats = self.dinet_renderer.stats

        avg_pipeline_time = (
            self.total_pipeline_time / self.total_frames_rendered
            if self.total_frames_rendered > 0 else 0.0
        )

        return {
            "audio": audio_stats,
            "renderer": renderer_stats,
            "pipeline": {
                "total_audio_chunks": self.total_audio_chunks,
                "total_frames_rendered": self.total_frames_rendered,
                "avg_pipeline_time_ms": avg_pipeline_time * 1000,
                "potential_fps": 1000 / avg_pipeline_time if avg_pipeline_time > 0 else 0,
                "frame_buffer_size": len(self.frame_buffer)
            }
        }

    def get_latest_frame(self) -> Optional[np.ndarray]:
        """获取最新渲染的帧"""
        if self.frame_buffer:
            return self.frame_buffer[-1]
        return None

    def get_frame_buffer(self) -> list:
        """获取帧缓冲区中的所有帧"""
        return list(self.frame_buffer)


class StreamingPipelineBuilder:
    """
    流式管道构建器 - 简化管道创建
    """

    def __init__(self):
        self._wenet_encoder = None
        self._dinet_model = None
        self._device = 'cuda'
        self._fp16 = True
        self._sample_rate = 16000
        self._audio_chunk_size = 1600
        self._audio_overlap = 640
        self._output_size = (256, 256)

    def with_wenet(self, encoder) -> 'StreamingPipelineBuilder':
        """设置 WeNet 编码器"""
        self._wenet_encoder = encoder
        return self

    def with_dinet(self, model) -> 'StreamingPipelineBuilder':
        """设置 DINet 模型"""
        self._dinet_model = model
        return self

    def with_device(self, device: str) -> 'StreamingPipelineBuilder':
        """设置设备"""
        self._device = device
        return self

    def with_fp16(self, enabled: bool = True) -> 'StreamingPipelineBuilder':
        """设置 FP16"""
        self._fp16 = enabled
        return self

    def with_sample_rate(self, rate: int) -> 'StreamingPipelineBuilder':
        """设置采样率"""
        self._sample_rate = rate
        return self

    def with_audio_chunk_size(self, size: int) -> 'StreamingPipelineBuilder':
        """设置音频块大小"""
        self._audio_chunk_size = size
        return self

    def with_output_size(self, size: Tuple[int, int]) -> 'StreamingPipelineBuilder':
        """设置输出尺寸"""
        self._output_size = size
        return self

    def build(self) -> StreamingPipeline:
        """构建管道"""
        if self._wenet_encoder is None:
            raise ValueError("WeNet encoder is required")
        if self._dinet_model is None:
            raise ValueError("DINet model is required")

        return StreamingPipeline(
            wenet_encoder=self._wenet_encoder,
            dinet_model=self._dinet_model,
            device=self._device,
            fp16=self._fp16,
            sample_rate=self._sample_rate,
            audio_chunk_size=self._audio_chunk_size,
            audio_overlap=self._audio_overlap,
            output_size=self._output_size
        )
