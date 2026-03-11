"""
对话管道 - 整合 ASR/LLM/TTS
"""
import os
import asyncio
import logging
from typing import AsyncGenerator, Optional, Callable, Any
from dataclasses import dataclass
from enum import Enum

import numpy as np

from .asr import ASRService, create_asr
from .llm import LLMService, create_llm
from .tts import TTSService, create_tts

logger = logging.getLogger(__name__)


class ConversationState(Enum):
    """对话状态"""
    IDLE = "idle"
    LISTENING = "listening"
    PROCESSING = "processing"
    SPEAKING = "speaking"


@dataclass
class ConversationEvent:
    """对话事件"""
    type: str  # "text_input", "text_output", "audio_output", "state_change"
    data: Any
    metadata: dict = None


class ConversationPipeline:
    """
    对话管道
    - 整合 ASR -> LLM -> TTS 流程
    - 支持事件回调
    """

    def __init__(
        self,
        asr: Optional[ASRService] = None,
        llm: Optional[LLMService] = None,
        tts: Optional[TTSService] = None,
        sample_rate: int = 16000
    ):
        """
        Args:
            asr: ASR 服务 (可选，自动创建)
            llm: LLM 服务 (可选，自动创建)
            tts: TTS 服务 (可选，自动创建)
            sample_rate: 采样率
        """
        self.sample_rate = sample_rate
        self.state = ConversationState.IDLE

        # 创建服务
        self.asr = asr
        self.llm = llm
        self.tts = tts

        # 事件回调
        self._callbacks = []

        # 音频缓冲
        self._audio_buffer = []
        self._audio_buffer_size = sample_rate * 3  # 3秒缓冲

    def add_callback(self, callback: Callable[[ConversationEvent], None]):
        """添加事件回调"""
        self._callbacks.append(callback)

    def remove_callback(self, callback: Callable[[ConversationEvent], None]):
        """移除事件回调"""
        self._callbacks.remove(callback)

    def _emit(self, event: ConversationEvent):
        """发送事件"""
        for callback in self._callbacks:
            try:
                callback(event)
            except Exception as e:
                logger.error(f"Callback error: {e}")

    def _set_state(self, state: ConversationState):
        """设置状态"""
        if self.state != state:
            self.state = state
            self._emit(ConversationEvent(
                type="state_change",
                data=state.value
            ))

    async def process_audio(self, audio_data: np.ndarray) -> AsyncGenerator[np.ndarray, None]:
        """
        处理音频输入并生成音频输出

        Args:
            audio_data: 输入音频 (16kHz, float32)

        Yields:
            输出音频片段
        """
        if self.asr is None or self.llm is None or self.tts is None:
            logger.warning("Services not initialized")
            return

        # 添加到缓冲
        self._audio_buffer.append(audio_data)
        total_samples = sum(len(a) for a in self._audio_buffer)

        # 缓冲不足，等待更多数据
        if total_samples < self._audio_buffer_size:
            return

        # 合并缓冲
        combined_audio = np.concatenate(self._audio_buffer)
        self._audio_buffer.clear()

        # ASR 识别
        self._set_state(ConversationState.LISTENING)
        try:
            text = await self.asr.recognize(combined_audio.tobytes())
            if not text or text.strip() == "":
                logger.info("ASR returned empty text")
                return

            logger.info(f"User: {text}")
            self._emit(ConversationEvent(
                type="text_input",
                data=text
            ))

        except Exception as e:
            logger.error(f"ASR error: {e}")
            return

        # LLM 生成回复
        self._set_state(ConversationState.PROCESSING)
        response_text = ""

        async for chunk in self.llm.generate(text):
            response_text += chunk

        logger.info(f"Assistant: {response_text}")
        self._emit(ConversationEvent(
            type="text_output",
            data=response_text
        ))

        # TTS 合成语音
        self._set_state(ConversationState.SPEAKING)
        chunk_size = self.sample_rate // 50  # 20ms

        async for audio_chunk in self.tts.synthesize(response_text):
            # 分块输出
            if len(audio_chunk) >= chunk_size:
                for i in range(0, len(audio_chunk), chunk_size):
                    chunk = audio_chunk[i:i + chunk_size]
                    if len(chunk) < chunk_size:
                        # 填充
                        padded = np.zeros(chunk_size, dtype=np.float32)
                        padded[:len(chunk)] = chunk
                        chunk = padded
                    self._emit(ConversationEvent(
                        type="audio_output",
                        data=chunk
                    ))
                    yield chunk

        self._set_state(ConversationState.IDLE)

    async def process_text(self, text: str) -> AsyncGenerator[np.ndarray, None]:
        """
        处理文本输入并生成音频输出

        Args:
            text: 输入文本

        Yields:
            输出音频片段
        """
        if self.llm is None or self.tts is None:
            logger.warning("LLM/TTS not initialized")
            return

        self._emit(ConversationEvent(
            type="text_input",
            data=text
        ))

        # LLM 生成回复
        self._set_state(ConversationState.PROCESSING)
        response_text = ""

        async for chunk in self.llm.generate(text):
            response_text += chunk

        logger.info(f"Assistant: {response_text}")
        self._emit(ConversationEvent(
            type="text_output",
            data=response_text
        ))

        # TTS 合成语音
        self._set_state(ConversationState.SPEAKING)
        chunk_size = self.sample_rate // 50

        async for audio_chunk in self.tts.synthesize(response_text):
            if len(audio_chunk) >= chunk_size:
                for i in range(0, len(audio_chunk), chunk_size):
                    chunk = audio_chunk[i:i + chunk_size]
                    if len(chunk) < chunk_size:
                        padded = np.zeros(chunk_size, dtype=np.float32)
                        padded[:len(chunk)] = chunk
                        chunk = padded
                    self._emit(ConversationEvent(
                        type="audio_output",
                        data=chunk
                    ))
                    yield chunk

        self._set_state(ConversationState.IDLE)

    async def text_to_audio(self, text: str) -> AsyncGenerator[np.ndarray, None]:
        """
        直接将文本转换为音频 (不经过 LLM)

        Args:
            text: 要转换的文本

        Yields:
            音频片段
        """
        if self.tts is None:
            logger.warning("TTS not initialized")
            return

        self._set_state(ConversationState.SPEAKING)
        chunk_size = self.sample_rate // 50

        async for audio_chunk in self.tts.synthesize(text):
            if len(audio_chunk) >= chunk_size:
                for i in range(0, len(audio_chunk), chunk_size):
                    chunk = audio_chunk[i:i + chunk_size]
                    if len(chunk) < chunk_size:
                        padded = np.zeros(chunk_size, dtype=np.float32)
                        padded[:len(chunk)] = chunk
                        chunk = padded
                    self._emit(ConversationEvent(
                        type="audio_output",
                        data=chunk
                    ))
                    yield chunk

        self._set_state(ConversationState.IDLE)


class ConversationPipelineBuilder:
    """对话管道构建器"""

    def __init__(self):
        self._asr = None
        self._llm = None
        self._tts = None
        self._sample_rate = 16000

    def with_asr(self, asr_type: str = "tencent", **kwargs) -> "ConversationPipelineBuilder":
        """设置 ASR"""
        self._asr = create_asr(asr_type, **kwargs)
        return self

    def with_llm(self, llm_type: str = "openai", **kwargs) -> "ConversationPipelineBuilder":
        """设置 LLM"""
        self._llm = create_llm(llm_type, **kwargs)
        return self

    def with_tts(self, tts_type: str = "edge", **kwargs) -> "ConversationPipelineBuilder":
        """设置 TTS"""
        self._tts = create_tts(tts_type, **kwargs)
        return self

    def with_sample_rate(self, sample_rate: int) -> "ConversationPipelineBuilder":
        """设置采样率"""
        self._sample_rate = sample_rate
        return self

    def build(self) -> ConversationPipeline:
        """构建管道"""
        return ConversationPipeline(
            asr=self._asr,
            llm=self._llm,
            tts=self._tts,
            sample_rate=self._sample_rate
        )

    def build_from_env(self) -> ConversationPipeline:
        """从环境变量构建管道"""
        # ASR
        asr_type = os.environ.get("ASR_TYPE", "tencent")
        try:
            self._asr = create_asr(asr_type)
        except Exception as e:
            logger.warning(f"Failed to create ASR: {e}")

        # LLM
        try:
            self._llm = create_llm("openai")
        except Exception as e:
            logger.warning(f"Failed to create LLM: {e}")

        # TTS
        tts_type = os.environ.get("TTS_TYPE", "edge")
        try:
            self._tts = create_tts(tts_type)
        except Exception as e:
            logger.warning(f"Failed to create TTS: {e}")

        return self.build()
