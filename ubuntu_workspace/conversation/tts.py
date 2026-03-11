"""
TTS 服务 - 文本转语音
参考 LiveTalking/src/core/ttsreal.py
"""
import os
import asyncio
import logging
import time
from abc import ABC, abstractmethod
from io import BytesIO
from typing import AsyncGenerator, Optional

import numpy as np
import resampy
import soundfile as sf

logger = logging.getLogger(__name__)


class TTSService(ABC):
    """TTS 服务基类"""

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate

    @abstractmethod
    async def synthesize(self, text: str) -> AsyncGenerator[np.ndarray, None]:
        """
        合成语音

        Args:
            text: 要合成的文本

        Yields:
            音频片段 (numpy array, float32)
        """
        pass

    def _resample_audio(self, audio: np.ndarray, orig_sr: int) -> np.ndarray:
        """重采样音频到目标采样率"""
        if orig_sr != self.sample_rate:
            audio = resampy.resample(audio, orig_sr, self.sample_rate)
        return audio

    def _bytes_to_audio(self, audio_bytes: bytes) -> np.ndarray:
        """将 WAV bytes 转换为 numpy array"""
        stream, sample_rate = sf.read(BytesIO(audio_bytes))
        stream = stream.astype(np.float32)

        # 单声道
        if stream.ndim > 1:
            stream = stream[:, 0]

        # 重采样
        return self._resample_audio(stream, sample_rate)


class EdgeTTS(TTSService):
    """
    Edge TTS 服务 (免费)
    参考 LiveTalking/src/core/ttsreal.py EdgeTTS
    """

    def __init__(self, voice: str = "zh-CN-YunxiNeural", sample_rate: int = 16000):
        super().__init__(sample_rate)
        self.voice = voice

    async def synthesize(self, text: str) -> AsyncGenerator[np.ndarray, None]:
        """
        使用 Edge TTS 合成语音

        Args:
            text: 要合成的文本

        Yields:
            音频片段
        """
        import edge_tts

        start_time = time.time()

        # 收集所有音频数据
        audio_buffer = BytesIO()
        communicate = edge_tts.Communicate(text, self.voice)

        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_buffer.write(chunk["data"])

        if audio_buffer.getbuffer().nbytes == 0:
            logger.error("Edge TTS returned no audio")
            return

        logger.info(f"Edge TTS synthesis time: {time.time() - start_time:.3f}s")

        # 转换为 numpy array
        audio_buffer.seek(0)
        audio = self._bytes_to_audio(audio_buffer.getvalue())

        # 分块输出 (20ms per chunk)
        chunk_size = self.sample_rate // 50  # 320 samples
        for i in range(0, len(audio), chunk_size):
            yield audio[i:i + chunk_size]


class DoubaoTTS(TTSService):
    """
    豆包 TTS 服务
    参考 LiveTalking/src/core/ttsreal.py DoubaoTTS
    """

    def __init__(
        self,
        appid: Optional[str] = None,
        access_token: Optional[str] = None,
        voice_id: Optional[str] = None,
        resource_id: Optional[str] = None,
        sample_rate: int = 16000
    ):
        super().__init__(sample_rate)

        # 从环境变量加载配置
        self.appid = appid or os.environ.get("DOUBAO_APPID")
        self.access_token = access_token or os.environ.get("DOUBAO_ACCESS_TOKEN")
        self.voice_id = voice_id or os.environ.get("DOUBAO_VOICE_ID", "zh_female_tianxinxiaomei_emo_v2_mars_bigtts")
        self.resource_id = resource_id or os.environ.get("DOUBAO_RESOURCE_ID", "seed-tts-1.0")

        if not self.appid or not self.access_token:
            raise RuntimeError("DOUBAO_APPID and DOUBAO_ACCESS_TOKEN must be set")

        self._url = "https://openspeech.bytedance.com/api/v1/tts"
        logger.info(f"DoubaoTTS initialized: appid={self.appid}, voice={self.voice_id}")

    async def synthesize(self, text: str) -> AsyncGenerator[np.ndarray, None]:
        """
        使用豆包 TTS 合成语音

        Args:
            text: 要合成的文本

        Yields:
            音频片段
        """
        import httpx

        start_time = time.time()

        headers = {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json"
        }

        payload = {
            "app": {
                "appid": self.appid,
                "token": "access_token",
                "cluster": "volcano_tts"
            },
            "user": {
                "uid": "heygem"
            },
            "audio": {
                "voice_type": self.voice_id,
                "encoding": "wav",
                "sample_rate": self.sample_rate,
                "speed_ratio": 1.0,
                "volume_ratio": 1.0,
                "pitch_ratio": 1.0
            },
            "request": {
                "reqid": str(int(time.time() * 1000)),
                "text": text,
                "text_type": "plain",
                "operation": "query",
                "with_frontend": 1,
                "frontend_type": "unitTson"
            }
        }

        async with httpx.AsyncClient() as client:
            response = await client.post(
                self._url,
                headers=headers,
                json=payload,
                timeout=30.0
            )

            if response.status_code != 200:
                logger.error(f"Doubao TTS error: {response.status_code} - {response.text}")
                return

            result = response.json()

            if "data" not in result:
                logger.error(f"Doubao TTS no data: {result}")
                return

            # 解码 base64 音频
            import base64
            audio_bytes = base64.b64decode(result["data"])

            logger.info(f"Doubao TTS synthesis time: {time.time() - start_time:.3f}s")

            # 转换为 numpy array
            audio = self._bytes_to_audio(audio_bytes)

            # 分块输出
            chunk_size = self.sample_rate // 50
            for i in range(0, len(audio), chunk_size):
                yield audio[i:i + chunk_size]


class TTSPipeline:
    """
    TTS 管道 - 管理文本队列和音频输出
    """

    def __init__(self, tts: TTSService, chunk_size: int = 320):
        """
        Args:
            tts: TTS 服务实例
            chunk_size: 每个音频块的大小 (samples)
        """
        self.tts = tts
        self.chunk_size = chunk_size
        self.sample_rate = tts.sample_rate

    async def process_text(self, text: str) -> AsyncGenerator[np.ndarray, None]:
        """
        处理文本并生成音频块

        Args:
            text: 输入文本

        Yields:
            固定大小的音频块
        """
        buffer = np.array([], dtype=np.float32)

        async for audio_chunk in self.tts.synthesize(text):
            buffer = np.concatenate([buffer, audio_chunk])

            # 输出完整块
            while len(buffer) >= self.chunk_size:
                yield buffer[:self.chunk_size]
                buffer = buffer[self.chunk_size:]

        # 输出剩余部分 (填充零)
        if len(buffer) > 0:
            padded = np.zeros(self.chunk_size, dtype=np.float32)
            padded[:len(buffer)] = buffer
            yield padded


def create_tts(
    tts_type: str = "edge",
    **kwargs
) -> TTSService:
    """
    创建 TTS 服务

    Args:
        tts_type: TTS 类型 (edge, doubao, tencent)
        **kwargs: 传递给 TTS 服务的参数

    Returns:
        TTS 服务实例
    """
    tts_type = tts_type.lower()

    if tts_type == "edge" or tts_type == "edgetts":
        voice = kwargs.get('voice') or os.environ.get("EDGE_TTS_VOICE", "zh-CN-YunxiNeural")
        return EdgeTTS(voice=voice)
    elif tts_type == "doubao":
        return DoubaoTTS(**kwargs)
    else:
        raise ValueError(f"Unsupported TTS type: {tts_type}")
