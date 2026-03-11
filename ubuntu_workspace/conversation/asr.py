"""
ASR 服务 - 语音识别
参考 LiveTalking 实现
"""
import os
import base64
import hashlib
import hmac
import json
import time
import uuid
import asyncio
import logging
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from io import BytesIO
from typing import Optional, Tuple, Dict

import numpy as np

logger = logging.getLogger(__name__)


class ASRService(ABC):
    """ASR 服务基类"""

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate

    @abstractmethod
    async def recognize(self, audio_data: bytes) -> str:
        """
        识别音频

        Args:
            audio_data: 音频数据 (bytes 或 numpy array)

        Returns:
            识别的文本
        """
        pass

    def _pcm_to_wav_bytes(self, audio_data: np.ndarray, sample_rate: int = 16000) -> bytes:
        """将 PCM 数据转换为 WAV bytes"""
        import wave

        # 确保是 numpy array
        if not hasattr(audio_data, 'dtype'):
            audio_data = np.array(audio_data, dtype=np.float32)

        # float -> int16
        if np.issubdtype(audio_data.dtype, np.floating):
            int16_data = np.clip(audio_data * 32767, -32768, 32767).astype(np.int16)
        else:
            int16_data = audio_data.astype(np.int16)

        buf = BytesIO()
        with wave.open(buf, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(int16_data.tobytes())

        return buf.getvalue()

    def _convert_audio_format(self, audio_bytes: bytes) -> bytes:
        """转换音频格式为 WAV"""
        def _is_wav(b: bytes) -> bool:
            return len(b) >= 12 and b[0:4] == b"RIFF" and b[8:12] == b"WAVE"

        def _is_webm(b: bytes) -> bool:
            return len(b) >= 4 and b[0:4] == b'\x1a\x45\xdf\xa3'

        def _is_mp3(b: bytes) -> bool:
            return len(b) >= 3 and (b[0:3] == b"ID3" or (b[0] == 0xFF and (b[1] & 0xE0) == 0xE0))

        if _is_webm(audio_bytes) or _is_mp3(audio_bytes):
            try:
                from pydub import AudioSegment
                audio = AudioSegment.from_file(BytesIO(audio_bytes))
                audio = audio.set_frame_rate(self.sample_rate).set_channels(1)
                out = BytesIO()
                audio.export(out, format="wav")
                return out.getvalue()
            except Exception as e:
                logger.error(f"Audio conversion failed: {e}")

        if _is_wav(audio_bytes):
            # 检查是否需要重采样
            try:
                from pydub import AudioSegment
                audio = AudioSegment.from_wav(BytesIO(audio_bytes))
                if audio.frame_rate != self.sample_rate or audio.channels != 1:
                    audio = audio.set_frame_rate(self.sample_rate).set_channels(1)
                    out = BytesIO()
                    audio.export(out, format="wav")
                    return out.getvalue()
            except Exception:
                pass

        return audio_bytes


class TencentASR(ASRService):
    """
    腾讯云 ASR 服务
    参考 LiveTalking/src/core/tencentasr.py
    """

    def __init__(self):
        super().__init__()
        self._url = "https://asr.tencentcloudapi.com"
        self._secret_id = None
        self._secret_key = None
        self._engine_model_type = "16k_zh"
        self._load_credentials()

    def _load_credentials(self):
        """从环境变量加载凭证"""
        self._secret_id = os.environ.get("TENCENT_ASR_SECRET_ID")
        self._secret_key = os.environ.get("TENCENT_ASR_SECRET_KEY")

        if not self._secret_id or not self._secret_key:
            raise RuntimeError(
                "Tencent ASR credentials not provided. "
                "Set TENCENT_ASR_SECRET_ID and TENCENT_ASR_SECRET_KEY"
            )

        self._secret_id = self._secret_id.strip()
        self._secret_key = self._secret_key.strip()
        logger.info(f"TencentASR initialized with secret_id: {self._secret_id[:8]}...")

    def _sign(self, key: bytes, msg: str) -> bytes:
        """HMAC-SHA256 签名"""
        return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()

    def _build_request(self, audio_data: str) -> Tuple[Dict, str]:
        """构建腾讯云 ASR 请求"""
        service = "asr"
        host = "asr.tencentcloudapi.com"
        version = "2019-06-14"
        action = "SentenceRecognition"
        algorithm = "TC3-HMAC-SHA256"
        timestamp = int(time.time())
        date = datetime.fromtimestamp(timestamp, timezone.utc).strftime("%Y-%m-%d")

        params = {
            "ProjectId": 0,
            "SubServiceType": 2,
            "EngSerViceType": self._engine_model_type,
            "SourceType": 1,
            "VoiceFormat": "wav",
            "UsrAudioKey": str(uuid.uuid4()),
            "Data": audio_data,
            "DataLen": len(base64.b64decode(audio_data)),
        }

        payload = json.dumps(params, separators=(',', ':'), ensure_ascii=False)
        canonical_headers = f"content-type:application/json\nhost:{host}\n"
        signed_headers = "content-type;host"
        hashed_payload = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        canonical_request = f"POST\n/\n\n{canonical_headers}\n{signed_headers}\n{hashed_payload}"
        credential_scope = f"{date}/{service}/tc3_request"
        hashed_request = hashlib.sha256(canonical_request.encode("utf-8")).hexdigest()
        string_to_sign = f"{algorithm}\n{timestamp}\n{credential_scope}\n{hashed_request}"

        secret_date = self._sign(("TC3" + self._secret_key).encode("utf-8"), date)
        secret_service = self._sign(secret_date, service)
        secret_signing = self._sign(secret_service, "tc3_request")
        signature = hmac.new(secret_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()

        authorization = f"{algorithm} Credential={self._secret_id}/{credential_scope}, SignedHeaders={signed_headers}, Signature={signature}"

        headers = {
            "Authorization": authorization,
            "Content-Type": "application/json",
            "Host": host,
            "X-TC-Action": action,
            "X-TC-Timestamp": str(timestamp),
            "X-TC-Version": version,
            "X-TC-Region": "ap-beijing"
        }

        return headers, payload

    async def recognize(self, audio_data) -> str:
        """
        识别音频

        Args:
            audio_data: 音频数据 (bytes, numpy array, 或 list)

        Returns:
            识别的文本
        """
        import httpx

        # 处理输入
        if hasattr(audio_data, 'dtype') or isinstance(audio_data, (list, tuple)):
            wav_bytes = self._pcm_to_wav_bytes(np.array(audio_data, dtype=np.float32))
        elif isinstance(audio_data, bytes):
            wav_bytes = self._convert_audio_format(audio_data)
        else:
            raise ValueError(f"Unsupported audio data type: {type(audio_data)}")

        audio_base64 = base64.b64encode(wav_bytes).decode("utf-8")
        headers, payload = self._build_request(audio_base64)

        async with httpx.AsyncClient() as client:
            response = await client.post(self._url, headers=headers, data=payload, timeout=10.0)

            if response.status_code != 200:
                raise RuntimeError(f"Tencent ASR API error: {response.status_code}")

            result = response.json()

            if "Response" in result:
                response_body = result["Response"]
            else:
                response_body = result

            if "Error" in response_body:
                raise RuntimeError(f"Tencent ASR error: {response_body['Error']}")

            # 提取识别结果
            transcript = None
            for key in ("Result", "Text", "Transcript"):
                if isinstance(response_body.get(key), str):
                    transcript = response_body[key]
                    break

            if transcript is None:
                raise RuntimeError(f"No transcript in response: {response_body}")

            logger.info(f"ASR recognized: {transcript}")
            return transcript


def create_asr(asr_type: str = "tencent") -> ASRService:
    """
    创建 ASR 服务

    Args:
        asr_type: ASR 类型 (tencent, funasr, etc.)

    Returns:
        ASR 服务实例
    """
    if asr_type == "tencent":
        return TencentASR()
    else:
        raise ValueError(f"Unsupported ASR type: {asr_type}")
