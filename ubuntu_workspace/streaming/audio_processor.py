"""
流式音频处理器 - 实现滑动窗口的 WeNet PPG 特征提取
"""
import numpy as np
import torch
import librosa
from collections import deque
from typing import Optional, Tuple
import time


class AudioStreamProcessor:
    """
    流式音频处理器
    - 使用滑动窗口处理音频块
    - 保留历史上下文以实现连续的特征提取
    - 支持 FP16 加速
    """
    
    def __init__(
        self,
        wenet_encoder,
        device: str = 'cuda',
        sample_rate: int = 16000,
        chunk_size: int = 1600,  # 100ms @ 16kHz
        overlap_size: int = 640,  # 40ms overlap
        fp16: bool = True
    ):
        """
        Args:
            wenet_encoder: WeNet ConformerEncoder 模型
            device: 设备 ('cuda' or 'cpu')
            sample_rate: 采样率
            chunk_size: 每次处理的音频样本数
            overlap_size: 重叠样本数 (用于连续性)
            fp16: 是否使用 FP16
        """
        self.encoder = wenet_encoder
        self.device = device
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.overlap_size = overlap_size
        self.fp16 = fp16 and device == 'cuda'
        
        # 音频缓冲区 - 保留历史音频用于重叠
        self.audio_buffer = deque(maxlen=chunk_size * 10)  # 保留约1秒历史
        
        # 特征缓冲区
        self.feature_buffer = deque()
        
        # MFCC 参数
        self.n_fft = 1024
        self.hop_length = 160
        self.n_mels = 80
        
        # 统计信息
        self.total_chunks = 0
        self.total_inference_time = 0.0
        
    def reset(self):
        """重置处理器状态"""
        self.audio_buffer.clear()
        self.feature_buffer.clear()
        self.total_chunks = 0
        self.total_inference_time = 0.0
        
    def _extract_mel(self, audio: np.ndarray) -> np.ndarray:
        """提取 Mel 频谱特征"""
        # 确保 audio 长度足够
        if len(audio) < self.n_fft:
            audio = np.pad(audio, (0, self.n_fft - len(audio)))
        
        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_normalized = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-8)
        
        return mel_normalized.T  # (T, 80)
    
    def process_chunk(self, audio_chunk: np.ndarray) -> Optional[torch.Tensor]:
        """
        处理单个音频块
        
        Args:
            audio_chunk: 音频样本数组 (int16 or float32)
            
        Returns:
            PPG 特征张量 (1, T, 256) 或 None (如果缓冲不足)
        """
        start_time = time.time()
        
        # 转换为 float32
        if audio_chunk.dtype == np.int16:
            audio_chunk = audio_chunk.astype(np.float32) / 32768.0
        
        # 添加到缓冲区
        self.audio_buffer.extend(audio_chunk)
        
        # 检查是否有足够的音频进行处理
        buffer_size = len(self.audio_buffer)
        if buffer_size < self.chunk_size + self.overlap_size:
            return None
        
        # 提取处理窗口 (包含重叠)
        # 使用窗口: [overlap_size历史 + chunk_size新数据]
        process_window = np.array(list(self.audio_buffer)[-self.chunk_size - self.overlap_size:])
        
        # 提取 Mel 特征
        mel_features = self._extract_mel(process_window)
        
        # 转换为张量
        mel_tensor = torch.from_numpy(mel_features).unsqueeze(0).to(self.device)
        mel_length = torch.tensor([mel_features.shape[0]], device=self.device)
        
        if self.fp16:
            mel_tensor = mel_tensor.half()
        
        # WeNet 推理
        with torch.no_grad():
            ppg, _ = self.encoder(mel_tensor, mel_length)
        
        # 去除重叠部分的特征 (只返回新部分)
        # 计算新特征的数量
        new_frames = self.chunk_size // self.hop_length
        overlap_frames = self.overlap_size // self.hop_length
        
        # 返回去除重叠的特征
        ppg_new = ppg[:, overlap_frames:, :]
        
        # 从缓冲区移除已处理的音频 (保留重叠部分)
        for _ in range(self.chunk_size):
            if self.audio_buffer:
                self.audio_buffer.popleft()
        
        inference_time = time.time() - start_time
        self.total_inference_time += inference_time
        self.total_chunks += 1
        
        return ppg_new
    
    def get_ppg_for_dinet(self, ppg: torch.Tensor, target_frames: int = 20) -> torch.Tensor:
        """
        将 PPG 特征转换为 DINet 输入格式
        
        Args:
            ppg: PPG 特征 (1, T, 256)
            target_frames: 目标帧数
            
        Returns:
            DINet 输入格式 (1, 256, target_frames)
        """
        # ppg shape: (1, T, 256) -> 需要 (1, 256, target_frames)
        ppg_squeezed = ppg.squeeze(0)  # (T, 256)
        
        T = ppg_squeezed.shape[0]
        if T >= target_frames:
            audio_feature = ppg_squeezed[:target_frames, :].T.unsqueeze(0)
        else:
            # 填充
            pad_size = target_frames - T
            audio_feature = torch.nn.functional.pad(
                ppg_squeezed.T, (0, pad_size)
            ).unsqueeze(0)
        
        if self.fp16:
            audio_feature = audio_feature.half()
            
        return audio_feature.to(self.device)
    
    @property
    def stats(self) -> dict:
        """获取统计信息"""
        avg_inference_time = (
            self.total_inference_time / self.total_chunks 
            if self.total_chunks > 0 else 0.0
        )
        return {
            "total_chunks": self.total_chunks,
            "total_inference_time": self.total_inference_time,
            "avg_inference_time_ms": avg_inference_time * 1000,
            "buffer_size": len(self.audio_buffer)
        }
