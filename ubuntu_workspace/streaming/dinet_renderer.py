"""
DINet 流式渲染器 - 实现单帧实时视频生成
"""
import torch
import numpy as np
import cv2
from typing import Optional, Tuple, Union
import time


class DINetStreamRenderer:
    """
    流式 DINet 渲染器
    - 单帧推理
    - 支持预计算的人脸特征缓存
    - 支持 FP16 加速
    """
    
    def __init__(
        self,
        dinet_model,
        device: str = 'cuda',
        fp16: bool = True,
        output_size: Tuple[int, int] = (256, 256)
    ):
        """
        Args:
            dinet_model: DINet 模型
            device: 设备
            fp16: 是否使用 FP16
            output_size: 输出帧尺寸 (H, W)
        """
        self.model = dinet_model
        self.device = device
        self.fp16 = fp16 and device == 'cuda'
        self.output_size = output_size
        
        # 统计信息
        self.total_frames = 0
        self.total_inference_time = 0.0
        
        # 参考帧缓存 (旧的单帧逻辑保留，作为 fallback)
        self.reference_frame = None
        self.reference_face_tensor = None
        
        # 视频序列缓存 (新增的高阶动态驱动逻辑)
        self.source_face_tensors = None
        self.source_frame_index = 0
        
    def set_reference_frame(self, frame: np.ndarray) -> bool:
        """
        设置参考帧（数字人的基准图像）
        
        Args:
            frame: BGR 或 RGB 格式的 numpy 数组 (H, W, 3)
            
        Returns:
            是否成功
        """
        if frame is None or frame.size == 0:
            return False
            
        # 转换为 RGB 
        # opencv 默认加载是 BGR，这里为了统一，传入的如果是 BGR 就需要转换
        # 这里为了简单起见，强制转换为 RGB。外部如果传入的是 RGB 可以先转 BGR 再调用此方法，或者在这里做更严谨的判断
        # 由于系统主要使用 cv2 读取，默认当做 BGR 处理。
        if frame.shape[2] == 3:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        else:
            frame_rgb = frame
        
        # 调整大小到模型输入尺寸
        h, w = self.output_size
        frame_resized = cv2.resize(frame_rgb, (w, h))
        
        # 转换为 tensor: (1, 3, H, W)
        frame_tensor = torch.from_numpy(frame_resized).permute(2, 0, 1).float() / 255.0
        frame_tensor = frame_tensor.unsqueeze(0)  # (1, 3, H, W)
        
        self.reference_frame = frame_resized
        self.reference_face_tensor = frame_tensor.to(self.device)
        
        if self.fp16:
            self.reference_face_tensor = self.reference_face_tensor.half()
            
        return True
    
    def render_frame(
        self,
        audio_feature: torch.Tensor,
        source_frame: Optional[torch.Tensor] = None
    ) -> np.ndarray:
        """
        渲染单帧
        
        Args:
            audio_feature: DINet 音频特征 (1, 256, T)
            source_frame: 可选的源帧 tensor，默认使用参考帧
            
        Returns:
            渲染后的帧 (H, W, 3) uint8 RGB
        """
        if self.reference_face_tensor is None:
            raise ValueError("Reference frame not set. Call set_reference_frame() or set_source_video() first.")
        
        # 使用动态序列源帧，如果没有提供专门的 source_frame，并且有提取的高效数组，就开始循环驱动它
        if source_frame is not None:
            source = source_frame
        elif self.source_face_tensors and len(self.source_face_tensors) > 0:
            # 取模循环使用提取出的自然帧列表
            idx = self.source_frame_index % len(self.source_face_tensors)
            source = self.source_face_tensors[idx]
            self.source_frame_index += 1
        else:
            # 退化回到静态生成逻辑
            source = self.reference_face_tensor
        
        # 确保输入格式正确
        if audio_feature.dim() == 2:
            audio_feature = audio_feature.unsqueeze(0)
        
        # 确保在正确的设备上
        audio_feature = audio_feature.to(self.device)
        if self.fp16 and audio_feature.dtype != torch.float16:
            audio_feature = audio_feature.half()
        
        # 推理
        start_time = time.time()
        
        with torch.no_grad():
            output = self.model(source, self.reference_face_tensor, audio_feature)
        
        inference_time = time.time() - start_time
        
        # 后处理
        # output shape: (1, 3, H, W), 范围 [0, 1]
        output_np = output.squeeze(0).permute(1, 2, 0).cpu().numpy()  # (H, W, 3)
        output_np = (output_np * 255).astype(np.uint8)  # 转换为 0-255
        output_np = np.clip(output_np, 0, 255)
        
        # 更新统计
        self.total_frames += 1
        self.total_inference_time += inference_time
        
        return output_np
    
    def set_source_video(self, frames: list) -> bool:
        """
        设置连续视频帧作为动态生成的驱动源（闭眼/眨眼/轻微摆头自然表现）
        
        Args:
            frames: 包含一系 BGR/RGB numpy 数组的 list [(H, W, 3), ...]
            
        Returns:
            是否成功
        """
        if not frames or len(frames) == 0:
            return False
            
        tensor_list = []
        h, w = self.output_size
        
        # 批量处理至显存
        for frame in frames:
            if frame.shape[2] == 3:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            else:
                frame_rgb = frame
                
            frame_resized = cv2.resize(frame_rgb, (w, h))
            frame_tensor = torch.from_numpy(frame_resized).permute(2, 0, 1).float() / 255.0
            frame_tensor = frame_tensor.unsqueeze(0).to(self.device)
            
            if self.fp16:
                frame_tensor = frame_tensor.half()
                
            tensor_list.append(frame_tensor)
            
        self.source_face_tensors = tensor_list
        self.source_frame_index = 0
        
        # 为了兼容性，把第一帧也同步设置为静态的参考帧
        self.set_reference_frame(frames[0])
        
        return True

    def render_frames_batch(
        self,
        audio_features: torch.Tensor,
        source_frames: Optional[torch.Tensor] = None
    ) -> np.ndarray:
        """
        批量渲染多帧
        
        Args:
            audio_features: DINet 音频特征 (N, 256, T) 或 (1, N, 256, T)
            source_frames: 可选的源帧 tensor (N, 3, H, W)
            
        Returns:
            渲染后的帧序列 (N, H, W, 3) uint8 RGB
        """
        batch_size = audio_features.shape[0] if audio_features.dim() == 4 else 1
        
        # 如果是单一批， 调用单帧渲染
        if batch_size == 1:
            frame = self.render_frame(audio_features, source_frames)
            return frame.unsqueeze(0)
        
        # 批量处理
        results = []
        for i in range(batch_size):
                audio_feat = audio_features[i:i+1] if audio_features.dim() == 4 else audio_features
                source = source_frames[i] if source_frames is not None else None
                
                frame = self.render_frame(audio_feat, source)
                results.append(frame)
        
        return np.array(results)
    
    @property
    def stats(self) -> dict:
        """获取统计信息"""
        avg_inference_time = (
            self.total_inference_time / self.total_frames 
            if self.total_frames > 0 else 0.0
        )
        return {
            "total_frames": self.total_frames,
            "total_inference_time": self.total_inference_time,
            "avg_inference_time_ms": avg_inference_time * 1000,
            "fps_potential": 1000 / avg_inference_time if avg_inference_time > 0 else 0
        }
