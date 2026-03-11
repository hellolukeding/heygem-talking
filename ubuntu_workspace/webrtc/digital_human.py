"""
数字人渲染模块 - 使用 DINet 模型进行实时渲染
"""
import os
import sys
import torch
import numpy as np
import cv2
import logging
from typing import Optional, Tuple
import time
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger(__name__)


class DINetDigitalHuman:
    """
    基于 DINet 的数字人渲染器
    - 使用深度学习模型生成逼真的面部动画
    - 支持音频特征驱动的嘴部同步
    """

    def __init__(
        self,
        ref_image_path: str = None,
        output_size: Tuple[int, int] = (256, 256),
        device: str = 'cuda',
        fp16: bool = True
    ):
        self.output_size = output_size
        self.device = device
        self.fp16 = fp16 and device == 'cuda'
        self.frame_count = 0
        self.last_energy = 0.0

        # 模型组件
        self.dinet_model = None
        self.ref_frame = None
        self.ref_tensor = None

        # 音频特征缓冲
        self.audio_feature_buffer = []
        self.audio_feature_dim = 256
        self.audio_feature_frames = 20  # DINet 需要的帧数

        # 加载模型和参考图像
        self._load_models()
        self._load_reference(ref_image_path)

    def _load_models(self):
        """加载 DINet 模型"""
        try:
            # 检测 CUDA 可用性
            if self.device == 'cuda':
                if not torch.cuda.is_available():
                    logger.warning("CUDA not available, falling back to CPU")
                    self.device = 'cpu'
                    self.fp16 = False
                else:
                    # 检查 GPU 兼容性 (RTX 5090 需要更新的 PyTorch)
                    try:
                        test_tensor = torch.zeros(1, device='cuda')
                        # 尝试一个简单操作
                        _ = test_tensor + 1
                        del test_tensor
                    except Exception as cuda_err:
                        logger.warning(f"CUDA test failed: {cuda_err}, falling back to CPU")
                        self.device = 'cpu'
                        self.fp16 = False

            # 使用独立的 DINet 实现 (简化版，避免 .pyc 依赖)
            from .dinet_model import DINetV1 as DINetV1Simple

            # 创建模型
            self.dinet_model = DINetV1Simple(
                source_channel=3,
                ref_channel=3,
                audio_channel=self.audio_feature_dim
            )

            # 加载预训练权重
            checkpoint_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "core/landmark2face_wy/checkpoints/anylang/dinet_v1_20240131.pth"
            )

            if os.path.exists(checkpoint_path):
                logger.info(f"Loading DINet checkpoint from {checkpoint_path}")
                checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

                if 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                elif 'model' in checkpoint:
                    state_dict = checkpoint['model']
                else:
                    state_dict = checkpoint

                # 移除 'module.' 前缀
                new_state_dict = {}
                for k, v in state_dict.items():
                    name = k.replace('module.', '') if k.startswith('module.') else k
                    new_state_dict[name] = v

                self.dinet_model.load_state_dict(new_state_dict, strict=False)
                logger.info("DINet model loaded successfully")
            else:
                logger.warning(f"DINet checkpoint not found at {checkpoint_path}")

            # 移动到设备
            self.dinet_model = self.dinet_model.to(self.device)
            self.dinet_model.eval()

            if self.fp16:
                self.dinet_model = self.dinet_model.half()

            logger.info(f"DINet model ready on {self.device}, fp16={self.fp16}")

        except Exception as e:
            logger.error(f"Failed to load DINet model: {e}")
            import traceback
            traceback.print_exc()
            self.dinet_model = None

    def _load_reference(self, ref_path: str):
        """加载参考图像"""
        default_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "reference_face.jpg"
        )

        path = ref_path if ref_path and os.path.exists(ref_path) else default_path

        if os.path.exists(path):
            self.ref_frame = cv2.imread(path)
            if self.ref_frame is not None:
                self.ref_frame = cv2.cvtColor(self.ref_frame, cv2.COLOR_BGR2RGB)
                self.ref_frame = cv2.resize(self.ref_frame, (self.output_size[1], self.output_size[0]))

                # 转换为 tensor
                self.ref_tensor = torch.from_numpy(self.ref_frame).permute(2, 0, 1).float() / 255.0
                self.ref_tensor = self.ref_tensor.unsqueeze(0).to(self.device)  # (1, 3, H, W)

                if self.fp16:
                    self.ref_tensor = self.ref_tensor.half()

                logger.info(f"Loaded reference face from {path}")
                return

        logger.warning("No reference image, creating default avatar")
        self._create_default_avatar()

    def _create_default_avatar(self):
        """创建默认头像"""
        h, w = self.output_size
        frame = np.zeros((h, w, 3), dtype=np.uint8)

        # 渐变背景
        for i in range(h):
            intensity = int(40 + 30 * (1 - i / h))
            frame[i, :] = [intensity, intensity + 20, intensity + 40]

        # 绘制简单脸部轮廓
        center_x, center_y = w // 2, h // 2
        cv2.ellipse(frame, (center_x, center_y), (80, 100), 0, 0, 360, (200, 180, 160), -1)

        # 眼睛
        cv2.ellipse(frame, (center_x - 30, center_y - 20), (15, 10), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(frame, (center_x + 30, center_y - 20), (15, 10), 0, 0, 360, (255, 255, 255), -1)
        cv2.circle(frame, (center_x - 30, center_y - 20), 5, (30, 30, 30), -1)
        cv2.circle(frame, (center_x + 30, center_y - 20), 5, (30, 30, 30), -1)

        # 鼻子
        cv2.line(frame, (center_x, center_y - 5), (center_x, center_y + 20), (180, 150, 130), 2)

        # 嘴部
        cv2.ellipse(frame, (center_x, center_y + 40), (35, 5), 0, 0, 360, (180, 100, 100), -1)

        # 眉毛
        cv2.ellipse(frame, (center_x - 30, center_y - 40), (20, 5), -10, 0, 360, (100, 80, 60), -1)
        cv2.ellipse(frame, (center_x + 30, center_y - 40), (20, 5), 10, 0, 360, (100, 80, 60), -1)

        self.ref_frame = frame

        # 转换为 tensor
        self.ref_tensor = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
        self.ref_tensor = self.ref_tensor.unsqueeze(0).to(self.device)

        if self.fp16:
            self.ref_tensor = self.ref_tensor.half()

    def _generate_audio_feature(self, audio_energy: float) -> torch.Tensor:
        """
        根据音频能量生成简化的音频特征
        在实际应用中，这里应该使用 WeNet 提取的真实 PPG 特征
        """
        # 创建基于能量的伪音频特征
        # shape: (1, 256, 20)
        feature = torch.zeros(1, self.audio_feature_dim, self.audio_feature_frames)

        # 使用能量调制特征
        # 低频部分受能量影响更大（模拟嘴部动作）
        for t in range(self.audio_feature_frames):
            # 基础特征 + 能量调制
            energy_mod = audio_energy * (1 + 0.3 * math.sin(t * 0.5 + self.frame_count * 0.1))
            feature[0, :128, t] = energy_mod * 0.5  # 低频部分
            feature[0, 128:, t] = 0.1 * math.sin(t * 0.3)  # 高频部分（背景）

        feature = feature.to(self.device)
        if self.fp16:
            feature = feature.half()

        return feature

    def render_frame(self, audio_chunk=None, audio_energy: float = None) -> np.ndarray:
        """
        渲染一帧

        Args:
            audio_chunk: 音频数据 (用于驱动动画)
            audio_energy: 直接传入的音频能量值 (0.0 - 1.0)

        Returns:
            渲染后的帧 (H, W, 3) uint8 RGB
        """
        if self.ref_tensor is None:
            self._create_default_avatar()

        # 计算音频能量
        if audio_energy is not None:
            energy = float(audio_energy)
        elif audio_chunk is not None and hasattr(audio_chunk, '__len__') and len(audio_chunk) > 0:
            if isinstance(audio_chunk, np.ndarray):
                if audio_chunk.dtype == np.int16:
                    audio_float = audio_chunk.astype(np.float32) / 32768.0
                else:
                    audio_float = audio_chunk
                energy = np.sqrt(np.mean(audio_float ** 2))
            else:
                energy = 0.0
        else:
            energy = 0.0

        # 平滑能量
        self.last_energy = self.last_energy * 0.7 + energy * 0.3

        # 使用 DINet 渲染（如果模型可用）
        if self.dinet_model is not None:
            try:
                return self._render_with_dinet(self.last_energy)
            except Exception as e:
                logger.error(f"DINet render error: {e}")
                # 回退到简单渲染

        # 简单渲染（回退方案）
        return self._render_simple(self.last_energy)

    def _render_with_dinet(self, audio_energy: float) -> np.ndarray:
        """使用 DINet 模型渲染"""
        start_time = time.time()

        # 生成音频特征
        audio_feature = self._generate_audio_feature(audio_energy)

        # DINet 推理
        with torch.no_grad():
            output = self.dinet_model(self.ref_tensor, self.ref_tensor, audio_feature)

        # 后处理
        # output shape: (1, 3, H, W), 范围 [0, 1]
        output_np = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
        output_np = (output_np * 255).astype(np.uint8)
        output_np = np.ascontiguousarray(np.clip(output_np, 0, 255))

        inference_time = time.time() - start_time

        # 添加调试信息
        cv2.putText(
            output_np,
            f"DINet | {inference_time*1000:.1f}ms | E:{audio_energy:.2f}",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 0),
            1
        )

        self.frame_count += 1
        return output_np

    def _render_simple(self, audio_energy: float) -> np.ndarray:
        """简单渲染（回退方案）"""
        frame = self.ref_frame.copy()
        h, w = self.output_size

        # 基于能量计算嘴部开合度
        mouth_open = min(1.0, audio_energy * 10)

        # 绘制动态嘴部
        center_x = w // 2
        center_y = h // 2 + 40

        mouth_height = int(5 + 15 * mouth_open)

        cv2.ellipse(
            frame,
            (center_x, center_y),
            (35, mouth_height),
            0, 0, 360,
            (180, 100, 100),
            -1
        )

        # 添加微小的头部运动
        if mouth_open > 0.1:
            offset_x = int(2 * math.sin(self.frame_count * 0.2))
            offset_y = int(1 * math.sin(self.frame_count * 0.3))
            M = np.float32([[1, 0, offset_x], [0, 1, offset_y]])
            frame = cv2.warpAffine(frame, M, (w, h))

        # 添加调试信息
        cv2.putText(
            frame,
            f"Simple | E:{audio_energy:.2f}",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (150, 150, 150),
            1
        )

        self.frame_count += 1
        return frame

    @property
    def is_ready(self) -> bool:
        return self.ref_tensor is not None

    @property
    def has_dinet(self) -> bool:
        return self.dinet_model is not None


class SimpleDigitalHuman:
    """
    简化版数字人渲染器（备用）
    - 使用静态参考图像
    - 根据音频能量生成嘴部动画
    """

    def __init__(
        self,
        ref_image_path: str = None,
        output_size: Tuple[int, int] = (256, 256)
    ):
        self.output_size = output_size
        self.ref_frame = None
        self.frame_count = 0
        self.last_energy = 0.0
        self._load_reference(ref_image_path)

    def _load_reference(self, ref_path: str):
        """加载参考图像"""
        default_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "reference_face.jpg"
        )

        path = ref_path if ref_path and os.path.exists(ref_path) else default_path

        if os.path.exists(path):
            self.ref_frame = cv2.imread(path)
            if self.ref_frame is not None:
                self.ref_frame = cv2.cvtColor(self.ref_frame, cv2.COLOR_BGR2RGB)
                self.ref_frame = cv2.resize(self.ref_frame, (self.output_size[1], self.output_size[0]))
                logger.info(f"Loaded reference face from {path}")
                return

        logger.warning("No reference image, creating default avatar")
        self._create_default_avatar()

    def _create_default_avatar(self):
        """创建默认头像"""
        h, w = self.output_size
        frame = np.zeros((h, w, 3), dtype=np.uint8)

        for i in range(h):
            intensity = int(40 + 30 * (1 - i / h))
            frame[i, :] = [intensity, intensity + 20, intensity + 40]

        center_x, center_y = w // 2, h // 2
        cv2.ellipse(frame, (center_x, center_y), (80, 100), 0, 0, 360, (200, 180, 160), -1)
        cv2.ellipse(frame, (center_x - 30, center_y - 20), (15, 10), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(frame, (center_x + 30, center_y - 20), (15, 10), 0, 0, 360, (255, 255, 255), -1)
        cv2.circle(frame, (center_x - 30, center_y - 20), 5, (30, 30, 30), -1)
        cv2.circle(frame, (center_x + 30, center_y - 20), 5, (30, 30, 30), -1)
        cv2.line(frame, (center_x, center_y - 5), (center_x, center_y + 20), (180, 150, 130), 2)
        cv2.ellipse(frame, (center_x, center_y + 40), (35, 5), 0, 0, 360, (180, 100, 100), -1)
        cv2.ellipse(frame, (center_x - 30, center_y - 40), (20, 5), -10, 0, 360, (100, 80, 60), -1)
        cv2.ellipse(frame, (center_x + 30, center_y - 40), (20, 5), 10, 0, 360, (100, 80, 60), -1)

        self.ref_frame = frame

    def render_frame(self, audio_chunk=None, audio_energy: float = None) -> np.ndarray:
        """渲染一帧"""
        if self.ref_frame is None:
            self._create_default_avatar()

        frame = self.ref_frame.copy()
        h, w = self.output_size

        # 计算音频能量
        if audio_energy is not None:
            energy = float(audio_energy)
        elif audio_chunk is not None and hasattr(audio_chunk, '__len__') and len(audio_chunk) > 0:
            if isinstance(audio_chunk, np.ndarray):
                if audio_chunk.dtype == np.int16:
                    audio_float = audio_chunk.astype(np.float32) / 32768.0
                else:
                    audio_float = audio_chunk
                energy = np.sqrt(np.mean(audio_float ** 2))
            else:
                energy = 0.0
        else:
            energy = self.last_energy * 0.9

        self.last_energy = energy

        # 嘴部动画
        mouth_open = min(1.0, energy * 10)
        center_x = w // 2
        center_y = h // 2 + 40
        mouth_height = int(5 + 15 * mouth_open)

        cv2.ellipse(frame, (center_x, center_y), (35, mouth_height), 0, 0, 360, (180, 100, 100), -1)

        # 头部运动
        if mouth_open > 0.1:
            offset_x = int(2 * math.sin(self.frame_count * 0.2))
            offset_y = int(1 * math.sin(self.frame_count * 0.3))
            M = np.float32([[1, 0, offset_x], [0, 1, offset_y]])
            frame = cv2.warpAffine(frame, M, (w, h))

        self.frame_count += 1
        return frame

    @property
    def is_ready(self) -> bool:
        return self.ref_frame is not None


# 全局渲染器实例
_renderer: Optional[DINetDigitalHuman] = None


def get_renderer(use_dinet: bool = True) -> DINetDigitalHuman:
    """获取全局渲染器实例"""
    global _renderer
    if _renderer is None:
        try:
            if use_dinet:
                _renderer = DINetDigitalHuman()
                if _renderer.has_dinet:
                    logger.info("Using DINet renderer")
                else:
                    logger.warning("DINet not available, using fallback")
        except Exception as e:
            logger.error(f"Failed to create DINet renderer: {e}")
            _renderer = SimpleDigitalHuman()
    return _renderer


def get_simple_renderer() -> SimpleDigitalHuman:
    """获取简单渲染器（不使用 DINet）"""
    return SimpleDigitalHuman()
