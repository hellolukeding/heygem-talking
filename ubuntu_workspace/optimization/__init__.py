"""
TensorRT 优化模块
- 模型导出为 ONNX
- ONNX 转换为 TensorRT Engine
- 推理加速
"""
import os
import logging
from typing import Optional, Tuple

import torch
import torch.nn as nn
import numpy as np

logger = logging.getLogger(__name__)


class TensorRTOptimizer:
    """
    TensorRT 优化器
    - 将 PyTorch 模型转换为 TensorRT Engine
    - 支持 FP16/INT8 精度
    """

    def __init__(self, device: str = "cuda"):
        self.device = device
        self._trt_available = self._check_tensorrt()

    def _check_tensorrt(self) -> bool:
        """检查 TensorRT 是否可用"""
        try:
            import tensorrt as trt
            logger.info(f"TensorRT version: {trt.__version__}")
            return True
        except ImportError:
            logger.warning("TensorRT not available, using PyTorch inference")
            return False

    def export_onnx(
        self,
        model: nn.Module,
        output_path: str,
        input_shape: Tuple[int, ...],
        input_names: list = None,
        output_names: list = None,
        dynamic_axes: dict = None
    ) -> bool:
        """
        导出模型为 ONNX 格式
        """
        model.eval()
        model = model.to(self.device)

        dummy_input = torch.randn(*input_shape, device=self.device)

        if input_names is None:
            input_names = ["input"]
        if output_names is None:
            output_names = ["output"]

        try:
            torch.onnx.export(
                model,
                dummy_input,
                output_path,
                export_params=True,
                opset_version=17,
                do_constant_folding=True,
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes
            )
            logger.info(f"Exported ONNX model to {output_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to export ONNX: {e}")
            return False

    def onnx_to_tensorrt(
        self,
        onnx_path: str,
        engine_path: str,
        fp16: bool = True,
        int8: bool = False,
        max_workspace_size: int = 1 << 30,
        max_batch_size: int = 1
    ) -> bool:
        """将 ONNX 模型转换为 TensorRT Engine"""
        if not self._trt_available:
            logger.warning("TensorRT not available, skipping conversion")
            return False

        import tensorrt as trt

        trt_logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(trt_logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, trt_logger)

        with open(onnx_path, "rb") as f:
            if not parser.parse(f.read()):
                for error in range(parser.num_errors):
                    trt_logger.log(trt.Logger.ERROR, parser.get_error(error))
                return False

        config = builder.create_builder_config()
        config.max_workspace_size = max_workspace_size

        if fp16 and builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            logger.info("Enabled FP16 mode")

        if int8 and builder.platform_has_fast_int8:
            config.set_flag(trt.BuilderFlag.INT8)
            logger.info("Enabled INT8 mode")

        engine = builder.build_engine(network, config)
        if engine is None:
            logger.error("Failed to build TensorRT engine")
            return False

        with open(engine_path, "wb") as f:
            f.write(engine.serialize())

        logger.info(f"Saved TensorRT engine to {engine_path}")
        return True


class OptimizedDINet:
    """
    优化后的 DINet 推理
    - 支持 TensorRT 加速
    - 支持 ONNX Runtime
    - 自动选择最佳后端
    """

    def __init__(
        self,
        model: nn.Module = None,
        onnx_path: str = None,
        engine_path: str = None,
        device: str = "cuda",
        fp16: bool = True
    ):
        self.device = device
        self.fp16 = fp16 and device == "cuda"
        self.backend = "pytorch"
        self.engine = None
        self.session = None

        if engine_path and os.path.exists(engine_path):
            self._load_tensorrt(engine_path)
        elif onnx_path and os.path.exists(onnx_path):
            self._load_onnx(onnx_path)
        elif model is not None:
            self.model = model.to(device)
            if self.fp16:
                self.model = self.model.half()
            self.model.eval()
            logger.info("Using PyTorch backend")

    def _load_tensorrt(self, engine_path: str):
        """加载 TensorRT Engine"""
        try:
            import tensorrt as trt
            trt_logger = trt.Logger(trt.Logger.WARNING)
            with open(engine_path, "rb") as f:
                self.engine = trt.Runtime(trt_logger).deserialize_cuda_engine(f.read())
            self.context = self.engine.create_execution_context()
            self.backend = "tensorrt"
            logger.info(f"Loaded TensorRT engine from {engine_path}")
        except Exception as e:
            logger.warning(f"Failed to load TensorRT: {e}")

    def _load_onnx(self, onnx_path: str):
        """加载 ONNX 模型"""
        try:
            import onnxruntime as ort
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            self.session = ort.InferenceSession(onnx_path, providers=providers)
            self.backend = "onnx"
            logger.info(f"Loaded ONNX model from {onnx_path}")
        except Exception as e:
            logger.warning(f"Failed to load ONNX: {e}")

    def __call__(self, source, ref, audio):
        """推理"""
        if self.backend == "tensorrt":
            return self._infer_tensorrt(source, ref, audio)
        elif self.backend == "onnx":
            return self._infer_onnx(source, ref, audio)
        else:
            return self._infer_pytorch(source, ref, audio)

    def _infer_pytorch(self, source, ref, audio):
        """PyTorch 推理"""
        with torch.no_grad():
            if self.fp16:
                source = source.half()
                ref = ref.half()
                audio = audio.half()
            return self.model(source, ref, audio)

    def _infer_onnx(self, source, ref, audio):
        """ONNX Runtime 推理"""
        source_np = source.cpu().numpy()
        ref_np = ref.cpu().numpy()
        audio_np = audio.cpu().numpy()

        inputs = {"source": source_np, "ref": ref_np, "audio": audio_np}
        outputs = self.session.run(None, inputs)

        return torch.from_numpy(outputs[0]).to(self.device)

    def _infer_tensorrt(self, source, ref, audio):
        """TensorRT 推理"""
        raise NotImplementedError("TensorRT inference not implemented")


class OptimizedWeNet:
    """优化后的 WeNet 推理"""

    def __init__(
        self,
        model: nn.Module = None,
        onnx_path: str = None,
        device: str = "cuda",
        fp16: bool = True
    ):
        self.device = device
        self.fp16 = fp16 and device == "cuda"
        self.backend = "pytorch"
        self.session = None

        if onnx_path and os.path.exists(onnx_path):
            self._load_onnx(onnx_path)
        elif model is not None:
            self.model = model.to(device)
            if self.fp16:
                self.model = self.model.half()
            self.model.eval()

    def _load_onnx(self, onnx_path: str):
        try:
            import onnxruntime as ort
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            self.session = ort.InferenceSession(onnx_path, providers=providers)
            self.backend = "onnx"
            logger.info(f"Loaded WeNet ONNX from {onnx_path}")
        except Exception as e:
            logger.warning(f"Failed to load ONNX: {e}")

    def __call__(self, x, lengths):
        if self.backend == "onnx":
            return self._infer_onnx(x, lengths)
        else:
            return self._infer_pytorch(x, lengths)

    def _infer_pytorch(self, x, lengths):
        with torch.no_grad():
            if self.fp16:
                x = x.half()
            return self.model(x, lengths)

    def _infer_onnx(self, x, lengths):
        x_np = x.cpu().numpy()
        lengths_np = lengths.cpu().numpy().astype(np.int64)

        inputs = {"input": x_np, "lengths": lengths_np}
        outputs = self.session.run(None, inputs)

        return torch.from_numpy(outputs[0]).to(self.device), lengths


def export_models(
    dinet_model: nn.Module,
    wenet_model: nn.Module,
    output_dir: str,
    fp16: bool = True
):
    """导出所有模型为 ONNX"""
    os.makedirs(output_dir, exist_ok=True)
    optimizer = TensorRTOptimizer()

    # 导出 DINet
    dinet_path = os.path.join(output_dir, "dinet.onnx")
    optimizer.export_onnx(
        dinet_model,
        dinet_path,
        input_shape=(1, 3, 256, 256),
        input_names=["source", "ref", "audio"],
        output_names=["output"],
        dynamic_axes={
            "source": {0: "batch"},
            "ref": {0: "batch"},
            "audio": {0: "batch", 2: "frames"},
            "output": {0: "batch"}
        }
    )

    # 导出 WeNet
    wenet_path = os.path.join(output_dir, "wenet.onnx")
    optimizer.export_onnx(
        wenet_model,
        wenet_path,
        input_shape=(1, 100, 80),
        input_names=["input", "lengths"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch", 1: "time"},
            "output": {0: "batch", 1: "time"}
        }
    )

    logger.info(f"Exported models to {output_dir}")
