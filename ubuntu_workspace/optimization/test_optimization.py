#!/usr/bin/env python3
"""
优化模块测试
"""
import sys
import os
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np


def test_onnx_export():
    """测试 ONNX 导出"""
    print("=" * 60)
    print("测试 ONNX 导出")
    print("=" * 60)

    from optimization import TensorRTOptimizer

    class SimpleModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 3, 3, padding=1)

        def forward(self, x):
            return torch.sigmoid(self.conv(x))

    model = SimpleModel()
    optimizer = TensorRTOptimizer()

    output_path = "/tmp/test_model.onnx"
    success = optimizer.export_onnx(
        model,
        output_path,
        input_shape=(1, 3, 256, 256),
        input_names=["input"],
        output_names=["output"]
    )

    if success:
        print(f"  ONNX 模型已导出: {output_path}")
        size = os.path.getsize(output_path)
        print(f"  文件大小: {size / 1024:.1f} KB")

    print("✓ ONNX 导出测试通过\n" if success else "✗ ONNX 导出测试失败\n")
    return success


def test_onnx_inference():
    """测试 ONNX 推理"""
    print("=" * 60)
    print("测试 ONNX Runtime 推理")
    print("=" * 60)

    try:
        import onnxruntime as ort
        print(f"  ONNX Runtime 版本: {ort.__version__}")
    except ImportError:
        print("  ONNX Runtime 未安装，跳过测试")
        return True

    onnx_path = "/tmp/test_model.onnx"
    if not os.path.exists(onnx_path):
        print("  ONNX 模型不存在，跳过测试")
        return True

    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])

    input_data = np.random.randn(1, 3, 256, 256).astype(np.float32)

    start = time.time()
    for _ in range(10):
        output = session.run(None, {"input": input_data})
    elapsed = time.time() - start

    print(f"  输出形状: {output[0].shape}")
    print(f"  10次推理时间: {elapsed * 1000:.2f}ms")
    print(f"  平均推理时间: {elapsed * 100:.2f}ms")

    print("✓ ONNX Runtime 测试通过\n")
    return True


def test_optimized_wenet():
    """测试优化后的 WeNet"""
    print("=" * 60)
    print("测试 OptimizedWeNet")
    print("=" * 60)

    from optimization import OptimizedWeNet

    class MockWenet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(80, 256)

        def forward(self, x, lengths):
            return self.linear(x), lengths

    model = MockWenet()

    # PyTorch 后端测试
    optimized = OptimizedWeNet(model=model, device="cpu")

    x = torch.randn(1, 100, 80)
    lengths = torch.tensor([100])

    start = time.time()
    for _ in range(10):
        output, _ = optimized(x, lengths)
    elapsed = time.time() - start

    print(f"  后端: {optimized.backend}")
    print(f"  输出形状: {output.shape}")
    print(f"  10次推理时间: {elapsed * 1000:.2f}ms")

    print("✓ OptimizedWeNet 测试通过\n")
    return True


def test_gpu_inference():
    """测试 GPU 推理"""
    print("=" * 60)
    print("测试 GPU 推理")
    print("=" * 60)

    if not torch.cuda.is_available():
        print("  CUDA 不可用，跳过测试")
        return True

    print(f"  GPU: {torch.cuda.get_device_name(0)}")

    class SimpleModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(3, 64, 3, padding=1)
            self.conv2 = torch.nn.Conv2d(64, 64, 3, padding=1)
            self.conv3 = torch.nn.Conv2d(64, 3, 3, padding=1)

        def forward(self, x):
            x = torch.relu(self.conv1(x))
            x = torch.relu(self.conv2(x))
            return torch.sigmoid(self.conv3(x))

    model = SimpleModel().cuda()

    # FP32 推理
    x_fp32 = torch.randn(1, 3, 256, 256, device='cuda')

    for _ in range(5):
        _ = model(x_fp32)
    torch.cuda.synchronize()

    start = time.time()
    for _ in range(100):
        _ = model(x_fp32)
    torch.cuda.synchronize()
    fp32_time = time.time() - start

    # FP16 推理
    model_fp16 = model.half()
    x_fp16 = x_fp32.half()

    for _ in range(5):
        _ = model_fp16(x_fp16)
    torch.cuda.synchronize()

    start = time.time()
    for _ in range(100):
        _ = model_fp16(x_fp16)
    torch.cuda.synchronize()
    fp16_time = time.time() - start

    print(f"  FP32: {fp32_time * 10:.2f}ms/iter")
    print(f"  FP16: {fp16_time * 10:.2f}ms/iter")
    print(f"  加速比: {fp32_time / fp16_time:.2f}x")

    print("✓ GPU 推理测试通过\n")
    return True


def main():
    print("\n" + "=" * 60)
    print("  优化模块测试")
    print("=" * 60 + "\n")

    results = []

    results.append(("ONNX 导出", test_onnx_export()))
    results.append(("ONNX Runtime", test_onnx_inference()))
    results.append(("OptimizedWeNet", test_optimized_wenet()))
    results.append(("GPU 推理", test_gpu_inference()))

    print("\n" + "=" * 60)
    print("  测试结果汇总")
    print("=" * 60)

    all_passed = True
    for name, passed in results:
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"  {name}: {status}")
        if not passed:
            all_passed = False

    print("\n" + "=" * 60)
    if all_passed:
        print("  所有测试通过!")
    else:
        print("  部分测试失败!")
    print("=" * 60 + "\n")

    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
