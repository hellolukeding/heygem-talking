#!/usr/bin/env python3
"""
流式推理模块测试脚本
"""
import sys
import os
import time
import numpy as np
import torch

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_audio_processor():
    """测试音频处理器"""
    print("=" * 60)
    print("测试 AudioStreamProcessor")
    print("=" * 60)

    from streaming.audio_processor import AudioStreamProcessor

    # 创建模拟的 WeNet 编码器
    class MockWenetEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(80, 256)

        def forward(self, x, lengths):
            # x: (B, T, 80) -> (B, T, 256)
            return self.linear(x), lengths

    mock_encoder = MockWenetEncoder()

    processor = AudioStreamProcessor(
        wenet_encoder=mock_encoder,
        device='cpu',
        sample_rate=16000,
        chunk_size=1600,
        overlap_size=640,
        fp16=False
    )

    # 生成测试音频 (1秒)
    sample_rate = 16000
    duration = 1.0
    t = np.linspace(0, duration, int(sample_rate * duration))
    test_audio = (np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)

    # 分块处理
    chunk_size = 1600  # 100ms
    chunks_processed = 0

    for i in range(0, len(test_audio), chunk_size):
        chunk = test_audio[i:i + chunk_size]
        if len(chunk) < chunk_size:
            chunk = np.pad(chunk, (0, chunk_size - len(chunk)))

        ppg = processor.process_chunk(chunk)
        if ppg is not None:
            chunks_processed += 1
            print(f"  Chunk {chunks_processed}: PPG shape = {ppg.shape}")

    stats = processor.stats
    print(f"\n统计信息:")
    print(f"  处理块数: {stats['total_chunks']}")
    print(f"  平均推理时间: {stats['avg_inference_time_ms']:.2f}ms")

    print("✓ AudioStreamProcessor 测试通过\n")
    return True


def test_dinet_renderer():
    """测试 DINet 渲染器"""
    print("=" * 60)
    print("测试 DINetStreamRenderer")
    print("=" * 60)

    from streaming.dinet_renderer import DINetStreamRenderer

    # 创建模拟的 DINet 模型
    class MockDINet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 3, 3, padding=1)

        def forward(self, source, ref, audio):
            # 简单返回处理后的源图像
            return torch.sigmoid(self.conv(source))

    mock_dinet = MockDINet()

    renderer = DINetStreamRenderer(
        dinet_model=mock_dinet,
        device='cpu',
        fp16=False,
        output_size=(256, 256)
    )

    # 设置参考帧
    ref_frame = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    success = renderer.set_reference_frame(ref_frame)
    print(f"  设置参考帧: {'成功' if success else '失败'}")

    # 渲染测试帧
    audio_feature = torch.randn(1, 256, 20)

    num_test_frames = 10
    start_time = time.time()

    for i in range(num_test_frames):
        frame = renderer.render_frame(audio_feature)
        print(f"  Frame {i + 1}: shape = {frame.shape}, dtype = {frame.dtype}")

    total_time = time.time() - start_time
    stats = renderer.stats

    print(f"\n统计信息:")
    print(f"  渲染帧数: {stats['total_frames']}")
    print(f"  平均推理时间: {stats['avg_inference_time_ms']:.2f}ms")
    print(f"  潜在 FPS: {stats['fps_potential']:.1f}")
    print(f"  总测试时间: {total_time:.2f}s")

    print("✓ DINetStreamRenderer 测试通过\n")
    return True


def test_streaming_pipeline():
    """测试完整流式管道"""
    print("=" * 60)
    print("测试 StreamingPipeline")
    print("=" * 60)

    from streaming.pipeline import StreamingPipeline, StreamingPipelineBuilder

    # 创建模拟模型
    class MockWenetEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(80, 256)

        def forward(self, x, lengths):
            return self.linear(x), lengths

    class MockDINet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 3, 3, padding=1)

        def forward(self, source, ref, audio):
            return torch.sigmoid(self.conv(source))

    # 使用构建器创建管道
    pipeline = (StreamingPipelineBuilder()
                .with_wenet(MockWenetEncoder())
                .with_dinet(MockDINet())
                .with_device('cpu')
                .with_fp16(False)
                .with_sample_rate(16000)
                .with_audio_chunk_size(1600)
                .with_output_size((256, 256))
                .build())

    # 设置参考帧
    ref_frame = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    pipeline.set_reference_frame(ref_frame)
    print("  参考帧已设置")

    # 生成测试音频 (2秒)
    sample_rate = 16000
    duration = 2.0
    t = np.linspace(0, duration, int(sample_rate * duration))
    test_audio = (np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)

    # 分块处理
    chunk_size = 1600
    frames_rendered = 0

    print("\n  开始流式处理...")
    start_time = time.time()

    for i in range(0, len(test_audio), chunk_size):
        chunk = test_audio[i:i + chunk_size]
        if len(chunk) < chunk_size:
            chunk = np.pad(chunk, (0, chunk_size - len(chunk)))

        frame = pipeline.process_audio_chunk(chunk, render=True)
        if frame is not None:
            frames_rendered += 1

    total_time = time.time() - start_time

    stats = pipeline.stats
    print(f"\n  处理完成!")
    print(f"  音频块处理: {stats['pipeline']['total_audio_chunks']}")
    print(f"  帧渲染数: {stats['pipeline']['total_frames_rendered']}")
    print(f"  平均管道时间: {stats['pipeline']['avg_pipeline_time_ms']:.2f}ms")
    print(f"  潜在 FPS: {stats['pipeline']['potential_fps']:.1f}")
    print(f"  总处理时间: {total_time:.2f}s")
    print(f"  实际 FPS: {frames_rendered / total_time:.1f}")

    print("\n✓ StreamingPipeline 测试通过\n")
    return True


def test_async_pipeline():
    """测试异步管道"""
    print("=" * 60)
    print("测试异步 StreamingPipeline")
    print("=" * 60)

    from streaming.pipeline import StreamingPipeline

    # 创建模拟模型
    class MockWenetEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(80, 256)

        def forward(self, x, lengths):
            return self.linear(x), lengths

    class MockDINet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 3, 3, padding=1)

        def forward(self, source, ref, audio):
            return torch.sigmoid(self.conv(source))

    pipeline = StreamingPipeline(
        wenet_encoder=MockWenetEncoder(),
        dinet_model=MockDINet(),
        device='cpu',
        fp16=False
    )

    # 设置参考帧
    ref_frame = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    pipeline.set_reference_frame(ref_frame)

    # 启动异步模式
    pipeline.start_async()
    print("  异步模式已启动")

    # 推送音频
    chunk_size = 1600
    num_chunks = 20

    for i in range(num_chunks):
        audio_chunk = np.random.randint(-1000, 1000, chunk_size, dtype=np.int16)
        pipeline.push_audio_async(audio_chunk)
        time.sleep(0.01)  # 模拟实时音频输入

    # 等待处理完成
    time.sleep(0.5)

    # 获取帧
    frames_collected = 0
    while True:
        frame = pipeline.get_frame_async(timeout=0.1)
        if frame is None:
            break
        frames_collected += 1

    # 停止异步模式
    pipeline.stop_async()
    print(f"  异步模式已停止")
    print(f"  收集帧数: {frames_collected}")

    stats = pipeline.stats
    print(f"\n统计信息:")
    print(f"  音频块处理: {stats['pipeline']['total_audio_chunks']}")
    print(f"  帧渲染数: {stats['pipeline']['total_frames_rendered']}")

    print("\n✓ 异步模式测试通过\n")
    return True


def main():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("  流式推理模块测试")
    print("=" * 60 + "\n")

    results = []

    # 运行测试
    results.append(("AudioStreamProcessor", test_audio_processor()))
    results.append(("DINetStreamRenderer", test_dinet_renderer()))
    results.append(("StreamingPipeline", test_streaming_pipeline()))
    results.append(("AsyncPipeline", test_async_pipeline()))

    # 汇总结果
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
