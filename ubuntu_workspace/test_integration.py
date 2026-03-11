#!/usr/bin/env python3
"""
完整集成测试 - 对话 + 流式推理 + WebRTC
"""
import sys
import os
import asyncio
import time
import numpy as np
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

# 加载环境变量
from dotenv import load_dotenv
env_path = "/opt/2026/heygem-talking/.env"
if os.path.exists(env_path):
    load_dotenv(env_path)


def test_streaming_module():
    """测试流式推理模块"""
    print("=" * 60)
    print("测试流式推理模块")
    print("=" * 60)

    from streaming import StreamingPipeline, StreamingPipelineBuilder
    import torch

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

    pipeline = (StreamingPipelineBuilder()
        .with_wenet(MockWenetEncoder())
        .with_dinet(MockDINet())
        .with_device('cpu')
        .with_fp16(False)
        .build())

    # 设置参考帧
    ref_frame = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    pipeline.set_reference_frame(ref_frame)

    # 测试处理
    audio_chunk = np.random.randint(-1000, 1000, 1600, dtype=np.int16)
    frame = pipeline.process_audio_chunk(audio_chunk, render=True)

    print(f"  输入音频: {len(audio_chunk)} samples")
    print(f"  输出帧: {frame.shape if frame is not None else 'None'}")

    stats = pipeline.stats
    print(f"  音频块处理: {stats['pipeline']['total_audio_chunks']}")
    print(f"  帧渲染数: {stats['pipeline']['total_frames_rendered']}")

    print("✓ 流式推理模块测试通过\n")
    return True


def test_conversation_module():
    """测试对话模块"""
    print("=" * 60)
    print("测试对话模块")
    print("=" * 60)

    from conversation import ConversationPipelineBuilder

    pipeline = (ConversationPipelineBuilder()
        .with_tts("edge")
        .build())

    # 测试 TTS
    async def test_tts():
        chunks = []
        async for chunk in pipeline.text_to_audio("集成测试"):
            chunks.append(chunk)
        return chunks

    chunks = asyncio.run(test_tts())
    print(f"  TTS 生成音频块: {len(chunks)}")

    print("✓ 对话模块测试通过\n")
    return True


def test_webrtc_module():
    """测试 WebRTC 模块"""
    print("=" * 60)
    print("测试 WebRTC 模块")
    print("=" * 60)

    from webrtc import create_app, SessionManager

    # 创建应用
    app = create_app(max_sessions=5)

    print(f"  应用标题: {app.title}")
    print(f"  路由数量: {len(app.routes)}")

    # 测试会话管理
    manager = SessionManager(max_sessions=5)

    session = manager.create_session()
    print(f"  创建会话: {session.session_id}")

    # 添加音频
    audio = np.random.randint(-1000, 1000, 1600, dtype=np.int16)
    session.add_audio(audio)
    print(f"  音频缓冲: {session.get_audio_available()} samples")

    manager.remove_session(session.session_id)
    print(f"  会话已移除")

    print("✓ WebRTC 模块测试通过\n")
    return True


def test_full_pipeline():
    """测试完整管道"""
    print("=" * 60)
    print("测试完整管道 (Conversation + Streaming)")
    print("=" * 60)

    from conversation import ConversationPipelineBuilder
    from streaming import StreamingPipelineBuilder
    import torch

    # 创建对话管道 (仅 TTS)
    conv_pipeline = (ConversationPipelineBuilder()
        .with_tts("edge")
        .build())

    # 创建流式推理管道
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

    stream_pipeline = (StreamingPipelineBuilder()
        .with_wenet(MockWenetEncoder())
        .with_dinet(MockDINet())
        .with_device('cpu')
        .with_fp16(False)
        .build())

    # 设置参考帧
    ref_frame = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    stream_pipeline.set_reference_frame(ref_frame)

    # 完整流程: 文本 -> TTS -> 音频 -> 流式推理 -> 视频
    async def full_flow():
        print("  开始完整流程测试...")
        start_time = time.time()

        frames_produced = 0
        audio_buffer = []

        # 1. TTS 生成音频
        async for audio_chunk in conv_pipeline.text_to_audio("你好，这是一个完整流程测试"):
            audio_buffer.append(audio_chunk)

            # 2. 累积足够的音频后进行渲染
            if len(audio_buffer) >= 5:  # 5 * 320 = 1600 samples (100ms)
                combined = np.concatenate(audio_buffer[:5])
                audio_buffer = audio_buffer[5:]

                # 转换为 int16
                audio_int16 = (combined * 32767).astype(np.int16)

                # 3. 流式推理渲染
                frame = stream_pipeline.process_audio_chunk(audio_int16, render=True)
                if frame is not None:
                    frames_produced += 1

        total_time = time.time() - start_time
        print(f"  总时间: {total_time:.2f}s")
        print(f"  生成帧数: {frames_produced}")

        return frames_produced > 0

    result = asyncio.run(full_flow())
    print("✓ 完整管道测试通过\n" if result else "✗ 完整管道测试失败\n")
    return result


def test_gpu_availability():
    """测试 GPU 可用性"""
    print("=" * 60)
    print("测试 GPU 可用性")
    print("=" * 60)

    import torch

    if torch.cuda.is_available():
        print(f"  CUDA 可用: True")
        print(f"  CUDA 版本: {torch.version.cuda}")
        print(f"  GPU 数量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {props.name}")
            print(f"    显存: {props.total_memory / 1024**3:.1f} GB")
            print(f"    计算能力: {props.major}.{props.minor}")

        # 测试 FP16 支持
        x = torch.randn(1, 3, 256, 256, device='cuda', dtype=torch.float16)
        y = x * 2
        print(f"  FP16 测试: ✓")
    else:
        print(f"  CUDA 可用: False (使用 CPU)")

    print()
    return True


def main():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("  完整集成测试")
    print("=" * 60 + "\n")

    results = []

    # 运行测试
    results.append(("GPU 检测", test_gpu_availability()))
    results.append(("流式推理模块", test_streaming_module()))
    results.append(("对话模块", test_conversation_module()))
    results.append(("WebRTC 模块", test_webrtc_module()))
    results.append(("完整管道", test_full_pipeline()))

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
        print("  所有集成测试通过!")
    else:
        print("  部分测试失败!")
    print("=" * 60 + "\n")

    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
