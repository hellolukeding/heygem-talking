#!/usr/bin/env python3
"""
对话模块测试脚本
"""
import sys
import os
import asyncio
import time

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 加载环境变量
from dotenv import load_dotenv
env_path = "/opt/2026/heygem-talking/.env"
if os.path.exists(env_path):
    load_dotenv(env_path)
    print(f"Loaded .env from {env_path}")


def test_tts_edge():
    """测试 Edge TTS"""
    print("=" * 60)
    print("测试 EdgeTTS")
    print("=" * 60)

    from conversation.tts import EdgeTTS

    tts = EdgeTTS(voice="zh-CN-YunxiNeural")

    async def test():
        chunks = []
        async for chunk in tts.synthesize("你好，这是一个测试。"):
            chunks.append(chunk)

        total_samples = sum(len(c) for c in chunks)
        duration = total_samples / 16000

        print(f"  生成音频块数: {len(chunks)}")
        print(f"  总样本数: {total_samples}")
        print(f"  音频时长: {duration:.2f}s")

        return len(chunks) > 0

    result = asyncio.run(test())
    print("✓ EdgeTTS 测试通过\n" if result else "✗ EdgeTTS 测试失败\n")
    return result


def test_llm():
    """测试 LLM"""
    print("=" * 60)
    print("测试 OpenAILLM")
    print("=" * 60)

    api_key = os.environ.get("OPEN_AI_API_KEY")
    base_url = os.environ.get("OPEN_AI_URL")
    model = os.environ.get("LLM_MODEL")

    if not api_key or not base_url:
        print("  跳过: OPEN_AI_API_KEY 或 OPEN_AI_URL 未设置")
        return True

    print(f"  API URL: {base_url}")
    print(f"  Model: {model}")

    from conversation.llm import OpenAILLM

    llm = OpenAILLM()

    async def test():
        response = ""
        async for chunk in llm.generate("你好，请简短回复。"):
            response += chunk
            print(f"  接收: {chunk}", end="", flush=True)
        print()
        print(f"  完整回复: {response}")
        return len(response) > 0

    try:
        result = asyncio.run(test())
        print("✓ OpenAILLM 测试通过\n" if result else "✗ OpenAILLM 测试失败\n")
        return result
    except Exception as e:
        print(f"  错误: {e}")
        print("✗ OpenAILLM 测试失败\n")
        return False


def test_asr_tencent():
    """测试腾讯 ASR"""
    print("=" * 60)
    print("测试 TencentASR")
    print("=" * 60)

    secret_id = os.environ.get("TENCENT_ASR_SECRET_ID")
    secret_key = os.environ.get("TENCENT_ASR_SECRET_KEY")

    if not secret_id or not secret_key:
        print("  跳过: TENCENT_ASR_SECRET_ID 或 TENCENT_ASR_SECRET_KEY 未设置")
        return True

    print(f"  Secret ID: {secret_id[:8]}...")

    from conversation.asr import TencentASR

    try:
        asr = TencentASR()
        print("  ASR 初始化成功")
        print("✓ TencentASR 初始化测试通过\n")
        return True
    except Exception as e:
        print(f"  错误: {e}")
        print("✗ TencentASR 测试失败\n")
        return False


def test_pipeline_builder():
    """测试管道构建器"""
    print("=" * 60)
    print("测试 ConversationPipelineBuilder")
    print("=" * 60)

    from conversation.pipeline import ConversationPipelineBuilder

    # 构建只包含 TTS 的管道
    builder = ConversationPipelineBuilder()

    try:
        pipeline = builder.with_tts("edge").build()
        print("  管道构建成功 (仅 TTS)")

        # 测试事件回调
        events = []

        def on_event(event):
            events.append(event)
            print(f"  事件: {event.type} - {event.data if event.type != 'audio_output' else 'audio chunk'}")

        pipeline.add_callback(on_event)

        async def test():
            chunks = []
            async for chunk in pipeline.text_to_audio("测试文本转语音"):
                chunks.append(chunk)
            return len(chunks) > 0

        result = asyncio.run(test())
        print(f"  收集事件数: {len(events)}")
        print("✓ Pipeline 测试通过\n" if result else "✗ Pipeline 测试失败\n")
        return result

    except Exception as e:
        print(f"  错误: {e}")
        print("✗ Pipeline 测试失败\n")
        return False


def test_module_imports():
    """测试模块导入"""
    print("=" * 60)
    print("测试模块导入")
    print("=" * 60)

    try:
        from conversation import (
            ASRService, TencentASR,
            LLMService, OpenAILLM,
            TTSService, EdgeTTS, DoubaoTTS,
            ConversationPipeline
        )
        print("  ✓ conversation.asr")
        print("  ✓ conversation.llm")
        print("  ✓ conversation.tts")
        print("  ✓ conversation.pipeline")
        print("✓ 模块导入测试通过\n")
        return True
    except Exception as e:
        print(f"  错误: {e}")
        print("✗ 模块导入测试失败\n")
        return False


def main():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("  对话模块测试")
    print("=" * 60 + "\n")

    results = []

    # 运行测试
    results.append(("模块导入", test_module_imports()))
    results.append(("EdgeTTS", test_tts_edge()))
    results.append(("OpenAILLM", test_llm()))
    results.append(("TencentASR", test_asr_tencent()))
    results.append(("PipelineBuilder", test_pipeline_builder()))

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
    # 安装 python-dotenv
    try:
        import dotenv
    except ImportError:
        print("Installing python-dotenv...")
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "python-dotenv", "-q"])

    success = main()
    sys.exit(0 if success else 1)
