#!/usr/bin/env python3
"""
数字人系统主入口
完整集成: Conversation + Streaming + WebRTC
"""
import os
import sys
import asyncio
import argparse
import logging
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

# 加载环境变量
from dotenv import load_dotenv
env_path = Path(__file__).parent.parent / ".env"
if env_path.exists():
    load_dotenv(env_path)
    print(f"Loaded .env from {env_path}")

# 配置日志
logging.basicConfig(
    level=getattr(logging, os.environ.get("LOG_LEVEL", "INFO")),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def create_digital_human_server(
    host: str = "0.0.0.0",
    port: int = 8010,
    use_gpu: bool = True,
    fp16: bool = True
):
    """
    创建数字人服务器

    Args:
        host: 监听地址
        port: 监听端口
        use_gpu: 是否使用 GPU
        fp16: 是否使用 FP16
    """
    import torch

    # 检查 GPU
    device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        logger.info(f"GPU: {props.name}, Memory: {props.total_memory / 1024**3:.1f} GB")

    import os
    from pathlib import Path

    # 获取 core 目录的路径
    base_dir = Path(__file__).parent
    core_dir = base_dir / "core"
    sys.path.insert(0, str(core_dir))

    # 1. 加载真实的 WeNet 模型
    from wenet.compute_ctc_att_bnf import load_ppg_model
    wenet_config = str(core_dir / "wenet/examples/aishell/aidata/conf/train_conformer_multi_cn.yaml")
    wenet_ckpt = str(core_dir / "wenet/examples/aishell/aidata/exp/conformer/wenetmodel.pt")
    
    logger.info("Loading WeNet model...")
    ppg_model, _ = load_ppg_model(wenet_config, wenet_ckpt, device=device, fp16=(fp16 and device == "cuda"))
    wenet_encoder = ppg_model.encoder

    # 2. 加载真实的 DINet 模型
    from landmark2face_wy.models.DINet import DINetV1
    dinet_ckpt = str(core_dir / "landmark2face_wy/checkpoints/anylang/dinet_v1_20240131.pth")
    
    logger.info("Loading DINet model...")
    dinet_model = DINetV1(3, 3, 256)
    
    if os.path.exists(dinet_ckpt):
        checkpoint = torch.load(dinet_ckpt, map_location='cpu', weights_only=False)
        state_dict = checkpoint.get('state_dict', checkpoint.get('model', checkpoint))
        
        # 移除 'module.' 前缀
        new_state_dict = {}
        for k, v in state_dict.items():
            name = k.replace('module.', '') if k.startswith('module.') else k
            new_state_dict[name] = v
            
        dinet_model.load_state_dict(new_state_dict, strict=False)
        logger.info("DINet model weights loaded.")
    else:
        logger.warning(f"DINet checkpoint not found at {dinet_ckpt}. Using random weights!")
        
    dinet_model = dinet_model.to(device)
    dinet_model.eval()
    if fp16 and device == "cuda":
        dinet_model = dinet_model.half()

    # 创建流式管道工厂
    def create_streaming_pipeline():
        from streaming import StreamingPipelineBuilder

        logger.info("Building Streaming Pipeline...")
        pipeline = (StreamingPipelineBuilder()
            .with_wenet(wenet_encoder)
            .with_dinet(dinet_model)
            .with_device(device)
            .with_fp16(fp16 and device == "cuda")
            .build())
            
        import cv2
        ref_path = str(base_dir / "webrtc" / "reference_face.jpg")
        if os.path.exists(ref_path):
            img = cv2.imread(ref_path)
            if img is not None:
                pipeline.set_reference_frame(img)
                logger.info("Loaded default reference_face.jpg")
            else:
                logger.warning("Failed to decode reference_face.jpg")
        else:
            logger.warning("No reference_face.jpg found in webrtc/")
            
        return pipeline

    # 创建 WebRTC 应用
    from webrtc import create_app

    app = create_app(
        pipeline_factory=create_streaming_pipeline,
        max_sessions=int(os.environ.get("MAX_SESSION", 10)),
        session_timeout=300.0
    )

    return app, host, port


def run_server(host: str, port: int, use_gpu: bool, fp16: bool):
    """运行 WebRTC 服务器"""
    import uvicorn

    app, host, port = create_digital_human_server(host, port, use_gpu, fp16)

    logger.info(f"Starting Digital Human Server on {host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")


async def run_cli_test():
    """运行 CLI 测试"""
    from conversation import ConversationPipelineBuilder

    logger.info("Running CLI test...")

    # 创建对话管道
    pipeline = (ConversationPipelineBuilder()
        .with_llm("openai")
        .with_tts("edge")
        .build())

    # 添加事件回调
    def on_event(event):
        if event.type == "text_input":
            print(f"\n用户: {event.data}")
        elif event.type == "text_output":
            print(f"助手: {event.data}")
        elif event.type == "state_change":
            logger.info(f"状态: {event.data}")

    pipeline.add_callback(on_event)

    # 交互循环
    print("\n数字人 CLI 测试 (输入 'quit' 退出)")
    print("-" * 40)

    while True:
        try:
            text = input("\n你: ").strip()
            if text.lower() == "quit":
                break
            if not text:
                continue

            # 处理文本
            audio_chunks = []
            async for chunk in pipeline.process_text(text):
                audio_chunks.append(chunk)

            print(f"  (生成了 {len(audio_chunks)} 个音频块)")

        except KeyboardInterrupt:
            break
        except Exception as e:
            logger.error(f"Error: {e}")

    print("\n再见!")


def main():
    parser = argparse.ArgumentParser(description="数字人系统")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址")
    parser.add_argument("--port", type=int, default=8010, help="监听端口")
    parser.add_argument("--no-gpu", action="store_true", help="禁用 GPU")
    parser.add_argument("--no-fp16", action="store_true", help="禁用 FP16")
    parser.add_argument("--cli", action="store_true", help="运行 CLI 测试模式")
    parser.add_argument("--test", action="store_true", help="运行集成测试")

    args = parser.parse_args()

    if args.test:
        # 运行集成测试
        import subprocess
        result = subprocess.run([sys.executable, "test_integration.py"])
        sys.exit(result.returncode)

    if args.cli:
        # CLI 模式
        asyncio.run(run_cli_test())
    else:
        # 服务器模式
        run_server(
            host=args.host,
            port=args.port,
            use_gpu=not args.no_gpu,
            fp16=not args.no_fp16
        )


if __name__ == "__main__":
    main()
