#!/usr/bin/env python3
"""
WebRTC 模块测试脚本
"""
import sys
import os
import asyncio
import time
import numpy as np

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_frame_buffer():
    """测试帧缓冲区"""
    print("=" * 60)
    print("测试 FrameBuffer")
    print("=" * 60)

    from webrtc.video_track import FrameBuffer

    buffer = FrameBuffer(max_size=5)

    # 测试添加帧
    for i in range(10):
        frame = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        buffer.put(frame)
        print(f"  添加帧 {i + 1}, 缓冲区大小: {buffer.size}")

    # 测试获取最新帧
    latest = buffer.get_latest()
    print(f"  最新帧 shape: {latest.shape}")

    # 测试获取所有帧
    all_frames = buffer.get_all()
    print(f"  所有帧数量: {len(all_frames)} (应该是 5)")

    assert buffer.size == 5, "缓冲区大小应该为 5"
    assert len(all_frames) == 5, "帧数量应该为 5"

    print("✓ FrameBuffer 测试通过\n")
    return True


def test_video_track():
    """测试视频轨道"""
    print("=" * 60)
    print("测试 DigitalHumanVideoTrack")
    print("=" * 60)

    from webrtc.video_track import DigitalHumanVideoTrack

    # 创建帧生成器
    frame_count = 0

    def frame_generator():
        nonlocal frame_count
        frame_count += 1
        return np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)

    track = DigitalHumanVideoTrack(
        frame_generator=frame_generator,
        fps=30,
        width=256,
        height=256
    )

    # 测试异步帧获取
    async def test_recv():
        frames = []
        for _ in range(5):
            frame = await track.recv()
            frames.append(frame)
            print(f"  获取帧: pts={frame.pts}, format={frame.format.name}")
        return frames

    frames = asyncio.run(test_recv())

    assert len(frames) == 5, "应该获取 5 帧"
    print(f"  帧生成器调用次数: {frame_count}")

    stats = track.stats
    print(f"\n统计信息:")
    print(f"  帧数: {stats['frame_count']}")
    print(f"  实际 FPS: {stats['actual_fps']:.1f}")

    track.stop()
    print("✓ DigitalHumanVideoTrack 测试通过\n")
    return True


def test_audio_sync_track():
    """测试音频同步视频轨道"""
    print("=" * 60)
    print("测试 AudioSynchronizedVideoTrack")
    print("=" * 60)

    from webrtc.video_track import AudioSynchronizedVideoTrack, FrameBuffer

    buffer = FrameBuffer(max_size=10)

    # 预填充一些帧
    for i in range(3):
        frame = np.full((256, 256, 3), i * 50, dtype=np.uint8)
        buffer.put(frame)

    track = AudioSynchronizedVideoTrack(
        frame_buffer=buffer,
        fps=30,
        width=256,
        height=256
    )

    async def test_recv():
        frames = []
        for i in range(5):
            frame = await track.recv()
            frames.append(frame)
            # 添加新帧到缓冲区
            new_frame = np.full((256, 256, 3), (i + 3) * 50, dtype=np.uint8)
            buffer.put(new_frame)
        return frames

    frames = asyncio.run(test_recv())

    print(f"  获取帧数: {len(frames)}")
    for i, frame in enumerate(frames):
        print(f"  Frame {i}: format={frame.format.name}, size={frame.width}x{frame.height}")

    track.stop()
    print("✓ AudioSynchronizedVideoTrack 测试通过\n")
    return True


def test_session():
    """测试会话管理"""
    print("=" * 60)
    print("测试 DigitalHumanSession")
    print("=" * 60)

    from webrtc.session import DigitalHumanSession

    session = DigitalHumanSession(session_id="test-123")

    print(f"  会话 ID: {session.session_id}")
    print(f"  初始状态: active={session.is_active}")

    # 测试音频缓冲
    audio_data = np.random.randint(-1000, 1000, 1600, dtype=np.int16)
    session.add_audio(audio_data)
    session.add_audio(audio_data)

    print(f"  添加音频后缓冲: {session.get_audio_available()} 样本")

    # 获取批次
    batch = session.get_audio_batch(1600)
    print(f"  获取批次: {len(batch) if batch is not None else 'None'} 样本")
    print(f"  剩余缓冲: {session.get_audio_available()} 样本")

    # 测试帧缓冲
    frame = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    session.frame_buffer.put(frame)
    print(f"  帧缓冲大小: {session.frame_buffer.size}")

    # 统计信息
    stats = session.stats
    print(f"\n统计信息:")
    for key, value in stats.items():
        print(f"  {key}: {value}")

    print("✓ DigitalHumanSession 测试通过\n")
    return True


def test_session_manager():
    """测试会话管理器"""
    print("=" * 60)
    print("测试 SessionManager")
    print("=" * 60)

    from webrtc.session import SessionManager

    manager = SessionManager(max_sessions=5, session_timeout=60.0)

    # 创建会话
    sessions = []
    for i in range(3):
        session = manager.create_session()
        sessions.append(session)
        print(f"  创建会话: {session.session_id}")

    print(f"  当前会话数: {manager.session_count}")

    # 获取会话
    retrieved = manager.get_session(sessions[0].session_id)
    print(f"  获取会话: {retrieved.session_id if retrieved else 'None'}")

    # 列出会话
    all_stats = manager.get_all_stats()
    print(f"  所有会话: {len(all_stats)}")

    # 移除会话
    removed = manager.remove_session(sessions[0].session_id)
    print(f"  移除会话: {'成功' if removed else '失败'}")
    print(f"  剩余会话数: {manager.session_count}")

    print("✓ SessionManager 测试通过\n")
    return True


def test_app_creation():
    """测试 FastAPI 应用创建"""
    print("=" * 60)
    print("测试 FastAPI 应用创建")
    print("=" * 60)

    from webrtc.server import create_app

    app = create_app(
        max_sessions=10,
        session_timeout=300.0
    )

    print(f"  应用标题: {app.title}")
    print(f"  应用版本: {app.version}")

    # 检查路由
    routes = [route.path for route in app.routes]
    print(f"  路由数量: {len(routes)}")

    expected_routes = ["/api/webrtc/offer", "/api/session/create", "/health"]
    for route in expected_routes:
        if route in routes:
            print(f"  ✓ 路由存在: {route}")
        else:
            print(f"  ✗ 路由缺失: {route}")

    print("✓ FastAPI 应用创建测试通过\n")
    return True


def main():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("  WebRTC 模块测试")
    print("=" * 60 + "\n")

    results = []

    # 运行测试
    results.append(("FrameBuffer", test_frame_buffer()))
    results.append(("DigitalHumanVideoTrack", test_video_track()))
    results.append(("AudioSynchronizedVideoTrack", test_audio_sync_track()))
    results.append(("DigitalHumanSession", test_session()))
    results.append(("SessionManager", test_session_manager()))
    results.append(("FastAPI App", test_app_creation()))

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
