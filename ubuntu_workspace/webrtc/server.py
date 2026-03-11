"""
FastAPI + aiortc WebRTC 服务器
"""
import asyncio
import json
import logging
import os
import sys
from typing import Optional

from typing import Optional

import numpy as np
import cv2
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import tempfile
import shutil

from aiortc import RTCPeerConnection, RTCSessionDescription, MediaStreamTrack
from aiortc.contrib.media import MediaPlayer, MediaRecorder

from .session import SessionManager, DigitalHumanSession, PipelineSessionManager
from .video_track import AudioSynchronizedVideoTrack

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 尝试导入 StreamingPipeline (可选)
try:
    from streaming import StreamingPipeline
    HAS_STREAMING = True
except ImportError:
    HAS_STREAMING = False
    StreamingPipeline = None

logger = logging.getLogger(__name__)


# ==================== 请求/响应模型 ====================

class OfferRequest(BaseModel):
    """WebRTC Offer 请求"""
    sdp: str
    type: str
    session_id: Optional[str] = None


class SessionResponse(BaseModel):
    """会话响应"""
    session_id: str
    status: str
    message: str = ""


class AudioDataRequest(BaseModel):
    """音频数据请求"""
    session_id: str
    audio_data: list  # int16 音频样本


class TextRequest(BaseModel):
    """文本消息请求"""
    text: str


# ==================== 应用工厂 ====================

def create_app(
    pipeline_factory=None,
    static_dir: Optional[str] = None,
    max_sessions: int = 10,
    session_timeout: float = 300.0
) -> FastAPI:
    """
    创建 FastAPI 应用

    Args:
        pipeline_factory: 创建 StreamingPipeline 的工厂函数
        static_dir: 静态文件目录
        max_sessions: 最大会话数
        session_timeout: 会话超时时间

    Returns:
        FastAPI 应用实例
    """
    app = FastAPI(
        title="Digital Human WebRTC Server",
        description="实时数字人 WebRTC 视频服务",
        version="1.0.0"
    )

    # CORS 中间件
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 会话管理器
    if pipeline_factory:
        session_manager = PipelineSessionManager(
            pipeline_factory=pipeline_factory,
            max_sessions=max_sessions,
            session_timeout=session_timeout
        )
    else:
        session_manager = SessionManager(
            max_sessions=max_sessions,
            session_timeout=session_timeout
        )

    # WebRTC 连接管理
    pcs = {}  # peer connections

    # 静态文件
    if static_dir and os.path.exists(static_dir):
        app.mount("/static", StaticFiles(directory=static_dir), name="static")

    # ==================== 事件处理 ====================

    @app.on_event("startup")
    async def startup():
        """启动时初始化"""
        await session_manager.start_cleanup_task()
        logger.info("WebRTC Server started")

    @app.on_event("shutdown")
    async def shutdown():
        """关闭时清理"""
        await session_manager.stop_cleanup_task()
        # 关闭所有 WebRTC 连接
        coros = [pc.close() for pc in pcs.values()]
        await asyncio.gather(*coros)
        logger.info("WebRTC Server stopped")

    # ==================== WebRTC 端点 ====================

    @app.post("/api/webrtc/offer")
    async def webrtc_offer(request: OfferRequest):
        """
        处理 WebRTC Offer
        客户端发送 SDP offer，返回 answer
        """
        try:
            logger.info(f"Received WebRTC offer, type={request.type}, sdp_len={len(request.sdp) if request.sdp else 0}")

            # 创建或获取会话
            if request.session_id:
                session = session_manager.get_session(request.session_id)
                if not session:
                    raise HTTPException(status_code=404, detail="Session not found")
            else:
                session = session_manager.create_session()

            logger.info(f"Created session: {session.session_id}")

            # 创建 PeerConnection (使用 Google STUN 服务器)
            from aiortc import RTCIceServer, RTCConfiguration
            config = RTCConfiguration(iceServers=[
                RTCIceServer(urls=["stun:stun.l.google.com:19302"])
            ])
            pc = RTCPeerConnection(configuration=config)
            pcs[session.session_id] = pc

            # 监听 ICE 状态
            @pc.on("iceconnectionstatechange")
            async def on_ice_state_change():
                logger.info(f"ICE state: {pc.iceConnectionState}")

            # 监听 Track (音频)
            @pc.on("track")
            def on_track(track):
                logger.info(f"Received WebRTC track: {track.kind}")
                if track.kind == "audio":
                    logger.info("Starting audio processing task")
                    async def process_audio_track():
                        while True:
                            try:
                                frame = await track.recv()
                                # 提取 PCM 数据
                                audio_np = frame.to_ndarray()
                                if audio_np.ndim > 1:
                                    audio_np = audio_np[0]  # 取单声道
                                
                                # 检查采样率并重采样 (浏览器通常发 48kHz，WeNet 需要 16kHz)
                                sr = getattr(frame, 'sample_rate', 48000)
                                if sr != 16000:
                                    import librosa
                                    audio_np = librosa.resample(
                                        audio_np.astype(np.float32),
                                        orig_sr=sr,
                                        target_sr=16000
                                    )
                                
                                # 将 int16 加入会话缓冲区
                                session.add_audio(audio_np.astype(np.int16))
                                
                                # 驱动 Pipeline 处理音频
                                if hasattr(session_manager, 'get_pipeline'):
                                    pipeline = session_manager.get_pipeline(session.session_id)
                                    if pipeline:
                                        chunk_size = 1600  # 100ms
                                        while session.get_audio_available() >= chunk_size:
                                            audio_batch = session.get_audio_batch(chunk_size)
                                            if audio_batch is not None:
                                                out_frame = pipeline.process_audio_chunk(
                                                    audio_batch, render=True
                                                )
                                                if out_frame is not None:
                                                    session.frame_buffer.put(out_frame)
                                                    session.frames_rendered += 1
                            except Exception as e:
                                logger.error(f"WebRTC audio track ended or error: {e}")
                                break
                    import asyncio
                    asyncio.create_task(process_audio_track())

            # 设置远程描述
            offer = RTCSessionDescription(sdp=request.sdp, type=request.type)
            await pc.setRemoteDescription(offer)
            logger.info("Set remote description successfully")

            # 创建视频轨道 (使用帧缓冲区同步和音频能量驱动)
            video_track = AudioSynchronizedVideoTrack(
                frame_buffer=session.frame_buffer,
                session=session,
                fps=30,
                width=256,
                height=256
            )
            pc.addTrack(video_track)
            logger.info("Added video track")

            # 创建 Answer
            answer = await pc.createAnswer()
            await pc.setLocalDescription(answer)
            logger.info("Created and set local description (answer)")

            return JSONResponse({
                "sdp": pc.localDescription.sdp,
                "type": pc.localDescription.type,
                "session_id": session.session_id
            })

        except Exception as e:
            import traceback
            logger.error(f"WebRTC offer error: {e}")
            logger.error(traceback.format_exc())
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/session/create")
    async def create_session():
        """创建新会话"""
        try:
            session = session_manager.create_session()
            return SessionResponse(
                session_id=session.session_id,
                status="created"
            )
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=str(e))

    @app.get("/api/session/{session_id}")
    async def get_session_info(session_id: str):
        """获取会话信息"""
        session = session_manager.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        return session.stats

    @app.delete("/api/session/{session_id}")
    async def close_session(session_id: str):
        """关闭会话"""
        # 关闭 WebRTC 连接
        if session_id in pcs:
            await pcs[session_id].close()
            del pcs[session_id]

        # 移除会话
        removed = session_manager.remove_session(session_id)
        if not removed:
            raise HTTPException(status_code=404, detail="Session not found")

        return SessionResponse(
            session_id=session_id,
            status="closed"
        )

    @app.post("/api/session/{session_id}/text")
    async def send_text_message(session_id: str, request: TextRequest):
        """
        发送文本消息到会话
        文本将通过 LLM 处理并生成回复
        """
        session = session_manager.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")

        try:
            # 设置待处理文本，WebSocket 会处理
            session.pending_text = request.text
            session.text_ready = True

            # 如果有 WebSocket 连接，触发处理
            if session_id in ws_connections:
                ws = ws_connections[session_id]
                # 获取对话管道
                conversation_pipeline = None
                if hasattr(session_manager, 'get_pipeline'):
                    conversation_pipeline = session_manager.get_pipeline(session_id)

                async def process_and_send():
                    """异步处理文本并发送响应"""
                    try:
                        if conversation_pipeline:
                            await ws.send_json({"status": "thinking"})

                            response_text = ""
                            async for _ in conversation_pipeline.process_text(request.text):
                                pass

                            # 简化：直接返回确认
                            response_text = f"收到您的消息: {request.text}"

                            await ws.send_json({"status": "speaking", "text": response_text})
                            await ws.send_json({"status": "idle"})
                        else:
                            # 没有对话管道，返回模拟响应
                            await ws.send_json({"status": "thinking"})
                            await asyncio.sleep(0.5)
                            await ws.send_json({"status": "speaking", "text": f"收到: {request.text}"})
                            await ws.send_json({"status": "idle"})
                    except Exception as e:
                        logger.error(f"Process text error: {e}")
                        await ws.send_json({"status": "idle"})

                # 启动异步任务处理
                asyncio.create_task(process_and_send())

            return {"status": "ok", "message": "Text received"}
        except Exception as e:
            logger.error(f"Send text error: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/api/session/{session_id}/reference")
    async def set_reference_frame(session_id: str, frame_data: dict):
        """设置参考帧 (Base64)"""
        session = session_manager.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")

        # 解码 base64 图像
        import base64
        try:
            image_bytes = base64.b64decode(frame_data["image"])
            nparr = np.frombuffer(image_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            session.reference_frame = frame

            # 如果有管道，设置参考帧
            if hasattr(session_manager, 'get_pipeline'):
                pipeline = session_manager.get_pipeline(session_id)
                if pipeline:
                    pipeline.set_reference_frame(frame)

            return {"status": "ok"}
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/session/{session_id}/video")
    async def upload_reference_video(session_id: str, file: UploadFile = File(...)):
        """上传参考视频自动提取首帧"""
        session = session_manager.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        # 验证文件类型
        if not file.content_type.startswith("video/"):
            raise HTTPException(status_code=400, detail="Only video files are supported")
        
        # 存入临时文件
        temp_video = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        try:
            shutil.copyfileobj(file.file, temp_video)
            temp_video.close()
            
            # 使用 cv2 提取连续帧以支持自然序列驱动
            cap = cv2.VideoCapture(temp_video.name)
            frames_list = []
            max_frames = 250  # 约 10 秒钟 25fps 的视频（防止爆显存）
            
            while True:
                ret, frame = cap.read()
                if not ret or len(frames_list) >= max_frames:
                    break
                frames_list.append(frame)
                
            cap.release()
            
            if len(frames_list) == 0:
                raise HTTPException(status_code=400, detail="Could not extract any frames from the video")
            
            # 保存到 session 中（默认以第一帧为后备参考帧）
            session.reference_frame = frames_list[0]
            session.source_frames = frames_list
            
            # 设置到 pipeline 中
            if hasattr(session_manager, 'get_pipeline'):
                pipeline = session_manager.get_pipeline(session_id)
                if pipeline and hasattr(pipeline.dinet_renderer, 'set_source_video'):
                    pipeline.dinet_renderer.set_source_video(frames_list)
                    logger.info(f"Injected {len(frames_list)} driving frames into active rendering pipeline.")
                elif pipeline:
                    # fallback
                    pipeline.set_reference_frame(frames_list[0])
                    
            logger.info(f"Successfully extracted {len(frames_list)} reference frames from video for session {session_id}")
            return {"status": "ok", "message": f"Video processed: Extracted {len(frames_list)} frames"}
        except Exception as e:
            logger.error(f"Error processing video upload: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to process video: {str(e)}")
        finally:
            if os.path.exists(temp_video.name):
                os.unlink(temp_video.name)

    @app.get("/api/sessions")
    async def list_sessions():
        """列出所有会话"""
        return {
            "count": session_manager.session_count,
            "sessions": session_manager.get_all_stats()
        }

    # ==================== WebSocket 音频流 ====================

    # 存储会话的 WebSocket 连接
    ws_connections: Dict[str, WebSocket] = {}

    @app.websocket("/ws/audio/{session_id}")
    async def websocket_audio(websocket: WebSocket, session_id: str):
        """
        WebSocket 音频流端点
        客户端通过此端点发送音频数据或接收状态更新
        """
        await websocket.accept()

        session = session_manager.get_session(session_id)
        if not session:
            await websocket.close(code=4004, reason="Session not found")
            return

        # 保存 WebSocket 连接
        ws_connections[session_id] = websocket

        # 获取对话管道 (如果有)
        conversation_pipeline = None
        if hasattr(session_manager, 'get_pipeline'):
            conversation_pipeline = session_manager.get_pipeline(session_id)

        async def send_status(status: str, text: str = None, stats: dict = None):
            """发送状态消息到客户端"""
            try:
                msg = {"status": status}
                if text:
                    msg["text"] = text
                if stats:
                    msg["stats"] = stats
                await websocket.send_json(msg)
            except Exception as e:
                logger.error(f"Failed to send status: {e}")

        try:
            # 发送初始状态
            await send_status("idle")

            while True:
                # 接收消息 (支持二进制音频和文本)
                message = await websocket.receive()

                if message["type"] == "websocket.receive":
                    if "bytes" in message:
                        # 处理二进制数据
                        data = message["bytes"]

                        # 检查数据类型：Float32 音频能量 或 Int16 音频数据
                        if len(data) == 4:
                            # Float32 音频能量 (4 bytes)
                            energy = np.frombuffer(data, dtype=np.float32)[0]
                            session.audio_energy = float(energy)
                            logger.debug(f"Audio energy: {energy:.3f}")
                        else:
                            # Int16 音频数据
                            audio = np.frombuffer(data, dtype=np.int16)
                            session.add_audio(audio)

                        # 如果有管道，处理音频
                        if hasattr(session_manager, 'get_pipeline'):
                            pipeline = session_manager.get_pipeline(session_id)
                            if pipeline:
                                chunk_size = 1600  # 100ms
                                while session.get_audio_available() >= chunk_size:
                                    audio_batch = session.get_audio_batch(chunk_size)
                                    if audio_batch is not None:
                                        frame = pipeline.process_audio_chunk(
                                            audio_batch, render=True
                                        )
                                        if frame is not None:
                                            session.frame_buffer.put(frame)
                                            session.frames_rendered += 1

                    elif "text" in message:
                        # 处理文本消息
                        try:
                            msg_data = json.loads(message["text"])
                            if msg_data.get("type") == "text_input":
                                user_text = msg_data.get("text", "")
                                if user_text and conversation_pipeline:
                                    # 处理文本并生成回复
                                    await send_status("thinking")

                                    response_text = ""
                                    async for chunk in conversation_pipeline.process_text(user_text):
                                        # 这里可以流式处理音频
                                        pass

                                    # 发送回复
                                    await send_status("speaking", text=response_text)
                                    await send_status("idle")
                        except json.JSONDecodeError:
                            pass

                # 检查是否有待处理的文本
                if session.text_ready and session.pending_text:
                    text = session.pending_text
                    session.pending_text = None
                    session.text_ready = False

                    if conversation_pipeline:
                        await send_status("thinking")

                        response_text = ""
                        async for chunk in conversation_pipeline.process_text(text):
                            pass

                        # 获取最后生成的文本
                        # 这里简化处理，实际应该从回调获取
                        response_text = "收到您的消息: " + text

                        await send_status("speaking", text=response_text)
                        await send_status("idle")
                    else:
                        # 没有对话管道，返回模拟响应
                        await send_status("thinking")
                        await asyncio.sleep(0.5)
                        await send_status("speaking", text=f"收到: {text}")
                        await send_status("idle")

        except WebSocketDisconnect:
            logger.info(f"WebSocket disconnected: {session_id}")
        except Exception as e:
            logger.error(f"WebSocket error: {e}")
            await websocket.close(code=4000, reason=str(e))
        finally:
            # 清理连接
            if session_id in ws_connections:
                del ws_connections[session_id]

    # ==================== 健康检查 ====================

    @app.get("/health")
    async def health_check():
        """健康检查"""
        return {
            "status": "healthy",
            "sessions": session_manager.session_count
        }

    # ==================== 测试页面 ====================

    @app.get("/", response_class=HTMLResponse)
    async def index():
        """测试页面"""
        return HTMLResponse(content=get_test_html())

    return app


def get_test_html() -> str:
    """返回测试页面 HTML"""
    return """
<!DOCTYPE html>
<html>
<head>
    <title>Digital Human WebRTC Test</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 800px;
            margin: 0 auto;
            padding: 20px;
            background: #1a1a1a;
            color: #fff;
        }
        video {
            width: 100%;
            max-width: 512px;
            background: #000;
            border-radius: 8px;
        }
        .controls {
            margin: 20px 0;
        }
        button {
            padding: 10px 20px;
            margin: 5px;
            border: none;
            border-radius: 4px;
            cursor: pointer;
            font-size: 14px;
        }
        .btn-start { background: #4CAF50; color: white; }
        .btn-stop { background: #f44336; color: white; }
        .status {
            padding: 10px;
            margin: 10px 0;
            border-radius: 4px;
            background: #333;
        }
        .info {
            font-size: 12px;
            color: #888;
        }
    </style>
</head>
<body>
    <h1>Digital Human WebRTC Test</h1>

    <div class="controls">
        <button class="btn-start" onclick="start()">Start</button>
        <button class="btn-stop" onclick="stop()">Stop</button>
    </div>

    <div class="status" id="status">Ready</div>

    <video id="video" autoplay playsinline muted></video>

    <div class="info">
        <p>Session: <span id="sessionId">-</span></p>
        <p>Status: <span id="connectionStatus">Disconnected</span></p>
    </div>

    <script>
        let pc = null;
        let sessionId = null;
        let ws = null;

        async function start() {
            try {
                updateStatus('Connecting...');

                // Create peer connection
                pc = new RTCPeerConnection({
                    iceServers: [{ urls: 'stun:stun.l.google.com:19302' }]
                });

                // Handle incoming tracks
                pc.ontrack = (evt) => {
                    document.getElementById('video').srcObject = evt.streams[0];
                    updateStatus('Video connected');
                };

                // Handle connection state changes
                pc.onconnectionstatechange = () => {
                    document.getElementById('connectionStatus').textContent = pc.connectionState;
                };

                // Create offer
                const offer = await pc.createOffer();
                await pc.setLocalDescription(offer);

                // Send offer to server
                const response = await fetch('/api/webrtc/offer', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        sdp: offer.sdp,
                        type: offer.type
                    })
                });

                const answer = await response.json();
                sessionId = answer.session_id;
                document.getElementById('sessionId').textContent = sessionId;

                await pc.setRemoteDescription({
                    type: answer.type,
                    sdp: answer.sdp
                });

                updateStatus('WebRTC connected, session: ' + sessionId);

                // Connect WebSocket for audio
                connectWebSocket();

            } catch (err) {
                updateStatus('Error: ' + err.message);
                console.error(err);
            }
        }

        function connectWebSocket() {
            const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
            ws = new WebSocket(protocol + '//' + window.location.host + '/ws/audio/' + sessionId);

            ws.onopen = () => {
                updateStatus('WebSocket connected');
            };

            ws.onmessage = (evt) => {
                const data = JSON.parse(evt.data);
                console.log('Audio ACK:', data);
            };

            ws.onerror = (err) => {
                console.error('WebSocket error:', err);
            };
        }

        function stop() {
            if (pc) {
                pc.close();
                pc = null;
            }
            if (ws) {
                ws.close();
                ws = null;
            }
            if (sessionId) {
                fetch('/api/session/' + sessionId, { method: 'DELETE' });
            }
            sessionId = null;
            document.getElementById('sessionId').textContent = '-';
            updateStatus('Stopped');
        }

        function updateStatus(msg) {
            document.getElementById('status').textContent = msg;
        }
    </script>
</body>
</html>
"""


def run_server(
    host: str = "0.0.0.0",
    port: int = 8010,
    pipeline_factory=None,
    **kwargs
):
    """
    运行 WebRTC 服务器

    Args:
        host: 监听地址
        port: 监听端口
        pipeline_factory: 创建 StreamingPipeline 的工厂函数
        **kwargs: 传递给 create_app 的其他参数
    """
    import uvicorn

    app = create_app(pipeline_factory=pipeline_factory, **kwargs)

    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info"
    )


# ==================== 主入口 ====================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Digital Human WebRTC Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind")
    parser.add_argument("--port", type=int, default=8010, help="Port to bind")
    parser.add_argument("--max-sessions", type=int, default=10, help="Max sessions")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    run_server(
        host=args.host,
        port=args.port,
        max_sessions=args.max_sessions
    )
