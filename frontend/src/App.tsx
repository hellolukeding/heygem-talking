import { useState, useRef, useEffect } from 'react'
import AvatarVideo from './components/AvatarVideo'
import ControlPanel from './components/ControlPanel'
import MessageList from './components/MessageList'
import TextInput from './components/TextInput'
import StatusIndicator from './components/StatusIndicator'
import { ConnectionState, AvatarState, Message, Stats } from './types'
import './App.css'

function App() {
  const [connectionState, setConnectionState] = useState<ConnectionState>(ConnectionState.DISCONNECTED)
  const [avatarState, setAvatarState] = useState<AvatarState>(AvatarState.IDLE)
  const [messages, setMessages] = useState<Message[]>([])
  const [stats, setStats] = useState<Stats>({ fps: 0, latency: 0 })
  const [micEnabled, setMicEnabled] = useState(true)

  const videoRef = useRef<HTMLVideoElement>(null)
  const [sessionId, setSessionId] = useState<string | null>(null)
  const wsRef = useRef<WebSocket | null>(null)
  const audioContextRef = useRef<AudioContext | null>(null)
  const analyserRef = useRef<AnalyserNode | null>(null)
  const micStreamRef = useRef<MediaStream | null>(null)
  const animationFrameRef = useRef<number | null>(null)

  // 添加消息
  const addMessage = (text: string, isUser: boolean) => {
    setMessages(prev => [
      ...prev,
      {
        id: Date.now(),
        text,
        isUser,
        timestamp: new Date()
      }
    ])
  }

  // 连接 WebSocket
  const connectWebSocket = (sid: string) => {
    const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const wsUrl = `${wsProtocol}//${window.location.host}/ws/audio/${sid}`
    const ws = new WebSocket(wsUrl)
    ws.binaryType = 'arraybuffer'

    ws.onopen = () => {
      console.log('WebSocket connected')
      wsRef.current = ws
    }

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data)
        console.log('WS message:', data)

        if (data.status === 'speaking') {
          setAvatarState(AvatarState.SPEAKING)
          if (data.text) {
            addMessage(data.text, false)
          }
        } else if (data.status === 'idle') {
          setAvatarState(AvatarState.IDLE)
        } else if (data.stats) {
          setStats(data.stats)
        }
      } catch (e) {
        // 非 JSON 消息
      }
    }

    ws.onerror = (error) => {
      console.error('WebSocket error:', error)
    }

    ws.onclose = () => {
      console.log('WebSocket closed')
      wsRef.current = null
    }
  }

  // 发送音频能量到后端
  const sendAudioEnergy = (energy: number) => {
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      const energyData = new Float32Array([energy])
      wsRef.current.send(energyData.buffer)
    }
  }

  // 启动音频分析
  const startAudioAnalysis = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          sampleRate: 16000
        }
      })
      micStreamRef.current = stream

      const audioContext = new AudioContext({ sampleRate: 16000 })
      audioContextRef.current = audioContext

      const source = audioContext.createMediaStreamSource(stream)
      const analyser = audioContext.createAnalyser()
      analyser.fftSize = 256
      source.connect(analyser)
      analyserRef.current = analyser

      const dataArray = new Uint8Array(analyser.frequencyBinCount)

      const analyzeAudio = () => {
        if (!analyserRef.current) return

        analyser.getByteFrequencyData(dataArray)

        // 计算音频能量 (0-1)
        const sum = dataArray.reduce((a, b) => a + b, 0)
        const average = sum / dataArray.length
        const energy = Math.min(1, average / 128) // 归一化到 0-1

        // 发送能量值到后端
        sendAudioEnergy(energy)

        animationFrameRef.current = requestAnimationFrame(analyzeAudio)
      }

      analyzeAudio()
      console.log('Audio analysis started')
    } catch (err) {
      console.error('Failed to start audio analysis:', err)
    }
  }

  // 停止音频分析
  const stopAudioAnalysis = () => {
    if (animationFrameRef.current) {
      cancelAnimationFrame(animationFrameRef.current)
      animationFrameRef.current = null
    }
    if (audioContextRef.current) {
      audioContextRef.current.close()
      audioContextRef.current = null
    }
    if (micStreamRef.current) {
      micStreamRef.current.getTracks().forEach(track => track.stop())
      micStreamRef.current = null
    }
    analyserRef.current = null
  }

  // 启动连接
  const startConnection = async () => {
    try {
      setConnectionState(ConnectionState.CONNECTING)

      // 创建 PeerConnection (使用 Google STUN 服务器)
      const pc = new RTCPeerConnection({
        iceServers: [{ urls: 'stun:stun.l.google.com:19302' }]
      })

      // 保存到 window 以便调试和清理
      ;(window as any).pc = pc

      // ICE 候选收集
      let iceCandidates: any[] = []
      let iceGatheringComplete = false

      pc.onicecandidate = (event) => {
        if (event.candidate) {
          iceCandidates.push(event.candidate.toJSON())
          console.log('ICE candidate collected:', event.candidate.candidate)
        }
      }

      pc.onicegatheringstatechange = () => {
        console.log('ICE gathering state:', pc.iceGatheringState)
        if (pc.iceGatheringState === 'complete') {
          iceGatheringComplete = true
        }
      }

      // 处理远程视频流
      pc.ontrack = (event) => {
        console.log('Received remote track:', event.track.kind)
        if (videoRef.current && event.streams[0]) {
          videoRef.current.srcObject = event.streams[0]
          // 隐藏占位图
          const placeholder = videoRef.current.parentElement?.querySelector('.absolute')
          if (placeholder) {
            (placeholder as HTMLElement).style.display = 'none'
          }
        }
      }

      // 监控连接状态
      pc.onconnectionstatechange = () => {
        console.log('Connection state:', pc.connectionState)
        if (pc.connectionState === 'connected') {
          setConnectionState(ConnectionState.CONNECTED)
          setAvatarState(AvatarState.IDLE)
        } else if (pc.connectionState === 'failed' || pc.connectionState === 'disconnected') {
          setConnectionState(ConnectionState.ERROR)
        }
      }

      // 获取本地音频流
      try {
        if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
          const stream = await navigator.mediaDevices.getUserMedia({
            audio: {
              echoCancellation: true,
              noiseSuppression: true,
              sampleRate: 16000
            }
          })
          stream.getAudioTracks().forEach(track => pc.addTrack(track, stream))
        } else {
          console.warn('mediaDevices not available - HTTPS required for microphone access')
        }
      } catch (err) {
        console.warn('Could not get audio:', err)
      }

      // 添加接收视频的 transceiver (重要：让服务器知道我们要接收视频)
      pc.addTransceiver('video', { direction: 'recvonly' })

      // 创建 Offer
      const offer = await pc.createOffer()
      await pc.setLocalDescription(offer)

      // 等待 ICE 收集完成 (最多等待 3 秒)
      console.log('Waiting for ICE gathering...')
      await new Promise<void>((resolve) => {
        if (pc.iceGatheringState === 'complete') {
          resolve()
        } else {
          const checkState = () => {
            if (pc.iceGatheringState === 'complete') {
              pc.removeEventListener('icegatheringstatechange', checkState)
              resolve()
            }
          }
          pc.addEventListener('icegatheringstatechange', checkState)
          // 超时处理
          setTimeout(() => {
            pc.removeEventListener('icegatheringstatechange', checkState)
            resolve()
          }, 3000)
        }
      })
      console.log('ICE gathering complete, state:', pc.iceGatheringState)

      // 发送 Offer 到服务器 (包含收集到的 ICE 候选)
      const apiBase = window.location.origin
      const response = await fetch(`${apiBase}/api/webrtc/offer`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          sdp: pc.localDescription?.sdp,
          type: pc.localDescription?.type,
          iceCandidates: iceCandidates
        })
      })

      if (!response.ok) {
        throw new Error('Failed to send offer')
      }

      const answer = await response.json()
      setSessionId(answer.session_id)

      await pc.setRemoteDescription({
        type: answer.type,
        sdp: answer.sdp
      })

      // 连接 WebSocket
      connectWebSocket(answer.session_id)

      // 启动音频分析
      await startAudioAnalysis()

    } catch (error) {
      console.error('Connection error:', error)
      setConnectionState(ConnectionState.ERROR)
    }
  }

  // 停止连接
  const stopConnection = async () => {
    // 停止音频分析
    stopAudioAnalysis()

    // 关闭 WebSocket
    if (wsRef.current) {
      wsRef.current.close()
    }

    // 关闭 PeerConnection
    const pc = (window as any).pc
    if (pc) {
      pc.close()
    }

    // 通知服务器
    if (sessionId) {
      try {
        await fetch(`${window.location.origin}/api/session/${sessionId}`, {
          method: 'DELETE'
        })
      } catch (e) {
        console.error('Failed to close session:', e)
      }
    }

    setConnectionState(ConnectionState.DISCONNECTED)
    setAvatarState(AvatarState.IDLE)
    setSessionId(null)
  }

  // 发送文字消息
  const sendTextMessage = async (text: string) => {
    addMessage(text, true)
    setAvatarState(AvatarState.THINKING)

    try {
      const response = await fetch(`${window.location.origin}/api/session/${sessionId}/text`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text })
      })

      if (!response.ok) {
        throw new Error('Failed to send text')
      }
    } catch (error) {
      console.error('Send text error:', error)
      setAvatarState(AvatarState.IDLE)
    }
  }

  // 切换麦克风
  const toggleMic = () => {
    if (micStreamRef.current) {
      const audioTracks = micStreamRef.current.getAudioTracks()
      audioTracks.forEach(track => {
        track.enabled = !track.enabled
      })
      setMicEnabled(!micEnabled)
    }
  }

  // 清理
  useEffect(() => {
    return () => {
      stopConnection()
    }
  }, [])

  return (
    <div className="min-h-screen bg-gradient-to-br from-gray-900 via-gray-800 to-gray-900 text-white">
      {/* 顶部导航 */}
      <header className="border-b border-gray-700 bg-gray-900/50 backdrop-blur-sm sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-4 py-3 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-blue-500 to-purple-600 flex items-center justify-center">
              <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 10l4.553-2.276A1 1 0 012 8.618v6.764a1 1 0 01-1.447.894L15 14M5 18h8a2 2 0 002 2v8a2 2 0 002 2z" />
              </svg>
            </div>
            <div>
              <h1 className="font-bold text-lg">数字人交互系统</h1>
              <p className="text-xs text-gray-400">Digital Human Interaction</p>
            </div>
          </div>
          <div className="flex items-center gap-4">
            <StatusIndicator state={connectionState} />
            {stats.fps > 0 && (
              <div className="text-xs text-gray-400">
                {stats.fps} FPS | {stats.latency}ms
              </div>
            )}
          </div>
        </div>
      </header>

      {/* 主内容 */}
      <main className="max-w-7xl mx-auto px-4 py-6">
        <div className="grid lg:grid-cols-3 gap-6">
          {/* 左侧：数字人视频 */}
          <div className="lg:col-span-2">
            <div className="bg-gray-800 rounded-3xl p-4">
              <AvatarVideo state={avatarState} videoRef={videoRef} />
            </div>

            {/* 文字输入 */}
            <div className="mt-4">
              <TextInput
                onSend={sendTextMessage}
                disabled={connectionState !== ConnectionState.CONNECTED}
              />
            </div>
          </div>

          {/* 右侧：控制面板和消息 */}
          <div className="space-y-4">
            <ControlPanel
              isConnected={connectionState === ConnectionState.CONNECTED}
              onStart={startConnection}
              onStop={stopConnection}
              onToggleMic={toggleMic}
              micEnabled={micEnabled}
            />

            <MessageList messages={messages} />

            {/* 使用说明 */}
            <div className="bg-gray-800/50 rounded-2xl p-4">
              <h3 className="text-white font-medium mb-2">使用说明</h3>
              <ul className="text-gray-400 text-sm space-y-1">
                <li>1. 点击"开始对话"建立连接</li>
                <li>2. 允许浏览器访问麦克风</li>
                <li>3. 对着麦克风说话或输入文字</li>
                <li>4. 数字人将实时响应您的输入</li>
              </ul>
            </div>
          </div>
        </div>
      </main>

      {/* 底部信息 */}
      <footer className="border-t border-gray-800 mt-8">
        <div className="max-w-7xl mx-auto px-4 py-4 text-center text-gray-500 text-sm">
          <p>Powered by DINet + WeNet + WebRTC</p>
          <p className="mt-1">RTX 5090 Optimized | FP16 Accelerated</p>
        </div>
      </footer>
    </div>
  )
}

export default App
