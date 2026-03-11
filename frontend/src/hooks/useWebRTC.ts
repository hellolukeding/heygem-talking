import { useState, useRef, useCallback, useEffect } from 'react'
import { ConnectionState, AvatarState, Message, Stats, WebSocketMessage } from '../types'

const API_BASE = window.location.origin

export function useWebRTC() {
  const [connectionState, setConnectionState] = useState<ConnectionState>(ConnectionState.DISCONNECTED)
  const [avatarState, setAvatarState] = useState<AvatarState>(AvatarState.IDLE)
  const [messages, setMessages] = useState<Message[]>([])
  const [sessionId, setSessionId] = useState<string | null>(null)
  const [stats, setStats] = useState<Stats>({ fps: 0, latency: 0 })
  const [micEnabled, setMicEnabled] = useState(true)

  const videoRef = useRef<HTMLVideoElement>(null)
  const pcRef = useRef<RTCPeerConnection | null>(null)
  const wsRef = useRef<WebSocket | null>(null)
  const mediaStreamRef = useRef<MediaStream | null>(null)

  // 添加消息
  const addMessage = useCallback((text: string, isUser: boolean) => {
    setMessages(prev => [
      ...prev,
      { id: Date.now(), text, isUser, timestamp: new Date() }
    ])
  }, [])

  // 连接 WebSocket
  const connectWebSocket = useCallback((sid: string) => {
    const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const wsUrl = `${wsProtocol}//${window.location.host}/ws/audio/${sid}`
    const ws = new WebSocket(wsUrl)
    wsRef.current = ws

    ws.onopen = () => console.log('WebSocket connected')

    ws.onmessage = (event) => {
      try {
        const data: WebSocketMessage = JSON.parse(event.data)
        if (data.status === 'speaking') {
          setAvatarState(AvatarState.SPEAKING)
          if (data.text) addMessage(data.text, false)
        } else if (data.status === 'idle') {
          setAvatarState(AvatarState.IDLE)
        }
        if (data.stats) setStats(data.stats)
      } catch { /* ignore parse errors */ }
    }

    ws.onclose = () => console.log('WebSocket closed')
    ws.onerror = (err) => console.error('WebSocket error:', err)
  }, [addMessage])

  // 启动连接
  const startConnection = useCallback(async () => {
    try {
      setConnectionState(ConnectionState.CONNECTING)

      const pc = new RTCPeerConnection({
        iceServers: [{ urls: 'stun:stun.l.google.com:19302' }]
      })
      pcRef.current = pc

      pc.ontrack = (event) => {
        if (videoRef.current && event.streams[0]) {
          videoRef.current.srcObject = event.streams[0]
        }
      }

      pc.onconnectionstatechange = () => {
        if (pc.connectionState === 'connected') {
          setConnectionState(ConnectionState.CONNECTED)
          setAvatarState(AvatarState.IDLE)
        } else if (['failed', 'disconnected'].includes(pc.connectionState)) {
          setConnectionState(ConnectionState.ERROR)
        }
      }

      // 获取本地音频
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: { echoCancellation: true, noiseSuppression: true, sampleRate: 16000 }
        })
        mediaStreamRef.current = stream
        stream.getAudioTracks().forEach(track => pc.addTrack(track, stream))
      } catch (err) {
        console.warn('Could not get audio:', err)
      }

      // 创建并发送 Offer
      const offer = await pc.createOffer()
      await pc.setLocalDescription(offer)

      const response = await fetch(`${API_BASE}/api/webrtc/offer`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sdp: offer.sdp, type: offer.type })
      })

      if (!response.ok) throw new Error('Failed to send offer')

      const answer = await response.json()
      setSessionId(answer.session_id)

      await pc.setRemoteDescription({ type: answer.type, sdp: answer.sdp })
      connectWebSocket(answer.session_id)

    } catch (error) {
      console.error('Connection error:', error)
      setConnectionState(ConnectionState.ERROR)
    }
  }, [connectWebSocket])

  // 停止连接
  const stopConnection = useCallback(async () => {
    if (wsRef.current) { wsRef.current.close(); wsRef.current = null }
    if (pcRef.current) { pcRef.current.close(); pcRef.current = null }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach(track => track.stop())
      mediaStreamRef.current = null
    }
    if (sessionId) {
      try {
        await fetch(`${API_BASE}/api/session/${sessionId}`, { method: 'DELETE' })
      } catch (e) {
        console.error('Failed to close session:', e)
      }
    }
    setConnectionState(ConnectionState.DISCONNECTED)
    setAvatarState(AvatarState.IDLE)
    setSessionId(null)
  }, [sessionId])

  // 发送文字消息
  const sendTextMessage = useCallback(async (text: string) => {
    addMessage(text, true)
    setAvatarState(AvatarState.THINKING)
    try {
      const response = await fetch(`${API_BASE}/api/session/${sessionId}/text`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text })
      })
      if (!response.ok) throw new Error('Failed to send text')
    } catch (error) {
      console.error('Send text error:', error)
      setAvatarState(AvatarState.IDLE)
    }
  }, [sessionId, addMessage])

  // 切换麦克风
  const toggleMic = useCallback(() => {
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getAudioTracks().forEach(track => {
        track.enabled = !track.enabled
      })
      setMicEnabled(!micEnabled)
    }
  }, [micEnabled])

  // 清理
  useEffect(() => {
    return () => {
      wsRef.current?.close()
      pcRef.current?.close()
      mediaStreamRef.current?.getTracks().forEach(track => track.stop())
    }
  }, [])

  return {
    connectionState,
    avatarState,
    messages,
    stats,
    sessionId,
    micEnabled,
    videoRef,
    startConnection,
    stopConnection,
    sendTextMessage,
    toggleMic,
    addMessage,
  }
}
