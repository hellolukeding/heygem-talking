// 连接状态枚举
export enum ConnectionState {
  DISCONNECTED = 'disconnected',
  CONNECTING = 'connecting',
  CONNECTED = 'connected',
  ERROR = 'error'
}

// 数字人状态枚举
export enum AvatarState {
  IDLE = 'idle',
  LISTENING = 'listening',
  THINKING = 'thinking',
  SPEAKING = 'speaking'
}

// 消息接口
export interface Message {
  id: number
  text: string
  isUser: boolean
  timestamp: Date
}

// 统计信息接口
export interface Stats {
  fps: number
  latency: number
}

// WebSocket 消息接口
export interface WebSocketMessage {
  status: string
  text?: string
  stats?: Stats
  audio_received?: number
  buffer_size?: number
}
