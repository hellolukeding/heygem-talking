import { ConnectionState } from '../types'

interface StatusIndicatorProps {
  state: ConnectionState
}

const stateConfig = {
  [ConnectionState.DISCONNECTED]: { color: 'bg-gray-500', text: '未连接' },
  [ConnectionState.CONNECTING]: { color: 'bg-yellow-500', text: '连接中...' },
  [ConnectionState.CONNECTED]: { color: 'bg-green-500', text: '已连接' },
  [ConnectionState.ERROR]: { color: 'bg-red-500', text: '连接错误' }
}

export default function StatusIndicator({ state }: StatusIndicatorProps) {
  const config = stateConfig[state] || stateConfig[ConnectionState.DISCONNECTED]

  return (
    <div className="flex items-center gap-2">
      <div className={`w-3 h-3 rounded-full ${config.color} ${
        state === ConnectionState.CONNECTING ? 'animate-pulse' : ''
      }`}></div>
      <span className="text-gray-300 text-sm">{config.text}</span>
    </div>
  )
}
