import { RefObject } from 'react'
import { AvatarState } from '../types'
import AudioWaveform from './AudioWaveform'

interface AvatarVideoProps {
  state: AvatarState
  videoRef: RefObject<HTMLVideoElement | null>
}

const stateConfig = {
  [AvatarState.IDLE]: { ring: 'bg-gray-600', text: '等待中' },
  [AvatarState.LISTENING]: { ring: 'bg-blue-500', text: '正在聆听...' },
  [AvatarState.THINKING]: { ring: 'bg-yellow-500', text: '思考中...' },
  [AvatarState.SPEAKING]: { ring: 'bg-green-500', text: '正在说话' }
}

export default function AvatarVideo({ state, videoRef }: AvatarVideoProps) {
  const config = stateConfig[state] || stateConfig[AvatarState.IDLE]

  return (
    <div className="relative">
      {/* 脉冲环 */}
      {state !== AvatarState.IDLE && (
        <div className={`absolute inset-0 rounded-3xl ${config.ring} opacity-30 pulse-ring`}></div>
      )}

      {/* 视频容器 */}
      <div className={`relative rounded-3xl overflow-hidden bg-gray-800 ${
        state === AvatarState.SPEAKING ? 'speaking' : ''
      }`}>
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
          className="w-full h-full object-cover"
          style={{ aspectRatio: '1/1' }}
        />

        {/* 占位图 */}
        <div className="absolute inset-0 flex items-center justify-center bg-gradient-to-br from-gray-800 to-gray-900">
          <div className="text-center">
            <div className="w-32 h-32 mx-auto mb-4 rounded-full bg-gradient-to-br from-blue-500 to-purple-600 flex items-center justify-center">
              <svg className="w-16 h-16 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M16 7a4 4 0 11-8 0 4 4 0 018 0zM12 14a7 7 0 00-7 7h14a7 7 0 00-7-7z" />
              </svg>
            </div>
            <p className="text-gray-400">等待连接...</p>
          </div>
        </div>

        {/* 状态指示器 */}
        <div className="absolute bottom-4 left-4 right-4">
          <div className="bg-black/50 backdrop-blur-sm rounded-xl px-4 py-2 flex items-center justify-between">
            <span className="text-white text-sm">{config.text}</span>
            <AudioWaveform isActive={state === AvatarState.SPEAKING} />
          </div>
        </div>
      </div>
    </div>
  )
}
