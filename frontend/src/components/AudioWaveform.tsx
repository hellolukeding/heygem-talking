interface AudioWaveformProps {
  isActive: boolean
}

export default function AudioWaveform({ isActive }: AudioWaveformProps) {
  return (
    <div className="flex items-center justify-center gap-1 h-10">
      {[...Array(5)].map((_, i) => (
        <div
          key={i}
          className={`w-1 bg-blue-400 rounded-full transition-all ${
            isActive ? 'animate-[wave_0.5s_ease-in-out_infinite]' : ''
          }`}
          style={{
            height: isActive ? undefined : '10px',
            animationDelay: `${i * 0.1}s`
          }}
        />
      ))}
    </div>
  )
}
