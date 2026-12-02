import type { Phase } from '@/lib/api'

type Segment = { start: number; end: number; phase: number }

function segments(labels: number[]): Segment[] {
  const result: Segment[] = []
  labels.forEach((phase, index) => {
    const last = result.at(-1)
    if (last && last.phase === phase && last.end === index) {
      last.end = index + 1
    } else {
      result.push({ start: index, end: index + 1, phase })
    }
  })
  return result
}

type Props = {
  label: string
  labels: number[]
  total: number
  phases: Phase[]
  cursor?: number
}

export function PhaseTimeline({ label, labels, total, phases, cursor }: Props) {
  return (
    <div className="flex items-center gap-3">
      <span className="w-28 shrink-0 text-right text-xs text-muted-foreground">{label}</span>
      <div className="relative h-6 flex-1 overflow-hidden rounded-md bg-muted">
        {segments(labels).map((segment) => (
          <div
            key={segment.start}
            className="absolute inset-y-0"
            title={phases[segment.phase]?.name}
            style={{
              left: `${(segment.start / total) * 100}%`,
              width: `${((segment.end - segment.start) / total) * 100}%`,
              backgroundColor: phases[segment.phase]?.color ?? 'transparent',
            }}
          />
        ))}
        {cursor !== undefined && (
          <div
            className="absolute inset-y-0 w-0.5 bg-foreground"
            style={{ left: `${(cursor / total) * 100}%` }}
          />
        )}
      </div>
    </div>
  )
}
