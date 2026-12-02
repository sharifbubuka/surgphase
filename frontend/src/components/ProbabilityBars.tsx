import type { Phase } from '@/lib/api'

type Props = {
  phases: Phase[]
  probabilities: number[] | null
  current: number | null
}

export function ProbabilityBars({ phases, probabilities, current }: Props) {
  return (
    <div className="flex flex-col gap-2.5">
      {phases.map((phase, index) => {
        const value = probabilities?.[index] ?? 0
        return (
          <div key={phase.id} className="flex flex-col gap-1">
            <div className="flex justify-between text-xs">
              <span className={index === current ? 'font-medium text-foreground' : 'text-muted-foreground'}>
                {phase.name}
              </span>
              <span className="tabular-nums text-muted-foreground">{(value * 100).toFixed(0)}%</span>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-muted">
              <div
                className="h-full rounded-full transition-[width] duration-200"
                style={{ width: `${value * 100}%`, backgroundColor: phase.color }}
              />
            </div>
          </div>
        )
      })}
    </div>
  )
}
