import type { Actual } from '../../data/types.gen'

interface Props {
  before: number
  /** The model's forecast change, or null when it made no call. */
  pred: number | null
  /** Rank-only models get a direction marker instead of a bar: their numbers are not presence. */
  scale: 'delta' | 'rank'
  actual: Actual | null
  /** Presence at the right edge of the track, shared by every row of a patch. */
  max: number
  height?: number
}

const tone = (v: number) => (v < 0 ? 'var(--fall)' : 'var(--rise)')

/**
 * Presence before the patch (tick), the forecast (outlined bar, upper lane) and what pro teams did (solid
 * bar, lower lane), on one axis from 0 to `max`. The actual bar carries data-rv="actual" so the reveal
 * timeline can grow it out of the tick.
 */
export function PresenceTrack({ before, pred, scale, actual, max, height = 22 }: Props) {
  const x = (v: number) => Math.min(1, Math.max(0, v / max)) * 100
  const lane = Math.round(height * 0.3)
  const span = (to: number) => ({ left: `${Math.min(x(before), x(to))}%`, width: `max(2px, ${Math.abs(x(to) - x(before))}%)` })
  return (
    <div className="relative" style={{ height }} aria-hidden>
      <div className="absolute inset-x-0 top-1/2 h-px bg-line" />
      {pred !== null && pred !== 0 && scale === 'delta' && (
        <div
          data-rv="forecast"
          className="absolute"
          style={{
            ...span(before + pred),
            top: Math.round(height * 0.12),
            height: lane,
            border: `1.5px solid ${tone(pred)}`,
            background: `color-mix(in srgb, ${tone(pred)} 20%, transparent)`,
          }}
        />
      )}
      {pred !== null && pred !== 0 && scale === 'rank' && (
        <svg
          data-rv="forecast"
          className="absolute"
          width={lane + 2}
          height={lane + 2}
          viewBox="0 0 8 8"
          style={{ top: Math.round(height * 0.12) - 1, left: `calc(${x(before)}% + ${pred < 0 ? -(lane + 5) : 4}px)` }}
        >
          <path d={pred < 0 ? 'M7 1v6L1 4z' : 'M1 1v6l6-3z'} fill="none" stroke={tone(pred)} strokeWidth="1.5" />
        </svg>
      )}
      {actual && (
        <div
          data-rv="actual"
          className="absolute"
          style={{
            ...span(actual.presence),
            bottom: Math.round(height * 0.12),
            height: lane,
            background: tone(actual.delta),
            transformOrigin: actual.delta < 0 ? 'right center' : 'left center',
          }}
        />
      )}
      <div className="absolute inset-y-0 w-0.5 -translate-x-1/2 bg-ink" style={{ left: `${x(before)}%` }} />
    </div>
  )
}
