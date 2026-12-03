import type { Comparison } from '../../data/types.gen'
import { rho } from '../../lib/format'

export interface ForestRow {
  label: string
  comparison: Comparison | undefined
}

/**
 * Paired differences in mean within-patch Spearman (a minus b), each with its 95% bootstrap interval,
 * on one shared axis with a line at zero and, when a hypothesis names one, the gap it needed.
 */
export function ForestPlot({ rows, threshold }: { rows: ForestRow[]; threshold?: number }) {
  const found = rows.flatMap((r) => (r.comparison ? [r.comparison] : []))
  const lo = Math.min(0, threshold ?? 0, ...found.map((c) => c.ci[0]))
  const hi = Math.max(0, threshold ?? 0, ...found.map((c) => c.ci[1]))
  const pad = (hi - lo || 0.1) * 0.08
  // Differences near zero need a fifth decimal to show their sign.
  const show = (v: number) => rho(v, true, Math.abs(v) < 0.001 ? 5 : 4)
  const x = (v: number) => `${((v - (lo - pad)) / (hi - lo + 2 * pad)) * 100}%`
  return (
    <div>
      {rows.map(({ label, comparison: c }) => (
        <div key={label} className="grid grid-cols-[minmax(0,260px)_minmax(80px,1fr)_290px] items-center gap-4 border-b border-line py-1.5">
          <span className="text-ink-2">{label}</span>
          <span className="relative h-5">
            <span className="absolute inset-y-0 w-px bg-ink-2" style={{ left: x(0) }} />
            {threshold !== undefined && <span className="absolute inset-y-0 border-l border-dashed" style={{ left: x(threshold), borderColor: 'var(--hit)' }} />}
            {c && (
              <>
                <span className="absolute top-1/2 h-0.5 -translate-y-1/2 bg-ink" style={{ left: x(c.ci[0]), width: `max(1px, calc(${x(c.ci[1])} - ${x(c.ci[0])}))` }} />
                <span className="absolute top-1/2 size-2 -translate-1/2 bg-ink" style={{ left: x(c.meanDifference) }} />
              </>
            )}
          </span>
          {c ? (
            <span className="whitespace-nowrap">
              <span className="num text-base">{show(c.meanDifference)}</span>{' '}
              <span className="text-ink-2">
                [{show(c.ci[0])}, {show(c.ci[1])}]
              </span>{' '}
              <span className="text-muted">
                ahead {Math.round(c.shareABetter * c.nPatches)}/{c.nPatches}
              </span>
            </span>
          ) : (
            <span className="text-muted">not computed</span>
          )}
        </div>
      ))}
      {threshold !== undefined && (
        <p className="mt-1 mb-0 text-xs text-muted">
          Dashed: the {rho(threshold, true, 2)} gap the hypothesis needed. Solid: zero.
        </p>
      )}
    </div>
  )
}
