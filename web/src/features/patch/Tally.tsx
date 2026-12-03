import type { Derived } from '../../data/derive'
import type { PatchIndex } from '../../data/types.gen'

const hits = (calls: Derived['fallers']) => calls.filter((c) => c.verdict === 'top10').length

/**
 * How the forecast did on this patch, in counts a coach can read: calls with the right direction among the
 * champions the patch changed, and top-10 calls that were among the 10 biggest actual movers. Hidden until
 * the reveal reaches it.
 */
export function Tally({ index, derived }: { index: PatchIndex; derived: Derived }) {
  if (index.status !== 'scored')
    return (
      <p className="m-0 text-ink-2" data-testid="forecast-note">
        Forecast only: the {index.games.toLocaleString()} pro games on {index.id} are not scored in this build.
      </p>
    )
  const items: [value: string, label: string][] = [
    [`${derived.changedRight}/${derived.changedScored}`, 'changed champions moved as called'],
    [`${hits(derived.fallers)}/${derived.fallers.length}`, 'top fallers hit'],
    [`${hits(derived.risers)}/${derived.risers.length}`, 'top risers hit'],
  ]
  return (
    <div data-rv="late" data-testid="tally" className="flex flex-wrap items-baseline gap-x-7 gap-y-1">
      {items.map(([value, label]) => (
        <span key={label} className="text-ink-2">
          <span className="num mr-1.5 text-[22px] text-ink">{value}</span>
          {label}
        </span>
      ))}
    </div>
  )
}
